"""True-streaming CPU ASR powered by sherpa-onnx (Streaming Paraformer ZH/EN + Silero VAD).

Runs 100% on CPU (0 MiB GPU VRAM, leaving the entire GPU for SGLang/vLLM) with:
- Real-time 16 kHz PCM16 ingestion over WebSocket (`/gateway/v1/audio/stream`)
- Silero neural VAD gating + 320 ms pre-roll ring buffer (never clips first syllable)
- Incremental `partial` transcript emission every ~80-160 ms while speaking
- Crisp ~200 ms endpointing into `final` transcripts so desktop HUD can fire
  instant mid-utterance stop/barge-in without waiting for full sentence silence.
"""

from __future__ import annotations

from collections import deque
import importlib.util
import io
import logging
import os
from pathlib import Path
import re
import threading
import time
import urllib.request
from typing import Any, Callable
import wave

try:
    import numpy as np
except ImportError:  # Base installations can still use the gateway without local speech.
    np = None

from ..config import default_home

logger = logging.getLogger("openskydive.gateway.streaming_asr")

SAMPLE_RATE = 16000
VAD_WINDOW_SAMPLES = 512  # 32 ms @ 16 kHz (Silero VAD native frame)
DEFAULT_PARAFORMER_REPO = "csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en"
DEFAULT_SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
DEFAULT_SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
DEFAULT_DPDFNET4_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet4.onnx"
)
DEFAULT_GTCRN_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
)
DEFAULT_MODEL_SUBDIR = "streaming-paraformer-bilingual-zh-en"
DEFAULT_SENSEVOICE_SUBDIR = "sense-voice-zh-en-ja-ko-yue-int8"

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_QWEN3_ASR_PREFIX_RE = re.compile(r"^(?:language\s+[^<]+)?<asr_text>\s*", re.IGNORECASE)
DEFAULT_QWEN3_ASR_MODEL = "/data/models/Qwen3-ASR-1.7B-hf"
DEFAULT_QWEN3_ASR_CONTEXT = (
    "浏览器, Chrome, Safari, Firefox, Edge, 哔哩哔哩, B站, 小红书, 知乎, 微博, 抖音, "
    "淘宝, 京东, 微信, 飞书, 钉钉, GitHub, YouTube, Google, tab, 标签页, 关闭, 停止, 停下, 打开"
)
_FILLER_ONLY_SET = {
    "呃",
    "嗯",
    "啊",
    "哦",
    "噢",
    "额",
    "唔",
    "唉",
    "uh",
    "um",
    "ah",
    "er",
    "hm",
    "hmm",
    "he",
    "ha",
    "oh",
    "eh",
    "the",
    "a",
    "an",
    "to",
    "of",
    "it",
    "is",
    "in",
    "and",
    "or",
    "so",
    "but",
    "this",
    "that",
    "my",
    "you",
    "we",
}
_REPEATED_CHAR_HALLUCINATION_RE = re.compile(r"^(.)\1{2,}$")


def sherpa_onnx_installed() -> bool:
    return np is not None and importlib.util.find_spec("sherpa_onnx") is not None


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("Local streaming speech requires NumPy. Install openskydive[asr].")


def default_sherpa_models_dir() -> Path:
    env = (os.environ.get("OPENSKYDIVE_SHERPA_DIR") or "").strip()
    if env:
        return Path(env).expanduser()
    return default_home() / "models" / "sherpa-onnx"


def _find_model_files(base_dir: Path) -> tuple[Path, Path, Path, Path] | None:
    """Return (encoder, decoder, tokens, silero_vad) if all exist and are non-empty."""
    candidates = [base_dir, base_dir / DEFAULT_MODEL_SUBDIR]
    for model_dir in candidates:
        tokens = model_dir / "tokens.txt"
        encoder = model_dir / "encoder.int8.onnx"
        if not encoder.exists():
            encoder = model_dir / "encoder.onnx"
        decoder = model_dir / "decoder.int8.onnx"
        if not decoder.exists():
            decoder = model_dir / "decoder.onnx"
        if tokens.exists() and encoder.exists() and decoder.exists():
            vad = base_dir / "silero_vad.onnx"
            if not vad.exists():
                vad = model_dir / "silero_vad.onnx"
            if vad.exists() and vad.stat().st_size > 0:
                return encoder, decoder, tokens, vad
    return None


def ensure_sherpa_models(base_dir: Path | None = None) -> tuple[Path, Path, Path, Path]:
    """Ensure Streaming Paraformer (bilingual ZH/EN int8) and Silero VAD ONNX files exist."""
    root = (base_dir or default_sherpa_models_dir()).expanduser()
    found = _find_model_files(root)
    if found is not None:
        return found

    para_dir = root / DEFAULT_MODEL_SUBDIR
    para_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "huggingface_hub is required to auto-download sherpa-onnx Streaming Paraformer weights"
        ) from exc

    for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"):
        dest = para_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            logger.info("Downloading %s/%s -> %s", DEFAULT_PARAFORMER_REPO, fname, dest)
            hf_hub_download(
                repo_id=DEFAULT_PARAFORMER_REPO,
                filename=fname,
                local_dir=str(para_dir),
            )

    vad_path = root / "silero_vad.onnx"
    if not vad_path.exists() or vad_path.stat().st_size == 0:
        logger.info("Downloading silero_vad.onnx -> %s", vad_path)
        urllib.request.urlretrieve(DEFAULT_SILERO_VAD_URL, str(vad_path))

    found = _find_model_files(root)
    if found is None:
        raise RuntimeError(f"Failed to locate downloaded sherpa-onnx models under {root}")
    return found


def pcm16_bytes_to_float32(pcm16: bytes) -> np.ndarray:
    """Convert raw 16 kHz mono PCM16LE bytes into a float32 numpy array in [-1, 1]."""
    _require_numpy()
    n = len(pcm16) // 2
    if n <= 0:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(pcm16[: n * 2], dtype="<i2").astype(np.float32) / 32768.0


def wav_bytes_to_float32_16k(audio_bytes: bytes) -> np.ndarray | None:
    """Decode PCM16 WAV bytes directly into a 16 kHz mono float32 numpy array."""
    if np is None or len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF":
        return None
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sampwidth != 2 or not frames:
            return None
        pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1)
        if rate != SAMPLE_RATE and len(pcm) > 1:
            new_len = max(1, int(round(len(pcm) * float(SAMPLE_RATE) / float(rate))))
            x_old = np.linspace(0.0, 1.0, num=len(pcm), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
        return pcm
    except Exception:  # noqa: BLE001
        return None


_APP_PHONETIC_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Common Chinese-accented ASR slips for popular English desktop apps in voice commands.
    (
        re.compile(
            r"(?:(?<=^)|(?<=[\u4e00-\u9fff\s]))"
            r"(?:fire\s*force|file\s*source|fire\s*fox|firerefox|firef|file\s*f|filef|fif)"
            r"(?=$|[\s，,。.！!？?\u4e00-\u9fff])",
            re.I,
        ),
        "Firefox",
    ),
    (re.compile(r"\bwe\s*chat\b", re.I), "WeChat"),
    (re.compile(r"\bvs\s*code\b", re.I), "VSCode"),
    (re.compile(r"\bsub\s*lime(?:\s*text)?\b", re.I), "Sublime Text"),
    # Common SenseVoice Chinese homophone slips for "停下来" / "停下" (tíng -> tīng/qǐng).
    (re.compile(r"[听请]下来"), "停下来"),
    (re.compile(r"(?:(?<=^)|(?<=[，,、\s])|(?<=[先快就再]))听下(?=$|[，,。.！!？?吧呀啊])"), "停下"),
)


def _clean_transcript(text: str) -> str:
    """Strip ASR metadata tags, drop 1-letter noise hallucinations, and fix common app slips."""
    cleaned = _QWEN3_ASR_PREFIX_RE.sub("", text or "")
    cleaned = _SENSEVOICE_TAG_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.strip().split())
    stripped_punc = cleaned.strip("，,。.！!？?、~… \t\n").lower()
    if not stripped_punc or stripped_punc in _FILLER_ONLY_SET:
        return ""
    # Single-letter ASCII utterances ("H.", "A.", "S.") or repeated-char echo hallucinations
    # ("你你你你你", "啊啊啊") are mic/breath artifacts, never valid desktop commands.
    if len(stripped_punc) == 1 and stripped_punc.isascii() and stripped_punc.isalpha():
        return ""
    if _REPEATED_CHAR_HALLUCINATION_RE.match(stripped_punc):
        return ""
    for pat, repl in _APP_PHONETIC_FIXES:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def ensure_silero_vad(base_dir: Path | None = None) -> Path:
    """Ensure only silero_vad.onnx exists (without downloading SenseVoice or Paraformer)."""
    root = (base_dir or default_sherpa_models_dir()).expanduser()
    for candidate in (root / "silero_vad.onnx", root / DEFAULT_SENSEVOICE_SUBDIR / "silero_vad.onnx"):
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    root.mkdir(parents=True, exist_ok=True)
    vad_path = root / "silero_vad.onnx"
    logger.info("Downloading silero_vad.onnx -> %s", vad_path)
    urllib.request.urlretrieve(DEFAULT_SILERO_VAD_URL, str(vad_path))
    if not vad_path.exists() or vad_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to download silero_vad.onnx to {vad_path}")
    return vad_path


def ensure_denoiser_model(
    base_dir: Path | None = None,
    preference: str = "auto",
) -> tuple[str, Path] | None:
    """Locate (or download if online) a sherpa-onnx neural speech denoiser (DPDFNet4 or GTCRN)."""
    pref = (preference or "auto").strip().lower()
    if pref in {"off", "none", "0", "false"}:
        return None
    root = (base_dir or default_sherpa_models_dir()).expanduser()
    candidates: list[tuple[str, str, str]] = []
    if pref in {"dpdfnet4", "dpdfnet", "auto"}:
        candidates.append(("dpdfnet4", "dpdfnet4.onnx", DEFAULT_DPDFNET4_URL))
    if pref in {"gtcrn", "auto"}:
        candidates.append(("gtcrn", "gtcrn_simple.onnx", DEFAULT_GTCRN_URL))
    for kind, fname, _url in candidates:
        p = root / fname
        if p.exists() and p.stat().st_size > 0:
            return kind, p
    if os.environ.get("HF_HUB_OFFLINE", "").strip() in {"1", "true", "yes"}:
        return None
    root.mkdir(parents=True, exist_ok=True)
    for kind, fname, url in candidates:
        dest = root / fname
        try:
            logger.info("Downloading neural speech denoiser %s -> %s", fname, dest)
            urllib.request.urlretrieve(url, str(dest))
            if dest.exists() and dest.stat().st_size > 0:
                return kind, dest
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to download denoiser %s: %s", fname, exc)
    return None


def create_online_denoiser(
    kind: str,
    model_path: Path,
    *,
    attenuation_limit_db: float = 40.0,
    num_threads: int = 2,
) -> Any:
    """Create a per-stream sherpa-onnx OnlineSpeechDenoiser (DPDFNet4 or GTCRN)."""
    import sherpa_onnx

    mcfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
        num_threads=max(1, int(num_threads)),
        provider="cpu",
    )
    if kind == "gtcrn":
        mcfg.gtcrn.model = str(model_path)
    else:
        mcfg.dpdfnet.model = str(model_path)
        mcfg.dpdfnet.attenuation_limit_db = float(attenuation_limit_db)
    cfg = sherpa_onnx.OnlineSpeechDenoiserConfig(model=mcfg)
    return sherpa_onnx.OnlineSpeechDenoiser(cfg)


def create_offline_denoiser(
    kind: str,
    model_path: Path,
    *,
    attenuation_limit_db: float = 40.0,
    num_threads: int = 2,
) -> Any:
    """Create a batch sherpa-onnx OfflineSpeechDenoiser (DPDFNet4 or GTCRN)."""
    import sherpa_onnx

    mcfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
        num_threads=max(1, int(num_threads)),
        provider="cpu",
    )
    if kind == "gtcrn":
        mcfg.gtcrn.model = str(model_path)
    else:
        mcfg.dpdfnet.model = str(model_path)
        mcfg.dpdfnet.attenuation_limit_db = float(attenuation_limit_db)
    cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(model=mcfg)
    return sherpa_onnx.OfflineSpeechDenoiser(cfg)


class _HighPass80Hz:
    """Stateful 1st-order ~80 Hz high-pass filter at 16 kHz to strip DC, fan hum & desk thuds."""

    def __init__(self, alpha: float = 0.969) -> None:
        self._alpha = float(alpha)
        self._prev_x = 0.0
        self._prev_y = 0.0

    def reset(self) -> None:
        self._prev_x = 0.0
        self._prev_y = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        if samples.size == 0:
            return samples
        a = self._alpha
        try:
            from scipy.signal import lfilter

            b = np.array([a, -a], dtype=np.float32)
            a_coef = np.array([1.0, -a], dtype=np.float32)
            zi = np.array([a * (self._prev_y - self._prev_x)], dtype=np.float32)
            out, _zf = lfilter(b, a_coef, samples.astype(np.float32, copy=False), zi=zi)
            self._prev_x = float(samples[-1])
            self._prev_y = float(out[-1])
            return np.asarray(out, dtype=np.float32)
        except Exception:  # noqa: BLE001
            out = np.empty_like(samples, dtype=np.float32)
            px = self._prev_x
            py = self._prev_y
            for i in range(samples.size):
                x = float(samples[i])
                y = a * (py + x - px)
                out[i] = y
                px = x
                py = y
            self._prev_x = px
            self._prev_y = py
            return out


def _find_sensevoice_files(base_dir: Path) -> tuple[Path, Path, Path] | None:
    """Return (model_onnx, tokens_txt, silero_vad_onnx) if all exist."""
    candidates = [base_dir / DEFAULT_SENSEVOICE_SUBDIR, base_dir]
    for model_dir in candidates:
        tokens = model_dir / "tokens.txt"
        model = model_dir / "model.int8.onnx"
        if not model.exists():
            model = model_dir / "model.onnx"
        if tokens.exists() and model.exists() and model.stat().st_size > 0:
            vad = base_dir / "silero_vad.onnx"
            if not vad.exists():
                vad = model_dir / "silero_vad.onnx"
            if vad.exists() and vad.stat().st_size > 0:
                return model, tokens, vad
    return None


def ensure_sensevoice_models(base_dir: Path | None = None) -> tuple[Path, Path, Path]:
    """Ensure SenseVoice-Small (ZH/EN/JA/KO/YUE int8) and Silero VAD ONNX files exist."""
    root = (base_dir or default_sherpa_models_dir()).expanduser()
    found = _find_sensevoice_files(root)
    if found is not None:
        return found

    sv_dir = root / DEFAULT_SENSEVOICE_SUBDIR
    sv_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "huggingface_hub is required to auto-download sherpa-onnx SenseVoice-Small weights"
        ) from exc

    for fname in ("model.int8.onnx", "tokens.txt"):
        dest = sv_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            logger.info("Downloading %s/%s -> %s", DEFAULT_SENSEVOICE_REPO, fname, dest)
            hf_hub_download(
                repo_id=DEFAULT_SENSEVOICE_REPO,
                filename=fname,
                local_dir=str(sv_dir),
            )

    vad_path = root / "silero_vad.onnx"
    if not vad_path.exists() or vad_path.stat().st_size == 0:
        logger.info("Downloading silero_vad.onnx -> %s", vad_path)
        urllib.request.urlretrieve(DEFAULT_SILERO_VAD_URL, str(vad_path))

    found = _find_sensevoice_files(root)
    if found is None:
        raise RuntimeError(f"Failed to locate downloaded SenseVoice models under {root}")
    return found


class SenseVoiceVadSession:
    """Per-WebSocket Silero VAD + SenseVoice-Small (int8) session.

    Uses adaptive silence endpointing:
    - Idle mode (``agent_active=False``): 650 ms trailing silence so complete multi-word
      commands (e.g. "打开 2048 游戏") are never chopped into fragments.
    - Active mode (``agent_active=True``): 380 ms trailing silence for fast voice barge-in
      and emergency stop ("停" / "停止").
    """

    _SEMANTIC_TERMINAL_RE = re.compile(r"[。！？!?]\s*$")
    # Dangling transitive prefixes that must NOT be prematurely finalized just because SenseVoice
    # inserts a trailing period during a brief mid-sentence breath (e.g. "给我用浏览器打开。" + "哔哩哔哩").
    _INCOMPLETE_PREFIX_RE = re.compile(
        r"(?:给我|帮我|请|用浏览器|在浏览器|去)?(?:打开|开启|启动|点击|搜索|输入|进入|前往|切换到|查看|open|click|go to|search for|type)\s*$",
        re.IGNORECASE,
    )
    _STOP_WORDS = {
        "停", "停下", "停止", "别动", "停下吧", "停止吧",
        "不对", "哦不对", "不是", "等等", "等一下", "算了", "取消",
        "stop", "cancel", "abort", "halt", "freeze", "wait",
    }

    def __init__(
        self,
        recognizer: Any,
        vad: Any,
        *,
        pre_roll_ms: int = 380,
        idle_silence_ms: int = 450,
        active_silence_ms: int = 330,
        max_utterance_s: float = 15.0,
        partial_interval_ms: int = 150,
        min_partial_speech_ms: int = 240,
        semantic_endpoint: bool = True,
        semantic_silence_ms: int = 120,
        clock: Any = None,
        transcribe_fn: Callable[[np.ndarray], str] | None = None,
        denoiser: Any = None,
        enable_highpass: bool = True,
        min_speech_rms: float = 0.024,
        min_snr_ratio: float = 2.8,
        onset_min_frames: int = 4,
        active_rms_multiplier: float = 1.35,
    ) -> None:
        _require_numpy()
        self._recognizer = recognizer
        self._transcribe_fn = transcribe_fn
        self._vad = vad
        self._denoiser = denoiser
        self._hpf = _HighPass80Hz() if enable_highpass else None
        self._external_clock = clock if callable(clock) else None
        self._sample_clock_s = 0.0
        self._clock = self._external_clock if self._external_clock is not None else (lambda: self._sample_clock_s)
        self._lock = threading.Lock()
        self._vad_buf = np.empty(0, dtype=np.float32)
        self._pre_roll_frames = max(1, int(round((pre_roll_ms / 1000.0) * SAMPLE_RATE / VAD_WINDOW_SAMPLES)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        self._onset_frames: deque[np.ndarray] = deque(maxlen=max(2, int(onset_min_frames) + 2))
        self._onset_rms: deque[float] = deque(maxlen=max(2, int(onset_min_frames) + 2))
        self._speech_frames: list[np.ndarray] = []
        self._voiced_rms_list: list[float] = []
        self._in_speech = False
        self._speech_started_at = 0.0
        self._last_speech_at = 0.0
        self._idle_silence_s = max(0.30, float(idle_silence_ms) / 1000.0)
        self._active_silence_s = max(0.28, float(active_silence_ms) / 1000.0)
        self._max_utterance_s = max(3.0, float(max_utterance_s))
        self._agent_active = False
        self._tail_pad = np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)
        self._partial_interval_s = max(0.0, float(partial_interval_ms) / 1000.0)
        self._min_partial_speech_s = max(0.0, float(min_partial_speech_ms) / 1000.0)
        self._semantic_endpoint = bool(semantic_endpoint)
        self._semantic_silence_s = max(0.08, float(semantic_silence_ms) / 1000.0)
        self._min_speech_rms = max(0.005, float(min_speech_rms))
        self._min_snr_ratio = max(1.2, float(min_snr_ratio))
        self._onset_min_frames = max(1, int(onset_min_frames))
        self._active_rms_multiplier = max(1.0, float(active_rms_multiplier))
        self._noise_floor_rms = 0.004
        self._last_partial_text = ""
        self._last_partial_at = 0.0

    def set_agent_active(self, active: bool) -> None:
        with self._lock:
            self._agent_active = bool(active)

    def reset(self) -> None:
        with self._lock:
            self._vad.reset()
            if self._denoiser is not None and hasattr(self._denoiser, "reset"):
                self._denoiser.reset()
            if self._hpf is not None:
                self._hpf.reset()
            self._vad_buf = np.empty(0, dtype=np.float32)
            self._pre_roll.clear()
            self._onset_frames.clear()
            self._onset_rms.clear()
            self._speech_frames.clear()
            self._voiced_rms_list.clear()
            self._in_speech = False
            self._noise_floor_rms = 0.004
            self._last_partial_text = ""
            self._last_partial_at = 0.0

    def _transcribe_samples(self, samples: np.ndarray) -> str:
        # Pad 250ms trailing silence so conv/attention receptive fields
        # never truncate trailing unvoiced consonants (e.g. "-ox" in "Firefox").
        padded = np.concatenate((samples, self._tail_pad))
        if self._transcribe_fn is not None:
            return _clean_transcript(self._transcribe_fn(padded))
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, padded)
        self._recognizer.decode_stream(stream)
        return _clean_transcript(getattr(stream.result, "text", ""))

    def _transcribe_partial(self, samples: np.ndarray) -> str:
        if self._transcribe_fn is not None:
            return _clean_transcript(self._transcribe_fn(samples))
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        return _clean_transcript(getattr(stream.result, "text", ""))

    def _is_stop_word(self, text: str) -> bool:
        if not text:
            return False
        cleaned = re.sub(r"[，,。.！!？?\s]+", "", text).lower()
        return cleaned in self._STOP_WORDS

    def _is_incomplete_prefix(self, text: str) -> bool:
        if not text:
            return False
        stripped = re.sub(r"[，,。.！!？?\s]+$", "", text.strip())
        return bool(stripped) and bool(self._INCOMPLETE_PREFIX_RE.search(stripped))

    def _is_semantic_endpoint(self, text: str) -> bool:
        if not self._semantic_endpoint or not text:
            return False
        if self._is_stop_word(text):
            return True
        if self._is_incomplete_prefix(text):
            return False
        cleaned = text.strip()
        return len(cleaned) >= 2 and bool(self._SEMANTIC_TERMINAL_RE.search(cleaned))

    def _finalize_locked(self, reason: str = "silence") -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        was_speaking = self._in_speech
        frames = self._speech_frames
        voiced_rms_list = self._voiced_rms_list
        agent_was_active = self._agent_active
        self._speech_frames = []
        self._voiced_rms_list = []
        self._onset_frames.clear()
        self._onset_rms.clear()
        self._in_speech = False
        self._last_partial_text = ""
        self._last_partial_at = 0.0
        self._pre_roll.clear()
        while not self._vad.empty():
            self._vad.pop()
        self._vad.reset()

        if was_speaking:
            events.append({"type": "vad", "speaking": False})
        if not frames:
            return events

        audio = np.concatenate(frames) if len(frames) > 1 else frames[0]
        # Ignore ultra-short clicks/pops or quiet far-field ambient leakage.
        eff_min_rms = self._min_speech_rms * (self._active_rms_multiplier if agent_was_active else 1.0)
        if voiced_rms_list:
            voiced_rms = float(np.sqrt(np.mean(np.square(voiced_rms_list))))
            peak_rms = float(max(voiced_rms_list))
            min_voiced_frames = max(3, self._onset_min_frames)
            if (
                audio.size < int(SAMPLE_RATE * 0.32)
                or len(voiced_rms_list) < min_voiced_frames
                or voiced_rms < eff_min_rms * 0.78
                or peak_rms < eff_min_rms * 1.10
            ):
                return events
        else:
            rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
            if audio.size < int(SAMPLE_RATE * 0.32) or rms < eff_min_rms:
                return events

        t0 = time.monotonic()
        text = self._transcribe_samples(audio)
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        # While agent is actively executing, ignore stray 1-char non-stop-word chatter
        # so distant ambient interjections never trigger false barge-ins.
        if text and agent_was_active and not self._is_stop_word(text):
            stripped = re.sub(r"[，,。.！!？?、~…\s]+", "", text)
            if len(stripped) <= 1:
                text = ""
        if text:
            events.append(
                {
                    "type": "final",
                    "text": text,
                    "reason": reason,
                    "latency_ms": latency_ms,
                }
            )
        return events

    def feed_pcm16(self, pcm16: bytes) -> list[dict[str, Any]]:
        samples = pcm16_bytes_to_float32(pcm16)
        if samples.size == 0:
            return []
        with self._lock:
            return self._feed_samples_locked(samples)

    def _feed_samples_locked(self, samples: np.ndarray) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if self._hpf is not None:
            samples = self._hpf.process(samples)
        if self._denoiser is not None:
            try:
                dn_res = self._denoiser.run(samples, SAMPLE_RATE)
                samples = np.asarray(dn_res.samples, dtype=np.float32)
            except Exception as exc:  # noqa: BLE001
                logger.warning("OnlineSpeechDenoiser run failed: %s", exc)
            if samples.size == 0:
                return events

        now = float(self._clock())
        self._vad_buf = np.concatenate((self._vad_buf, samples)) if self._vad_buf.size else samples
        eff_min_rms = self._min_speech_rms * (self._active_rms_multiplier if self._agent_active else 1.0)
        eff_onset_frames = self._onset_min_frames + (1 if self._agent_active else 0)

        while self._vad_buf.size >= VAD_WINDOW_SAMPLES:
            frame = self._vad_buf[:VAD_WINDOW_SAMPLES]
            self._vad_buf = self._vad_buf[VAD_WINDOW_SAMPLES:]
            if self._external_clock is None:
                self._sample_clock_s += float(frame.size) / float(SAMPLE_RATE)
            now = float(self._clock())
            frame_rms = float(np.sqrt(np.mean(frame * frame)))
            self._vad.accept_waveform(frame)
            vad_hit = bool(self._vad.is_speech_detected())

            onset_thresh = max(eff_min_rms, self._noise_floor_rms * self._min_snr_ratio)
            hold_thresh = max(eff_min_rms * 0.50, self._noise_floor_rms * max(1.5, self._min_snr_ratio * 0.55))

            if not self._in_speech:
                if vad_hit:
                    self._onset_frames.append(frame)
                    self._onset_rms.append(frame_rms)
                    if len(self._onset_frames) >= eff_onset_frames:
                        recent_rms = list(self._onset_rms)[-eff_onset_frames:]
                        win_rms = float(np.sqrt(np.mean(np.square(recent_rms))))
                        loud_frames = sum(1 for r in recent_rms if r >= onset_thresh * 0.62)
                        min_loud = max(2, eff_onset_frames - 1)
                        near_field = (loud_frames >= min_loud) and (win_rms >= onset_thresh)
                        if near_field:
                            self._in_speech = True
                            onset_list = list(self._onset_frames)
                            onset_rms_list = list(self._onset_rms)
                            onset_dur = (len(onset_list) - 1) * (float(VAD_WINDOW_SAMPLES) / float(SAMPLE_RATE))
                            self._speech_started_at = max(0.0, now - onset_dur)
                            self._last_speech_at = now
                            if self._pre_roll:
                                self._speech_frames.extend(self._pre_roll)
                                self._pre_roll.clear()
                            self._speech_frames.extend(onset_list)
                            self._voiced_rms_list.extend(onset_rms_list)
                            self._onset_frames.clear()
                            self._onset_rms.clear()
                            events.append({"type": "vad", "speaking": True})
                        else:
                            # Distant quiet background voice: slide window without firing VAD!
                            dropped = self._onset_frames.popleft()
                            self._onset_rms.popleft()
                            self._pre_roll.append(dropped)
                else:
                    if self._onset_frames:
                        for f in self._onset_frames:
                            self._pre_roll.append(f)
                        self._onset_frames.clear()
                        self._onset_rms.clear()
                    self._pre_roll.append(frame)
                    # Smoothly track ambient noise floor ONLY on truly quiet non-speech frames
                    # so speech onset syllables (before Silero VAD's 160ms latency flips) never poison the floor.
                    if frame_rms < eff_min_rms * 0.75:
                        self._noise_floor_rms = max(
                            0.001,
                            min(0.010, self._noise_floor_rms * 0.96 + frame_rms * 0.04),
                        )
            else:
                self._speech_frames.append(frame)
                if vad_hit and frame_rms >= hold_thresh * 0.45:
                    self._last_speech_at = now
                    self._voiced_rms_list.append(frame_rms)

        if self._in_speech:
            # Drain internal VAD queue so it doesn't accumulate unbounded segments;
            # we govern endpointing using adaptive idle/active silence duration so
            # natural mid-sentence pauses never fragment commands.
            while not self._vad.empty():
                self._vad.pop()
            target_silence = self._active_silence_s if self._agent_active else self._idle_silence_s
            silent_for = now - self._last_speech_at
            utt_len = now - self._speech_started_at
            if silent_for >= target_silence or utt_len >= self._max_utterance_s:
                reason = "max_duration" if utt_len >= self._max_utterance_s else "silence"
                events.extend(self._finalize_locked(reason=reason))
                return events
            # Incremental partial + semantic endpointing: emit updated transcripts
            # while the user is still speaking (partial barge-in/stop, live captions)
            # and finalize early when the utterance is clearly complete.
            if (
                self._speech_frames
                and utt_len >= self._min_partial_speech_s
                and (now - self._last_partial_at) >= self._partial_interval_s
            ):
                self._last_partial_at = now
                try:
                    audio = np.concatenate(self._speech_frames) if len(self._speech_frames) > 1 else self._speech_frames[0]
                    partial = self._transcribe_partial(audio)
                except Exception:  # noqa: BLE001
                    partial = ""
                if partial and partial != self._last_partial_text:
                    self._last_partial_text = partial
                    events.append({"type": "partial", "text": partial})
                if self._is_stop_word(partial) and silent_for >= 0.06:
                    events.extend(self._finalize_locked(reason="barge_in"))
                elif self._is_semantic_endpoint(partial) and silent_for >= self._semantic_silence_s:
                    events.extend(self._finalize_locked(reason="semantic"))
        return events

    def flush(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self._in_speech and not self._speech_frames:
                return []
            return self._finalize_locked(reason="flush")


class SenseVoiceVadASR:
    """Thread-safe factory for SenseVoice-Small (int8) + Silero VAD (~60-100ms CPU, 0 VRAM)."""

    def __init__(
        self,
        *,
        models_dir: str | Path | None = None,
        num_threads: int = 4,
        vad_threshold: float = 0.42,
        min_speech_duration: float = 0.18,
        idle_silence_ms: int = 450,
        active_silence_ms: int = 330,
        partial_interval_ms: int = 150,
    ) -> None:
        def _env_int(name: str, default: int) -> int:
            raw = (os.environ.get(name) or "").strip()
            try:
                return int(raw) if raw else default
            except ValueError:
                return default

        self.models_dir = Path(models_dir).expanduser() if models_dir else default_sherpa_models_dir()
        self.num_threads = max(1, int(num_threads))
        self.vad_threshold = float(vad_threshold)
        self.min_speech_duration = float(min_speech_duration)
        self.idle_silence_ms = _env_int("OPENSKYDIVE_STT_IDLE_SILENCE_MS", int(idle_silence_ms))
        self.active_silence_ms = _env_int("OPENSKYDIVE_STT_ACTIVE_SILENCE_MS", int(active_silence_ms))
        self.partial_interval_ms = _env_int("OPENSKYDIVE_STT_PARTIAL_INTERVAL_MS", int(partial_interval_ms))
        self.semantic_endpoint = (os.environ.get("OPENSKYDIVE_STT_SEMANTIC_ENDPOINT", "1").strip().lower() not in {"0", "false", "no", "off"})
        self.language = (os.environ.get("OPENSKYDIVE_STT_LANGUAGE") or "auto").strip() or "auto"
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._vad_path: Path | None = None

    @property
    def backend_name(self) -> str:
        if self.language and self.language != "auto":
            return f"sherpa-onnx:sensevoice-small-int8+silero-vad(cpu,lang={self.language})"
        return "sherpa-onnx:sensevoice-small-int8+silero-vad(cpu)"

    def preload(self) -> bool:
        self._ensure_loaded()
        return True

    def _ensure_loaded(self) -> tuple[Any, Path]:
        if self._recognizer is not None and self._vad_path is not None:
            return self._recognizer, self._vad_path
        with self._lock:
            if self._recognizer is not None and self._vad_path is not None:
                return self._recognizer, self._vad_path
            import sherpa_onnx

            t0 = time.monotonic()
            model_path, tokens_path, vad_path = ensure_sensevoice_models(self.models_dir)
            logger.info("Loading sherpa-onnx SenseVoice-Small (%s, lang=%s) on CPU...", model_path.name, self.language)
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=self.num_threads,
                sample_rate=SAMPLE_RATE,
                use_itn=True,
                language=self.language,
                provider="cpu",
            )
            self._vad_path = vad_path
            logger.info(
                "Loaded sherpa-onnx SenseVoice-Small + Silero VAD in %d ms",
                int((time.monotonic() - t0) * 1000),
            )
            return self._recognizer, self._vad_path

    def create_session(self) -> SenseVoiceVadSession:
        import sherpa_onnx

        recognizer, vad_path = self._ensure_loaded()
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(vad_path)
        vad_cfg.silero_vad.threshold = self.vad_threshold
        vad_cfg.silero_vad.min_silence_duration = 0.35
        vad_cfg.silero_vad.min_speech_duration = self.min_speech_duration
        vad_cfg.sample_rate = SAMPLE_RATE
        vad_cfg.num_threads = 1
        vad_cfg.provider = "cpu"
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
        return SenseVoiceVadSession(
            recognizer,
            vad,
            pre_roll_ms=350,
            idle_silence_ms=self.idle_silence_ms,
            active_silence_ms=self.active_silence_ms,
            partial_interval_ms=self.partial_interval_ms,
            semantic_endpoint=self.semantic_endpoint,
        )

    def transcribe_wav_sync(self, audio_bytes: bytes) -> dict[str, Any]:
        """Ultra-fast (~60-100ms CPU) batch transcription of a PCM16 WAV clip via SenseVoice-Small."""
        t0 = time.monotonic()
        try:
            samples = wav_bytes_to_float32_16k(audio_bytes)
            if samples is None or samples.size == 0:
                return {
                    "ok": False,
                    "status": 400,
                    "latency_ms": 0,
                    "text": "",
                    "error": "SenseVoice expects 16-bit PCM WAV audio.",
                    "backend": self.backend_name,
                }
            recognizer, _ = self._ensure_loaded()
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            recognizer.decode_stream(stream)
            text = _clean_transcript(getattr(stream.result, "text", ""))
            ms = int(round((time.monotonic() - t0) * 1000))
            return {
                "ok": True,
                "status": 200,
                "latency_ms": ms,
                "text": text,
                "language": self.language,
                "backend": self.backend_name,
            }
        except Exception as exc:  # noqa: BLE001
            ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("SenseVoice transcription failed: %s", exc)
            return {
                "ok": False,
                "status": 500,
                "latency_ms": ms,
                "text": "",
                "error": f"SenseVoice STT failed: {type(exc).__name__}: {exc}",
                "backend": self.backend_name,
            }


class StreamingASRSession:
    """Per-WebSocket streaming ASR session combining Silero VAD + OnlineRecognizer."""

    def __init__(
        self,
        recognizer: Any,
        vad: Any | None,
        *,
        pre_roll_ms: int = 320,
        trailing_silence_ms: int = 450,
        clock: Any = None,
    ) -> None:
        _require_numpy()
        self._recognizer = recognizer
        self._vad = vad
        self._clock = clock if callable(clock) else time.monotonic
        self._stream = recognizer.create_stream()
        self._lock = threading.Lock()

        self._vad_buf = np.empty(0, dtype=np.float32)
        self._pre_roll_frames = max(1, int(round((pre_roll_ms / 1000.0) * SAMPLE_RATE / VAD_WINDOW_SAMPLES)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        self._trailing_silence_s = max(0.2, float(trailing_silence_ms) / 1000.0)

        self._in_speech = False
        self._speech_started_at = 0.0
        self._last_speech_at = 0.0
        self._last_partial = ""
        self._tail_pad = np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32)

    def reset(self) -> None:
        with self._lock:
            self._recognizer.reset(self._stream)
            if self._vad is not None:
                self._vad.reset()
            self._vad_buf = np.empty(0, dtype=np.float32)
            self._pre_roll.clear()
            self._in_speech = False
            self._last_partial = ""

    def _decode_current(self) -> str:
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        return _clean_transcript(self._recognizer.get_result(self._stream))

    def _finalize_locked(self, reason: str = "endpoint") -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        t0 = time.monotonic()
        # Flush Paraformer encoder lookahead with short silence tail.
        self._stream.accept_waveform(SAMPLE_RATE, self._tail_pad)
        text = self._decode_current()
        self._recognizer.reset(self._stream)
        if self._vad is not None:
            while not self._vad.empty():
                self._vad.pop()
            self._vad.reset()
        was_speaking = self._in_speech
        self._in_speech = False
        self._last_partial = ""
        self._pre_roll.clear()
        if was_speaking:
            events.append({"type": "vad", "speaking": False})
        if text:
            events.append(
                {
                    "type": "final",
                    "text": text,
                    "reason": reason,
                    "latency_ms": int(round((time.monotonic() - t0) * 1000)),
                }
            )
        return events

    def feed_pcm16(self, pcm16: bytes) -> list[dict[str, Any]]:
        """Ingest a 16 kHz mono PCM16LE chunk and return incremental VAD/partial/final events."""
        samples = pcm16_bytes_to_float32(pcm16)
        if samples.size == 0:
            return []
        with self._lock:
            return self._feed_samples_locked(samples)

    def _feed_samples_locked(self, samples: np.ndarray) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        now = float(self._clock())

        if self._vad is None:
            # Pure recognizer endpointing without Silero VAD.
            self._stream.accept_waveform(SAMPLE_RATE, samples)
            text = self._decode_current()
            if text and not self._in_speech:
                self._in_speech = True
                events.append({"type": "vad", "speaking": True})
            if text and text != self._last_partial:
                self._last_partial = text
                events.append({"type": "partial", "text": text})
            if self._recognizer.is_endpoint(self._stream):
                events.extend(self._finalize_locked(reason="recognizer_endpoint"))
            return events

        self._vad_buf = np.concatenate((self._vad_buf, samples)) if self._vad_buf.size else samples
        feed_to_asr: list[np.ndarray] = []

        while self._vad_buf.size >= VAD_WINDOW_SAMPLES:
            frame = self._vad_buf[:VAD_WINDOW_SAMPLES]
            self._vad_buf = self._vad_buf[VAD_WINDOW_SAMPLES:]
            if self._external_clock is None:
                self._sample_clock_s += float(frame.size) / float(SAMPLE_RATE)
            now = float(self._clock())
            self._vad.accept_waveform(frame)
            speaking = bool(self._vad.is_speech_detected())

            if not self._in_speech:
                if speaking:
                    self._in_speech = True
                    self._speech_started_at = now
                    self._last_speech_at = now
                    # Seed ASR stream with pre-roll so the opening syllable is never lost.
                    if self._pre_roll:
                        feed_to_asr.extend(self._pre_roll)
                        self._pre_roll.clear()
                    feed_to_asr.append(frame)
                    events.append({"type": "vad", "speaking": True})
                else:
                    self._pre_roll.append(frame)
            else:
                feed_to_asr.append(frame)
                if speaking:
                    self._last_speech_at = now

        if feed_to_asr:
            merged = np.concatenate(feed_to_asr) if len(feed_to_asr) > 1 else feed_to_asr[0]
            self._stream.accept_waveform(SAMPLE_RATE, merged)
            text = self._decode_current()
            if text and text != self._last_partial:
                self._last_partial = text
                events.append({"type": "partial", "text": text})

            vad_segment_done = not self._vad.empty()
            rec_endpoint = self._recognizer.is_endpoint(self._stream)
            silence_timeout = (
                self._in_speech
                and not bool(self._vad.is_speech_detected())
                and (now - self._last_speech_at) >= self._trailing_silence_s
            )
            if vad_segment_done or rec_endpoint or silence_timeout:
                reason = "vad" if vad_segment_done else ("recognizer_endpoint" if rec_endpoint else "silence")
                events.extend(self._finalize_locked(reason=reason))

        return events

    def flush(self) -> list[dict[str, Any]]:
        """Force-finalize any active utterance (e.g., when user turns off mic)."""
        with self._lock:
            if not self._in_speech and not self._last_partial:
                return []
            return self._finalize_locked(reason="flush")


class SherpaStreamingASR:
    """Thread-safe factory for Streaming Paraformer + Silero VAD sessions & batch WAV fallback."""

    def __init__(
        self,
        *,
        models_dir: str | Path | None = None,
        num_threads: int = 4,
        vad_threshold: float = 0.45,
        min_silence_duration: float = 0.35,
        min_speech_duration: float = 0.12,
        rule2_trailing_silence: float = 0.55,
    ) -> None:
        self.models_dir = Path(models_dir).expanduser() if models_dir else default_sherpa_models_dir()
        self.num_threads = max(1, int(num_threads))
        self.vad_threshold = float(vad_threshold)
        self.min_silence_duration = float(min_silence_duration)
        self.min_speech_duration = float(min_speech_duration)
        self.rule2_trailing_silence = float(rule2_trailing_silence)
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._vad_path: Path | None = None

    @property
    def backend_name(self) -> str:
        return "sherpa-onnx:streaming-paraformer-zh-en+silero-vad(cpu/int8)"

    def preload(self) -> bool:
        self._ensure_loaded()
        return True

    def _ensure_loaded(self) -> tuple[Any, Path]:
        if self._recognizer is not None and self._vad_path is not None:
            return self._recognizer, self._vad_path
        with self._lock:
            if self._recognizer is not None and self._vad_path is not None:
                return self._recognizer, self._vad_path
            import sherpa_onnx

            t0 = time.monotonic()
            encoder, decoder, tokens, vad_path = ensure_sherpa_models(self.models_dir)
            logger.info("Loading sherpa-onnx Streaming Paraformer (%s) on CPU...", encoder.name)
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                num_threads=self.num_threads,
                sample_rate=SAMPLE_RATE,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=1.2,
                rule2_min_trailing_silence=self.rule2_trailing_silence,
                rule3_min_utterance_length=15.0,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self._vad_path = vad_path
            logger.info(
                "Loaded sherpa-onnx Streaming Paraformer + Silero VAD in %d ms",
                int((time.monotonic() - t0) * 1000),
            )
            return self._recognizer, self._vad_path

    def create_session(self) -> StreamingASRSession:
        import sherpa_onnx

        recognizer, vad_path = self._ensure_loaded()
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(vad_path)
        vad_cfg.silero_vad.threshold = self.vad_threshold
        vad_cfg.silero_vad.min_silence_duration = self.min_silence_duration
        vad_cfg.silero_vad.min_speech_duration = self.min_speech_duration
        vad_cfg.sample_rate = SAMPLE_RATE
        vad_cfg.num_threads = 1
        vad_cfg.provider = "cpu"
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
        return StreamingASRSession(
            recognizer,
            vad,
            pre_roll_ms=320,
            trailing_silence_ms=int(round(self.min_silence_duration * 1000)) + 100,
        )

    def transcribe_wav_sync(self, audio_bytes: bytes) -> dict[str, Any]:
        """Fast batch transcription of a PCM16 WAV clip using the same Streaming Paraformer."""
        t0 = time.monotonic()
        try:
            samples = wav_bytes_to_float32_16k(audio_bytes)
            if samples is None or samples.size == 0:
                return {
                    "ok": False,
                    "status": 400,
                    "latency_ms": 0,
                    "text": "",
                    "error": "Sherpa-ONNX expects 16-bit PCM WAV audio.",
                    "backend": self.backend_name,
                }
            recognizer, _ = self._ensure_loaded()
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            stream.accept_waveform(SAMPLE_RATE, np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32))
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            text = _clean_transcript(recognizer.get_result(stream))
            ms = int(round((time.monotonic() - t0) * 1000))
            return {
                "ok": True,
                "status": 200,
                "latency_ms": ms,
                "text": text,
                "language": "zh-en",
                "backend": self.backend_name,
            }
        except Exception as exc:  # noqa: BLE001
            ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("Sherpa-ONNX transcription failed: %s", exc)
            return {
                "ok": False,
                "status": 500,
                "latency_ms": ms,
                "text": "",
                "error": f"Sherpa-ONNX STT failed: {type(exc).__name__}: {exc}",
                "backend": self.backend_name,
            }


def _resolve_torch_asr_device(requested: str) -> str:
    """Resolve an ASR device string (e.g. 'cuda:1', 'cuda', 'cpu') safely."""
    req = (requested or "").strip().lower()
    try:
        import torch
    except Exception:  # noqa: BLE001
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    count = int(torch.cuda.device_count())
    if not req or req == "auto":
        return "cuda:1" if count > 1 else "cuda:0"
    if req == "cuda":
        return "cuda:0"
    if req.startswith("cuda:"):
        try:
            idx = int(req.split(":", 1)[1])
        except ValueError:
            idx = 0
        if 0 <= idx < count:
            return f"cuda:{idx}"
        return "cuda:0"
    return req


class Qwen3ASRVadASR:
    """GPU-accelerated LLM-based ASR using HuggingFace Qwen3-ASR + Silero VAD streaming.

    Designed to sit on a dedicated secondary GPU (e.g. ``cuda:1`` alongside ``cuda:0``
    running the white-box CUA VLM) with ~4 GiB VRAM and ~50-120 ms transcription latency,
    supporting both real-time WebSocket partials/barge-in and batch HTTP WAV transcription.
    """

    def __init__(
        self,
        *,
        model_path: str = DEFAULT_QWEN3_ASR_MODEL,
        device: str = "cuda:1",
        models_dir: str | Path | None = None,
        vad_threshold: float = 0.58,
        min_speech_duration: float = 0.16,
        idle_silence_ms: int = 480,
        active_silence_ms: int = 380,
        partial_interval_ms: int = 240,
        max_new_tokens: int = 96,
        language: str | None = None,
        context_prompt: str | None = None,
        denoiser: str = "auto",
        denoise_attenuation_db: float = 28.0,
        min_speech_rms: float = 0.022,
        min_snr_ratio: float = 2.6,
        onset_min_frames: int = 3,
        active_rms_multiplier: float = 1.45,
    ) -> None:
        def _env_int(name: str, default: int) -> int:
            raw = (os.environ.get(name) or "").strip()
            try:
                return int(raw) if raw else default
            except ValueError:
                return default

        def _env_float(name: str, default: float) -> float:
            raw = (os.environ.get(name) or "").strip()
            try:
                return float(raw) if raw else default
            except ValueError:
                return default

        self.model_path = (model_path or DEFAULT_QWEN3_ASR_MODEL).strip() or DEFAULT_QWEN3_ASR_MODEL
        self.requested_device = (device or "cuda:1").strip() or "cuda:1"
        self.device = _resolve_torch_asr_device(self.requested_device)
        self.models_dir = Path(models_dir).expanduser() if models_dir else default_sherpa_models_dir()
        self.vad_threshold = _env_float("OPENSKYDIVE_STT_VAD_THRESHOLD", float(vad_threshold))
        self.min_speech_duration = float(min_speech_duration)
        self.idle_silence_ms = _env_int("OPENSKYDIVE_STT_IDLE_SILENCE_MS", int(idle_silence_ms))
        self.active_silence_ms = _env_int("OPENSKYDIVE_STT_ACTIVE_SILENCE_MS", int(active_silence_ms))
        self.partial_interval_ms = _env_int("OPENSKYDIVE_STT_PARTIAL_INTERVAL_MS", int(partial_interval_ms))
        self.semantic_endpoint = (
            os.environ.get("OPENSKYDIVE_STT_SEMANTIC_ENDPOINT", "1").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        self.denoiser_pref = (os.environ.get("OPENSKYDIVE_STT_DENOISE") or denoiser or "auto").strip().lower()
        self.denoise_attenuation_db = _env_float(
            "OPENSKYDIVE_STT_DENOISE_ATTENUATION_DB", float(denoise_attenuation_db)
        )
        self.min_speech_rms = _env_float("OPENSKYDIVE_STT_MIN_SPEECH_RMS", float(min_speech_rms))
        self.min_snr_ratio = _env_float("OPENSKYDIVE_STT_MIN_SNR_RATIO", float(min_snr_ratio))
        self.onset_min_frames = _env_int("OPENSKYDIVE_STT_ONSET_FRAMES", int(onset_min_frames))
        self.active_rms_multiplier = _env_float("OPENSKYDIVE_STT_ACTIVE_RMS_MULT", float(active_rms_multiplier))
        self.max_new_tokens = max(16, int(max_new_tokens))

        raw_lang = language if language is not None else (os.environ.get("OPENSKYDIVE_STT_LANGUAGE") or "")
        norm_lang = raw_lang.strip()
        self.language: str | None = None if (not norm_lang or norm_lang.lower() == "auto") else norm_lang

        raw_ctx = context_prompt if context_prompt is not None else os.environ.get("OPENSKYDIVE_STT_CONTEXT")
        if raw_ctx is None:
            self.context_prompt: str | None = DEFAULT_QWEN3_ASR_CONTEXT
        elif raw_ctx.strip().lower() in {"", "off", "none", "0", "false"}:
            self.context_prompt = None
        else:
            self.context_prompt = raw_ctx.strip()

        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._denoise_lock = threading.Lock()
        self._processor: Any = None
        self._model: Any = None
        self._vad_path: Path | None = None
        self._denoiser_spec: tuple[str, Path] | None = None
        self._offline_denoiser: Any = None

    @property
    def backend_name(self) -> str:
        tag = Path(self.model_path).name or self.model_path
        lang_tag = self.language or "auto"
        dn_tag = f"+{self._denoiser_spec[0]}" if self._denoiser_spec is not None else ""
        return (
            f"qwen3-asr:{tag}{dn_tag}+silero-vad"
            f"({self.device},lang={lang_tag},vad={self.vad_threshold:.2f},rms={self.min_speech_rms:.3f})"
        )

    def preload(self) -> bool:
        self._ensure_loaded()
        return True

    def _ensure_denoiser_loaded(self) -> Any:
        if self._offline_denoiser is not None or self._denoiser_spec is not None:
            return self._offline_denoiser
        if not sherpa_onnx_installed():
            return None
        try:
            denoiser_spec = ensure_denoiser_model(self.models_dir, preference=self.denoiser_pref)
            if denoiser_spec is not None:
                self._denoiser_spec = denoiser_spec
                self._offline_denoiser = create_offline_denoiser(
                    denoiser_spec[0],
                    denoiser_spec[1],
                    attenuation_limit_db=self.denoise_attenuation_db,
                    num_threads=2,
                )
                logger.info(
                    "Enabled neural speech denoiser %s (%s, atten=%.0fdB) for Qwen3-ASR",
                    denoiser_spec[0],
                    denoiser_spec[1].name,
                    self.denoise_attenuation_db,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialize neural speech denoiser: %s", exc)
        return self._offline_denoiser

    def _ensure_loaded(self) -> tuple[Any, Any, Path | None]:
        if self._model is not None and self._processor is not None:
            return self._processor, self._model, self._vad_path
        with self._load_lock:
            if self._model is not None and self._processor is not None:
                return self._processor, self._model, self._vad_path
            import torch
            from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

            t0 = time.monotonic()
            self.device = _resolve_torch_asr_device(self.requested_device)
            is_local_dir = Path(self.model_path).is_dir()
            dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
            logger.info(
                "Loading Qwen3-ASR (%s, device=%s, dtype=%s, lang=%s)...",
                self.model_path,
                self.device,
                dtype,
                self.language or "auto",
            )
            processor = AutoProcessor.from_pretrained(
                self.model_path,
                local_files_only=is_local_dir,
            )
            model = Qwen3ASRForConditionalGeneration.from_pretrained(
                self.model_path,
                dtype=dtype,
                device_map={"": self.device},
                local_files_only=is_local_dir,
            ).eval()
            vad_path: Path | None = None
            if sherpa_onnx_installed():
                try:
                    vad_path = ensure_silero_vad(self.models_dir)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to prepare silero_vad.onnx for Qwen3-ASR streaming: %s", exc)
            self._ensure_denoiser_loaded()
            self._processor = processor
            self._model = model
            self._vad_path = vad_path

            # Warmup CUDA kernels with 0.5s silence so first live utterance is instant.
            try:
                _require_numpy()
                self.transcribe_samples_sync(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), max_new_tokens=8)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Qwen3-ASR warmup skipped: %s", exc)

            logger.info(
                "Loaded Qwen3-ASR (%s) on %s in %d ms",
                Path(self.model_path).name,
                self.device,
                int((time.monotonic() - t0) * 1000),
            )
            return self._processor, self._model, self._vad_path

    def transcribe_samples_sync(
        self,
        samples: np.ndarray,
        *,
        language: str | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        """Run thread-safe Qwen3-ASR inference on a 16 kHz mono float32 waveform."""
        _require_numpy()
        if samples is None or samples.size == 0:
            return ""
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        processor, model, _ = self._ensure_loaded()
        import torch

        eff_lang = language if language is not None else self.language
        if eff_lang and eff_lang.strip().lower() == "auto":
            eff_lang = None
        req_kwargs: dict[str, Any] = {"audio": audio}
        if eff_lang:
            req_kwargs["language"] = eff_lang
        if self.context_prompt:
            req_kwargs["prompt"] = self.context_prompt

        with self._infer_lock:
            dev = torch.device(self.device)
            ctx = torch.cuda.device(dev) if dev.type == "cuda" else None
            if ctx is not None:
                ctx.__enter__()
            try:
                if hasattr(processor, "apply_transcription_request"):
                    inputs = processor.apply_transcription_request(**req_kwargs)
                else:
                    msgs = [{"role": "user", "content": [{"type": "audio", "audio": audio}]}]
                    inputs = processor.apply_chat_template(
                        msgs,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                model_dtype = next(model.parameters()).dtype
                moved = {
                    k: (v.to(dev, dtype=model_dtype) if torch.is_floating_point(v) else v.to(dev))
                    for k, v in inputs.items()
                }
                in_len = int(moved["input_ids"].shape[1])
                with torch.inference_mode():
                    gen = model.generate(
                        **moved,
                        max_new_tokens=int(max_new_tokens or self.max_new_tokens),
                        do_sample=False,
                    )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                gen_tokens = gen[0, in_len:]
                try:
                    raw = processor.decode(gen_tokens, return_format="transcription_only")
                except TypeError:
                    raw = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)[0]
                if isinstance(raw, list):
                    raw = raw[0] if raw else ""
                return _clean_transcript(str(raw or ""))
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)

    def create_session(self) -> SenseVoiceVadSession:
        import sherpa_onnx

        _, _, vad_path = self._ensure_loaded()
        if vad_path is None:
            vad_path = ensure_silero_vad(self.models_dir)
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(vad_path)
        vad_cfg.silero_vad.threshold = self.vad_threshold
        vad_cfg.silero_vad.min_silence_duration = 0.35
        vad_cfg.silero_vad.min_speech_duration = self.min_speech_duration
        vad_cfg.sample_rate = SAMPLE_RATE
        vad_cfg.num_threads = 1
        vad_cfg.provider = "cpu"
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
        online_denoiser: Any = None
        if self._denoiser_spec is not None:
            try:
                online_denoiser = create_online_denoiser(
                    self._denoiser_spec[0],
                    self._denoiser_spec[1],
                    attenuation_limit_db=self.denoise_attenuation_db,
                    num_threads=2,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to create OnlineSpeechDenoiser for session: %s", exc)
        return SenseVoiceVadSession(
            recognizer=None,
            vad=vad,
            pre_roll_ms=350,
            idle_silence_ms=self.idle_silence_ms,
            active_silence_ms=self.active_silence_ms,
            partial_interval_ms=self.partial_interval_ms,
            semantic_endpoint=False,
            semantic_silence_ms=360,
            transcribe_fn=self.transcribe_samples_sync,
            denoiser=online_denoiser,
            enable_highpass=True,
            min_speech_rms=self.min_speech_rms,
            min_snr_ratio=self.min_snr_ratio,
            onset_min_frames=self.onset_min_frames,
            active_rms_multiplier=self.active_rms_multiplier,
        )

    def transcribe_wav_sync(self, audio_bytes: bytes, *, language: str = "") -> dict[str, Any]:
        """Batch transcription of a WAV/audio clip via Qwen3-ASR on GPU."""
        t0 = time.monotonic()
        try:
            samples = wav_bytes_to_float32_16k(audio_bytes)
            if (samples is None or samples.size == 0) and importlib.util.find_spec("soundfile") is not None:
                import soundfile as sf

                arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                if sr != SAMPLE_RATE and len(arr) > 1:
                    new_len = max(1, int(round(len(arr) * float(SAMPLE_RATE) / float(sr))))
                    x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
                    arr = np.interp(x_new, x_old, arr).astype(np.float32)
                samples = arr
            if samples is None or samples.size == 0:
                return {
                    "ok": False,
                    "status": 400,
                    "latency_ms": 0,
                    "text": "",
                    "error": "Qwen3-ASR expects valid 16 kHz PCM WAV audio.",
                    "backend": self.backend_name,
                }
            hpf = _HighPass80Hz()
            samples = hpf.process(samples)
            dn_engine = self._ensure_denoiser_loaded()
            if dn_engine is not None:
                with self._denoise_lock:
                    dn = dn_engine.run(samples, SAMPLE_RATE)
                    samples = np.asarray(dn.samples, dtype=np.float32)
                if samples.size >= VAD_WINDOW_SAMPLES:
                    n_f = samples.size // VAD_WINDOW_SAMPLES
                    f_rms = np.sqrt(np.mean(samples[: n_f * VAD_WINDOW_SAMPLES].reshape(n_f, VAD_WINDOW_SAMPLES) ** 2, axis=1))
                    if float(f_rms.max()) < self.min_speech_rms * 0.75:
                        ms = int(round((time.monotonic() - t0) * 1000))
                        return {
                            "ok": True,
                            "status": 200,
                            "latency_ms": ms,
                            "text": "",
                            "language": (language or "").strip() or self.language or "auto",
                            "backend": self.backend_name,
                        }
            lang_override = (language or "").strip() or None
            text = self.transcribe_samples_sync(samples, language=lang_override)
            ms = int(round((time.monotonic() - t0) * 1000))
            return {
                "ok": True,
                "status": 200,
                "latency_ms": ms,
                "text": text,
                "language": lang_override or self.language or "auto",
                "backend": self.backend_name,
            }
        except Exception as exc:  # noqa: BLE001
            ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("Qwen3-ASR transcription failed: %s", exc)
            return {
                "ok": False,
                "status": 500,
                "latency_ms": ms,
                "text": "",
                "error": f"Qwen3-ASR STT failed: {type(exc).__name__}: {exc}",
                "backend": self.backend_name,
            }
