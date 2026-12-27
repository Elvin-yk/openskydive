"""Gateway-side Speech-to-Text (STT) service.

Allows thin desktop/web clients in Gateway mode to configure **only the gateway
URL** and still get fast, accurate multilingual voice commands (even when the
gateway's vision backend is SGLang Qwen3-VL / UI-TARS without an audio tower).

Backends (selected automatically):
1. Remote OpenAI-compatible ``/audio/transcriptions`` when ``base_url`` is given.
2. Local offline ``faster-whisper`` (default ``small``, ``cpu``, ``int8`` so it
   uses **0 MiB GPU VRAM**, leaving the full GPU for SGLang/vLLM).
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
import math
import threading
import time
from typing import Any

from ..providers.openai_compat import transcribe_openai_compat
from ..providers.transcription import normalize_whisper_language
from .streaming_asr import (
    MAX_DECODED_SAMPLES,
    SAMPLE_RATE,
    AudioTooLong,
    SenseVoiceVadASR,
    SenseVoiceVadSession,
    SherpaStreamingASR,
    StreamingASRSession,
    cached_sensevoice_dir,
    sherpa_onnx_installed,
    wav_bytes_to_float32_16k as _wav_bytes_to_float32_16k,
)

logger = logging.getLogger("openskydive.gateway.stt")

_ZH_SHORT_PROMPT = "以下是中文电脑桌面操作语音指令，如打开软件、点击链接、向下滚动、输入文字、停止。"
_ZH_DESKTOP_PROMPT = "在记事本中输入文字，在浏览器里打开网页，用计算器计算，在文件资源管理器中选中文件。"
_ZH_MIN_SPEECH = SAMPLE_RATE * 3 // 2


def faster_whisper_installed() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def _decode_audio_file(payload: bytes) -> Any:
    """Use Whisper's PyAV dependency for non-PCM16 inputs, including PyAV 19."""
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    pcm = bytearray()

    def append(frame: Any) -> None:
        for output in resampler.resample(frame):
            if len(pcm) // 2 + output.samples > MAX_DECODED_SAMPLES:
                raise AudioTooLong
            pcm.extend(output.to_ndarray().tobytes())

    # Only decode the submitted bytes. A container cannot refer to other files or URLs.
    with av.open(io.BytesIO(payload), mode="r", options={"protocol_whitelist": ""}) as container:
        for frame in container.decode(audio=0):
            frame.pts = None
            append(frame)
        append(None)  # Flush delayed samples before checking for a constant signal.
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _mandarin_prompt(audio: Any) -> str:
    """Use speech duration only to choose vocabulary. Decode every original sample."""
    if len(audio) < _ZH_MIN_SPEECH:
        return _ZH_SHORT_PROMPT
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        options = VadOptions(min_speech_duration_ms=80, min_silence_duration_ms=160, speech_pad_ms=0)
        for span in get_speech_timestamps(audio, options):
            start, end = span["start"], span["end"]
            if 0 <= start <= end <= len(audio) and end - start >= _ZH_MIN_SPEECH:
                return _ZH_DESKTOP_PROMPT
    except Exception as exc:
        # Older Whisper installations can lack the optional speech detector.
        logger.debug("Mandarin prompt duration unavailable (%s)", type(exc).__name__)
    return _ZH_SHORT_PROMPT


class GatewaySTT:
    """Thread-safe gateway STT engine (sherpa-onnx streaming, local faster-whisper, or remote Whisper API)."""

    def __init__(
        self,
        *,
        backend: str = "auto",  # "auto" | "sensevoice" | "sherpa" | "paraformer" | "whisper" | "local" | "remote" | "off"
        model: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        base_url: str = "",
        api_key: str = "",
        sherpa_dir: str = "",
    ) -> None:
        self.base_url = (base_url or "").strip()
        self.api_key = (api_key or "").strip()
        self.model_name = (model or "small").strip() or "small"
        self.device = (device or "cpu").strip() or "cpu"
        self.compute_type = (compute_type or ("int8" if self.device == "cpu" else "float16")).strip()
        self._lock = threading.Lock()
        self._whisper_model: Any = None
        self._sherpa_engine: SherpaStreamingASR | None = None
        self._sensevoice_engine: SenseVoiceVadASR | None = None
        self._sherpa_dir = (sherpa_dir or "").strip() or None

        req = (backend or "auto").strip().lower()
        if req == "off":
            self.mode = "off"
        elif req == "remote" or (req == "auto" and self.base_url):
            self.mode = "remote"
        elif req in {"sensevoice", "sherpa"} and sherpa_onnx_installed():
            self.mode = "sensevoice"
        elif req == "paraformer" and sherpa_onnx_installed():
            self.mode = "paraformer"
        elif req == "whisper" and faster_whisper_installed():
            self.mode = "local"
        elif req == "auto" and sherpa_onnx_installed() and (cached := cached_sensevoice_dir()):
            # Every installation has the recognizer. Only an explicit choice may download its model.
            self.mode = "sensevoice"
            self._sherpa_dir = self._sherpa_dir or str(cached)
        elif req in {"local", "auto"} and faster_whisper_installed():
            self.mode = "local"
        else:
            self.mode = "off"

    @property
    def available(self) -> bool:
        return self.mode in {"sensevoice", "paraformer", "local", "remote"}

    @property
    def supports_streaming(self) -> bool:
        return self.mode in {"sensevoice", "paraformer"}

    @property
    def backend_name(self) -> str:
        if self.mode == "remote":
            return f"remote:{self.model_name}"
        if self.mode == "sensevoice":
            return self._ensure_sensevoice_engine().backend_name
        if self.mode == "paraformer":
            return "sherpa-onnx:streaming-paraformer-zh-en+silero-vad(cpu/int8)"
        if self.mode == "local":
            return f"faster-whisper:{self.model_name}({self.device}/{self.compute_type})"
        return "off"

    def _ensure_sensevoice_engine(self) -> SenseVoiceVadASR:
        if self._sensevoice_engine is not None:
            return self._sensevoice_engine
        with self._lock:
            if self._sensevoice_engine is None:
                self._sensevoice_engine = SenseVoiceVadASR(models_dir=self._sherpa_dir)
            return self._sensevoice_engine

    def _ensure_sherpa_engine(self) -> SherpaStreamingASR:
        if self._sherpa_engine is not None:
            return self._sherpa_engine
        with self._lock:
            if self._sherpa_engine is None:
                self._sherpa_engine = SherpaStreamingASR(models_dir=self._sherpa_dir)
            return self._sherpa_engine

    def create_stream_session(self, language: str = "") -> SenseVoiceVadSession | StreamingASRSession:
        """Create a per-WebSocket streaming ASR session (Silero VAD + SenseVoice or Paraformer)."""
        if self.mode == "sensevoice":
            return self._ensure_sensevoice_engine().create_session(language=language)
        if self.mode == "paraformer":
            return self._ensure_sherpa_engine().create_session()
        raise RuntimeError(f"Streaming ASR is unavailable in mode={self.mode!r}")

    def preload(self) -> bool:
        """Eagerly load local ASR weights so the first voice command is instant."""
        if self.mode == "sensevoice":
            return self._ensure_sensevoice_engine().preload()
        if self.mode == "paraformer":
            return self._ensure_sherpa_engine().preload()
        if self.mode == "local":
            self._ensure_local_model()
            return True
        return False

    def _ensure_local_model(self) -> Any:
        if self._whisper_model is not None:
            return self._whisper_model
        with self._lock:
            if self._whisper_model is not None:
                return self._whisper_model
            from faster_whisper import WhisperModel

            t0 = time.monotonic()
            logger.info(
                "Loading local faster-whisper model=%s device=%s compute_type=%s",
                self.model_name,
                self.device,
                self.compute_type,
            )
            self._whisper_model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            logger.info("Loaded faster-whisper in %d ms", int((time.monotonic() - t0) * 1000))
            return self._whisper_model

    def _transcribe_local_sync(self, audio_bytes: bytes, language: str = "") -> dict[str, Any]:
        t0 = time.monotonic()
        lang = normalize_whisper_language(language) or None

        def result(text: str, detected: str) -> dict[str, Any]:
            return {
                "ok": True, "status": 200, "latency_ms": round((time.monotonic() - t0) * 1000),
                "text": text, "language": detected, "backend": self.backend_name,
            }

        try:
            audio_input = _wav_bytes_to_float32_16k(audio_bytes)
            codec = audio_input is None
            if codec:
                audio_input = _decode_audio_file(audio_bytes)
            if not audio_input.size:
                raise ValueError("No samples")
            low, high = float(audio_input.min()), float(audio_input.max())
            if not math.isfinite(low) or not math.isfinite(high):
                raise ValueError("Invalid samples")
        except AudioTooLong as exc:
            return exc.response(self.backend_name, t0)
        except Exception:  # Invalid files and optional codec failures must not return a draft.
            return {
                "ok": False, "status": 400, "latency_ms": round((time.monotonic() - t0) * 1000),
                "text": "", "error": "Cannot decode audio.", "backend": self.backend_name,
            }
        # A prompt can produce words even on digital silence. Do not mistake a
        # constant microphone offset for speech or gate quiet speech by level.
        if low == high:
            return result("", lang or "")
        try:
            model = self._ensure_local_model()
            duration_s = len(audio_input) / SAMPLE_RATE
            # Client HUD already applies energy VAD with pre-roll on short utterances;
            # double-VAD on short clips often clips the first syllable of Chinese commands.
            use_vad = codec or duration_s > 15.0
            transcribe_kwargs: dict[str, Any] = {
                "language": lang,
                "beam_size": 2,
                "best_of": 2,
                "vad_filter": use_vad,
                "condition_on_previous_text": False,
                "no_speech_threshold": 0.65,
            }
            if use_vad:
                transcribe_kwargs["vad_parameters"] = {
                    "min_silence_duration_ms": 400,
                    "speech_pad_ms": 250,
                }
            if lang and lang.lower().startswith("zh"):
                transcribe_kwargs["initial_prompt"] = _ZH_SHORT_PROMPT if use_vad else _mandarin_prompt(audio_input)
            with self._lock:
                segments, info = model.transcribe(audio_input, **transcribe_kwargs)
                kept: list[str] = []
                for seg in segments:
                    seg_text = (seg.text or "").strip()
                    if not seg_text:
                        continue
                    no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                    if no_speech_prob > 0.78 and len(seg_text) <= 40:
                        continue
                    kept.append(seg_text)
                text = " ".join(kept).strip()
            return result(text, getattr(info, "language", lang or ""))
        except Exception as exc:  # noqa: BLE001
            ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("Local faster-whisper transcription failed: %s", exc)
            return {
                "ok": False,
                "status": 500,
                "latency_ms": ms,
                "text": "",
                "error": f"Local STT failed: {type(exc).__name__}: {exc}",
                "backend": self.backend_name,
            }

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "voice.wav",
        content_type: str = "audio/wav",
        language: str = "",
        model: str = "",
    ) -> dict[str, Any]:
        if not audio_bytes:
            return {"ok": False, "status": 400, "latency_ms": 0, "text": "", "error": "Empty audio payload."}
        if self.mode == "off":
            return {
                "ok": False,
                "status": 503,
                "latency_ms": 0,
                "text": "",
                "gateway_stt_unavailable": True,
                "error": "Gateway STT is not enabled (install faster-whisper or pass --stt-base-url).",
            }
        if self.mode == "remote":
            return await transcribe_openai_compat(
                base_url=self.base_url,
                api_key=self.api_key,
                audio_bytes=audio_bytes,
                filename=filename,
                content_type=content_type,
                model=(model or self.model_name or "whisper-1"),
                language=normalize_whisper_language(language),
            )
        if self.mode == "sensevoice":
            engine = self._ensure_sensevoice_engine()
            return await asyncio.to_thread(engine.transcribe_wav_sync, audio_bytes, language)
        if self.mode == "paraformer":
            engine = self._ensure_sherpa_engine()
            return await asyncio.to_thread(engine.transcribe_wav_sync, audio_bytes)
        return await asyncio.to_thread(self._transcribe_local_sync, audio_bytes, language)
