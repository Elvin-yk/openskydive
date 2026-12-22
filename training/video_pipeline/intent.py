"""Multimodal intent analysis operator (audio ASR + multi-frame hindsight VLM + anti-leakage).

Generates clean, leak-free, visually verified semantic task intents for video-derived
training datasets across drawing, vector annotation, gameplay, and desktop GUI domains.

Architecture
------------
1. **Windowed audio ASR (CPU, 0 VRAM)** — extracts mono 16 kHz PCM16 audio via FFmpeg
   (if an audio track exists) and transcribes speech utterances with timestamps using
   the repository's local ``sherpa-onnx`` SenseVoice-Small + Silero VAD stack.
2. **Visual diff highlight composer (CPU)** — given ``before`` and ``after`` frames,
   computes RGB max-channel change and draws an auxiliary highlight box on a third
   reference image fed *only* to the offline hindsight VLM (never stored as model input).
3. **True multi-frame Hindsight Intent VLM** — feeds ``[BEFORE, AFTER, CHANGE_HIGHLIGHT]``
   together in one multi-image turn along with time-aligned ``audio_context`` and
   domain/app metadata to infer the human-level semantic goal.
4. **Strict anti-leakage validator** — deterministically rejects intents containing
   coordinates, hex colors, stroke widths, raw protocol verbs/keys, meta image references,
   or low-specificity boilerplate; triggers a stricter retry or clean fallback.
5. **Second-pass visual consistency verifier** — independently checks whether the
   visual transition from ``BEFORE`` to ``AFTER`` matches the candidate intent.

Every produced record stores full structured provenance under ``meta["intent"]``
(schema ``openskydive.intent.v1``). Downstream training prompts receive only the
verified leak-free semantic goal; post-action images and action geometry never enter
the model prompt.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from .config import PipelineConfig
from .video_io import probe_video

INTENT_SCHEMA = "openskydive.intent.v1"

# ---------------------------------------------------------------------------
# Anti-leakage rules (deterministic, CPU)

_LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Coordinates & norm1000 / pixel geometry
    ("coord_pair", re.compile(r"(?:\(\s*\d{1,4}\s*,\s*\d{1,4}\s*\)|\b\d{2,4}\s*,\s*\d{2,4}\b)")),
    ("coord_axis", re.compile(r"\b(?:x|y|to_x|to_y|x1|y1|x2|y2|cx|cy|dx|dy)\s*[:=]\s*-?\d+", re.I)),
    ("coord_space", re.compile(r"\b(?:norm1000|pixel(?:s)?\s+(?:at|from|to)\s+\d+|\d+\s*px\b)", re.I)),
    # Hex colors & raw style attributes
    ("hex_color", re.compile(r"#[0-9a-f]{3,8}\b", re.I)),
    ("raw_style_kv", re.compile(r"\b(?:color|fill|width|conf|confidence|radius)\s*=\s*\S+", re.I)),
    # Raw protocol action DSL / keyboard names
    (
        "protocol_verb",
        re.compile(
            r"\b(?:ink_down|ink_up|mouse_down|mouse_up|key_down|key_up|double_click|right_click|"
            r"middle_click|triple_click|scroll\s+d[xy]|hotkey\s+[a-z0-9_+]+)\b",
            re.I,
        ),
    ),
    (
        "raw_key_leak",
        re.compile(
            r"\b(?:press(?:ing)?|hold(?:ing)?|tap(?:ping)?|hit(?:ting)?)\s+(?:the\s+)?"
            r"(?:key\s+)?[\"']?(?:[wasdqerfzxc]|[0-9]|space|enter|shift|ctrl|alt|tab|esc|escape|"
            r"left|right|up|down)[\"']?\s*(?:key)?\b",
            re.I,
        ),
    ),
    (
        "meta_frame_ref",
        re.compile(
            r"\b(?:image\s*[123]|frame\s*[123]|before\s+(?:image|frame)|after\s+(?:image|frame)|"
            r"magenta\s+(?:box|outline|rectangle|highlight)|bounding\s+box|red\s+box|"
            r"highlighted\s+(?:region|area|box)|the\s+screenshot\s+shows)\b",
            re.I,
        ),
    ),
)

_GENERIC_BOILERPLATE: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^continue\s+(?:painting|drawing|adding\s+details|working)(?:\s+(?:to|on))?(?:\s+the)?"
        r"(?:\s+[a-z]+){0,4}\s+(?:illustration|image|artwork|canvas|landscape|scene|drawing|background|figure)(?:\s+in\s+\w+)?\.?$",
        re.I,
    ),
    re.compile(r"^continue\s+(?:painting|drawing|adding\s+details)(?:\s+to\s+the\s+(?:figure\s+and\s+background|landscape\s+scene))?\.?$", re.I),
    re.compile(r"^draw\s+(?:the\s+)?(?:vector\s+)?(?:shape|shapes|annotation|lines?)(?:\s+or\s+annotation)?(?:\s+on\s+the\s+canvas)?(?:\s+in\s+\w+)?\.?$", re.I),
    re.compile(r"^play\s+(?:the\s+)?game\.?$", re.I),
    re.compile(r"^(?:perform|execute|do)\s+(?:an?\s+)?(?:action|operation|step|task)\.?$", re.I),
    re.compile(r"^(?:paint|draw|click|move|edit)(?:\s+something|\s+here|\s+on\s+screen)?\.?$", re.I),
)


def check_intent_leakage(
    text: str | None,
    *,
    min_words: int = 3,
    max_words: int = 26,
    reject_generic: bool = True,
) -> dict[str, Any]:
    """Deterministically verify that a candidate intent has no answer/protocol leakage."""
    cleaned = " ".join(str(text or "").split()).strip()
    reasons: list[str] = []
    if not cleaned:
        return {"ok": False, "cleaned": "", "reasons": ["empty_intent"], "generic": False}

    words = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+(?:'[A-Za-z]+)?", cleaned)
    if len(words) < min_words:
        reasons.append(f"too_short:{len(words)}_words")
    if len(words) > max_words:
        reasons.append(f"too_long:{len(words)}_words")

    for name, pattern in _LEAKAGE_PATTERNS:
        if pattern.search(cleaned):
            reasons.append(f"leak:{name}")

    generic = any(pat.fullmatch(cleaned) for pat in _GENERIC_BOILERPLATE)
    if reject_generic and generic:
        reasons.append("generic_low_specificity")

    return {
        "ok": len(reasons) == 0,
        "cleaned": cleaned,
        "reasons": reasons,
        "generic": generic,
        "word_count": len(words),
    }


def normalize_sentence(text: str | None) -> str:
    s = " ".join(str(text or "").split()).strip().strip('"\'`')
    if not s:
        return ""
    if s[0].isascii() and s[0].isalpha():
        s = s[0].upper() + s[1:]
    if s[-1] not in ".!?。！？":
        s += "."
    return s


# ---------------------------------------------------------------------------
# Stage 1: Windowed CPU Audio ASR (reuses SenseVoice-Small + Silero VAD)

def video_has_audio(video: Path) -> bool:
    """Return True if ffprobe detects at least one audio stream in ``video``."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(video),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return proc.returncode == 0 and "audio" in (proc.stdout or "").lower()
    except Exception:
        return False


def extract_audio_pcm16_16k(video: Path, wav_out: Path) -> bool:
    """Extract mono 16 kHz PCM16 WAV from ``video``. Returns False if no audio stream."""
    if not video_has_audio(video):
        return False
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_out),
        ],
        capture_output=True,
        timeout=180,
        check=False,
    )
    return proc.returncode == 0 and wav_out.is_file() and wav_out.stat().st_size > 44


def transcribe_wav_utterances(
    wav_path: Path,
    *,
    asr: Any | None = None,
    max_segment_s: float = 14.0,
    min_speech_s: float = 0.25,
    silence_pad_s: float = 0.25,
    logger: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run CPU Silero VAD + SenseVoice-Small to produce timestamped speech utterances."""
    import wave

    from openskydive.gateway.streaming_asr import (
        SAMPLE_RATE,
        VAD_WINDOW_SAMPLES,
        SenseVoiceVadASR,
        _clean_transcript,
    )

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(
                f"Expected mono 16kHz PCM16 WAV, got ch={wf.getnchannels()} "
                f"sw={wf.getsampwidth()} sr={wf.getframerate()}"
            )
        pcm = wf.readframes(wf.getnframes())
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return []

    engine = asr if asr is not None else SenseVoiceVadASR()
    recognizer, vad_path = engine._ensure_loaded()
    import sherpa_onnx

    vad_cfg = sherpa_onnx.VadModelConfig()
    vad_cfg.silero_vad.model = str(vad_path)
    vad_cfg.silero_vad.threshold = 0.42
    vad_cfg.silero_vad.min_silence_duration = 0.40
    vad_cfg.silero_vad.min_speech_duration = min_speech_s
    vad_cfg.silero_vad.max_speech_duration = max_segment_s
    vad_cfg.sample_rate = SAMPLE_RATE
    vad_cfg.num_threads = 1
    vad_cfg.provider = "cpu"
    vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)

    tail_pad = np.zeros(int(SAMPLE_RATE * silence_pad_s), dtype=np.float32)
    utterances: list[dict[str, Any]] = []
    t0 = time.monotonic()

    def _drain_segments() -> None:
        while not vad.empty():
            seg = vad.front
            start_s = float(seg.start) / SAMPLE_RATE
            seg_samples = np.asarray(seg.samples, dtype=np.float32)
            end_s = start_s + (seg_samples.size / SAMPLE_RATE)
            vad.pop()
            if seg_samples.size < int(SAMPLE_RATE * min_speech_s):
                continue
            rms = float(np.sqrt(np.mean(seg_samples * seg_samples)))
            if rms < 0.008:
                continue
            padded = np.concatenate((seg_samples, tail_pad))
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, padded)
            recognizer.decode_stream(stream)
            text = _clean_transcript(getattr(stream.result, "text", ""))
            if text:
                utterances.append(
                    {
                        "t0": round(start_s, 3),
                        "t1": round(end_s, 3),
                        "text": text,
                        "backend": engine.backend_name,
                    }
                )

    n_windows = samples.size // VAD_WINDOW_SAMPLES
    for i in range(n_windows):
        frame = samples[i * VAD_WINDOW_SAMPLES : (i + 1) * VAD_WINDOW_SAMPLES]
        vad.accept_waveform(frame)
        if not vad.empty():
            _drain_segments()
    vad.flush()
    _drain_segments()

    if logger is not None:
        logger(
            f"  [intent/asr] {len(utterances)} utterances from {samples.size / SAMPLE_RATE:.1f}s audio "
            f"in {time.monotonic() - t0:.2f}s (CPU)"
        )
    return utterances


def transcribe_video_audio(
    video: Path,
    out_dir: Path,
    *,
    reuse: bool = True,
    asr: Any | None = None,
    logger: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Extract and transcribe ``video`` audio track to ``analysis/audio_transcript.jsonl``."""
    analysis = out_dir / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    cache_path = analysis / "audio_transcript.jsonl"
    if reuse and cache_path.is_file():
        rows = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if logger is not None:
            logger(f"  [intent/asr] reused {len(rows)} utterances from {cache_path}")
        return rows

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio16k.wav"
        if not extract_audio_pcm16_16k(video, wav_path):
            cache_path.write_text("", encoding="utf-8")
            if logger is not None:
                logger(f"  [intent/asr] no audio stream in {video.name}; skipping ASR")
            return []
        try:
            utterances = transcribe_wav_utterances(wav_path, asr=asr, logger=logger)
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger(f"  [intent/asr] ASR unavailable ({exc}); continuing vision-only")
            return []

    cache_path.write_text(
        "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in utterances),
        encoding="utf-8",
    )
    return utterances


def query_audio_context(
    utterances: Sequence[Mapping[str, Any]],
    t_start: float,
    t_end: float,
    *,
    pre_window_s: float = 10.0,
    post_window_s: float = 2.0,
    max_chars: int = 320,
) -> dict[str, Any]:
    """Collect time-aligned ASR narration overlapping ``[t_start - pre, t_end + post]``."""
    lo = max(0.0, float(t_start) - float(pre_window_s))
    hi = float(t_end) + float(post_window_s)
    matched: list[dict[str, Any]] = []
    for u in utterances:
        u0 = float(u.get("t0", 0.0))
        u1 = float(u.get("t1", u0))
        txt = str(u.get("text") or "").strip()
        if not txt:
            continue
        if u1 >= lo and u0 <= hi:
            matched.append({"t0": u0, "t1": u1, "text": txt})
    matched.sort(key=lambda x: x["t0"])
    joined = " ".join(m["text"] for m in matched).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
    return {
        "speech_present": bool(joined),
        "text": joined,
        "window_s": [round(lo, 3), round(hi, 3)],
        "utterances": matched,
    }


# ---------------------------------------------------------------------------
# Stage 2: Visual diff highlight composer (offline hindsight reference only)

def build_diff_overlay_image(
    before: Image.Image,
    after: Image.Image,
    *,
    diff_threshold: int = 20,
    resize: tuple[int, int] | None = None,
) -> tuple[Image.Image, Image.Image, Image.Image, dict[str, Any]]:
    """Prepare ``(before_vlm, after_vlm, diff_highlight_vlm, stats)`` for multi-frame VLM.

    The third image overlays a magenta bounding outline around changed regions on ``after``
    so a compact VLM can reliably localize subtle strokes, shape insertions, or card moves.
    It is strictly an offline labeling aid and must NEVER be written as model input.
    """
    b_rgb = before.convert("RGB")
    a_rgb = after.convert("RGB")
    if resize is not None:
        b_rgb = b_rgb.resize(resize, Image.Resampling.BILINEAR)
        a_rgb = a_rgb.resize(resize, Image.Resampling.BILINEAR)
    elif b_rgb.size != a_rgb.size:
        a_rgb = a_rgb.resize(b_rgb.size, Image.Resampling.BILINEAR)

    b_arr = np.asarray(b_rgb, dtype=np.int16)
    a_arr = np.asarray(a_rgb, dtype=np.int16)
    diff = np.abs(a_arr - b_arr).max(axis=2)
    mask = diff > int(diff_threshold)
    h, w = mask.shape
    changed_px = int(mask.sum())
    changed_frac = float(changed_px) / float(max(1, h * w))

    overlay = a_rgb.copy()
    bbox_norm: list[int] | None = None
    if changed_px > 0:
        ys, xs = np.nonzero(mask)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bbox_norm = [
            int(round(x0 * 1000 / max(1, w - 1))),
            int(round(y0 * 1000 / max(1, h - 1))),
            int(round(x1 * 1000 / max(1, w - 1))),
            int(round(y1 * 1000 / max(1, h - 1))),
        ]
        # Blend subtle highlight tint on changed pixels + magenta outline with padding.
        ov_arr = np.asarray(overlay, dtype=np.float32).copy()
        tint = np.array([255.0, 64.0, 200.0], dtype=np.float32)
        ov_arr[mask] = ov_arr[mask] * 0.65 + tint * 0.35
        overlay = Image.fromarray(np.clip(ov_arr, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(overlay)
        pad = max(6, int(round(min(w, h) * 0.015)))
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w - 1, x1 + pad), min(h - 1, y1 + pad)
        draw.rectangle([rx0, ry0, rx1, ry1], outline=(255, 0, 200), width=3)

    stats = {
        "changed_px": changed_px,
        "changed_frac": round(changed_frac, 6),
        "change_bbox_norm": bbox_norm,
        "size": [w, h],
    }
    return b_rgb, a_rgb, overlay, stats


# ---------------------------------------------------------------------------
# Stage 3: Domain-aware multi-frame Hindsight Intent prompts & parsers

_DOMAIN_HINTS = {
    "drawing": (
        "This is a digital painting/drawing session. Describe the concrete artistic goal achieved "
        "between the first and second frame (subject part, shading, silhouette, highlight, linework, "
        "or region being painted). Do NOT invent UI/layer actions unless a panel actually changed."
    ),
    "vector": (
        "This is a vector graphics or document annotation session. Describe the concrete geometric "
        "shape, diagram element, label, or annotation added or edited on the canvas."
    ),
    "game": (
        "This is real human gameplay. Describe the concrete gameplay tactical intent achieved between "
        "the first and second frame (e.g., moving a specific card/stack, turning/peeking/aiming toward "
        "an area, navigating around an obstacle, collecting an item, interacting with a game menu)."
    ),
    "gui": (
        "This is a desktop application session. Describe the concrete user-visible software goal "
        "accomplished between the first and second frame."
    ),
}

_ANTI_LEAK_RULES = (
    "STRICT RULES:\n"
    "- Write a natural, specific imperative English goal a human would give BEFORE seeing the result (5 to 16 words).\n"
    "- NEVER mention coordinates, numbers like 500,300, hex colors (#...), brush pixel widths, confidence scores, "
    "or raw key/button names (no 'press W', 'click at x=...', 'double_click', 'ink_down').\n"
    "- NEVER mention 'before image', 'after image', 'image 1/2/3', 'frame', 'magenta box', or 'highlighted region'.\n"
    "- Avoid vague boilerplate like 'Continue adding details' or 'Play the game'; name the actual visible subject or goal.\n"
)


def build_intent_prompt(
    *,
    domain: str,
    platform: str = "",
    episode_title: str = "",
    audio_context: str = "",
    strict_retry_reasons: Sequence[str] | None = None,
) -> str:
    """Build the multi-image Hindsight Intent prompt (for [BEFORE, AFTER, DIFF_OVERLAY])."""
    dom = domain.lower().strip()
    if dom in {"drawing_ink", "paint", "painting"}:
        dom = "drawing"
    elif dom in {"vector_annotation", "annotation", "shapes"}:
        dom = "vector"
    elif dom in {"game_action", "games"}:
        dom = "game"
    elif dom not in _DOMAIN_HINTS:
        dom = "gui"

    parts = [
        "You are analyzing 3 chronological reference views of one short human interaction window: "
        "Image 1 is BEFORE the action, Image 2 is AFTER the action, and Image 3 highlights the changed area.",
        _DOMAIN_HINTS[dom],
    ]
    if platform:
        parts.append(f"Application/Game: {platform}.")
    if episode_title:
        parts.append(f"Session context: {episode_title}.")
    if audio_context:
        parts.append(
            f'Spoken narration near this moment (may describe the goal or be off-topic): "{audio_context}"\n'
            "Use the narration ONLY if it matches what visibly changed on screen; set audio_matches_visual accordingly."
        )
    else:
        parts.append("No spoken narration is available; rely only on the visible transition.")
    parts.append(_ANTI_LEAK_RULES)
    if strict_retry_reasons:
        parts.append(
            f"PREVIOUS ATTEMPT WAS REJECTED ({', '.join(strict_retry_reasons)}). "
            "Fix every issue above and output a clean, specific, leak-free semantic goal."
        )
    parts.append(
        'Reply with ONE valid JSON object only (no markdown fences): '
        '{"task": "<specific imperative goal, 5-16 words>", '
        '"phase_intent": "<broader phase goal, 5-14 words>", '
        '"visible_change": "<short factual summary of what changed>", '
        '"audio_matches_visual": true or false, '
        '"tags": ["<up to 3 short topic tags>"]}'
    )
    return "\n".join(parts)


def parse_hindsight_response(raw: str) -> dict[str, Any]:
    """Parse structured JSON output from the Hindsight Intent VLM."""
    text = str(raw or "").strip()
    # Strip optional fenced code block.
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"parse_ok": False, "task": "", "phase_intent": "", "visible_change": "", "audio_matches_visual": False, "tags": []}
    try:
        data = json.loads(match.group(0))
    except Exception:
        return {"parse_ok": False, "task": "", "phase_intent": "", "visible_change": "", "audio_matches_visual": False, "tags": []}
    if not isinstance(data, dict):
        return {"parse_ok": False, "task": "", "phase_intent": "", "visible_change": "", "audio_matches_visual": False, "tags": []}
    tags_raw = data.get("tags") or []
    if isinstance(tags_raw, str):
        tags_raw = [tags_raw]
    tags = [str(t).strip() for t in tags_raw if str(t).strip()][:3]
    amv = data.get("audio_matches_visual")
    if isinstance(amv, str):
        amv = amv.strip().lower() in {"true", "yes", "1"}
    return {
        "parse_ok": True,
        "task": normalize_sentence(data.get("task")),
        "phase_intent": normalize_sentence(data.get("phase_intent")),
        "visible_change": str(data.get("visible_change") or "").strip(),
        "audio_matches_visual": bool(amv),
        "tags": tags,
    }


# ---------------------------------------------------------------------------
# Stage 4: Second-pass visual-intent consistency verification

_MATCH_RE = re.compile(r"MATCH\s*=\s*(yes|partial|no)", re.I)
_REASON_RE = re.compile(r"REASON\s*=\s*(.+)$", re.I)


def build_consistency_prompt(candidate_task: str) -> str:
    return (
        "Image 1 is BEFORE an action and Image 2 is AFTER the action.\n"
        f'Candidate goal: "{candidate_task}"\n'
        "Does the actual visible change between Image 1 and Image 2 genuinely match this goal? "
        "Reply in ONE line only: MATCH=<yes|partial|no>; REASON=<concise reason max 15 words>"
    )


def parse_consistency_response(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip().replace("\n", " ")
    m_match = _MATCH_RE.search(text)
    r_match = _REASON_RE.search(text)
    verdict = m_match.group(1).lower() if m_match else "unknown"
    reason = r_match.group(1).strip()[:160] if r_match else text[:160]
    return {
        "match": verdict,
        "ok": verdict in {"yes", "partial"},
        "strict_ok": verdict == "yes",
        "reason": reason,
        "raw": text[:240],
    }


# ---------------------------------------------------------------------------
# Unified multi-frame VLM call adapter (supports real VlmClient & test doubles)

def _call_vlm_multi(client: Any, images: list[Image.Image], prompt: str, max_new_tokens: int) -> str:
    if hasattr(client, "generate_multi"):
        return str(client.generate_multi(images, prompt, max_new_tokens=max_new_tokens))
    # Fallback for simple test doubles exposing only .generate(...)
    out = client.generate(images, prompt, max_new_tokens=max_new_tokens, batch_size=len(images))
    return str(out[0]) if isinstance(out, list) and out else str(out)


def infer_window_intent(
    *,
    before_img: Image.Image,
    after_img: Image.Image,
    client: Any,
    domain: str,
    platform: str = "",
    episode_title: str = "",
    audio_context: Mapping[str, Any] | None = None,
    fallback_intent: str = "",
    verify_consistency: bool = True,
    vlm_size: tuple[int, int] = (896, 504),
    diff_threshold: int = 20,
) -> dict[str, Any]:
    """Run the complete Hindsight Intent + Anti-Leakage + Consistency pipeline on one window."""
    b_vlm, a_vlm, overlay_vlm, diff_stats = build_diff_overlay_image(
        before_img, after_img, diff_threshold=diff_threshold, resize=vlm_size
    )
    audio_text = str((audio_context or {}).get("text") or "").strip()

    # Attempt 1 (+ at most 1 strict anti-leakage retry)
    parsed: dict[str, Any] = {}
    leak_check: dict[str, Any] = {"ok": False, "reasons": ["not_run"]}
    raw_answers: list[str] = []
    retry_reasons: list[str] | None = None

    for attempt in range(2):
        prompt = build_intent_prompt(
            domain=domain,
            platform=platform,
            episode_title=episode_title,
            audio_context=audio_text,
            strict_retry_reasons=retry_reasons,
        )
        raw = _call_vlm_multi(client, [b_vlm, a_vlm, overlay_vlm], prompt, max_new_tokens=140)
        raw_answers.append(raw)
        parsed = parse_hindsight_response(raw)
        leak_check = check_intent_leakage(parsed.get("task"), reject_generic=True)
        if parsed.get("parse_ok") and leak_check["ok"]:
            break
        retry_reasons = list(leak_check.get("reasons") or ["parse_failed"])

    # Consistency verification on clean candidate
    consistency: dict[str, Any] | None = None
    if parsed.get("parse_ok") and leak_check["ok"] and verify_consistency:
        c_raw = _call_vlm_multi(
            client,
            [b_vlm, a_vlm],
            build_consistency_prompt(parsed["task"]),
            max_new_tokens=48,
        )
        consistency = parse_consistency_response(c_raw)

    # Decide final safe model_input_task & status
    audio_used = bool(audio_text)
    audio_matched = bool(audio_used and parsed.get("audio_matches_visual"))
    final_task = ""
    status = "rejected"

    if parsed.get("parse_ok") and leak_check["ok"]:
        if consistency is None or consistency["strict_ok"]:
            final_task = parsed["task"]
            status = "vlm_audio_visual_verified" if audio_matched else "vlm_visual_verified"
        elif consistency["ok"]:  # partial
            final_task = parsed["task"]
            status = "vlm_partial_match"
        else:
            status = "consistency_rejected"
    else:
        status = "leakage_or_parse_rejected"

    # Safe fallback (phase_intent if itself leak-free, else explicit fallback_intent)
    if not final_task:
        phase_cand = parsed.get("phase_intent") or ""
        phase_check = check_intent_leakage(phase_cand, reject_generic=False)
        if phase_check["ok"] and status != "consistency_rejected":
            final_task = phase_cand
            status = f"{status}:used_phase_fallback"
        elif fallback_intent:
            fb_check = check_intent_leakage(fallback_intent, reject_generic=False)
            if fb_check["ok"]:
                final_task = normalize_sentence(fallback_intent)
                status = f"{status}:used_explicit_fallback"

    return {
        "schema": INTENT_SCHEMA,
        "model_input_task": final_task,
        "status": status,
        "episode": {
            "text": episode_title or f"{platform} {domain} session".strip(),
            "source": "provenance_metadata",
            "not_user_instruction": True,
        },
        "phase": {
            "text": parsed.get("phase_intent") or "",
            "source": "asr_sensevoice+vlm" if audio_used else "vlm_visual",
            "audio_quote": audio_text,
            "audio_window_s": (audio_context or {}).get("window_s"),
        },
        "hindsight": {
            "text": parsed.get("task") or "",
            "visible_change": parsed.get("visible_change") or "",
            "tags": parsed.get("tags") or [],
            "audio_used": audio_used,
            "audio_matches_visual": audio_matched,
            "diff_stats": diff_stats,
            "leakage_check": leak_check,
            "consistency_check": consistency,
            "attempts": len(raw_answers),
            "raw_last": (raw_answers[-1] if raw_answers else "")[:300],
        },
    }


# ---------------------------------------------------------------------------
# Stage 5: Frame helper & dataset-level window relabeling

def decode_frame_at_time(video: Path, timestamp_s: float) -> Image.Image:
    """Decode one exact RGB frame from ``video`` near ``timestamp_s`` via FFmpeg."""
    t = max(0.0, float(timestamp_s))
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{t:.6f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
        capture_output=True,
        timeout=60,
        check=True,
    )
    if not proc.stdout:
        raise RuntimeError(f"FFmpeg decoded empty frame at t={t:.3f}s from {video}")
    return Image.open(io.BytesIO(proc.stdout)).convert("RGB")


def group_records_into_windows(
    records: Sequence[Mapping[str, Any]],
    *,
    window_s: float = 5.0,
    max_records_per_window: int = 8,
) -> list[dict[str, Any]]:
    """Group chronologically ordered single-step records into cohesive intent windows."""
    singles = [r for r in records if r.get("target_kind", "single") == "single"]
    singles.sort(key=lambda r: (str(r.get("split") or ""), str(r.get("segment_id") or ""), float((r.get("meta") or {}).get("timestamp_s") or 0.0)))

    windows: list[dict[str, Any]] = []
    cur: list[Mapping[str, Any]] = []
    cur_key: tuple[str, str] | None = None
    cur_t0 = 0.0

    def _flush() -> None:
        nonlocal cur
        if not cur:
            return
        ts_list = [float((r.get("meta") or {}).get("timestamp_s") or 0.0) for r in cur]
        obs_list = [float((r.get("meta") or {}).get("obs_timestamp_s") or (t - 0.2)) for r, t in zip(cur, ts_list)]
        windows.append(
            {
                "window_id": f"win{len(windows):04d}",
                "split": str(cur[0].get("split") or "train"),
                "segment_id": cur[0].get("segment_id"),
                "t_obs": min(obs_list),
                "t_start": min(ts_list),
                "t_end": max(ts_list),
                "first_image": cur[0].get("image"),
                "last_image": cur[-1].get("image"),
                "record_ids": [str(r["id"]) for r in cur],
            }
        )
        cur = []

    for r in singles:
        meta = r.get("meta") or {}
        t = float(meta.get("timestamp_s") or 0.0)
        key = (str(r.get("split") or ""), str(r.get("segment_id") or r.get("task_id") or ""))
        if not cur:
            cur = [r]
            cur_key = key
            cur_t0 = t
            continue
        if key != cur_key or (t - cur_t0) > float(window_s) or len(cur) >= int(max_records_per_window):
            _flush()
            cur = [r]
            cur_key = key
            cur_t0 = t
        else:
            cur.append(r)
    _flush()
    return windows


def relabel_dataset_intents(
    dataset_dir: Path,
    *,
    video_path: Path | None = None,
    out_dir: Path | None = None,
    domain: str | None = None,
    client: Any | None = None,
    asr: Any | None = None,
    window_s: float = 5.0,
    after_offset_s: float = 0.4,
    verify_consistency: bool = True,
    max_windows: int = 0,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Relabel an existing video_pipeline dataset with multimodal verified intents.

    Reads ``train.jsonl`` and ``eval.jsonl`` from ``dataset_dir``, runs CPU audio ASR
    (if ``video_path`` is provided) + multi-frame hindsight VLM per cohesive window,
    updates ``task``/``instruction`` and ``meta["intent"]`` for singles and dependent
    chunks, and writes an audit report ``intent_report.json`` (never overwriting
    ``dataset_dir`` unless ``out_dir == dataset_dir``).
    """
    src_dir = Path(dataset_dir)
    dst_dir = Path(out_dir) if out_dir is not None else src_dir
    dst_dir.mkdir(parents=True, exist_ok=True)

    source_meta: dict[str, Any] = {}
    if (src_dir / "source.json").is_file():
        source_meta = json.loads((src_dir / "source.json").read_text(encoding="utf-8"))
    prov = source_meta.get("provenance") or {}
    if video_path is None and source_meta.get("video"):
        cand = Path(source_meta["video"])
        if cand.is_file():
            video_path = cand

    all_rows: list[dict[str, Any]] = []
    for split_name in ("train", "eval"):
        p = src_dir / f"{split_name}.jsonl"
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    row.setdefault("split", split_name)
                    all_rows.append(row)
    if not all_rows:
        raise ValueError(f"No records found in {src_dir}")

    resolved_domain = domain or str(all_rows[0].get("domain") or "drawing")
    platform = str(all_rows[0].get("platform") or prov.get("platform") or "")
    episode_title = str(prov.get("title") or source_meta.get("id") or src_dir.name)

    utterances: list[dict[str, Any]] = []
    if video_path is not None and video_path.is_file():
        utterances = transcribe_video_audio(video_path, dst_dir, reuse=True, asr=asr, logger=logger)

    windows = group_records_into_windows(all_rows, window_s=window_s)
    if max_windows > 0:
        windows = windows[:max_windows]

    own_client = False
    if client is None:
        from .vlm_stage import VlmClient

        cfg = PipelineConfig(video=video_path or Path("dummy.mp4"), out_dir=dst_dir, domain=resolved_domain)
        client = VlmClient(cfg)
        own_client = True

    window_results: list[dict[str, Any]] = []
    intent_by_record: dict[str, dict[str, Any]] = {}
    status_counts: dict[str, int] = {}

    try:
        for idx, win in enumerate(windows):
            before_path = src_dir / str(win["first_image"])
            before_img = Image.open(before_path).convert("RGB")
            after_img: Image.Image | None = None
            if video_path is not None and video_path.is_file():
                try:
                    after_img = decode_frame_at_time(video_path, float(win["t_end"]) + float(after_offset_s))
                except Exception:
                    after_img = None
            if after_img is None:
                after_path = src_dir / str(win["last_image"])
                after_img = Image.open(after_path).convert("RGB")

            audio_ctx = query_audio_context(utterances, win["t_start"], win["t_end"])
            first_row = next(r for r in all_rows if str(r["id"]) == win["record_ids"][0])
            res = infer_window_intent(
                before_img=before_img,
                after_img=after_img,
                client=client,
                domain=resolved_domain,
                platform=platform,
                episode_title=episode_title,
                audio_context=audio_ctx,
                fallback_intent=str(first_row.get("task") or ""),
                verify_consistency=verify_consistency,
            )
            res["window_id"] = win["window_id"]
            res["t_range_s"] = [win["t_start"], win["t_end"]]
            res["record_ids"] = win["record_ids"]
            res["old_task"] = str(first_row.get("task") or "")
            window_results.append(res)
            status_counts[res["status"]] = status_counts.get(res["status"], 0) + 1
            for rid in win["record_ids"]:
                intent_by_record[rid] = res
            if logger is not None:
                logger(
                    f"  [intent] {win['window_id']} [{win['t_start']:.1f}-{win['t_end']:.1f}s] "
                    f"status={res['status']} audio={res['hindsight']['audio_used']} "
                    f"task={res['model_input_task']!r}"
                )
    finally:
        if own_client and hasattr(client, "close"):
            client.close()

    # Apply new intents to singles and dependent chunks (matching by source_single_id or first member id).
    updated_train: list[dict[str, Any]] = []
    updated_eval: list[dict[str, Any]] = []
    relabelled_rows = 0

    for row in all_rows:
        row_copy = dict(row)
        meta = dict(row_copy.get("meta") or {})
        rid = str(row_copy["id"])
        intent_rec = intent_by_record.get(rid)
        if intent_rec is None and row_copy.get("target_kind") == "chunk":
            src_single = meta.get("source_single_id")
            if src_single and str(src_single) in intent_by_record:
                intent_rec = intent_by_record[str(src_single)]
            else:
                mids = meta.get("member_ids") or meta.get("member_single_ids") or meta.get("source_ids") or []
                for mid in mids:
                    if str(mid) in intent_by_record:
                        intent_rec = intent_by_record[str(mid)]
                        break
        if intent_rec is not None and intent_rec.get("model_input_task"):
            new_task = intent_rec["model_input_task"]
            meta["legacy_task"] = row_copy.get("task")
            meta["intent"] = {
                "schema": intent_rec["schema"],
                "window_id": intent_rec["window_id"],
                "status": intent_rec["status"],
                "model_input_task": new_task,
                "episode": intent_rec["episode"],
                "phase": intent_rec["phase"],
                "hindsight": intent_rec["hindsight"],
            }
            row_copy["task"] = new_task
            row_copy["instruction"] = new_task
            if isinstance(row_copy.get("target_structured"), dict):
                ts = dict(row_copy["target_structured"])
                ts["instruction"] = new_task
                row_copy["target_structured"] = ts
            row_copy["meta"] = meta
            relabelled_rows += 1
        if str(row_copy.get("split")) == "eval":
            updated_eval.append(row_copy)
        else:
            updated_train.append(row_copy)

    # Write updated files (only write jsonl if out_dir != src_dir or explicitly requested)
    if dst_dir.resolve() != src_dir.resolve():
        # Reference images via relative copy or link only when writing a standalone copy;
        # keep original relative paths valid by writing intent_report + relabeled jsonl.
        pass
    (dst_dir / "train.relabeled.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in updated_train), encoding="utf-8"
    )
    (dst_dir / "eval.relabeled.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in updated_eval), encoding="utf-8"
    )
    report = {
        "schema": "openskydive.intent_operator_report.v1",
        "dataset_dir": str(src_dir),
        "video_path": str(video_path) if video_path else None,
        "domain": resolved_domain,
        "platform": platform,
        "asr_utterances": len(utterances),
        "windows_processed": len(window_results),
        "records_total": len(all_rows),
        "records_relabeled": relabelled_rows,
        "status_counts": status_counts,
        "windows": window_results,
    }
    (dst_dir / "intent_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multimodal Intent Operator (ASR + Multi-frame Hindsight VLM)")
    ap.add_argument("--dataset", type=Path, required=True, help="Existing video_pipeline dataset directory")
    ap.add_argument("--video", type=Path, default=None, help="Optional source video for audio ASR & exact after-frame decode")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for intent_report.json and relabeled JSONL")
    ap.add_argument("--domain", default=None, choices=["drawing", "vector", "game", "gui"])
    ap.add_argument("--window-s", type=float, default=5.0)
    ap.add_argument("--after-offset-s", type=float, default=0.4)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--no-consistency", action="store_true")
    args = ap.parse_args(argv)

    def _log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    rep = relabel_dataset_intents(
        args.dataset,
        video_path=args.video,
        out_dir=args.out,
        domain=args.domain,
        window_s=args.window_s,
        after_offset_s=args.after_offset_s,
        verify_consistency=not args.no_consistency,
        max_windows=args.max_windows,
        logger=_log,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "windows"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
