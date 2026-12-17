"""Full-duplex CPU streaming voice bridge powered by openskydive's native SenseVoice + Silero VAD."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from openskydive.gateway.streaming_asr import (
    SenseVoiceVadASR,
    SherpaStreamingASR,
    sherpa_onnx_installed,
)

logger = logging.getLogger("openskydive.r1lite.voice")

_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’~～…\-]+")
_FILLERS = {"嗯", "啊", "呃", "哦", "噢", "诶", "额", "唔", "哎", "um", "uh", "er", "ah"}
_STOP_EXACT = {
    "停",
    "停下",
    "停一下",
    "暂停",
    "先停",
    "先停下",
    "别动",
    "先别动",
    "等等",
    "等一下",
    "取消",
    "急停",
    "哦不对",
    "不对",
    "stop",
    "pause",
    "halt",
    "wait",
    "cancel",
}
_BARGEIN_PREFIXES = ("哦不对", "喔不对", "哎不对", "不对", "停下", "停一下", "别动", "等等", "急停", "stop")


def normalize_voice_text(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"^[，。！？、,.!?\s]+|[，。！？、,.!?\s]+$", "", text)
    compact = _PUNCT_RE.sub("", text).lower()
    if not compact or compact in _FILLERS:
        return ""
    return text


def is_stop_command(text: str) -> bool:
    compact = _PUNCT_RE.sub("", text).lower()
    if not compact:
        return False
    return compact in _STOP_EXACT


def is_barge_in_partial(text: str) -> bool:
    """Fast partial barge-in check: fires immediately when user utters '停'/'哦不对'/'等等'."""
    compact = _PUNCT_RE.sub("", text).lower()
    if not compact:
        return False
    if compact in _STOP_EXACT:
        return True
    return any(compact.startswith(p) for p in _BARGEIN_PREFIXES)


class R1LiteVoiceEngine:
    """Wraps openskydive's native CPU SenseVoice-Small + Silero VAD (0 MiB VRAM)."""

    def __init__(self, *, language: str = "zh", active_silence_ms: int = 480) -> None:
        self.language = language
        self.active_silence_ms = int(active_silence_ms)
        self._factory: Any = None
        self.available: bool = False
        self.backend_name: str = "browser_fallback"
        self.reason: str = ""

        if not sherpa_onnx_installed():
            self.reason = "sherpa-onnx not installed; using browser fallback"
            return

        os.environ.setdefault("OPENSKYDIVE_STT_LANGUAGE", self.language)
        os.environ.setdefault("OPENSKYDIVE_STT_ACTIVE_SILENCE_MS", str(self.active_silence_ms))

        # Prefer SenseVoice-Small int8 + Silero VAD (proven 100% barge-in recall in Stage 5-7)
        try:
            sv = SenseVoiceVadASR(active_silence_ms=self.active_silence_ms)
            sv.preload()
            self._factory = sv
            self.available = True
            self.backend_name = sv.backend_name
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("SenseVoiceVadASR unavailable (%s), trying SherpaStreamingASR...", exc)
            self.reason = str(exc)

        try:
            pf = SherpaStreamingASR()
            pf.preload()
            self._factory = pf
            self.available = True
            self.backend_name = pf.backend_name
            self.reason = ""
        except Exception as exc2:  # noqa: BLE001
            logger.warning("SherpaStreamingASR unavailable (%s)", exc2)
            self.reason = str(exc2)

    def status_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "backend": self.backend_name,
            "language": self.language,
            "sample_rate": 16000,
            "active_silence_ms": self.active_silence_ms,
            "reason": self.reason,
        }

    def create_session(self) -> Any:
        if not self.available or self._factory is None:
            return None
        return self._factory.create_session()
