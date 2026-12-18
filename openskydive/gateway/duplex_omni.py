"""Full-duplex vLLM-Omni gateway adapter (openskydive.gateway.v1).

Connects OpenSkydive desktop clients (macOS / Linux / Windows) to native
full-duplex multimodal models served by ``vllm-omni`` (e.g. ``MiniCPM-o 4.5``
and ``AURA_2``) over loopback or private VPC, supporting two explicit
architectures:

* **Mode A (``duplex_mode="single"``)**: A single full-duplex Omni model
  directly receives the desktop video stream and audio stream and emits
  canonical ``openskydive.actions.v2`` ``norm1000`` actions plus concise
  real-time commentary.
* **Mode B (``duplex_mode="dual"``)**: Dual-brain full-duplex architecture.
  The foreground full-duplex Omni model continuously ingests live video frames
  and native audio for real-time observation, voice intent decoding, and
  conversational commentary, while a precision GUI executor (e.g.
  ``DeepSeek-V4.1-Flash`` via :class:`DeepSeekRealtimeSimAdapter`) produces
  high-precision ``norm1000`` coordinates on the same frame stream. Both brains
  cancel immediately on user barge-in.

All coordinates are validated strictly against ``openskydive.actions.v2``
``0..999`` integer bounds at the adapter boundary (finite floats such as
``500.0`` are rounded to ``int``; booleans, non-finite values, and out-of-range
coordinates are rejected without silent clamping).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import re
import time
from collections import deque
from typing import Any, AsyncIterator
from urllib.parse import urlencode, urlsplit, urlunsplit

import aiohttp

from ..actions import TYPE_ALIASES
from ..protocol import (
    COORDINATE_SPACE,
    INVALID_ACTION,
    MODEL_UNAVAILABLE,
    TERMINAL_ACTION_TYPES,
    FramePacket,
    ProtocolError,
    canonicalize_key_chord,
    validate_norm1000_action,
)
from .adapters import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterSession,
    InferenceAdapter,
    SessionConfig,
    TurnRequest,
)
from .deepseek_realtime import (
    DeepSeekRealtimeSimAdapter,
    _pcm16_rms,
)

logger = logging.getLogger("openskydive.gateway.duplex_omni")

DEFAULT_DUPLEX_BASE_URL = "http://127.0.0.1:8810/v1"
DEFAULT_DUPLEX_MODEL = "MiniCPM-o-4_5"
PCM16_1S_BYTES = 16000 * 2
_BOX_PATTERN = re.compile(r"<\|box_start\|>([\s\S]*?)<\|box_end\|>")
_BOX_NUM = r"-?\d+(?:\.\d+)?"
_BOX_BODY_PATTERN = re.compile(
    rf"^\s*(?P<open>[\[\(]?)\s*(?P<x1>{_BOX_NUM})\s*,\s*(?P<y1>{_BOX_NUM})\s*,"
    rf"\s*(?P<x2>{_BOX_NUM})\s*,\s*(?P<y2>{_BOX_NUM})\s*(?P<close>[\]\)]?)\s*$"
)
_BOX_BRACKET_PAIRS = {"": "", "[": "]", "(": ")"}
_CLOSED_FENCE_PATTERN = re.compile(r"^```[a-zA-Z0-9_-]*[ \t]*\r?\n([\s\S]*?)\r?\n?```$")
_BOUNDARY_CONTROL_PREFIX = re.compile(r"^(?:\s*<\|(?:respond|silent)\|>)+")
_BOUNDARY_CONTROL_SUFFIX = re.compile(r"(?:<\|(?:respond|silent)\|>\s*)+$")
_SPECIAL_TAG_PATTERN = re.compile(
    r"<\|(?:respond|silent|box_start|box_end|object_ref_start|object_ref_end)\|>|</?(?:ref-object|bbox)>"
)

DUPLEX_SINGLE_SYSTEM_PROMPT = """\
You are OpenSkydive, a real-time full-duplex desktop GUI agent watching the user's live computer screen.
You MUST reply with a single valid JSON object on one line and nothing else:
{"thought":"brief reason","message":"short status","action":{"type":"click","x":500,"y":500}}

Coordinate system: norm1000 integers in [0, 999] where (0,0) is top-left, (500,500) is center, (999,999) is bottom-right.
Allowed canonical action types (openskydive.actions.v2):
- {"type":"open_app","text":"<application name or https:// URL>"}
- {"type":"click","x":0..999,"y":0..999,"label":"<target>"}
- {"type":"double_click","x":0..999,"y":0..999,"label":"<target>"}
- {"type":"right_click","x":0..999,"y":0..999,"label":"<target>"}
- {"type":"move","x":0..999,"y":0..999}
- {"type":"drag","x":0..999,"y":0..999,"to_x":0..999,"to_y":0..999,"label":"<target>"}
- {"type":"scroll","amount":int(-50..50 non-zero),"x":0..999,"y":0..999}
- {"type":"type","text":"..."}
- {"type":"key","keys":"ctrl+s"}
- {"type":"wait","duration_ms":0..30000}
- {"type":"ask","text":"short question for user"}
- {"type":"done","text":"short completion summary"}
- {"type":"noop","text":"brief observation"}

Output format rules:
- Output strictly valid JSON matching the schema above (no markdown fences, no prose outside JSON).
- Keep "message" concise (1 short sentence).
- Emit {"type":"done","text":"..."} when the task is complete."""

DUPLEX_FOREGROUND_PROMPT = """\
You are the real-time full-duplex foreground observer of OpenSkydive watching the user's live screen.
Reply in ONE concise natural sentence (<= 25 words, matching the user's language) describing:
1. What you see relevant to the user's request or any urgent screen change, and
2. The user's exact latest intent (especially if the user spoke in audio or interrupted/corrected).
Do not output markdown or code blocks."""


def infer_duplex_backend(backend: str, model: str, base_url: str) -> str:
    """Resolve ``minicpm`` vs ``aura`` from explicit flag, model name, or port."""
    norm = (backend or "auto").strip().lower()
    if norm in {"minicpm", "minicpmo", "minicpm-o"}:
        return "minicpm"
    if norm in {"aura", "aura2", "aura_2", "aura-2"}:
        return "aura"
    model_lc = (model or "").strip().lower()
    if "aura" in model_lc:
        return "aura"
    if "minicpm" in model_lc:
        return "minicpm"
    parsed = urlsplit(base_url or "")
    if parsed.port == 8820:
        return "aura"
    return "minicpm"


def derive_duplex_ws_url(base_url: str, model: str, explicit_ws_url: str = "") -> str:
    """Derive ``ws(s)://<host>:<port>/v1/realtime?duplex=1&model=...`` from ``base_url``."""
    raw = (explicit_ws_url or "").strip()
    if raw:
        return raw
    base = (base_url or DEFAULT_DUPLEX_BASE_URL).strip()
    if "://" not in base:
        base = "http://" + base
    parsed = urlsplit(base)
    scheme = "wss" if parsed.scheme.lower() in {"https", "wss"} else "ws"
    query = urlencode({"duplex": "1", "model": model or DEFAULT_DUPLEX_MODEL})
    return urlunsplit((scheme, parsed.netloc, "/v1/realtime", query, ""))


def derive_http_root(base_url: str) -> str:
    """Return ``http(s)://<host>:<port>`` without trailing ``/v1``."""
    base = (base_url or DEFAULT_DUPLEX_BASE_URL).strip().rstrip("/")
    if "://" not in base:
        base = "http://" + base
    parsed = urlsplit(base)
    scheme = "https" if parsed.scheme.lower() in {"https", "wss"} else "http"
    return urlunsplit((scheme, parsed.netloc, "", "", ""))


def _strict_norm_int(value: Any, field_name: str, *, allow_inclusive_edge: bool = False) -> int:
    """Convert an exact int or finite float in ``0..999`` into an int without silent clamping."""
    if isinstance(value, bool):
        raise ProtocolError(INVALID_ACTION, f"Coordinate {field_name} must be numeric, got bool")
    if isinstance(value, int):
        fval = float(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ProtocolError(INVALID_ACTION, f"Coordinate {field_name} must be finite")
        fval = value
    else:
        raise ProtocolError(INVALID_ACTION, f"Coordinate {field_name} must be numeric, got {type(value).__name__}")
    upper = 1000 if allow_inclusive_edge else 999
    if not (0.0 <= fval <= float(upper)):
        raise ProtocolError(INVALID_ACTION, f"Coordinate {field_name}={value!r} out of norm1000 range [0, {upper}]")
    return min(int(round(fval)), 999)


def _strict_exact_int(value: Any, field_name: str) -> int:
    """Convert an exact int or integer-valued finite float without rounding or clamping."""
    if isinstance(value, bool):
        raise ProtocolError(INVALID_ACTION, f"Field '{field_name}' must be an integer, got bool")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        raise ProtocolError(INVALID_ACTION, f"Field '{field_name}' must be an integer, got {value!r}")
    raise ProtocolError(INVALID_ACTION, f"Field '{field_name}' must be an integer, got {type(value).__name__}")


def _extract_optional_label(raw: dict[str, Any]) -> str | None:
    if "label" not in raw or raw["label"] is None:
        return None
    label = raw["label"]
    if not isinstance(label, str):
        raise ProtocolError(INVALID_ACTION, "Field 'label' must be a string")
    stripped = label.strip()
    return stripped if stripped else None


def _normalize_raw_action(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize supported aliases and enforce strict ``actions.v2`` validation without mutating semantics."""
    if not isinstance(raw, dict):
        raise ProtocolError(INVALID_ACTION, "Action must be a JSON object")
    raw_type = raw["type"] if "type" in raw else raw.get("action")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise ProtocolError(INVALID_ACTION, "Missing action type")
    atype = raw_type.strip().lower()
    atype = TYPE_ALIASES.get(atype, atype)
    if atype in {"open", "launch", "open_url", "navigate"}:
        atype = "open_app"
    elif atype in {"press", "hotkey", "press_key"}:
        atype = "key"

    norm: dict[str, Any] = {"type": atype}
    if atype in {"click", "double_click", "right_click"}:
        norm["x"] = _strict_norm_int(raw.get("x"), "x")
        norm["y"] = _strict_norm_int(raw.get("y"), "y")
        label = _extract_optional_label(raw)
        if label is not None:
            norm["label"] = label
    elif atype == "move":
        norm["x"] = _strict_norm_int(raw.get("x"), "x")
        norm["y"] = _strict_norm_int(raw.get("y"), "y")
    elif atype == "drag":
        norm["x"] = _strict_norm_int(raw.get("x"), "x")
        norm["y"] = _strict_norm_int(raw.get("y"), "y")
        to_x_raw = raw["to_x"] if "to_x" in raw else raw.get("end_x")
        to_y_raw = raw["to_y"] if "to_y" in raw else raw.get("end_y")
        norm["to_x"] = _strict_norm_int(to_x_raw, "to_x")
        norm["to_y"] = _strict_norm_int(to_y_raw, "to_y")
        label = _extract_optional_label(raw)
        if label is not None:
            norm["label"] = label
        if "path" in raw and raw["path"] is not None:
            path = raw["path"]
            if not isinstance(path, list) or len(path) < 2 or len(path) > 64:
                raise ProtocolError(INVALID_ACTION, "drag.path must be a list of 2..64 [x, y] points")
            norm_path: list[list[int]] = []
            for idx, pt in enumerate(path):
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise ProtocolError(INVALID_ACTION, f"drag.path[{idx}] must be [x, y]")
                norm_path.append(
                    [_strict_norm_int(pt[0], f"path[{idx}].x"), _strict_norm_int(pt[1], f"path[{idx}].y")]
                )
            norm["path"] = norm_path
    elif atype == "scroll":
        if "amount" in raw:
            amt_raw = raw["amount"]
        elif "dy" in raw:
            amt_raw = raw["dy"]
        elif "delta" in raw:
            amt_raw = raw["delta"]
        else:
            raise ProtocolError(INVALID_ACTION, "scroll requires 'amount'")
        norm["amount"] = _strict_exact_int(amt_raw, "amount")
        if "x" in raw and raw["x"] is not None:
            norm["x"] = _strict_norm_int(raw["x"], "x")
        if "y" in raw and raw["y"] is not None:
            norm["y"] = _strict_norm_int(raw["y"], "y")
    elif atype == "type":
        if not isinstance(raw.get("text"), str):
            raise ProtocolError(INVALID_ACTION, "type.text must be a string")
        norm["text"] = raw["text"]
    elif atype == "key":
        raw_keys = raw["keys"] if "keys" in raw else raw.get("key")
        if not isinstance(raw_keys, str) or not raw_keys.strip():
            raise ProtocolError(INVALID_ACTION, "key action requires a non-empty 'keys' string")
        norm["keys"] = canonicalize_key_chord(raw_keys.strip())
    elif atype == "open_app":
        raw_target = raw["text"] if "text" in raw else (raw["url"] if "url" in raw else raw.get("app"))
        if not isinstance(raw_target, str) or not raw_target.strip():
            raise ProtocolError(INVALID_ACTION, "open_app.text must be a non-empty string")
        norm["text"] = raw_target.strip()
    elif atype == "wait":
        if "duration_ms" not in raw:
            raise ProtocolError(INVALID_ACTION, "wait requires 'duration_ms'")
        norm["duration_ms"] = _strict_exact_int(raw["duration_ms"], "duration_ms")
    elif atype in {"done", "ask", "noop"}:
        raw_text = raw["text"] if "text" in raw else raw.get("message")
        if raw_text is not None:
            if not isinstance(raw_text, str):
                raise ProtocolError(INVALID_ACTION, f"{atype}.text must be a string")
            norm["text"] = raw_text.strip()
    elif atype == "annotate":
        for k in ("shape", "text", "color"):
            if k in raw and raw[k] is not None:
                norm[k] = raw[k]
        if "ttl_ms" in raw and raw["ttl_ms"] is not None:
            norm["ttl_ms"] = _strict_exact_int(raw["ttl_ms"], "ttl_ms")
        if "x" in raw and raw["x"] is not None:
            norm["x"] = _strict_norm_int(raw["x"], "x")
        if "y" in raw and raw["y"] is not None:
            norm["y"] = _strict_norm_int(raw["y"], "y")
        if "to_x" in raw and raw["to_x"] is not None:
            norm["to_x"] = _strict_norm_int(raw["to_x"], "to_x")
        if "to_y" in raw and raw["to_y"] is not None:
            norm["to_y"] = _strict_norm_int(raw["to_y"], "to_y")
    else:
        norm = dict(raw)
        norm["type"] = atype

    return validate_norm1000_action(norm)


def clean_duplex_text(text: str) -> str:
    """Strip AURA_2 / Omni control tags while preserving readable speech."""
    cleaned = _BOX_PATTERN.sub("", text or "")
    cleaned = _SPECIAL_TAG_PATTERN.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _strip_envelope_controls(raw_text: str) -> str:
    """Strip AURA_2 respond/silent framing tokens only at the outer envelope boundaries."""
    s = (raw_text or "").strip()
    s = _BOUNDARY_CONTROL_PREFIX.sub("", s)
    s = _BOUNDARY_CONTROL_SUFFIX.sub("", s)
    return s.strip()


def _parse_complete_json_envelope(candidate: str) -> dict[str, Any] | None:
    """Parse one complete JSON object envelope (optionally wrapped in a closed markdown fence).

    Expects outer boundary control framing tokens to already be stripped. Never strips interior
    markup from JSON payloads and never extracts an inner object from an unclosed fence,
    truncated array, or unfinished parent.
    """
    if not candidate:
        return None
    if candidate.startswith("```"):
        match = _CLOSED_FENCE_PATTERN.fullmatch(candidate)
        if match is None:
            return None
        candidate = match.group(1).strip()
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return None
    try:
        obj = json.loads(candidate)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) and bool(obj) else None


def extract_aura_boxes(text: str) -> list[tuple[int, int, int, int]]:
    """Extract strictly formatted normalized 0..1000 bounding boxes emitted by AURA_2."""
    boxes: list[tuple[int, int, int, int]] = []
    for match in _BOX_PATTERN.finditer(text or ""):
        body = _BOX_BODY_PATTERN.fullmatch(match.group(1))
        if body is None or _BOX_BRACKET_PAIRS.get(body.group("open")) != body.group("close"):
            continue
        vals = [float(body.group(k)) for k in ("x1", "y1", "x2", "y2")]
        if all(math.isfinite(v) and 0.0 <= v <= 1000.0 for v in vals):
            x1, y1, x2, y2 = (int(round(v)) for v in vals)
            boxes.append((x1, y1, x2, y2))
    return boxes


def parse_duplex_action_response(
    raw_text: str,
    *,
    allow_text_fallback: bool = True,
    max_actions: int | None = None,
) -> list[tuple[str, str, dict[str, Any]]]:
    """Parse full-duplex model text into ``(thought, message, validated_norm1000_action)`` plans.

    Supports:
    1. One complete JSON object envelope (``{"thought", "message", "action"|"actions"}`` or bare action object),
       optionally wrapped in a closed markdown fence, with control tokens consumed only at outer boundaries.
    2. Standalone AURA_2 native ``<|box_start|>x1,y1,x2,y2<|box_end|>`` grounding boxes converted to center clicks.
    3. Clean conversational/observation prose converted to a safe ``done`` action when
       ``allow_text_fallback=True`` (disabled in silent CUA mode and for malformed JSON/fence envelopes).
    """
    text = (raw_text or "").strip()
    if not text:
        return []

    stripped = _strip_envelope_controls(text)

    # 1. Strict top-level JSON envelope parsing (never strip interior markup or extract a child object).
    if stripped.startswith(("{", "[", "```")):
        obj = _parse_complete_json_envelope(stripped)
        if obj is None:
            raise ProtocolError(INVALID_ACTION, f"Incomplete or invalid JSON action response: {stripped[:120]!r}")
        thought = str(obj.get("thought") or "").strip()
        message = str(obj.get("message") or "").strip()
        raw_actions: list[dict[str, Any]]
        if "actions" in obj:
            acts = obj["actions"]
            if not isinstance(acts, list) or not acts or not all(isinstance(a, dict) for a in acts):
                raise ProtocolError(INVALID_ACTION, "Field 'actions' must be a non-empty list of action objects")
            raw_actions = acts
        elif "action" in obj:
            act_obj = obj["action"]
            if not isinstance(act_obj, dict):
                raise ProtocolError(INVALID_ACTION, "Field 'action' must be a JSON object")
            raw_actions = [act_obj]
        elif "type" in obj:
            raw_actions = [obj]
        else:
            raise ProtocolError(INVALID_ACTION, "JSON action envelope missing 'action', 'actions', or 'type'")

        plans: list[tuple[str, str, dict[str, Any]]] = []
        for idx, raw_act in enumerate(raw_actions):
            validated = _normalize_raw_action(raw_act)
            plans.append((thought if idx == 0 else "", message if idx == 0 else "", validated))
        return plans[:max_actions] if max_actions is not None else plans

    # 2. Standalone AURA_2 native grounding box (<|box_start|>x1,y1,x2,y2<|box_end|>).
    if "<|box_start|>" in text or "<|box_end|>" in text:
        remainder = _BOX_PATTERN.sub("", text)
        if "<|box_start|>" in remainder or "<|box_end|>" in remainder:
            raise ProtocolError(INVALID_ACTION, f"Unclosed or mismatched AURA_2 grounding box: {stripped[:120]!r}")
        all_matches = list(_BOX_PATTERN.finditer(text))
        boxes = extract_aura_boxes(text)
        if not all_matches or len(boxes) != len(all_matches):
            raise ProtocolError(INVALID_ACTION, f"Invalid AURA_2 grounding box: {stripped[:120]!r}")
        x1, y1, x2, y2 = boxes[0]
        cx = _strict_norm_int((x1 + x2) / 2.0, "x", allow_inclusive_edge=True)
        cy = _strict_norm_int((y1 + y2) / 2.0, "y", allow_inclusive_edge=True)
        msg = clean_duplex_text(text)
        act = validate_norm1000_action({"type": "click", "x": cx, "y": cy, "label": (msg or "visual target")[:80]})
        return [("AURA_2 native grounding box", msg, act)]

    # 3. Never turn silent-mode prose into a fake ``done``.
    if not allow_text_fallback:
        raise ProtocolError(INVALID_ACTION, f"Incomplete or invalid JSON action response: {stripped[:120]!r}")

    spoken = clean_duplex_text(text)
    if spoken:
        act = validate_norm1000_action({"type": "done", "text": spoken[:240]})
        return [("", spoken, act)]
    return []


def _silent_pcm16_b64(ms: int = 120) -> str:
    n_bytes = max(2, int(16000 * ms / 1000) * 2)
    return base64.b64encode(bytes(n_bytes)).decode("ascii")


def _unsuccessful_response_status(ev: dict[str, Any]) -> str | None:
    """Return a failure reason when a terminal response event is malformed or not completed."""
    containers: list[dict[str, Any]] = [ev]
    if "response" in ev:
        resp = ev["response"]
        if not isinstance(resp, dict):
            return "invalid_response"
        containers.append(resp)

    for obj in containers:
        if "error" in obj and obj["error"] is not None:
            return "error"
        if "status" in obj:
            raw_status = obj["status"]
            if not isinstance(raw_status, str) or raw_status.strip().lower() != "completed":
                return (
                    raw_status.strip().lower()
                    if isinstance(raw_status, str) and raw_status.strip()
                    else repr(raw_status)
                )
        if "status_details" in obj and obj["status_details"] is not None:
            details = obj["status_details"]
            if not isinstance(details, dict):
                return "invalid_status_details"
            if "error" in details and details["error"] is not None:
                return "error"
            if "type" in details:
                raw_detail_type = details["type"]
                if not isinstance(raw_detail_type, str) or raw_detail_type.strip().lower() != "completed":
                    return (
                        raw_detail_type.strip().lower()
                        if isinstance(raw_detail_type, str) and raw_detail_type.strip()
                        else repr(raw_detail_type)
                    )
    return None


class _DuplexOmniSession(AdapterSession):
    """Per-session full-duplex Omni driver supporting Mode A (single) and Mode B (dual)."""

    def __init__(
        self,
        cfg: SessionConfig,
        *,
        backend: str,
        duplex_mode: str,
        model: str,
        base_url: str,
        ws_url: str,
        api_key: str,
        executor_adapter: DeepSeekRealtimeSimAdapter | None = None,
        foreground_timeout_s: float = 1.2,
        turn_timeout_s: float = 25.0,
        mute_messages: bool = False,
    ) -> None:
        self.cfg = cfg
        self.backend = backend
        self.duplex_mode = duplex_mode
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.http_root = derive_http_root(self.base_url)
        self.ws_url = ws_url
        self.api_key = api_key
        self._executor_adapter = executor_adapter
        self._executor_session: AdapterSession | None = None
        self._foreground_timeout_s = max(0.3, float(foreground_timeout_s))
        self._turn_timeout_s = max(5.0, float(turn_timeout_s))
        self._mute_messages = bool(mute_messages)

        self._http: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._ws_lock = asyncio.Lock()

        self._latest_frame_b64: str = ""
        self._audio_buf = bytearray()
        self._streamed_media_samples = 0
        self._streamed_ws_units = 0
        self._active_goal_key: tuple[int, int] | None = None
        self._decoded_utterance_key: tuple[int, int] | None = None
        self._decoded_utterance_task = ""
        self._sticky_guidance: list[str] = []

        self._cancelled_turns: deque[str] = deque(maxlen=64)
        self._active_turn_id: str | None = None
        self._active_fg_task: asyncio.Task[Any] | None = None

    @staticmethod
    def _is_retryable_duplex_error(exc: BaseException) -> bool:
        """Identify transient vLLM-Omni duplex errors that should be retried quickly."""
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, aiohttp.WSServerHandshakeError, aiohttp.ClientPayloadError)):
            return True
        if isinstance(exc, aiohttp.ClientConnectorError):
            return False
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "resource_exhausted",
                "duplex_session_capacity_exhausted",
                "rate_limit_error",
                "retryable': true",
                'retryable": true',
                "websocket closed",
                "session_closed",
                "connection reset",
                "server disconnected",
            )
        )

    async def _interruptible_sleep(self, turn_id: str, seconds: float) -> None:
        deadline = time.monotonic() + max(0.05, seconds)
        while time.monotonic() < deadline:
            if turn_id in self._cancelled_turns:
                raise asyncio.CancelledError()
            await asyncio.sleep(min(0.1, max(0.01, deadline - time.monotonic())))

    async def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            timeout = aiohttp.ClientTimeout(total=self._turn_timeout_s + 10.0, sock_connect=10.0)
            self._http = aiohttp.ClientSession(timeout=timeout)
        return self._http

    @staticmethod
    def _remaining_timeout(deadline: float | None, default_s: float) -> float:
        if deadline is None:
            return default_s
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("AURA_2 turn exceeded bounded deadline")
        return rem

    async def _close_ws(
        self,
        *,
        cancel_response: bool = False,
        deadline: float | None = None,
    ) -> None:
        ws = self._ws
        self._ws = None
        self._streamed_ws_units = 0
        if ws is None or ws.closed:
            return

        if cancel_response and self.backend == "aura":
            cancel_timeout = 0.25 if deadline is None else min(0.25, deadline - time.monotonic())
            if cancel_timeout > 0.02:
                try:
                    await asyncio.wait_for(ws.send_json({"type": "response.cancel"}), timeout=cancel_timeout)
                except Exception:  # noqa: BLE001
                    pass

        # Bound the close handshake within the remaining turn budget so a peer that stops
        # reading can never push delivery past turn_deadline; abort the transport immediately
        # when the budget is exhausted.
        close_timeout = 0.25 if deadline is None else min(0.15, (deadline - time.monotonic()) - 0.05)
        if close_timeout > 0.02:
            try:
                await asyncio.wait_for(ws.close(), timeout=close_timeout)
                return
            except Exception:  # noqa: BLE001
                pass

        try:
            conn = getattr(ws, "_conn", None)
            if conn is not None:
                conn.close()
            else:
                await asyncio.wait_for(ws.close(), timeout=0.05)
        except Exception:  # noqa: BLE001
            pass

    async def _ensure_ws(
        self,
        instructions: str,
        *,
        user_text: str = "",
        force_respond: bool = False,
        temperature: float | None = None,
        deadline: float | None = None,
    ) -> aiohttp.ClientWebSocketResponse:
        """Open (or reuse) a ``/v1/realtime?duplex=1`` WebSocket session.

        vLLM-Omni forbids changing ``instructions`` on an already-initialized duplex context
        (``instructions_update_unsupported``), so when ``instructions`` changes we cleanly open
        a fresh loopback WebSocket instead of sending a second ``session.update``.
        """
        if self._ws is not None and not self._ws.closed:
            if self.backend == "aura":
                await self._close_ws(deadline=deadline)
            else:
                return self._ws

        http = await self._ensure_http()
        connect_timeout = self._remaining_timeout(deadline, 10.0)
        ws = await asyncio.wait_for(
            http.ws_connect(
                self.ws_url,
                max_msg_size=64 * 1024 * 1024,
                heartbeat=20.0,
            ),
            timeout=connect_timeout,
        )
        self._ws = ws
        try:
            await self._send_session_update(
                ws,
                instructions,
                user_text=user_text,
                force_respond=force_respond,
                temperature=temperature,
                deadline=deadline,
            )
        except BaseException:
            # Never leave a failed or rejected WebSocket open/poisoned in ``self._ws``.
            await self._close_ws(deadline=deadline)
            raise
        return ws

    async def _send_session_update(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        instructions: str,
        *,
        user_text: str = "",
        force_respond: bool = False,
        temperature: float | None = None,
        deadline: float | None = None,
    ) -> None:
        if self.backend == "aura":
            extra_body: dict[str, Any] = {
                "auto_response": True,
                "aura_system_prompt": instructions,
                "disable_tts": True,
                "aura_force_respond": bool(force_respond),
                "aura_user_text": user_text,
            }
            if temperature is not None:
                extra_body["aura_temperature"] = float(temperature)
            session_cfg: dict[str, Any] = {
                "modalities": ["text"],
                "instructions": instructions,
                "extra_body": extra_body,
            }
        else:
            # MiniCPM-o 4.5 vLLM-Omni duplex rejects changing ``instructions`` after
            # WebSocket session creation (``instructions_update_unsupported``).
            session_cfg = {
                "modalities": ["text"],
                "extra_body": {"auto_response": True},
            }
        update_deadline = time.monotonic() + 15.0
        if deadline is not None:
            update_deadline = min(update_deadline, deadline)
        await asyncio.wait_for(
            ws.send_json({"type": "session.update", "session": session_cfg}),
            timeout=self._remaining_timeout(update_deadline, 15.0),
        )
        while True:
            rem = update_deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("Timed out waiting for session.updated from vLLM-Omni duplex server")
            msg = await asyncio.wait_for(ws.receive(), timeout=rem)
            if msg.type == aiohttp.WSMsgType.TEXT:
                ev = json.loads(msg.data)
                if not isinstance(ev, dict):
                    raise RuntimeError("vLLM-Omni duplex emitted non-object event during session.update")
                tp = ev.get("type", "")
                if tp == "session.updated":
                    if self.backend == "aura":
                        ev_sess = ev.get("session") if isinstance(ev.get("session"), dict) else {}
                        ev_mods = ev_sess.get("modalities")
                        if not (
                            isinstance(ev_mods, list)
                            and all(isinstance(m, str) for m in ev_mods)
                            and set(ev_mods) == {"text"}
                        ):
                            # Require an explicit text-only modality acknowledgment on AURA_2;
                            # skip unsolicited connect or incomplete session.updated events.
                            continue
                    return
                if tp == "error":
                    raise RuntimeError(f"vLLM-Omni session.update error: {ev.get('error')}")
            elif msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.ERROR,
            ):
                raise RuntimeError("vLLM-Omni duplex WebSocket closed during session.update")

    async def _ensure_executor_session(self) -> AdapterSession:
        if self._executor_adapter is None:
            raise RuntimeError("Mode B (dual) requires a configured precision executor adapter")
        if self._executor_session is None:
            self._executor_session = await self._executor_adapter.open(self.cfg)
        return self._executor_session

    async def push_frame(self, frame: FramePacket) -> None:
        if self.backend == "minicpm":
            self._latest_frame_b64 = frame.to_base64()
        if self._executor_session is not None:
            await self._executor_session.push_frame(frame)

    async def push_audio(self, pcm16: bytes) -> None:
        if not pcm16:
            return
        # Keep bounded rolling buffer (max 12 seconds) for native audio turns.
        max_buf = PCM16_1S_BYTES * 12
        self._audio_buf.extend(pcm16)
        if len(self._audio_buf) > max_buf:
            del self._audio_buf[: len(self._audio_buf) - max_buf]
        if self._executor_session is not None:
            await self._executor_session.push_audio(pcm16)

    async def media_changed(self) -> None:
        """Stream incremental 1s TDM audio+video units into the live duplex WS during speech."""
        media = self.cfg.media
        if media is None or not media.native or self.backend != "minicpm":
            return
        avail_samples = media.samples
        new_samples = avail_samples - self._streamed_media_samples
        if new_samples < 16000:
            return
        async with self._ws_lock:
            try:
                sys_prompt = DUPLEX_SINGLE_SYSTEM_PROMPT if self.duplex_mode == "single" else DUPLEX_FOREGROUND_PROMPT
                ws = await self._ensure_ws(sys_prompt)
                while media.samples - self._streamed_media_samples >= 16000:
                    start_b = self._streamed_media_samples * 2
                    unit = bytes(media.pcm[start_b : start_b + PCM16_1S_BYTES])
                    payload: dict[str, Any] = {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(unit).decode("ascii"),
                        "format": "pcm16",
                        "sample_rate_hz": 16000,
                    }
                    if self._latest_frame_b64:
                        payload["video_frames"] = [self._latest_frame_b64]
                    await ws.send_json(payload)
                    self._streamed_media_samples += 16000
                    self._streamed_ws_units += 1
                await media.report(
                    {
                        "stage": "duplex_stream_prefill",
                        "prefilled_samples": self._streamed_media_samples,
                        "units": self._streamed_ws_units,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Incremental duplex media_changed failed: %s", exc)
                await self._close_ws()

    async def clear_goal(self) -> None:
        self._audio_buf.clear()
        self._streamed_media_samples = 0
        self._active_goal_key = None
        self._decoded_utterance_key = None
        self._decoded_utterance_task = ""
        self._sticky_guidance.clear()
        await self._close_ws(cancel_response=True)
        if self._executor_session is not None:
            await self._executor_session.clear_goal()

    def _build_turn_prompt(
        self,
        req: TurnRequest,
        *,
        task_override: str = "",
        for_commentary: bool = False,
    ) -> str:
        meta = dict(self.cfg.metadata)
        meta.update(req.metadata)
        task_text = (self.cfg.task or task_override or "").strip()
        lines: list[str] = []
        if task_text:
            lines.append(f"Task: {task_text}")
        lines.append(f"Step: {req.step}")
        if meta.get("active_app") or meta.get("active_window"):
            app_bits = [str(b) for b in (meta.get("active_app"), meta.get("active_window")) if b]
            lines.append("Active: " + " — ".join(app_bits))
        if req.history:
            steps_txt = "; ".join(
                f"#{item.get('step', '?')} {item.get('describe') or item.get('action', {}).get('type', '?')}->"
                f"{'ok' if item.get('ok') else 'FAIL'}"
                for item in req.history[-5:]
            )
            lines.append(f"Recent: {steps_txt}")
        guidance = self._sticky_guidance or list(req.user_messages)
        if guidance:
            lines.append("User messages: " + " | ".join(guidance))
        if req.memories:
            lines.append("Memories: " + " | ".join(req.memories[-4:]))
        lines.append("Reply in ONE concise sentence." if for_commentary else "Output ONE JSON action object.")
        return "\n".join(lines)

    async def _call_minicpm_chat(
        self,
        req: TurnRequest,
        *,
        system_prompt: str,
        user_text: str,
        max_tokens: int = 160,
    ) -> tuple[str, dict[str, int] | None]:
        """Fast text-modality multimodal turn against MiniCPM-o 4.5 ``/v1/chat/completions``."""
        http = await self._ensure_http()
        content: list[dict[str, Any]] = []
        if req.include_prev and req.prev_frame is not None:
            pm = req.prev_frame.mime or "image/jpeg"
            content.append({"type": "image_url", "image_url": {"url": f"data:{pm};base64,{req.prev_frame.to_base64()}"}})
        cm = req.frame.mime or "image/jpeg"
        content.append({"type": "image_url", "image_url": {"url": f"data:{cm};base64,{req.frame.to_base64()}"}})
        content.append({"type": "text", "text": user_text})

        payload = {
            "model": self.model,
            "modalities": ["text"],
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.http_root}/v1/chat/completions"
        async with http.post(url, json=payload, headers=headers) as resp:
            if resp.status >= 400:
                body = (await resp.text())[:300]
                raise RuntimeError(f"MiniCPM-o HTTP {resp.status}: {body}")
            data = await resp.json(content_type=None)
        choices = data.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "").strip()
        usage = None
        if isinstance(data.get("usage"), dict):
            u = data["usage"]
            pt = int(u.get("prompt_tokens") or 0)
            ct = int(u.get("completion_tokens") or 0)
            usage = {"input_tokens": pt, "output_tokens": ct, "total_tokens": int(u.get("total_tokens") or (pt + ct))}
        return text, usage

    async def _call_minicpm_duplex_audio(
        self,
        req: TurnRequest,
        *,
        system_prompt: str,
        pcm16: bytes,
    ) -> str:
        """Stream native PCM16 audio + live video frame(s) through MiniCPM-o 4.5 ``/v1/realtime?duplex=1``."""
        frame_b64 = req.frame.to_base64()
        async with self._ws_lock:
            ws = await self._ensure_ws(system_prompt)
            # Send any unstreamed audio units (or the full clip if not streamed incrementally yet).
            start_offset = self._streamed_media_samples * 2 if self._streamed_ws_units > 0 else 0
            remaining = pcm16[start_offset:] if start_offset < len(pcm16) else b""
            units: list[str] = []
            for off in range(0, len(remaining), PCM16_1S_BYTES):
                piece = remaining[off : off + PCM16_1S_BYTES]
                if len(piece) < PCM16_1S_BYTES:
                    piece = piece + bytes(PCM16_1S_BYTES - len(piece))
                units.append(base64.b64encode(piece).decode("ascii"))
            # Add trailing 1s silence units to prompt MiniCPM-o TDM turn completion.
            units.extend([_silent_pcm16_b64(1000), _silent_pcm16_b64(1000)])

            for unit_b64 in units:
                await ws.send_json(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": unit_b64,
                        "format": "pcm16",
                        "sample_rate_hz": 16000,
                        "video_frames": [frame_b64],
                    }
                )

            texts: list[str] = []
            got_text = False
            deadline = time.monotonic() + self._turn_timeout_s
            while time.monotonic() < deadline:
                if req.turn_id in self._cancelled_turns:
                    await self._close_ws()
                    raise asyncio.CancelledError()
                rem = max(0.2, min(3.0 if got_text else 6.0, deadline - time.monotonic()))
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=rem)
                except asyncio.TimeoutError:
                    if got_text:
                        break
                    continue
                if msg.type != aiohttp.WSMsgType.TEXT:
                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        await self._close_ws()
                        break
                    continue
                ev = json.loads(msg.data)
                tp = ev.get("type", "")
                if tp in (
                    "response.output_text.delta",
                    "response.text.delta",
                    "response.audio_transcript.delta",
                    "response.output_audio_transcript.delta",
                ):
                    delta = ev.get("delta", "")
                    if delta:
                        texts.append(delta)
                        got_text = True
                elif tp in ("response.done", "response.completed") and got_text:
                    break
                elif tp == "error":
                    await self._close_ws()
                    raise RuntimeError(f"MiniCPM-o duplex error: {ev.get('error')}")
            self._streamed_media_samples = 0
            self._streamed_ws_units = 0
            return "".join(texts).strip()

    async def _call_aura_duplex(
        self,
        req: TurnRequest,
        *,
        system_prompt: str,
        user_text: str = "",
        pcm16: bytes | None = None,
        force_respond: bool = True,
        deadline: float | None = None,
    ) -> tuple[str, str]:
        """Run one full-duplex turn over AURA_2 ``/v1/realtime?duplex=1`` WebSocket.

        Uses the single latest frame (empirically tighter grounding and lower latency than
        temporal blending with ``prev_frame``), keeps ``system_prompt`` static for Stage-1
        prefix caching, places dynamic task/step context in ``aura_user_text``, and sets
        ``aura_force_respond=True`` + greedy decoding on active CUA turns.
        """
        frames = [req.frame.to_base64()]
        turn_deadline = deadline if deadline is not None else (time.monotonic() + self._turn_timeout_s)
        backoffs = (0.35, 0.7, 1.2, 1.8, 2.5)
        for attempt in range(len(backoffs) + 1):
            if req.turn_id in self._cancelled_turns:
                raise asyncio.CancelledError()
            if time.monotonic() >= turn_deadline:
                raise TimeoutError("AURA_2 turn exceeded bounded deadline")
            try:
                async with self._ws_lock:
                    ws = await self._ensure_ws(
                        system_prompt,
                        user_text=user_text,
                        force_respond=force_respond,
                        temperature=0.0 if force_respond else None,
                        deadline=turn_deadline,
                    )
                    if req.turn_id in self._cancelled_turns:
                        await self._close_ws(cancel_response=True, deadline=turn_deadline)
                        raise asyncio.CancelledError()
                    is_speech = bool(pcm16 and len(pcm16) >= 320 and _pcm16_rms(pcm16) > 0.002)
                    audio_b64 = (
                        base64.b64encode(pcm16).decode("ascii")
                        if is_speech and pcm16
                        else _silent_pcm16_b64(120)
                    )
                    await asyncio.wait_for(
                        ws.send_json(
                            {
                                "type": "input_audio_buffer.append",
                                "audio": audio_b64,
                                "format": "pcm16",
                                "sample_rate_hz": 16000,
                                "is_speech": is_speech,
                                "video_frames": frames,
                            }
                        ),
                        timeout=self._remaining_timeout(turn_deadline, 5.0),
                    )
                    await asyncio.wait_for(
                        ws.send_json({"type": "input_audio_buffer.commit", "create_response": True}),
                        timeout=self._remaining_timeout(turn_deadline, 5.0),
                    )
                    texts: list[str] = []
                    asr_text = ""
                    while True:
                        if req.turn_id in self._cancelled_turns:
                            await self._close_ws(cancel_response=True, deadline=turn_deadline)
                            raise asyncio.CancelledError()
                        rem = self._remaining_timeout(turn_deadline, self._turn_timeout_s)
                        try:
                            msg = await asyncio.wait_for(ws.receive(), timeout=rem)
                        except asyncio.TimeoutError:
                            if req.turn_id in self._cancelled_turns:
                                raise asyncio.CancelledError() from None
                            raise TimeoutError("AURA_2 turn exceeded bounded deadline") from None
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            if req.turn_id in self._cancelled_turns:
                                raise asyncio.CancelledError()
                            if msg.type in (
                                aiohttp.WSMsgType.CLOSE,
                                aiohttp.WSMsgType.CLOSING,
                                aiohttp.WSMsgType.CLOSED,
                                aiohttp.WSMsgType.ERROR,
                            ):
                                raise RuntimeError("AURA_2 duplex response ended before completion (peer closed)")
                            continue
                        ev = json.loads(msg.data)
                        if not isinstance(ev, dict):
                            raise RuntimeError("AURA_2 duplex emitted non-object event")
                        tp = ev.get("type")
                        if not isinstance(tp, str) or not tp:
                            raise RuntimeError("AURA_2 duplex emitted event with invalid type")
                        if tp == "conversation.item.input_audio_transcription.completed":
                            raw_transcript = ev.get("transcript")
                            if raw_transcript is not None and not isinstance(raw_transcript, str):
                                raise RuntimeError("AURA_2 duplex emitted non-string transcript")
                            asr_text = (raw_transcript or "").strip()
                        elif tp in ("response.listen", "response.model_listen"):
                            if texts:
                                raise RuntimeError("AURA_2 duplex returned to listen after partial text")
                            break
                        elif tp in (
                            "response.output_text.delta",
                            "response.text.delta",
                            "response.audio_transcript.delta",
                            "response.output_audio_transcript.delta",
                        ):
                            if "delta" not in ev or not isinstance(ev["delta"], str):
                                raise RuntimeError(f"AURA_2 duplex emitted malformed text delta on {tp!r}")
                            if ev["delta"]:
                                texts.append(ev["delta"])
                        elif tp in (
                            "response.output_audio.delta",
                            "response.audio.delta",
                            "response.output_audio.done",
                            "response.audio.done",
                        ):
                            raise RuntimeError("AURA_2 duplex emitted unexpected audio on text-only session")
                        elif tp in ("response.done", "response.completed"):
                            bad_status = _unsuccessful_response_status(ev)
                            if bad_status is not None:
                                await self._close_ws(cancel_response=False, deadline=turn_deadline)
                                raise RuntimeError(f"AURA_2 duplex response ended with status={bad_status!r}")
                            break
                        elif tp in ("response.failed", "response.cancelled", "response.incomplete"):
                            await self._close_ws(cancel_response=False, deadline=turn_deadline)
                            raise RuntimeError(f"AURA_2 duplex response ended with event={tp!r}")
                        elif tp == "error":
                            await self._close_ws(cancel_response=False, deadline=turn_deadline)
                            raise RuntimeError(f"AURA_2 duplex error: {ev.get('error')}")
                    # Release the per-turn AURA_2 session slot within the remaining turn budget.
                    await self._close_ws(cancel_response=False, deadline=turn_deadline)
                    if time.monotonic() >= turn_deadline:
                        raise TimeoutError("AURA_2 turn exceeded bounded deadline")
                    return "".join(texts).strip(), asr_text
            except asyncio.CancelledError:
                await self._close_ws(cancel_response=True, deadline=turn_deadline)
                raise
            except Exception as exc:  # noqa: BLE001
                await self._close_ws(cancel_response=True, deadline=turn_deadline)
                rem_after = turn_deadline - time.monotonic()
                if attempt < len(backoffs) and rem_after > 0.2 and self._is_retryable_duplex_error(exc):
                    delay = min(backoffs[attempt], rem_after - 0.1)
                    logger.warning(
                        "AURA_2 transient error on attempt %d/%d (%s); retrying in %.2fs",
                        attempt + 1,
                        len(backoffs) + 1,
                        exc,
                        delay,
                    )
                    await self._interruptible_sleep(req.turn_id, delay)
                    continue
                raise

    def _extract_native_pcm(self) -> bytes | None:
        """Consume pending raw PCM16 audio for native-audio turns."""
        if self.cfg.media is not None and self.cfg.media.native and self.cfg.media.pcm:
            pcm = bytes(self.cfg.media.pcm)
            return pcm if any(pcm) else None
        if self._audio_buf:
            pcm = bytes(self._audio_buf)
            self._audio_buf.clear()
            return pcm if any(pcm) else None
        return None

    async def _run_foreground_commentary(
        self,
        req: TurnRequest,
        *,
        native_pcm: bytes | None,
    ) -> tuple[str, str]:
        """Run the foreground full-duplex model for Mode B observation / voice decoding."""
        sys_prompt = DUPLEX_FOREGROUND_PROMPT
        if self.cfg.instructions.strip():
            sys_prompt += f"\nCustom instructions: {self.cfg.instructions.strip()}"
        if self.backend == "aura":
            text, asr = await self._call_aura_duplex(
                req,
                system_prompt=sys_prompt,
                user_text=self._build_turn_prompt(req, for_commentary=True),
                pcm16=native_pcm,
                force_respond=False,
            )
            return clean_duplex_text(text), asr
        if native_pcm:
            text = await self._call_minicpm_duplex_audio(req, system_prompt=sys_prompt, pcm16=native_pcm)
            return clean_duplex_text(text), ""
        text, _ = await self._call_minicpm_chat(
            req,
            system_prompt=sys_prompt,
            user_text=self._build_turn_prompt(req, for_commentary=True),
            max_tokens=72,
        )
        return clean_duplex_text(text), ""

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        self._active_turn_id = req.turn_id
        t0 = time.perf_counter()
        turn_deadline = time.monotonic() + self._turn_timeout_s
        try:
            media = self.cfg.media
            goal_key: tuple[int, int] | None = (
                (media.revision, media.utterance if (media.native and media.complete) else 0)
                if (media is not None and media.active)
                else None
            )
            utterance_key: tuple[int, int] | None = (
                (media.revision, media.utterance)
                if (media is not None and media.native and media.complete)
                else None
            )
            if goal_key is not None and goal_key != self._active_goal_key:
                self._active_goal_key = goal_key
                self._decoded_utterance_key = None
                self._decoded_utterance_task = ""
                self._sticky_guidance.clear()
            if req.user_messages:
                # Persist live user messages in chronological order (including deliberate repeats)
                # for the active goal binding until clear_goal or a new goal binding.
                for msg in req.user_messages:
                    s = str(msg).strip()
                    if s:
                        self._sticky_guidance.append(s)
                if len(self._sticky_guidance) > 4:
                    self._sticky_guidance = self._sticky_guidance[-4:]

            # In continuous voice mode, once a turn produces a valid plan and Stage-0 ASR text,
            # reuse the decoded task text on subsequent steps of the same (revision, utterance)
            # instead of re-sending the original voice clip as a fresh spoken turn.
            cached_task = (
                self._decoded_utterance_task
                if (
                    self.backend == "aura"
                    and utterance_key is not None
                    and self._decoded_utterance_key == utterance_key
                    and self._decoded_utterance_task
                    and not (self.cfg.task or "").strip()
                )
                else ""
            )
            native_pcm = None if cached_task else self._extract_native_pcm()
            use_native_audio = bool(
                native_pcm
                and not cached_task
                and (
                    self.cfg.requires_clip
                    or (media is not None and media.complete)
                    or not (self.cfg.task or "").strip()
                )
            )

            if self.cfg.requires_clip and not cached_task and not native_pcm:
                yield AdapterEvent(
                    "error",
                    {
                        "code": MODEL_UNAVAILABLE,
                        "message": "Voice clip required for this session, but no audio clip was received.",
                        "retryable": False,
                    },
                )
                return

            # Guard speech-only turns with quiet nonzero PCM below the RMS speech gate so we never
            # force a hallucinated action when no intelligible instruction is present.
            if (
                self.backend == "aura"
                and use_native_audio
                and native_pcm is not None
                and not (self.cfg.task or "").strip()
                and not self._sticky_guidance
                and (len(native_pcm) < 320 or _pcm16_rms(native_pcm) <= 0.002)
            ):
                dt_ms = (time.perf_counter() - t0) * 1000.0
                thought = (
                    f"[{self.backend}/{self.duplex_mode} {dt_ms:.0f}ms] "
                    "audio below speech RMS threshold; waiting for clearer speech"
                )
                noop_action = validate_norm1000_action({"type": "noop"})
                yield AdapterEvent("thought", {"text": thought})
                yield AdapterEvent("action", {"action": noop_action, "thought": thought, "message": ""})
                yield AdapterEvent("turn_completed", {"finish_reason": "noop", "action_count": 1})
                return

            if self.duplex_mode == "dual":
                async for ev in self._infer_dual(req, native_pcm=native_pcm if use_native_audio else None, t0=t0):
                    yield ev
                return

            # ----------------- Mode A: Single full-duplex Omni model -----------------
            sys_prompt = DUPLEX_SINGLE_SYSTEM_PROMPT
            if self._mute_messages:
                sys_prompt += (
                    "\n- Output ONLY the JSON action object without 'message' or 'thought', "
                    'e.g. {"action":{"type":"click","x":500,"y":500}}.'
                )
            if self.cfg.instructions.strip():
                sys_prompt += f"\n\nCustom instructions:\n{self.cfg.instructions.strip()}"
            user_text = self._build_turn_prompt(req, task_override=cached_task)
            usage_payload: dict[str, int] | None = None
            asr_text = ""

            if self.backend == "aura":
                raw_text, asr_text = await self._call_aura_duplex(
                    req,
                    system_prompt=sys_prompt,
                    user_text=user_text,
                    pcm16=native_pcm if use_native_audio else None,
                    force_respond=True,
                    deadline=turn_deadline,
                )
            elif use_native_audio and native_pcm is not None:
                raw_text = await self._call_minicpm_duplex_audio(
                    req,
                    system_prompt=sys_prompt + "\n\n" + user_text,
                    pcm16=native_pcm,
                )
            else:
                raw_text, usage_payload = await self._call_minicpm_chat(
                    req,
                    system_prompt=sys_prompt,
                    user_text=user_text,
                )

            if req.turn_id in self._cancelled_turns:
                raise asyncio.CancelledError()

            allow_prose = not self._mute_messages
            max_acts = 1 if self._mute_messages else None
            try:
                plans = parse_duplex_action_response(raw_text, allow_text_fallback=allow_prose, max_actions=max_acts)
            except ProtocolError as exc:
                logger.warning(
                    "Duplex Omni (%s) emitted invalid action on turn %s: %s (raw=%r)",
                    self.backend,
                    req.turn_id,
                    exc,
                    raw_text[:260],
                )
                yield AdapterEvent("error", exc.to_error_dict())
                return

            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not plans:
                err_detail = f"Duplex Omni ({self.backend}) returned empty response."
                logger.warning("Duplex Omni (%s) empty response on turn %s (asr=%r)", self.backend, req.turn_id, asr_text)
                yield AdapterEvent(
                    "error",
                    {
                        "code": MODEL_UNAVAILABLE,
                        "message": err_detail,
                        "retryable": True,
                    },
                )
                return

            # Cache decoded Stage-0 ASR only after the turn produces a valid action plan.
            if utterance_key is not None and asr_text and not (self.cfg.task or "").strip():
                self._decoded_utterance_key = utterance_key
                self._decoded_utterance_task = asr_text

            action_count = 0
            finish_reason = "actions"
            for thought, message, norm_action in plans:
                prefix = f"[{self.backend}/single {dt_ms:.0f}ms]"
                if asr_text:
                    prefix += f" ASR={asr_text!r}"
                full_thought = f"{prefix} {thought}".strip()
                spoken = "" if self._mute_messages else message
                yield AdapterEvent("thought", {"text": full_thought})
                if spoken:
                    yield AdapterEvent("message", {"text": spoken})
                yield AdapterEvent(
                    "action",
                    {"action": norm_action, "thought": full_thought, "message": spoken},
                )
                action_count += 1
                atype = norm_action["type"]
                if atype in TERMINAL_ACTION_TYPES:
                    finish_reason = atype
                    break
                if atype == "noop" and action_count == 1:
                    finish_reason = "noop"

            if usage_payload:
                yield AdapterEvent("usage", usage_payload)
            yield AdapterEvent("turn_completed", {"finish_reason": finish_reason, "action_count": action_count})
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if req.turn_id in self._cancelled_turns:
                raise asyncio.CancelledError() from exc
            await self._close_ws(cancel_response=True, deadline=turn_deadline)
            logger.exception("Duplex Omni turn failed (%s/%s)", self.backend, self.duplex_mode)
            yield AdapterEvent(
                "error",
                {
                    "code": MODEL_UNAVAILABLE,
                    "message": f"Duplex Omni ({self.backend}/{self.duplex_mode}) error: {type(exc).__name__}: {exc}",
                    "retryable": True,
                },
            )
        finally:
            if self._active_turn_id == req.turn_id:
                self._active_turn_id = None
                self._active_fg_task = None

    async def _infer_dual(
        self,
        req: TurnRequest,
        *,
        native_pcm: bytes | None,
        t0: float,
    ) -> AsyncIterator[AdapterEvent]:
        """Mode B: Foreground full-duplex Omni + Background precision GUI executor."""
        exec_sess = await self._ensure_executor_session()
        fg_commentary = ""
        fg_asr = ""
        fg_ms = 0.0
        exec_req = req

        # If native audio arrived without a text task, decode intent via foreground duplex model first.
        if native_pcm is not None:
            t_fg = time.perf_counter()
            fg_commentary, fg_asr = await self._run_foreground_commentary(req, native_pcm=native_pcm)
            fg_ms = (time.perf_counter() - t_fg) * 1000.0
            decoded_intent = fg_asr or fg_commentary
            if decoded_intent:
                merged_msgs = list(req.user_messages) + [f"[Voice intent from {self.backend}]: {decoded_intent}"]
                exec_req = TurnRequest(
                    session_id=req.session_id,
                    turn_id=req.turn_id,
                    obs_seq=req.obs_seq,
                    step=req.step,
                    frame=req.frame,
                    prev_frame=req.prev_frame,
                    include_prev=req.include_prev,
                    history=req.history,
                    user_messages=merged_msgs,
                    memories=req.memories,
                    metadata=req.metadata,
                )
            fg_task: asyncio.Task[tuple[str, str]] | None = None
        else:
            # Run foreground duplex commentary concurrently with background precision executor.
            t_fg = time.perf_counter()
            fg_task = asyncio.create_task(self._run_foreground_commentary(req, native_pcm=None))
            self._active_fg_task = fg_task

        emitted_message = False
        bg_events: list[AdapterEvent] = []
        try:
            async for ev in exec_sess.infer(exec_req):
                if req.turn_id in self._cancelled_turns:
                    raise asyncio.CancelledError()
                if ev.kind == "error":
                    yield ev
                    return
                bg_events.append(ev)
        finally:
            if fg_task is not None and not fg_task.done():
                try:
                    fg_commentary, fg_asr = await asyncio.wait_for(fg_task, timeout=self._foreground_timeout_s)
                    fg_ms = (time.perf_counter() - t_fg) * 1000.0
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    fg_task.cancel()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Foreground commentary skipped: %s", exc)
            elif fg_task is not None and fg_task.done() and not fg_task.cancelled():
                try:
                    fg_commentary, fg_asr = fg_task.result()
                    fg_ms = (time.perf_counter() - t_fg) * 1000.0
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Foreground commentary error: %s", exc)

        total_ms = (time.perf_counter() - t0) * 1000.0
        tag = f"[{self.backend}+executor/dual fg={fg_ms:.0f}ms total={total_ms:.0f}ms]"
        if fg_commentary and not self._mute_messages:
            yield AdapterEvent("message", {"text": fg_commentary})
            emitted_message = True

        for ev in bg_events:
            if ev.kind == "thought":
                text = f"{tag} {ev.data.get('text', '')}".strip()
                yield AdapterEvent("thought", {"text": text})
            elif ev.kind == "message":
                if not self._mute_messages and not emitted_message and ev.data.get("text"):
                    yield ev
                    emitted_message = True
            elif ev.kind == "action":
                data = dict(ev.data)
                if self._mute_messages:
                    data["message"] = ""
                elif fg_commentary and not data.get("message"):
                    data["message"] = fg_commentary
                data["thought"] = f"{tag} {data.get('thought', '')}".strip()
                yield AdapterEvent("action", data)
            else:
                yield ev

    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)
        if turn_id and turn_id == self._active_turn_id:
            if self._active_fg_task is not None and not self._active_fg_task.done():
                self._active_fg_task.cancel()
            await self._close_ws(cancel_response=True)
        if self._executor_session is not None:
            await self._executor_session.cancel(turn_id)

    async def close(self) -> None:
        if self._active_fg_task is not None and not self._active_fg_task.done():
            self._active_fg_task.cancel()
        await self._close_ws()
        if self._executor_session is not None:
            await self._executor_session.close()
            self._executor_session = None
        if self._http is not None and not self._http.closed:
            await self._http.close()
        self._http = None


class DuplexOmniAdapter(InferenceAdapter):
    """Unified full-duplex Omni gateway adapter supporting Mode A (single) and Mode B (dual)."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_DUPLEX_MODEL,
        base_url: str = DEFAULT_DUPLEX_BASE_URL,
        ws_url: str = "",
        api_key: str = "",
        backend: str = "auto",
        duplex_mode: str = "single",
        executor_base_url: str = "",
        executor_model: str = "",
        executor_api_key: str = "",
        max_fps: int = 4,
        foreground_timeout_s: float = 1.2,
        turn_timeout_s: float = 25.0,
        mute_messages: bool = False,
        priority: int = 12,
    ) -> None:
        norm_mode = (duplex_mode or "single").strip().lower()
        if norm_mode not in {"single", "dual"}:
            raise ValueError(f"Unsupported duplex_mode {duplex_mode!r}; expected 'single' or 'dual'")

        self.backend = infer_duplex_backend(backend, model, base_url)
        self.duplex_mode = norm_mode
        self._model = (model or ("AURA_2" if self.backend == "aura" else DEFAULT_DUPLEX_MODEL)).strip()
        self._base_url = (base_url or DEFAULT_DUPLEX_BASE_URL).strip()
        self._ws_url = derive_duplex_ws_url(self._base_url, self._model, explicit_ws_url=ws_url)
        self._api_key = (api_key or "").strip()
        self._foreground_timeout_s = float(foreground_timeout_s)
        self._turn_timeout_s = float(turn_timeout_s)
        self._mute_messages = bool(mute_messages)

        self._executor_adapter: DeepSeekRealtimeSimAdapter | None = None
        if self.duplex_mode == "dual":
            ex_base = (executor_base_url or "").strip()
            ex_model = (executor_model or "").strip()
            if not ex_base or not ex_model:
                raise ValueError(
                    "duplex_mode='dual' (Mode B) requires --executor-base-url and --executor-model "
                    "(or OPENSKYDIVE_DUPLEX_EXECUTOR_BASE_URL / OPENSKYDIVE_DUPLEX_EXECUTOR_MODEL)."
                )
            ex_host = (urlsplit(ex_base).hostname or "").lower()
            ex_key = (executor_api_key or "").strip() or ("" if ex_host == "api.deepseek.com" else "local")
            self._executor_adapter = DeepSeekRealtimeSimAdapter(
                model=ex_model,
                base_url=ex_base,
                api_key=ex_key,
                route="duplex-executor",
                profiles=("auto", "realtime"),
                priority=priority + 1,
                max_fps=max_fps,
            )

        self.route = f"duplex-omni-{self.duplex_mode}-{self.backend}"
        self.profiles = ("auto", "realtime", "local-realtime", "low-latency", "native-realtime", "duplex-omni", "balanced")
        self.priority = priority
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=True,
            temporal_frames=1 if self.backend == "aura" else 2,
            audio=True,
            coordinate_space=COORDINATE_SPACE,
            max_fps=max(1, min(10, int(max_fps))),
            max_frame_width=1280,
            modes=("step", "realtime"),
            live_vision=True,
            incremental_audio=True,
        )

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    def preload(self) -> None:
        """Probe upstream vLLM-Omni duplex endpoint (and Mode B executor) synchronously."""
        import urllib.request

        http_root = derive_http_root(self._base_url)
        health_url = f"{http_root}/health"
        try:
            with urllib.request.urlopen(health_url, timeout=6.0) as resp:
                if resp.status >= 400:
                    raise ValueError(f"Duplex Omni health check failed ({health_url} -> HTTP {resp.status})")
        except Exception as exc:
            raise ValueError(f"Duplex Omni server unreachable at {health_url}: {exc}") from exc

        if self._executor_adapter is not None:
            ex_models = self._executor_adapter._base_url.rstrip("/") + "/models"
            try:
                with urllib.request.urlopen(ex_models, timeout=6.0) as resp:
                    if resp.status >= 400:
                        raise ValueError(f"Mode B executor probe failed ({ex_models} -> HTTP {resp.status})")
            except Exception as exc:
                raise ValueError(f"Mode B executor unreachable at {ex_models}: {exc}") from exc

        logger.info(
            "DuplexOmniAdapter ready: route=%s backend=%s mode=%s ws=%s",
            self.route,
            self.backend,
            self.duplex_mode,
            self._ws_url,
        )

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return _DuplexOmniSession(
            cfg,
            backend=self.backend,
            duplex_mode=self.duplex_mode,
            model=self._model,
            base_url=self._base_url,
            ws_url=self._ws_url,
            api_key=self._api_key,
            executor_adapter=self._executor_adapter,
            foreground_timeout_s=self._foreground_timeout_s,
            turn_timeout_s=self._turn_timeout_s,
            mute_messages=self._mute_messages,
        )
