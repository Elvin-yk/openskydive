"""Configuration and paths for OpenSkydive.

Settings are persisted as JSON under ``~/.openskydive/config.json`` (override with
``OPENSKYDIVE_HOME``). API keys may live in the environment or in the local config
file; the public representation never returns the key itself.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .routing import resolve_connection

logger = logging.getLogger("openskydive.config")

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {
        "model": "gpt-6-luna",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "label": "OpenAI-compatible",
    },
    "codex": {
        "model": "",
        "base_url": "",
        "api_key_env": "",
        "label": "Codex CLI (ChatGPT)",
    },
    "anthropic": {
        "model": "claude-sonnet-5-6",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "label": "Anthropic",
    },
    "gemini": {
        "model": "gemini-3.8-flash",
        "base_url": "https://generativelanguage.googleapis.com",
        "api_key_env": "GEMINI_API_KEY",
        "label": "Google Gemini",
    },
    "deepseek": {
        "model": "deepseek-flash",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "label": "DeepSeek",
    },
    "vllm": {
        "model": "holo-3.1-4b",
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key_env": "",
        "label": "Local Holo 3.1 4B on vLLM (visual gateway)",
    },
    "qwen4": {
        "model": "qwen4-35b-a3b",
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key_env": "",
        "label": "Local Qwen4-35B-A3B (OpenAI-compatible SGLang 1.0.1 / FP8)",
    },
    "qwen-stream": {
        "model": "",
        "base_url": "",
        "api_key_env": "",
        "label": "Local Qwen3.5 visual stream (GPU gateway)",
    },
    "local-omni": {
        "model": "Qwen/Qwen2.5-Omni-3B",
        "base_url": "",
        "api_key_env": "",
        "label": "Local Qwen2.5-Omni 4-bit (GPU)",
    },
    "tlive-omni": {
        "model": "TaoLiveAIGC/TLive-Omni-9B",
        "base_url": "",
        "api_key_env": "",
        "label": "Local TLive-Omni-9B 4-bit (v2 S2/S2b/S3)",
    },
    "sglang": {
        "model": "local-omni",
        "base_url": "http://127.0.0.1:30000/v1",
        "api_key_env": "SGLANG_API_KEY",
        "label": "SGLang (RadixAttention realtime)",
    },
    "mock": {
        "model": "mock-scripted",
        "base_url": "",
        "api_key_env": "",
        "label": "Scripted demo (no API key)",
    },
}

# Local model adapters are constructed on the gateway, never in the client.
DIRECT_PROVIDERS = ("openai", "codex", "anthropic", "gemini", "deepseek", "mock")


def direct_providers(*, virtual: bool = False) -> dict[str, dict[str, str]]:
    return {k: dict(PROVIDER_DEFAULTS[k]) for k in DIRECT_PROVIDERS if virtual or k != "mock"}


# "off" is an explicit unsafe opt-in that disables the safety layer. It is
# never selected by default or by normalization of legacy/invalid configs.
POLICIES = ("strict", "balanced", "permissive", "guide", "off")
MUTATING_ACTIONS = {"click", "double_click", "right_click", "drag", "type", "key"}
GATEWAY_DEFAULT_WS_PATH = "/gateway/v1/ws"
GATEWAY_DEFAULT_HEALTH_PATH = "/gateway/v1/health"


def normalize_gateway_url(raw: str) -> str:
    """Normalize user-entered gateway addresses into a valid ``ws(s)://.../gateway/v1/ws`` URL.

    Accepts shorthand such as ``127.0.0.1:8780``, ``http://127.0.0.1:8780``,
    ``https://gw.example.com``, ``ws://127.0.0.1:8780``, or full WS URLs.
    """
    text = (raw or "").strip()
    if not text:
        return ""
    candidate = text if "://" in text else f"ws://{text}"
    parsed = urlsplit(candidate)
    scheme = (parsed.scheme or "ws").lower()
    if scheme == "http":
        scheme = "ws"
    elif scheme == "https":
        scheme = "wss"
    elif scheme not in {"ws", "wss"}:
        return text
    netloc = parsed.netloc
    path = parsed.path or ""
    if not netloc:
        return text
    trimmed = path.rstrip("/")
    if not trimmed:
        path = GATEWAY_DEFAULT_WS_PATH
    elif trimmed == "/gateway/v1/health":
        path = GATEWAY_DEFAULT_WS_PATH
    elif trimmed == "/gateway/v1":
        path = GATEWAY_DEFAULT_WS_PATH
    elif trimmed == "/gateway":
        path = GATEWAY_DEFAULT_WS_PATH
    else:
        path = trimmed
    return urlunsplit((scheme, netloc, path, parsed.query, ""))


def gateway_health_url(raw: str) -> str:
    """Derive the HTTP(S) ``/gateway/v1/health`` URL from any gateway address."""
    ws_url = normalize_gateway_url(raw)
    if not ws_url:
        return ""
    parsed = urlsplit(ws_url)
    scheme = "https" if parsed.scheme == "wss" else "http"
    path = parsed.path or GATEWAY_DEFAULT_WS_PATH
    if path.endswith("/ws"):
        health_path = path[:-3] + "/health"
    else:
        health_path = GATEWAY_DEFAULT_HEALTH_PATH
    return urlunsplit((scheme, parsed.netloc, health_path, "", ""))


def gateway_stt_url(raw: str) -> str:
    """Derive the HTTP(S) ``/gateway/v1/audio/transcriptions`` URL from any gateway address."""
    ws_url = normalize_gateway_url(raw)
    if not ws_url:
        return ""
    parsed = urlsplit(ws_url)
    scheme = "https" if parsed.scheme == "wss" else "http"
    path = parsed.path or GATEWAY_DEFAULT_WS_PATH
    if path.endswith("/ws"):
        stt_path = path[:-3] + "/audio/transcriptions"
    else:
        stt_path = "/gateway/v1/audio/transcriptions"
    return urlunsplit((scheme, parsed.netloc, stt_path, "", ""))


def gateway_stt_ws_url(raw: str) -> str:
    """Derive the WS(S) ``/gateway/v1/audio/stream`` streaming ASR URL from any gateway address."""
    ws_url = normalize_gateway_url(raw)
    if not ws_url:
        return ""
    parsed = urlsplit(ws_url)
    path = parsed.path or GATEWAY_DEFAULT_WS_PATH
    if path.endswith("/ws"):
        stream_path = path[:-3] + "/audio/stream"
    else:
        stream_path = "/gateway/v1/audio/stream"
    return urlunsplit((parsed.scheme, parsed.netloc, stream_path, "", ""))


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def default_home() -> Path:
    env = os.environ.get("OPENSKYDIVE_HOME")
    home = Path(env).expanduser() if env else Path.home() / ".openskydive"
    return home


@dataclass
class Settings:
    """User-tunable runtime configuration."""

    provider: str = "openai"
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    api_key_env: str = ""
    policy: str = "balanced"  # strict | balanced | permissive | guide | off (unsafe: no safety guards)
    fps: int = 4
    max_steps: int = 40
    step_delay_ms: int = 40
    cursor_speed: int = 0  # pixels per second; 0 = instant teleport + restore (overlay animates)
    annotate_ttl_ms: int = 4000
    takeover_guard: bool = True
    focus_guard: bool = True  # block typing/keys into OpenSkydive's own console window
    focus_guard_windows: str = ""  # optional comma-separated extra window title keywords to protect
    openai_tool_calling: bool = True  # native OpenAI function calling with screenshot pixels
    codex_fast: bool = False  # Explicit opt-in to priority service.
    openai_json_format: str = "pixel"  # pixel, json_object, json_schema, compact or split_tools (with tools)
    voice_lang: str = ""
    voice_input: str = "auto"  # Resolved independently from the policy by resolve_connection.
    stt_base_url: str = ""  # Dedicated file transcription or OpenSkydive streaming ASR URL.
    stt_api_key: str = ""  # dedicated transcription key, separate from a shared API
    stt_model: str = "whisper-1"
    voice_auto_send: bool = True  # auto-submit transcribed voice command
    voice_tts: bool = False  # speak assistant replies aloud
    # Skydive-parity features ------------------------------------------------
    custom_instructions: str = ""
    memory_enabled: bool = True
    monitor: str = "off"  # Tier-2 text monitor disabled by default (no screenshot visibility)
    stream_actions: bool = True  # execute parsed JSON actions while tokens stream
    realtime: bool = False  # use a streaming omni model (audio + video) when available
    temporal_context: bool = False  # send previous observation alongside current (two-frame temporal input)
    budget_tokens: int = 0  # 0 = unlimited; local usage guard-rail
    # Decoupled gateway client & demo controls ------------------------------
    gateway_url: str = ""  # e.g. ws://127.0.0.1:8780/gateway/v1/ws (empty = legacy direct provider)
    gateway_token: str = ""
    gateway_profile: str = "auto"
    # Client-side frame width request for gateway presets (Qwen4):
    # 0 keeps existing behavior (loopback step/continuous up to 1920, remote
    # 1280), 1280 selects 720p and 1920 selects 1080p. The negotiated gateway
    # max_frame_width still caps the transmitted frame.
    gateway_frame_width: int = 0
    auto_overlay: bool = True  # derive overlay highlights automatically from action coordinates
    record_trajectory: bool = False  # opt-in local norm1000 trajectory recording (off by default)
    # Confidence routing (protocol v2: one scalar per response; calibrated per length).
    confidence_calibration_path: str = ""  # optional JSON LengthCalibrator table (off by default)
    confidence_target_per_step: float = 0.90  # L1->L2 target on equivalent per-step success
    # L0 fast commands & precision grounding --------------------------------
    vision_only: bool = False  # pixels + user context, no launch API, label anchors or hidden desktop state
    local_fast_commands: bool = True  # L0 local proposals, including opt-in native controls
    grounding_anchor: bool = False  # opt-in local UIA/label anchor calibration
    share_controls: bool = False  # bounded foreground hints for the selected action model only
    windows_uia_actions: bool = False  # deprecated/disabled native UIA click dispatch
    grounder_base_url: str = ""  # optional high-res visual grounder endpoint (e.g. Ollama qwen3-vl)
    grounder_model: str = ""  # e.g. qwen3-vl:2b-instruct
    grounder_api_key: str = ""
    grounder_api_key_env: str = "OPENSKYDIVE_GROUNDER_API_KEY"
    grounder_zoom_crop: bool = True  # crop around coarse coordinates before calling grounder
    # Real-desktop L1 observation gate & anti-loop guard ----------------------
    ui_settle: bool = True  # wait for the screen to settle after an action before re-observing
    ui_settle_timeout_ms: int = 400  # cap settle wait; use last frame when it expires
    ui_settle_interval_ms: int = 10  # capture cadence while waiting for UI readiness
    loop_guard: bool = True  # block identical repeated action when previous action left screen unchanged
    system2_verify_done: str = "off"  # off | auto | always (experimental extra-LLM verification)
    show_last_pointer_marker: bool = False  # experiment: draw hollow red crosshair on a copy sent to VLM

    def __post_init__(self) -> None:
        self.normalize()

    def normalize(self) -> None:
        if not isinstance(self.provider, str) or self.provider not in PROVIDER_DEFAULTS:
            logger.warning("Unknown provider %r in settings; falling back to 'openai'", self.provider)
            self.provider = "openai"
        if self.provider == "codex":
            self.base_url = self.api_key = self.api_key_env = ""
        if not isinstance(self.policy, str) or self.policy not in POLICIES:
            self.policy = "balanced"
        self.fps = max(1, min(30, _safe_int(self.fps or 4, 4)))
        self.max_steps = max(1, min(200, _safe_int(self.max_steps or 40, 40)))
        self.step_delay_ms = max(0, min(5000, _safe_int(self.step_delay_ms or 0, 0)))
        self.cursor_speed = max(0, min(20000, _safe_int(self.cursor_speed or 0, 0)))
        self.annotate_ttl_ms = max(500, min(60000, _safe_int(self.annotate_ttl_ms or 4000, 4000)))
        self.takeover_guard = _safe_bool(self.takeover_guard)
        self.focus_guard = _safe_bool(self.focus_guard)
        self.focus_guard_windows = str(self.focus_guard_windows or "").strip()
        self.openai_tool_calling = _safe_bool(self.openai_tool_calling)
        self.openai_json_format = str(self.openai_json_format or "").strip()
        self.voice_lang = str(self.voice_lang or "").strip()
        # Keep invalid saved values visible. Resolving them must fail closed.
        self.voice_input = str(self.voice_input or "").strip()
        self.stt_base_url = str(self.stt_base_url or "").strip()
        self.stt_api_key = str(self.stt_api_key or "").strip()
        self.stt_model = str(self.stt_model or "whisper-1").strip() or "whisper-1"
        self.voice_auto_send = _safe_bool(self.voice_auto_send)
        self.voice_tts = _safe_bool(self.voice_tts)
        if not isinstance(self.monitor, str) or self.monitor not in {"auto", "off"}:
            self.monitor = "off"
        self.memory_enabled = _safe_bool(self.memory_enabled)
        self.stream_actions = _safe_bool(self.stream_actions)
        self.realtime = _safe_bool(self.realtime)
        self.temporal_context = _safe_bool(self.temporal_context)
        self.budget_tokens = max(0, _safe_int(self.budget_tokens or 0, 0))
        self.gateway_url = normalize_gateway_url(str(self.gateway_url or ""))
        self.codex_fast = self.direct_codex and self.codex_fast is True
        self.gateway_token = str(self.gateway_token or "").strip()
        self.gateway_profile = str(self.gateway_profile or "auto").strip() or "auto"
        self.gateway_frame_width = _safe_int(self.gateway_frame_width, 0)
        if self.gateway_frame_width not in {0, 1280, 1920}:
            self.gateway_frame_width = 0
        self.auto_overlay = _safe_bool(self.auto_overlay)
        self.record_trajectory = _safe_bool(self.record_trajectory)
        self.confidence_calibration_path = str(self.confidence_calibration_path or "").strip()
        try:
            target = float(self.confidence_target_per_step)
        except (TypeError, ValueError):
            target = 0.90
        if not math.isfinite(target) or not 0.0 <= target <= 1.0:
            target = 0.90
        self.confidence_target_per_step = target
        self.vision_only = _safe_bool(self.vision_only)
        self.local_fast_commands = _safe_bool(self.local_fast_commands)
        self.grounding_anchor = _safe_bool(self.grounding_anchor)
        self.windows_uia_actions = self.windows_uia_actions is True
        self.grounder_zoom_crop = _safe_bool(self.grounder_zoom_crop)
        for attr in ("grounder_base_url", "grounder_model", "grounder_api_key", "grounder_api_key_env"):
            val = getattr(self, attr)
            setattr(self, attr, val.strip() if isinstance(val, str) else ("" if val is None else str(val).strip()))
        if not self.grounder_base_url:
            self.grounder_base_url = ""
        self.ui_settle = _safe_bool(self.ui_settle)
        self.ui_settle_timeout_ms = max(50, min(5000, _safe_int(self.ui_settle_timeout_ms or 400, 400)))
        self.ui_settle_interval_ms = max(10, min(500, _safe_int(self.ui_settle_interval_ms or 10, 10)))
        self.loop_guard = _safe_bool(self.loop_guard)
        if not isinstance(self.system2_verify_done, str) or self.system2_verify_done not in {"auto", "always", "off"}:
            self.system2_verify_done = "off"
        self.show_last_pointer_marker = _safe_bool(self.show_last_pointer_marker)
        self._bind_control_consent()

    def _control_recipient(self) -> str:
        """Bind opt-in to the action recipients, including possible direct tier fallbacks."""
        if self.gateway_url:
            plan = resolve_connection(self)
            if plan.mode != "step" and not plan.continuous:
                return ""
            route = ("gateway", self.gateway_url, self.gateway_profile, plan.mode)
        else:
            if self.provider == "mock":
                return ""
            route = ("direct", self.provider, self.effective_base_url, self.effective_model)
        return hashlib.sha256(json.dumps(route).encode()).hexdigest()

    def _bind_control_consent(self) -> None:
        destination = self._control_recipient()
        self.share_controls = bool(
            self.share_controls is True and not self.vision_only and destination
            and getattr(self, "_control_destination", destination) == destination
        )
        self._control_destination = destination

    @property
    def safety_guards_enabled(self) -> bool:
        """False only for the explicit unsafe ``policy='off'`` opt-in.

        Default policies and legacy configs that fall back to ``balanced`` keep
        every safety confirmation, block, monitor and guard enabled.
        """
        return self.policy != "off"

    @property
    def active_takeover_guard(self) -> bool:
        """Runtime-effective mouse takeover guard (inert under policy='off')."""
        return self.safety_guards_enabled and self.takeover_guard

    @property
    def active_focus_guard(self) -> bool:
        """Runtime-effective focus guard (inert under policy='off')."""
        return self.safety_guards_enabled and self.focus_guard

    @property
    def active_loop_guard(self) -> bool:
        """Runtime-effective anti-loop guard (inert under policy='off')."""
        return self.safety_guards_enabled and self.loop_guard

    @property
    def controls_shared(self) -> bool:
        """Check again at the observation boundary, including one-run overrides."""
        return bool(self.share_controls is True and not self.vision_only and self._control_destination
                    and self._control_destination == self._control_recipient())

    # ------------------------------------------------------------------ resolve
    @property
    def defaults(self) -> dict[str, str]:
        return PROVIDER_DEFAULTS[self.provider]

    @property
    def direct_codex(self) -> bool:
        return self.provider == "codex" and not self.gateway_url

    @property
    def effective_model(self) -> str:
        if self.direct_codex and self.codex_fast:
            return self.model.strip() or "gpt-6.3-astra"
        return (self.model or self.defaults["model"]).strip()

    @property
    def effective_base_url(self) -> str:
        return (self.base_url or self.defaults["base_url"]).strip().rstrip("/")

    @property
    def effective_api_key_env(self) -> str:
        # Implicit cloud credentials only belong to the default endpoint.
        # Custom servers can opt in with an explicit variable name or key.
        if self.effective_base_url != self.defaults["base_url"].rstrip("/"):
            return self.api_key_env.strip()
        return (self.api_key_env or self.defaults["api_key_env"]).strip()

    @property
    def effective_api_key(self) -> str:
        if self.api_key.strip():
            return self.api_key.strip()
        env_name = self.effective_api_key_env
        return os.environ.get(env_name, "").strip() if env_name else ""

    @property
    def effective_grounder_api_key(self) -> str:
        if self.grounder_api_key.strip():
            return self.grounder_api_key.strip()
        env_name = self.grounder_api_key_env.strip()
        return os.environ.get(env_name, "").strip() if env_name else ""

    @property
    def effective_stt_base_url(self) -> str:
        if self.voice_input == "shared":
            return self.effective_base_url
        return (self.stt_base_url or self.effective_base_url).strip().rstrip("/")

    @property
    def effective_stt_api_key(self) -> str:
        if not self.effective_stt_base_url:
            return ""
        if self.voice_input == "shared":
            return self.effective_api_key
        if self.voice_input in {"whisper", "stream"} or self.stt_api_key.strip():
            return self.stt_api_key.strip()
        # Only old auto configurations can implicitly reuse a same-address key.
        return self.effective_api_key if self.effective_stt_base_url == self.effective_base_url else ""

    @property
    def effective_stt_model(self) -> str:
        return (self.stt_model or "whisper-1").strip() or "whisper-1"

    def public_dict(self, *, gateway_mode: bool | None = None) -> dict[str, Any]:
        """Serializable view safe to send to the browser (all secrets masked)."""
        data = asdict(self)
        data["safety_guards_enabled"] = self.safety_guards_enabled
        data["share_controls"] = self.controls_shared
        data["api_key"] = ""
        data["grounder_api_key"] = ""
        data["gateway_token"] = ""
        data["stt_api_key"] = ""
        data["has_gateway_token"] = bool(self.gateway_token.strip())
        data["has_grounder_api_key"] = bool(self.effective_grounder_api_key)
        data["has_stt_api_key"] = bool(self.stt_api_key.strip())
        data["effective_stt_base_url"] = self.effective_stt_base_url
        data["effective_stt_model"] = self.effective_stt_model
        use_gw = bool(self.gateway_url.strip()) if gateway_mode is None else bool(gateway_mode)
        data["connection"] = resolve_connection(self, gateway=use_gw).public()
        if use_gw:
            # Protocol gateway.v1 §3.1: client UI never sees model provider details when using gateway.
            data["provider"] = "gateway"
            data["model"] = ""
            data["base_url"] = ""
            data["api_key_env"] = ""
            data["has_api_key"] = False
            data["api_key_source"] = "gateway"
            data["effective_model"] = ""
            data["effective_base_url"] = ""
            data["effective_api_key_env"] = ""
            data["provider_defaults"] = {}
            data["effective_stt_base_url"] = self.stt_base_url
        else:
            effective_key = self.effective_api_key
            data["has_api_key"] = bool(effective_key)
            data["api_key_source"] = (
                "config" if self.api_key.strip() else ("env:" + self.effective_api_key_env if effective_key else "none")
            )
            data["effective_model"] = self.effective_model
            data["effective_base_url"] = self.effective_base_url
            data["effective_api_key_env"] = self.effective_api_key_env
            data["provider_defaults"] = direct_providers(virtual=True)
        data["policies"] = list(POLICIES)
        return data

    def update(self, patch: dict[str, Any]) -> None:
        old_provider, old_url = self.provider, self.effective_base_url
        # A dormant independent STT credential stays bound to its own URL.
        old_gateway, old_stt = self.gateway_url, (self.stt_base_url or self.effective_base_url).rstrip("/")
        old_grounder = self.grounder_base_url
        supplied: set[str] = set()
        allowed = {f.name for f in fields(self)}
        for key, value in patch.items():
            if key not in allowed or value is None:
                continue
            if key in {"windows_uia_actions", "codex_fast", "share_controls"}:
                value = value is True
            current = getattr(self, key)
            if isinstance(current, bool):
                if isinstance(value, str):
                    value = value.strip().lower() in {"1", "true", "yes", "on"}
                else:
                    value = bool(value)
            elif isinstance(current, int):
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    continue
            elif isinstance(current, float):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
            else:
                value = str(value)
                stripped = value.strip()
                if key in {"api_key", "grounder_api_key", "gateway_token", "stt_api_key"} and stripped and set(stripped) <= {"*", "•"}:
                    # Masked value echoed back from the UI: keep the existing secret.
                    continue
            supplied.add(key)
            setattr(self, key, value)
        self.normalize()

        # A masked field is not an explicit replacement credential.
        def clear_unless_supplied(*names: str) -> None:
            for name in names:
                if name not in supplied:
                    setattr(self, name, "")

        if self.provider != old_provider:
            if self.direct_codex and "voice_input" not in supplied and self.voice_input not in {"whisper", "stream"}:
                self.voice_input = "off"
            clear_unless_supplied("model", "base_url")
        if self.provider != old_provider or self.effective_base_url != old_url:
            clear_unless_supplied("api_key", "api_key_env")
        if self.gateway_url != old_gateway:
            clear_unless_supplied("gateway_token")
        if (self.stt_base_url or self.effective_base_url).rstrip("/") != old_stt:
            clear_unless_supplied("stt_api_key")
        if old_grounder and old_grounder.rstrip("/") != self.grounder_base_url.rstrip("/"):
            clear_unless_supplied("grounder_api_key", "grounder_api_key_env")
        self._bind_control_consent()

    def to_file_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["share_controls"] = self.controls_shared
        if self.controls_shared:
            data["control_consent"] = self._control_destination
        return data


def load_settings(path: Path | None = None) -> Settings:
    path = path or (default_home() / "config.json")
    settings = Settings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            # Migrate stored encoding choices once. All direct formats now use image pixels.
            if raw.get("openai_json_format") == "normalized":
                raw["openai_json_format"] = "json_object"
            elif raw.get("openai_json_format") == "norm1000":
                raw["openai_json_format"] = "json_schema"
            share = raw.pop("share_controls", False)
            settings.update(raw)
            if share is True and raw.get("control_consent") == settings._control_destination:
                settings.update({"share_controls": True})
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        logger.warning("Failed to parse config file %s: %s", path, exc)
    return settings


def save_settings(settings: Settings, path: Path | None = None) -> Path:
    path = path or (default_home() / "config.json")
    data = json.dumps(settings.to_file_dict(), indent=2, ensure_ascii=False).encode("utf-8")
    return write_private_file(path, data)


def write_private_file(path: Path, data: bytes) -> Path:
    """Replace a local settings file without exposing a partially written copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def db_path() -> Path:
    home = default_home()
    home.mkdir(parents=True, exist_ok=True)
    return home / "openskydive.db"
