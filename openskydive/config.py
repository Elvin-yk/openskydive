"""Configuration and paths for OpenSkydive.

Settings are persisted as JSON under ``~/.openskydive/config.json`` (override with
``OPENSKYDIVE_HOME``). API keys may live in the environment or in the local config
file; the public representation never returns the key itself.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {
        "model": "gpt-4.1",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "label": "OpenAI-compatible",
    },
    "anthropic": {
        "model": "claude-sonnet-4-5",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "label": "Anthropic",
    },
    "gemini": {
        "model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com",
        "api_key_env": "GEMINI_API_KEY",
        "label": "Google Gemini",
    },
    "deepseek": {
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "label": "DeepSeek (simulated realtime)",
    },
    "mock": {
        "model": "mock-scripted",
        "base_url": "",
        "api_key_env": "",
        "label": "Scripted demo (no API key)",
    },
}

POLICIES = ("strict", "balanced", "permissive")
MUTATING_ACTIONS = {"click", "double_click", "right_click", "drag", "type", "key"}
REASONING_EFFORTS = ("", "minimal", "low", "medium", "high")
THINKING_MODES = ("", "enabled", "disabled")
ACTION_FORMATS = ("json", "compact")


def normalize_reasoning_effort(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    low = value.strip().lower()
    if low in {"", "none", "auto", "default"}:
        return ""
    return low if low in {"minimal", "low", "medium", "high"} else ""


def normalize_thinking_mode(value: Any) -> str:
    if isinstance(value, bool):
        return "enabled" if value else "disabled"
    if not isinstance(value, str):
        return ""
    low = value.strip().lower()
    if low in {"", "auto", "default"}:
        return ""
    if low in {"disabled", "off", "false", "0", "no"}:
        return "disabled"
    if low in {"enabled", "on", "true", "1", "yes"}:
        return "enabled"
    return ""


def normalize_action_format(value: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        return "" if allow_empty else "json"
    low = value.strip().lower()
    if not low:
        return "" if allow_empty else "json"
    if low == "compact":
        return "compact"
    if low == "json":
        return "json"
    return "" if allow_empty else "json"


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
    reasoning_effort: str = ""  # "" (provider default) | minimal | low | medium | high
    thinking: str = ""  # "" (provider default) | enabled | disabled
    action_format: str = ""  # "" (env/json default) | json | compact
    policy: str = "balanced"
    fps: int = 4
    max_steps: int = 40
    step_delay_ms: int = 120
    cursor_speed: int = 1800  # pixels per second; 0 = instant
    annotate_ttl_ms: int = 4000
    takeover_guard: bool = True
    voice_lang: str = ""
    # Skydive-parity features ------------------------------------------------
    custom_instructions: str = ""
    memory_enabled: bool = True
    monitor: str = "auto"  # "auto": tier-2 reasoning monitor escalates | "off"
    stream_actions: bool = True  # execute parsed JSON actions while tokens stream
    realtime: bool = False  # use a streaming omni model (audio + video) when available
    temporal_context: bool = False  # send previous observation alongside current (two-frame temporal input)
    budget_tokens: int = 0  # 0 = unlimited; local usage guard-rail
    # Decoupled gateway client & demo controls ------------------------------
    gateway_url: str = ""  # e.g. ws://127.0.0.1:8780/gateway/v1/ws (empty = legacy direct provider)
    gateway_token: str = ""
    gateway_profile: str = "auto"
    auto_overlay: bool = True  # derive overlay highlights automatically from action coordinates
    record_trajectory: bool = False  # opt-in local norm1000 trajectory recording (off by default)
    # Three-tier latency routing (L1 fast gate, L2 local action, L3 external) --
    tier_mode: str = "auto"  # auto | L1 | L2 | L3
    tier_latency_budget_ms: int = 500  # L2 first-token / end-to-end budget
    l2_model: str = ""  # local L2 model name served by an OpenAI-compatible endpoint
    l2_base_url: str = ""  # e.g. http://127.0.0.1:8000/v1 (empty = L2 unavailable)
    l2_api_key: str = ""
    l2_api_key_env: str = "OPENSKYDIVE_L2_API_KEY"
    l2_format: str = "compact"  # "compact" DSL or "json" (training-aligned JSON omni-VLA)

    def __post_init__(self) -> None:
        self.normalize()

    def normalize(self) -> None:
        if not isinstance(self.provider, str) or self.provider not in PROVIDER_DEFAULTS:
            self.provider = "openai"
        self.reasoning_effort = normalize_reasoning_effort(self.reasoning_effort)
        self.thinking = normalize_thinking_mode(self.thinking)
        self.action_format = normalize_action_format(self.action_format, allow_empty=True)
        if not isinstance(self.policy, str) or self.policy not in POLICIES:
            self.policy = "balanced"
        self.fps = max(1, min(30, _safe_int(self.fps or 4, 4)))
        self.max_steps = max(1, min(200, _safe_int(self.max_steps or 40, 40)))
        self.step_delay_ms = max(0, min(5000, _safe_int(self.step_delay_ms or 0, 0)))
        self.cursor_speed = max(0, min(20000, _safe_int(self.cursor_speed or 0, 0)))
        self.annotate_ttl_ms = max(500, min(60000, _safe_int(self.annotate_ttl_ms or 4000, 4000)))
        self.takeover_guard = _safe_bool(self.takeover_guard)
        if not isinstance(self.monitor, str) or self.monitor not in {"auto", "off"}:
            self.monitor = "auto"
        self.memory_enabled = _safe_bool(self.memory_enabled)
        self.stream_actions = _safe_bool(self.stream_actions)
        self.realtime = _safe_bool(self.realtime)
        self.temporal_context = _safe_bool(self.temporal_context)
        self.budget_tokens = max(0, _safe_int(self.budget_tokens or 0, 0))
        self.gateway_url = str(self.gateway_url or "").strip()
        self.gateway_token = str(self.gateway_token or "").strip()
        self.gateway_profile = str(self.gateway_profile or "auto").strip() or "auto"
        self.auto_overlay = _safe_bool(self.auto_overlay)
        self.record_trajectory = _safe_bool(self.record_trajectory)
        if not isinstance(self.tier_mode, str) or self.tier_mode not in {"auto", "L1", "L2", "L3"}:
            self.tier_mode = "auto"
        self.tier_latency_budget_ms = max(50, min(60000, _safe_int(self.tier_latency_budget_ms or 500, 500)))
        for attr in ("l2_model", "l2_base_url", "l2_api_key", "l2_api_key_env"):
            val = getattr(self, attr)
            setattr(self, attr, val.strip() if isinstance(val, str) else ("" if val is None else str(val).strip()))
        if not self.l2_base_url:
            self.l2_base_url = ""
        if not isinstance(self.l2_format, str) or self.l2_format not in {"compact", "json"}:
            self.l2_format = "compact"

    # ------------------------------------------------------------------ resolve
    @property
    def defaults(self) -> dict[str, str]:
        return PROVIDER_DEFAULTS[self.provider]

    @property
    def effective_model(self) -> str:
        return (self.model or self.defaults["model"]).strip()

    @property
    def effective_base_url(self) -> str:
        return (self.base_url or self.defaults["base_url"]).strip().rstrip("/")

    @property
    def effective_api_key_env(self) -> str:
        return (self.api_key_env or self.defaults["api_key_env"]).strip()

    @property
    def effective_api_key(self) -> str:
        if self.api_key.strip():
            return self.api_key.strip()
        env_name = self.effective_api_key_env
        val = os.environ.get(env_name, "").strip() if env_name else ""
        if val:
            return val
        if not self.api_key_env.strip() and "dashscope.aliyuncs.com" in self.effective_base_url.lower():
            return os.environ.get("DASHSCOPE_API_KEY", "").strip()
        return ""

    @property
    def effective_reasoning_effort(self) -> str:
        if self.reasoning_effort:
            return self.reasoning_effort
        return normalize_reasoning_effort(os.environ.get("OPENSKYDIVE_REASONING_EFFORT", ""))

    @property
    def effective_thinking(self) -> str:
        if self.thinking:
            return self.thinking
        return normalize_thinking_mode(os.environ.get("OPENSKYDIVE_THINKING", ""))

    @property
    def effective_action_format(self) -> str:
        if self.action_format:
            return self.action_format
        return normalize_action_format(os.environ.get("OPENSKYDIVE_ACTION_FORMAT", ""), allow_empty=False)

    @property
    def effective_l2_api_key(self) -> str:
        if self.l2_api_key.strip():
            return self.l2_api_key.strip()
        env_name = self.l2_api_key_env.strip()
        return os.environ.get(env_name, "").strip() if env_name else ""

    def public_dict(self, *, gateway_mode: bool | None = None) -> dict[str, Any]:
        """Serializable view safe to send to the browser (all secrets masked)."""
        data = asdict(self)
        data["api_key"] = ""
        data["l2_api_key"] = ""
        data["gateway_token"] = ""
        data["has_gateway_token"] = bool(self.gateway_token.strip())
        data["has_l2_api_key"] = bool(self.effective_l2_api_key)
        use_gw = bool(self.gateway_url.strip()) if gateway_mode is None else bool(gateway_mode)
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
        else:
            effective_key = self.effective_api_key
            data["has_api_key"] = bool(effective_key)
            if self.api_key.strip():
                key_source = "config"
            elif effective_key:
                env_name = self.effective_api_key_env
                if env_name and os.environ.get(env_name, "").strip():
                    key_source = "env:" + env_name
                elif "dashscope.aliyuncs.com" in self.effective_base_url.lower() and os.environ.get("DASHSCOPE_API_KEY", "").strip():
                    key_source = "env:DASHSCOPE_API_KEY"
                else:
                    key_source = "env:" + env_name
            else:
                key_source = "none"
            data["api_key_source"] = key_source
            data["effective_model"] = self.effective_model
            data["effective_base_url"] = self.effective_base_url
            data["effective_api_key_env"] = self.effective_api_key_env
            data["effective_reasoning_effort"] = self.effective_reasoning_effort
            data["effective_thinking"] = self.effective_thinking
            data["effective_action_format"] = self.effective_action_format
            data["provider_defaults"] = {
                k: {"model": v["model"], "base_url": v["base_url"], "api_key_env": v["api_key_env"], "label": v["label"]}
                for k, v in PROVIDER_DEFAULTS.items()
            }
        data["policies"] = list(POLICIES)
        return data

    def update(self, patch: dict[str, Any]) -> None:
        allowed = {f.name for f in fields(self)}
        for key, value in patch.items():
            if key not in allowed or value is None:
                continue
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
            else:
                value = str(value)
                stripped = value.strip()
                if key in {"api_key", "l2_api_key", "gateway_token"} and stripped and set(stripped) <= {"*", "•"}:
                    # Masked value echoed back from the UI: keep the existing secret.
                    continue
            setattr(self, key, value)
        self.normalize()

    def to_file_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_settings(path: Path | None = None) -> Settings:
    path = path or (default_home() / "config.json")
    settings = Settings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            settings.update(raw)
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        pass
    return settings


def save_settings(settings: Settings, path: Path | None = None) -> Path:
    path = path or (default_home() / "config.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(settings.to_file_dict(), handle, indent=2, ensure_ascii=False)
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
