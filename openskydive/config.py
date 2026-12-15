"""Configuration and paths for OpenSkydive.

Settings are persisted as JSON under ``~/.openskydive/config.json`` (override with
``OPENSKYDIVE_HOME``). API keys may live in the environment or in the local config
file; the public representation never returns the key itself.
"""

from __future__ import annotations

import json
import os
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
    "mock": {
        "model": "mock-scripted",
        "base_url": "",
        "api_key_env": "",
        "label": "Scripted demo (no API key)",
    },
}

POLICIES = ("strict", "balanced", "permissive")
MUTATING_ACTIONS = {"click", "double_click", "right_click", "drag", "type", "key"}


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

    def __post_init__(self) -> None:
        self.normalize()

    def normalize(self) -> None:
        if self.provider not in PROVIDER_DEFAULTS:
            self.provider = "openai"
        if self.policy not in POLICIES:
            self.policy = "balanced"
        self.fps = max(1, min(15, int(self.fps or 4)))
        self.max_steps = max(1, min(200, int(self.max_steps or 40)))
        self.step_delay_ms = max(0, min(5000, int(self.step_delay_ms or 0)))
        self.cursor_speed = max(0, min(20000, int(self.cursor_speed or 0)))
        self.annotate_ttl_ms = max(500, min(60000, int(self.annotate_ttl_ms or 4000)))
        self.takeover_guard = bool(self.takeover_guard)
        if self.monitor not in {"auto", "off"}:
            self.monitor = "auto"
        self.memory_enabled = bool(self.memory_enabled)
        self.stream_actions = bool(self.stream_actions)
        self.realtime = bool(self.realtime)
        self.temporal_context = bool(self.temporal_context)
        self.budget_tokens = max(0, int(self.budget_tokens or 0))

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
        if self.api_key:
            return self.api_key.strip()
        env_name = self.effective_api_key_env
        return os.environ.get(env_name, "").strip() if env_name else ""

    def public_dict(self) -> dict[str, Any]:
        """Serializable view safe to send to the browser (API key masked)."""
        data = asdict(self)
        data["api_key"] = ""
        data["has_api_key"] = bool(self.effective_api_key)
        data["api_key_source"] = (
            "config" if self.api_key else ("env:" + self.effective_api_key_env if self.effective_api_key else "none")
        )
        data["effective_model"] = self.effective_model
        data["effective_base_url"] = self.effective_base_url
        data["effective_api_key_env"] = self.effective_api_key_env
        data["provider_defaults"] = {k: {"model": v["model"], "base_url": v["base_url"], "api_key_env": v["api_key_env"], "label": v["label"]} for k, v in PROVIDER_DEFAULTS.items()}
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
                if key == "api_key" and set(value) == {"*"}:
                    # Masked value echoed back from the UI: keep the existing key.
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
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(settings.to_file_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    return path


def db_path() -> Path:
    home = default_home()
    home.mkdir(parents=True, exist_ok=True)
    return home / "openskydive.db"
