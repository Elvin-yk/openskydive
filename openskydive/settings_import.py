"""Local, single-use previews of the active connection in an older settings file."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any

from .config import Settings, default_home, write_private_file
from .routing import resolve_connection

BACKUP = "config.before-import.json"
PREVIEW_SECONDS = 300
_ROUTE_FIELDS = {"provider", "model", "base_url"}
_GATEWAY_FIELDS = {"gateway_profile", "gateway_url", "realtime"}
_KEYBOARD_PROFILES = {"auto", "step", "holo4", "qwen4", "continuous", "realtime", "local-realtime",
                      "balanced", "high-accuracy", "low-latency"}


class StaleImport(Exception):
    """The user must review a fresh preview before applying a connection."""


def import_patch(route: object) -> dict[str, Any]:
    """Accept only the active service. No credentials, consent or fallback settings."""
    if not isinstance(route, dict):
        raise ValueError("Select one saved connection.")
    for key, value in route.items():
        if key == "realtime" and type(value) is bool:
            continue
        if (not isinstance(value, str) or not value.isprintable() or value != value.strip()
                or len(value) > 2048):
            raise ValueError("Invalid connection field.")
    if route.keys() == _GATEWAY_FIELDS:
        if (not route["gateway_url"] or type(route["realtime"]) is not bool
                or route["gateway_profile"] not in _KEYBOARD_PROFILES):
            raise ValueError("Choose a supported gateway with keyboard input.")
        patch = route.copy()
    elif route.keys() == _ROUTE_FIELDS:
        if route["provider"] in ("codex", "mock") and route["base_url"]:
            raise ValueError("This client does not take an API URL.")
        patch = {**route, "gateway_url": "", "gateway_profile": "auto", "realtime": False}
    else:
        raise ValueError("Only active connection fields can be imported.")
    # Reject these before gateway normalization can discard parts of the original URL.
    url = patch.get("base_url") or patch["gateway_url"]
    if any(char in url for char in "@?#\\") or any(char.isspace() for char in url):
        raise ValueError("Remove URL credentials, query strings and fragments.")
    return {**patch, "voice_input": "off"}


def _describe(settings: Settings) -> dict[str, Any]:
    plan = resolve_connection(settings)
    return {
        **plan.public(),
        "service": plan.profile if settings.gateway_url else settings.provider,
        "url": settings.gateway_url or settings.effective_base_url,
        "model": "" if settings.gateway_url else settings.effective_model,
        "controls_shared": settings.controls_shared,
        "has_key": bool(settings.gateway_token if settings.gateway_url else settings.effective_api_key),
    }


def _previous() -> bytes | None:
    path = default_home() / "config.json"
    if path.is_symlink():
        raise ValueError("Cannot import over linked settings.")
    try:
        with path.open("rb") as handle:
            data = handle.read(1024 * 1024 + 1)
    except FileNotFoundError:
        return None
    try:
        if len(data) <= 1024 * 1024 and isinstance(json.loads(data.decode("utf-8")), dict):
            return data
    except (ValueError, RecursionError):
        pass
    raise ValueError("Restore the previous local settings before importing.")


def _fingerprint(settings: Settings, data: bytes | None) -> bytes:
    # The digest never leaves the daemon. Include live fields that do not bump connection_revision.
    encoded = json.dumps(settings.to_file_dict(), ensure_ascii=True).encode()
    return hashlib.sha256(encoded + b"\0" + (data or b"")).digest()


@dataclass(frozen=True, repr=False)
class ImportPreview:
    token: str
    revision: int
    expires: float
    patch: dict[str, Any]
    fingerprint: bytes

    @classmethod
    def create(cls, settings: Settings, revision: int, patch: dict[str, Any]) -> ImportPreview:
        return cls(secrets.token_urlsafe(), revision, time.monotonic() + PREVIEW_SECONDS,
                   patch, _fingerprint(settings, _previous()))

    def public(self, settings: Settings, candidate: Settings) -> dict[str, Any]:
        return {
            "token": self.token,
            "before": _describe(settings),
            "after": _describe(candidate),
            "cleared": [key for key in ("gateway_token", "api_key", "api_key_env", "stt_api_key")
                        if getattr(settings, key) and not getattr(candidate, key)],
            "backup": BACKUP,
        }

    def back_up(self, settings: Settings, revision: int) -> None:
        if self.revision != revision or time.monotonic() >= self.expires:
            raise StaleImport
        data = _previous()
        if self.fingerprint != _fingerprint(settings, data):
            raise StaleImport
        write_private_file(default_home() / BACKUP, data if data is not None else b"{}")
