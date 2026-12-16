"""Local document checks. Window titles must never become model instructions."""

from __future__ import annotations

import re

from ..config import default_home


_CONFIG = re.compile(r"(?:^|/)\.openskydive/config\.json(?=$|[\s*•])")
_UNTITLED = re.compile(r"^(?:untitled|未命名|无标题)(?:[- ]\d+)?(?:\s+[-–—]\s+|$)", re.I)


def client_settings_visible(title: str) -> bool:
    """Recognize a visible client configuration path, including a custom data directory."""
    name = title.replace("\\", "/").casefold()
    if "config.json" not in name:
        return False
    if _CONFIG.search(name):
        return True
    path = (default_home().absolute() / "config.json").as_posix().casefold()
    return bool(re.search(re.escape(path) + r"(?=$|[\s*•])", name))


def extra_protected(title: str, keywords: str) -> bool:
    return any(word.strip().casefold() in title.casefold() for word in keywords.split(",") if word.strip())


def untitled_document(title: str) -> bool:
    """A caption is a transition signal, never proof of document contents."""
    return bool(_UNTITLED.match(title.strip()) and not client_settings_visible(title))
