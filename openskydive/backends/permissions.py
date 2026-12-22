"""Non-interactive desktop preflights. Never open a display, record a frame or request access."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from functools import lru_cache

_GRAPHICS = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_SERVICES = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"


@lru_cache(maxsize=2)
def _framework(path):
    # Cache the library only. Grants can change while a session is running.
    return ctypes.CDLL(path)


def _probe(path, name, *, options=False) -> bool | None:
    try:
        check = getattr(_framework(path), name)
        check.restype = ctypes.c_bool
        check.argtypes = [ctypes.c_void_p] if options else []
        return bool(check(None) if options else check())
    except (OSError, AttributeError, ValueError, ctypes.ArgumentError):
        return None


def mac_capture() -> bool | None:
    return _probe(_GRAPHICS, "CGPreflightScreenCaptureAccess")


def mac_access() -> dict[str, bool | None]:
    return {
        "screen": mac_capture(),
        "accessibility": _probe(_SERVICES, "AXIsProcessTrustedWithOptions", options=True),
        "post_events": _probe(_GRAPHICS, "CGPreflightPostEventAccess"),
    }


class _Rect(ctypes.Structure):
    _fields_ = [(key, ctypes.c_double) for key in ("x", "y", "width", "height")]


def mac_size() -> tuple[int, int] | None:
    """Match the main display's logical coordinates, without asking Finder for automation access."""
    try:
        graphics = _framework(_GRAPHICS)
        main = graphics.CGMainDisplayID
        main.argtypes = []
        main.restype = ctypes.c_uint32
        bounds = graphics.CGDisplayBounds
        bounds.argtypes = [ctypes.c_uint32]
        bounds.restype = _Rect
        rect = bounds(main())
        if rect.x == rect.y == 0 and 0 < rect.width <= 65535 and 0 < rect.height <= 65535:
            return int(rect.width), int(rect.height)
    except (OSError, AttributeError, ValueError, ctypes.ArgumentError):
        pass
    return None


@dataclass(frozen=True)
class LinuxSession:
    """Keep the exact display binding local. Tool discovery alone never selects a protocol."""

    kind: str
    display: str = field(repr=False)
    wayland: str = field(repr=False)

    @property
    def capture_tools(self) -> tuple[str, ...]:
        if self.kind == "wayland":
            return ("grim", "gnome-screenshot")
        if self.kind == "x11":
            return ("gnome-screenshot", "scrot", "import")
        return ()


def linux_session() -> LinuxSession:
    session = os.environ.get("XDG_SESSION_TYPE", "").strip().casefold()
    display = os.environ.get("DISPLAY", "").strip()
    wayland = os.environ.get("WAYLAND_DISPLAY", "").strip()
    if wayland or session == "wayland":
        kind = "wayland"
    elif display and session in ("x11", ""):
        kind = "x11"
    else:
        kind = "unknown"
    return LinuxSession(kind, display, wayland)
