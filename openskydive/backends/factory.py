"""Runtime factory and capability probing."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys

from . import mac_native
from .base import Runtime
from .permissions import linux_session, mac_access
from .virtual import VirtualRuntime


def create_runtime(mode: str = "real") -> Runtime:
    if mode == "virtual":
        return VirtualRuntime()
    from .real import RealRuntime

    return RealRuntime()


def runtime_capabilities(mode: str = "real") -> dict:
    """Human-readable capability report used by `openskydive doctor`."""
    plat = sys.platform
    info: dict = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "requested_mode": mode,
        "virtual_desktop": {"available": True, "note": "Pillow-rendered 1280x800 demo desktop, no permissions needed."},
    }
    if mode == "virtual":
        info["real_desktop"] = {"available": False, "note": "Not probed (demo mode)."}
        return info
    details: dict = {"available": False, "capture": None, "input": None, "overlay": "tkinter", "notes": []}
    if plat == "win32":
        details["available"] = True
        if "OPENSKYDIVE_SHELL_PID" in os.environ:
            from .windows_capture import _WGC_BUILD

            version = sys.getwindowsversion() if hasattr(sys, "getwindowsversion") else None
            build = int(getattr(version, "build", 0) or 0)
            has_wgc_deps = importlib.util.find_spec("comtypes") is not None
            wgc = build >= _WGC_BUILD and has_wgc_deps
            details["capture"] = ("Windows Graphics Capture" if wgc else "Magnification") + " with shell exclusion"
            details["overlay"] = "desktop app window"
            details["notes"].append("The first observation checks the available window filter.")
            if build >= _WGC_BUILD and not has_wgc_deps:
                details["notes"].append("WGC is unavailable because comtypes is missing; using Magnification.")
        else:
            details["capture"] = "mss (fast)" if importlib.util.find_spec("mss") else "Pillow ImageGrab (fallback)"
            details["overlay"] = "Tk layered click-through overlay"
            if not importlib.util.find_spec("mss"):
                details["notes"].append("Optional: `pip install mss` for lower-latency screen capture on Windows.")
        details["input"] = "Win32 SendInput / SetCursorPos (native ctypes)"
        details["hotkeys"] = "global Esc×2 stop watcher"
    elif plat == "darwin":
        rights = details["permissions"] = mac_access()
        native = mac_native.ScreenGrabber().available
        capture = "ScreenCaptureKit" if native else "screencapture CLI" if shutil.which("screencapture") else None
        details["capture"] = capture if rights["screen"] else None
        details["input"] = "Core Graphics events (native ctypes)" if all(rights.values()) else None
        details["overlay"] = "desktop app window"
        details["hotkeys"] = "global Esc×2 stop watcher"
        details["available"] = bool(details["capture"] and details["input"])
        if not all(rights.values()):
            details["notes"].append("Check Screen Recording and Accessibility for the launching app. "
                                    "A missing or unknown grant prevents control.")
    else:
        session = linux_session()
        details["session"] = session.kind
        details["capture"] = next((c for c in session.capture_tools if shutil.which(c)), None)
        details["input"] = "xdotool" if session.kind == "x11" and shutil.which("xdotool") else None
        details["available"] = bool(details["input"] and details["capture"])
        if session.kind == "wayland":
            details["notes"].append("Wayland input is disabled. Capture depends on compositor permission.")
        elif not details["available"]:
            details["notes"].append("Use an X11 session with xdotool and scrot, or run the virtual demo.")
    info["real_desktop"] = details
    return info
