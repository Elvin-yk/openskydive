"""Runtime factory and capability probing."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys

from .base import Runtime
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
        details["capture"] = "mss (fast)" if importlib.util.find_spec("mss") else "Pillow ImageGrab (fallback)"
        details["input"] = "Win32 SendInput / SetCursorPos (native ctypes)"
        details["overlay"] = "Tk layered click-through overlay"
        details["hotkeys"] = "global Esc×2 stop watcher"
        if not importlib.util.find_spec("mss"):
            details["notes"].append("Optional: `pip install mss` for lower-latency screen capture on Windows.")
    elif plat == "darwin":
        has_cliclick = bool(shutil.which("cliclick"))
        details["capture"] = "screencapture CLI" if shutil.which("screencapture") else None
        details["input"] = "cliclick + osascript" if has_cliclick else None
        details["available"] = bool(details["capture"])
        details["notes"].append("Grant Screen Recording and Accessibility to the terminal/Python app.")
        if not has_cliclick:
            details["notes"].append("Install cliclick (`brew install cliclick`) for pointer/keyboard control.")
    else:
        has_display = bool(os.environ.get("DISPLAY"))
        has_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
        has_mss = bool(has_display and not has_wayland and importlib.util.find_spec("mss"))
        has_xdotool = bool(shutil.which("xdotool"))
        cli_capture = next((c for c in ("import", "scrot", "gnome-screenshot", "grim") if shutil.which(c)), None)
        if has_wayland and shutil.which("grim"):
            details["capture"] = "grim (Wayland)"
        elif has_mss:
            details["capture"] = "mss (X11 fast)" + (f" + {cli_capture} fallback" if cli_capture else "")
        else:
            details["capture"] = cli_capture
        details["input"] = "xdotool" if has_xdotool else None
        details["available"] = bool(has_xdotool and details["capture"])
        if has_display:
            details["hotkeys"] = "global Esc×2 stop watcher (X11)"
            clip = next((c for c in ("xclip", "xsel") if shutil.which(c)), None)
            details["clipboard"] = clip
            if not clip:
                details["notes"].append("Install xclip (or xsel) for reliable Chinese/Unicode text input on X11.")
        details["notes"].append(
            "X11 session required; mss provides fast X11 capture with ImageMagick import/scrot fallback, and xdotool handles input."
        )
    info["real_desktop"] = details
    return info
