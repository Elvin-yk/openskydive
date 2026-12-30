"""Private Windows monitor geometry. No device names, capture or window contents."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable


class DisplayUnavailable(RuntimeError):
    code = "display_unavailable"
    message = "The primary display or its scaling could not be verified. Check the display layout."

    def __init__(self, *, client_moving: bool = False) -> None:
        if client_moving:
            self.code = "capture_moving"
            self.message = ("An OpenSkydive window kept moving during capture, so this frame was withheld. "
                            "Wait a moment and try again.")
        super().__init__(self.message)


@dataclass(frozen=True, order=True)
class Monitor:
    handle: int = field(repr=False)
    bounds: tuple[int, int, int, int]
    scale: int


@dataclass(frozen=True)
class Layout:
    size: tuple[int, int]
    monitors: tuple[Monitor, ...] = field(repr=False)


def enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        fn = ctypes.windll.user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        if fn(ctypes.c_void_p(-4)):
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        fn = ctypes.windll.shcore.SetProcessDpiAwareness
        fn.argtypes = [ctypes.c_int]
        fn.restype = ctypes.c_int
        if fn(2) == 0:
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001
        pass


def checked_layout(size: tuple[int, int], count: int, awareness: int, monitors: list[Monitor]) -> Layout:
    width, height = size
    if (awareness != 2 or min(width, height, count) <= 0 or len(monitors) != count
            or len({m.handle for m in monitors}) != count):
        raise DisplayUnavailable()
    primary = []
    for monitor in monitors:
        left, top, right, bottom = monitor.bounds
        if not monitor.handle or right <= left or bottom <= top or monitor.scale <= 0:
            raise DisplayUnavailable()
        if left <= 0 < right and top <= 0 < bottom:
            primary.append(monitor.bounds)
    if primary != [(0, 0, width, height)]:
        raise DisplayUnavailable()
    # Enumeration order can change independently of the physical layout.
    return Layout(size, tuple(sorted(monitors)))


@lru_cache(maxsize=1)
def _reader() -> Callable[[], Layout]:
    from ctypes import wintypes as win

    user = ctypes.WinDLL("user32")
    scale = ctypes.WinDLL("shcore").GetScaleFactorForMonitor
    scale.argtypes = [win.HANDLE, ctypes.POINTER(ctypes.c_int)]
    scale.restype = ctypes.c_long
    callback = ctypes.WINFUNCTYPE(win.BOOL, win.HANDLE, win.HDC, ctypes.POINTER(win.RECT), win.LPARAM)
    enum = user.EnumDisplayMonitors
    enum.argtypes = [win.HDC, ctypes.POINTER(win.RECT), callback, win.LPARAM]
    enum.restype = win.BOOL
    context = user.GetThreadDpiAwarenessContext
    context.argtypes = []
    context.restype = win.HANDLE
    awareness = user.GetAwarenessFromDpiAwarenessContext
    awareness.argtypes = [win.HANDLE]
    awareness.restype = ctypes.c_int
    metric = user.GetSystemMetrics
    metric.argtypes = [ctypes.c_int]
    metric.restype = ctypes.c_int

    def read() -> Layout:
        monitors: list[Monitor] = []

        @callback
        def collect(handle, _dc, bounds, _data):
            # Never propagate Python exceptions across a Win32 callback.
            try:
                factor = ctypes.c_int()
                if scale(handle, ctypes.byref(factor)) != 0:
                    return False
                rect = bounds.contents
                monitors.append(Monitor(handle, (rect.left, rect.top, rect.right, rect.bottom), factor.value))
                return True
            except Exception:
                return False

        level = awareness(context())
        if level != 2 or not enum(None, None, collect, 0):
            raise DisplayUnavailable()
        return checked_layout((metric(0), metric(1)), metric(80), level, monitors)

    return read


def current_layout() -> Layout:
    """Read the calling thread's current layout. Cache only the Win32 bindings."""
    try:
        return _reader()()
    except (OSError, ValueError, AttributeError, ctypes.ArgumentError):
        raise DisplayUnavailable() from None
