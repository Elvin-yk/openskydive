"""Win32 presentation checks and windowed Magnification capture.

Only imported by the Windows capture helper. The host stays hidden and the
control is never attached to a client window or the full-screen magnifier.
"""

from __future__ import annotations

import ctypes as ct
from contextlib import ExitStack, contextmanager
from ctypes import wintypes as w
from uuid import UUID

from .windows_capture import CaptureUnavailable


def _bind(library, name, result, *args):
    function = getattr(library, name)
    function.argtypes = args
    function.restype = result
    return function


def _require(ok):
    if not ok:
        raise CaptureUnavailable()
    return ok


_user = ct.WinDLL("user32")
_kernel = ct.WinDLL("kernel32")
_wts = ct.WinDLL("wtsapi32")
_flush = _bind(ct.WinDLL("dwmapi"), "DwmFlush", ct.c_long)
_thread_id = _bind(_kernel, "GetCurrentThreadId", w.DWORD)
_thread_desktop = _bind(_user, "GetThreadDesktop", w.HANDLE, w.DWORD)
_input_desktop = _bind(_user, "OpenInputDesktop", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
_close_desktop = _bind(_user, "CloseDesktop", w.BOOL, w.HANDLE)
_object_info = _bind(_user, "GetUserObjectInformationW", w.BOOL, w.HANDLE, ct.c_int, w.LPVOID,
                     w.DWORD, w.LPVOID)
_session_info = _bind(_wts, "WTSQuerySessionInformationW", w.BOOL, w.HANDLE, w.DWORD, ct.c_int,
                      ct.POINTER(w.LPVOID), ct.POINTER(w.DWORD))
_free = _bind(_wts, "WTSFreeMemory", None, w.LPVOID)
_owner = _bind(_user, "GetWindowThreadProcessId", w.DWORD, w.HWND, ct.POINTER(w.DWORD))
_visible = _bind(_user, "IsWindowVisible", w.BOOL, w.HWND)
_iconic = _bind(_user, "IsIconic", w.BOOL, w.HWND)
_enum_proc = ct.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
_enum = _bind(_user, "EnumWindows", w.BOOL, _enum_proc, w.LPARAM)
_event = ct.WINFUNCTYPE(None, w.HANDLE, w.DWORD, w.HWND, w.LONG, w.LONG, w.DWORD, w.DWORD)
_hook = _bind(_user, "SetWinEventHook", w.HANDLE, w.DWORD, w.DWORD, w.HANDLE, _event,
              w.DWORD, w.DWORD, w.DWORD)
_unhook = _bind(_user, "UnhookWinEvent", w.BOOL, w.HANDLE)
_peek = _bind(_user, "PeekMessageW", w.BOOL, ct.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT)
_dispatch = _bind(_user, "DispatchMessageW", ct.c_ssize_t, ct.POINTER(w.MSG))


def _default_desktop(handle: int) -> bool:
    name = ct.create_unicode_buffer(128)
    return bool(_object_info(handle, 2, name, ct.sizeof(name), None) and name.value.casefold() == "default")


class DesktopGuard:
    """Observe only lifecycle events for the launching shell, including same-HWND reshow."""

    def __init__(self, stack: ExitStack, pid: int):
        _require(0 < pid <= 0xFFFFFFFF and ct.sizeof(ct.c_void_p) == 8)
        self._pid = pid
        self._epoch = 0
        self._callback = _event(self._changed)
        # Out of context, scoped to the shell. Create through hide, then cloak/uncloak.
        for first, last in ((0x8000, 0x8003), (0x8017, 0x8018)):
            token = _require(_hook(first, last, None, self._callback, pid, 0, 0))
            stack.callback(_unhook, token)

    def _changed(self, _hook, _kind, _hwnd, obj, child, _thread, _time):
        if obj == 0 and child == 0:  # OBJID_WINDOW, CHILDID_SELF
            self._epoch += 1

    def pump(self) -> int:
        message = w.MSG()
        while _peek(ct.byref(message), None, 0, 0, 1):
            _dispatch(ct.byref(message))
        return self._epoch

    def visible(self, handles: tuple[int, ...]) -> bool:
        # A new shell window may have appeared between the caller's snapshot
        # and registration of the first hook. Reject extra windows too.
        found = []

        @_enum_proc
        def visit(hwnd, _):
            try:
                pid = w.DWORD()
                if _visible(hwnd) and not _iconic(hwnd):
                    if not _owner(hwnd, ct.byref(pid)):
                        return False
                    if pid.value == self._pid:
                        found.append(hwnd)
                return True
            except Exception:
                return False

        return bool(_enum(visit, 0)) and tuple(sorted(found)) == handles

    def check(self) -> None:
        # A locked workstation can still report the default desktop as active.
        info, size = w.LPVOID(), w.DWORD()
        _require(_session_info(None, 0xFFFFFFFF, 25, ct.byref(info), ct.byref(size)))  # WTSSessionInfoEx
        try:
            # WTSINFOEXW on Win64 starts with Level, padding, SessionId, State and Flags.
            _require(info.value and size.value >= 20)
            level, _, _, state, flags = (w.DWORD * 5).from_address(info.value)
            _require(level == 1 and state == 0 and flags == 1)  # WTSActive, WTS_SESSIONSTATE_UNLOCK
        finally:
            _free(info)
        desktop = _require(_input_desktop(0, False, 1))
        try:
            _require(_default_desktop(desktop) and _default_desktop(_thread_desktop(_thread_id())))
        finally:
            _close_desktop(desktop)


class _Header(ct.Structure):
    _fields_ = [("width", w.UINT), ("height", w.UINT), ("format", ct.c_ubyte * 16),
                ("stride", w.UINT), ("offset", w.UINT), ("size", ct.c_size_t)]


_callback = ct.WINFUNCTYPE(w.BOOL, w.HWND, w.LPVOID, _Header, w.LPVOID, _Header, w.RECT, w.RECT, w.HANDLE)
_FORMATS = {
    UUID("f5c7ad2d-6a8d-43dd-a7a8-a29935261ae9").bytes_le,  # WIC 32bppRGBA
    UUID("6fddc324-4e03-4bfe-b185-3d77768dc90f").bytes_le,  # WIC 32bppBGRA
}


def _copy(source, header: _Header, width: int, height: int, pixels) -> None:
    row = width * 4
    _require(source and bytes(header.format) in _FORMATS and (header.width, header.height) == (width, height)
             and row <= header.stride <= row + 4096 and header.offset <= 4096
             and header.size >= header.offset + (height - 1) * header.stride + row
             and len(pixels) == row * height)
    # The desktop callback supplies little-endian BGRX even with the RGBA WIC
    # identifier on Windows 11 22631. Validate against an asymmetric color fixture.
    source += header.offset
    if row == header.stride:
        ct.memmove(pixels, source, len(pixels))
    else:
        for y in range(height):
            ct.memmove(ct.addressof(pixels) + y * row, source + y * header.stride, row)


class _Control:
    name = b"magnification"

    def __init__(self, cleanup: ExitStack, rect: tuple[int, int, int, int]):
        left, top, right, bottom = rect
        self._width, self._height = right - left, bottom - top
        self._rect = w.RECT(*rect)
        self._thread = _thread_id()
        self._filter = None
        self._pending = None
        self._received = False
        lib = ct.WinDLL("Magnification")
        init = _bind(lib, "MagInitialize", w.BOOL)
        uninit = _bind(lib, "MagUninitialize", w.BOOL)
        callback = _bind(lib, "MagSetImageScalingCallback", w.BOOL, w.HWND, w.LPVOID)
        self._set = _bind(lib, "MagSetWindowFilterList", w.BOOL, w.HWND, w.DWORD, ct.c_int, ct.POINTER(w.HWND))
        self._get = _bind(lib, "MagGetWindowFilterList", ct.c_int, w.HWND, ct.POINTER(w.DWORD),
                          ct.c_int, ct.POINTER(w.HWND))
        self._source = _bind(lib, "MagSetWindowSource", w.BOOL, w.HWND, w.RECT)
        create = _bind(_user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
                       ct.c_int, ct.c_int, ct.c_int, ct.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
        destroy = _bind(_user, "DestroyWindow", w.BOOL, w.HWND)
        position = _bind(_user, "SetWindowPos", w.BOOL, w.HWND, w.HWND, ct.c_int, ct.c_int,
                         ct.c_int, ct.c_int, w.UINT)
        _require(init())
        cleanup.callback(uninit)
        # Non-activating layered tool window, never shown. Only its child has WS_VISIBLE.
        host = _require(create(0x08080080, "STATIC", "", 0x80000000, 0, 0, 0, 0, None, None, None, None))
        cleanup.callback(destroy, host)
        self._window = _require(create(0, "Magnifier", "", 0x50000000, 0, 0, 0, 0, host, None, None, None))
        self._callback = _callback(self._on_pixels)
        _require(callback(self._window, self._callback))
        cleanup.callback(callback, self._window, None)
        _require(position(self._window, None, left, top, self._width, self._height, 0x14))

    def _on_pixels(self, _window, source, header, _target, _dest, _rect, _clip, _dirty):
        # The callback HWND can be an internal window. Bind it to the owning
        # thread and the synchronous request, and copy before the callback returns.
        if self._pending is None or _thread_id() != self._thread:
            return True
        try:
            _copy(source, header, self._width, self._height, self._pending)
            self._received = True
            return True
        except Exception:
            self._received = False
            return False

    def capture(self, handles: tuple[int, ...], epoch: int, pixels) -> None:
        key = handles, epoch
        changed = self._filter != key
        count = len(handles)
        if changed:
            self._filter = None
            _require(_flush() == 0)
            ids = (w.HWND * count)(*handles) if handles else None
            _require(self._set(self._window, 0, count, ids))  # MW_FILTERMODE_EXCLUDE
        mode = w.DWORD(1)
        actual = (w.HWND * (count + 1))()
        n = self._get(self._window, ct.byref(mode), len(actual), actual)
        _require(n == count and mode.value == 0 and set(actual[:n]) == set(handles))
        if changed:
            # The first callback can still contain the old composition even
            # after the list reads back correctly. Never copy that callback.
            _require(_flush() == 0)
            _require(self._source(self._window, self._rect))
            _require(_flush() == 0)
        self._pending, self._received = pixels, False
        try:
            _require(self._source(self._window, self._rect) and self._received)
        finally:
            self._pending = None
        self._filter = key


@contextmanager
def Magnifier(rect: tuple[int, int, int, int]):
    with ExitStack() as cleanup:
        yield _Control(cleanup, rect)
