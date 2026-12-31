"""Real desktop runtime.

The Windows shell uses isolated monitor capture. Standalone desktop capture
uses DXGI or GDI. Input uses Win32 SendInput and SetCursorPos. A background
thread watches for a global double-Esc stop gesture.

macOS uses the system frameworks through :mod:`.mac_native`: marked Core Graphics
events, accessibility focus, a listen-only pointer monitor and ScreenCaptureKit.
Linux is supported on a best-effort basis (``grim``/``scrot`` + ``xdotool``).
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageGrab

from ..actions import Action
from ..drawing import mark_anchor
from .permissions import win_point_elevated, win_window_elevated
from ..protocol.actions_v3 import CANONICAL_ACTION_TYPES, KEY_ALIASES, MODIFIER_ALIASES
from . import mac_native
from .base import ActionResult, Runtime, sanitize_overlay_snapshot
from .overlay import ScreenOverlay
from .overlay_engine import OverlayEngine
from .permissions import linux_session, mac_access, mac_capture, mac_size
from .windows_capture import CaptureFailed, CaptureUnavailable, WindowsCapture
from .windows_display import DisplayUnavailable, Layout, current_layout
from .windows_display import enable_dpi_awareness as _enable_dpi_awareness
from .windows_text import NotepadRange, notepad_range, short_document_text

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"


_Box = tuple[int, int, int, int]


def _shell_pid() -> int:
    owner = os.environ.get("OPENSKYDIVE_SHELL_PID", "")
    if (IS_WIN or IS_MAC) and len(owner) <= 10 and owner.isascii() and owner.isdecimal():
        value = int(owner)
        return value if value <= 0xFFFFFFFF else 0
    return 0


@dataclass(frozen=True)
class _ShellWindows:
    """Physical obstructions and local exclusion handles. Never send identities to a model."""

    hud: _Box | None = None
    controls: tuple[_Box, ...] = ()
    overlay_visible: bool = False
    handles: tuple[int, ...] = field(default=(), repr=False)

    @property
    def masks(self) -> tuple[_Box, ...]:
        return (self.hud, *self.controls) if self.hud else self.controls


class _DesktopAccessLost(RuntimeError):
    """Only fixed, non-sensitive descriptions are suitable for action feedback."""


_EDITOR_IMAGES = {
    "notepad": ("notepad.exe",),
    "sublime text": ("sublime_text.exe", "subl.exe"),
    "vscode": ("code.exe",),
    "word": ("winword.exe",),
}
# Names a person or a model may use, and the application's name on disk.
_MAC_APPS = {
    "notepad": "TextEdit", "记事本": "TextEdit", "文本编辑": "TextEdit", "notes": "Notes", "备忘录": "Notes",
    "files": "Finder", "explorer": "Finder", "file explorer": "Finder", "文件管理器": "Finder", "访达": "Finder",
    "settings": "System Settings", "设置": "System Settings", "系统设置": "System Settings",
    "terminal": "Terminal", "cmd": "Terminal", "powershell": "Terminal", "终端": "Terminal", "命令行": "Terminal",
    "calculator": "Calculator", "calc": "Calculator", "计算器": "Calculator",
    "calendar": "Calendar", "日历": "Calendar", "mail": "Mail", "邮件": "Mail", "music": "Music", "音乐": "Music",
    "chrome": "Google Chrome", "edge": "Microsoft Edge", "火狐": "Firefox",
    "vscode": "Visual Studio Code", "vs code": "Visual Studio Code", "sublime": "Sublime Text",
    "word": "Microsoft Word", "excel": "Microsoft Excel", "powerpoint": "Microsoft PowerPoint",
    "wechat": "WeChat", "微信": "WeChat",
}
_MAC_FOLDERS = {
    "desktop": "Desktop", "桌面": "Desktop", "downloads": "Downloads", "下载": "Downloads",
    "documents": "Documents", "文档": "Documents", "pictures": "Pictures", "图片": "Pictures",
    "videos": "Movies", "movies": "Movies", "视频": "Movies",
}
_SEARCH_IMAGES = {"searchhost.exe", "searchapp.exe", "searchui.exe", "startmenuexperiencehost.exe"}

if IS_WIN:
    from ctypes import wintypes

    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class MSLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("pt", wintypes.POINT),
            ("mouseData", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    WH_MOUSE_LL = 14
    LLMHF_INJECTED = 0x00000001
    LLMHF_LOWER_IL_INJECTED = 0x00000002
    WM_QUIT = 0x0012
    WM_MOUSEMOVE = 0x0200
    WM_LBUTTONDOWN = 0x0201
    WM_RBUTTONDOWN = 0x0204
    WM_MBUTTONDOWN = 0x0207
    WM_MOUSEWHEEL = 0x020A
    WM_XBUTTONDOWN = 0x020B
    WM_MOUSEHWHEEL = 0x020E
    _HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    class _GUITHREADINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD),
            ("hwndActive", wintypes.HWND), ("hwndFocus", wintypes.HWND),
            ("hwndCapture", wintypes.HWND), ("hwndMenuOwner", wintypes.HWND),
            ("hwndMoveSize", wintypes.HWND), ("hwndCaret", wintypes.HWND),
            ("rcCaret", wintypes.RECT),
        ]

    _user32 = ctypes.windll.user32
    _user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(_GUITHREADINFO)]
    _user32.GetGUIThreadInfo.restype = wintypes.BOOL
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    _user32.SendInput.restype = wintypes.UINT
    _user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    _user32.SetCursorPos.restype = wintypes.BOOL
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _user32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
    _user32.VkKeyScanW.argtypes = [wintypes.WCHAR]
    _user32.VkKeyScanW.restype = ctypes.c_short
    _user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
    _user32.MapVirtualKeyW.restype = wintypes.UINT
    _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _user32.GetAsyncKeyState.restype = ctypes.c_short
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetShellWindow.argtypes = []
    _user32.GetShellWindow.restype = wintypes.HWND
    _user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    _user32.FindWindowW.restype = wintypes.HWND
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _ENUMWINDOWSPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32.EnumWindows.argtypes = [_ENUMWINDOWSPROC, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsIconic.restype = wintypes.BOOL
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL
    _user32.BringWindowToTop.argtypes = [wintypes.HWND]
    _user32.BringWindowToTop.restype = wintypes.BOOL
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    _user32.AttachThreadInput.restype = wintypes.BOOL
    _user32.WindowFromPoint.argtypes = [wintypes.POINT]
    _user32.WindowFromPoint.restype = wintypes.HWND
    _user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetAncestor.restype = wintypes.HWND
    _user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.GetWindowLongW.restype = ctypes.c_long
    SW_RESTORE = 9
    SW_SHOW = 5
    GA_ROOT = 2
    GWL_EXSTYLE = -20
    WS_EX_TRANSPARENT = 0x00000020
    _user32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
    _user32.SetWindowsHookExW.restype = wintypes.HANDLE
    _user32.UnhookWindowsHookEx.argtypes = [wintypes.HANDLE]
    _user32.UnhookWindowsHookEx.restype = wintypes.BOOL
    _user32.CallNextHookEx.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
    _user32.CallNextHookEx.restype = ctypes.c_ssize_t
    _user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _user32.GetMessageW.restype = wintypes.BOOL
    _user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.PostThreadMessageW.restype = wintypes.BOOL
    _kernel32 = ctypes.windll.kernel32
    _kernel32.GetCurrentThreadId.argtypes = []
    _kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    _kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_MIDDLEDOWN = 0x0020
    MOUSEEVENTF_MIDDLEUP = 0x0040
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_HWHEEL = 0x1000
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_UNICODE = 0x0004

    _VK: dict[str, int] = {
        "ctrl": 0x11,
        "control": 0x11,
        "shift": 0x10,
        "alt": 0x12,
        "option": 0x12,
        "win": 0x5B,
        "cmd": 0x5B,
        "command": 0x5B,
        "super": 0x5B,
        "meta": 0x5B,
        "enter": 0x0D,
        "return": 0x0D,
        "esc": 0x1B,
        "escape": 0x1B,
        "tab": 0x09,
        "space": 0x20,
        "backspace": 0x08,
        "bksp": 0x08,
        "delete": 0x2E,
        "del": 0x2E,
        "insert": 0x2D,
        "ins": 0x2D,
        "home": 0x24,
        "end": 0x23,
        "pageup": 0x21,
        "pgup": 0x21,
        "pagedown": 0x22,
        "pgdn": 0x22,
        "up": 0x26,
        "down": 0x28,
        "left": 0x25,
        "right": 0x27,
        "capslock": 0x14,
        "printscreen": 0x2C,
        "prtsc": 0x2C,
        "minus": 0xBD,
        "-": 0xBD,
        "equal": 0xBB,
        "=": 0xBB,
        "plus": 0xBB,
        "comma": 0xBC,
        ",": 0xBC,
        "period": 0xBE,
        ".": 0xBE,
        "slash": 0xBF,
        "/": 0xBF,
        "backslash": 0xDC,
        "\\": 0xDC,
        "semicolon": 0xBA,
        ";": 0xBA,
        "quote": 0xDE,
        "'": 0xDE,
        "backquote": 0xC0,
        "`": 0xC0,
        "bracketleft": 0xDB,
        "[": 0xDB,
        "bracketright": 0xDD,
        "]": 0xDD,
        "media_play_pause": 0xB3,
        "playpause": 0xB3,
    }
    for _i in range(1, 13):
        _VK[f"f{_i}"] = 0x6F + _i

    _EXTENDED_VKS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D, 0xB3}

    def _mouse_input(flags: int, data: int = 0) -> "INPUT":
        inp = INPUT(type=0)
        inp.mi.dx = 0
        inp.mi.dy = 0
        inp.mi.mouseData = data & 0xFFFFFFFF
        inp.mi.dwFlags = flags
        inp.mi.time = 0
        inp.mi.dwExtraInfo = 0
        return inp

    def _key_input(vk: int = 0, scan: int = 0, flags: int = 0) -> "INPUT":
        if vk and not scan and not (flags & KEYEVENTF_UNICODE):
            try:
                scan = int(_user32.MapVirtualKeyW(int(vk), 0))
            except Exception:  # noqa: BLE001
                scan = 0
        inp = INPUT(type=1)
        inp.ki.wVk = vk
        inp.ki.wScan = scan
        inp.ki.dwFlags = flags
        inp.ki.time = 0
        inp.ki.dwExtraInfo = 0
        return inp

    def _send_inputs(inputs: list["INPUT"]) -> None:
        if not inputs:
            return
        arr = (INPUT * len(inputs))(*inputs)
        sent = _user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
        if sent != len(inputs):
            raise OSError(f"SendInput injected {sent}/{len(inputs)} input events")

    def _set_cursor_pos(x: int, y: int) -> None:
        result = _user32.SetCursorPos(int(x), int(y))
        if result == 0:
            raise OSError(f"SetCursorPos({int(x)}, {int(y)}) failed")


class _MouseTakeoverError(RuntimeError):
    """Raised when the physical user moves or presses the mouse during injection."""


class _TargetChangedError(RuntimeError):
    """The foreground window or the control under the pointer changed."""


def _check_dispatch(allowed: Callable[[], bool] | None) -> None:
    """A cheap task check, distinct from verifying a control on the UIA thread."""
    if allowed is not None and not allowed():
        raise _TargetChangedError("Input interrupted. Observe the current state before continuing.")


def _input_delay(seconds: float, allowed: Callable[[], bool] | None) -> None:
    if allowed is None or seconds <= .016:
        time.sleep(seconds)
        return
    deadline = time.monotonic() + seconds
    while True:
        _check_dispatch(allowed)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(.016, remaining))


class _PhysicalMouseHook:
    """Low-level Windows mouse hook distinguishing hardware input from LLMHF_INJECTED."""

    def __init__(self, move_deadzone: int = 32) -> None:
        self._deadzone = max(1, int(move_deadzone))
        self.seq = 0
        self.press_count = 0
        self.left_press_seq = 0
        self.last_pos: tuple[int, int] | None = None
        self.active = False
        self._anchor: tuple[int, int] | None = None
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._closed = False

    def start(self) -> bool:
        if not IS_WIN:
            return False
        with self._lock:
            if self._closed:
                return False
            if self._thread is not None and self._thread.is_alive():
                return self.active
            self._ready.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="openskydive-mouse-hook",
                daemon=True,
            )
            self._thread.start()
        self._ready.wait(timeout=0.5)
        return self.active

    def _run(self) -> None:
        hhook = None
        try:
            self._thread_id = int(_kernel32.GetCurrentThreadId())

            def _proc(n_code: int, w_param: int, l_param: int) -> int:
                if n_code == 0 and l_param:
                    try:
                        ms = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                        # Ignore events injected by OpenSkydive SendInput / SetCursorPos.
                        if not (int(ms.flags) & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED)):
                            pos = (int(ms.pt.x), int(ms.pt.y))
                            if w_param in (WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN, WM_XBUTTONDOWN,
                                           WM_MOUSEWHEEL, WM_MOUSEHWHEEL):
                                self.seq += 1
                                self.press_count += 1
                                self.left_press_seq = self.seq if w_param == WM_LBUTTONDOWN else 0
                                self.last_pos = pos
                                self._anchor = pos
                            elif w_param == WM_MOUSEMOVE:
                                if self._anchor is None:
                                    self._anchor = pos
                                    self.last_pos = pos
                                elif (
                                    abs(pos[0] - self._anchor[0]) >= self._deadzone
                                    or abs(pos[1] - self._anchor[1]) >= self._deadzone
                                ):
                                    self.seq += 1
                                    self.last_pos = pos
                                    self._anchor = pos
                    except Exception:  # noqa: BLE001
                        pass
                return int(_user32.CallNextHookEx(hhook, n_code, w_param, l_param))

            cb = _HOOKPROC(_proc)
            hhook = _user32.SetWindowsHookExW(WH_MOUSE_LL, cb, None, 0)
            if not hhook:
                self.active = False
                self._ready.set()
                return
            self.active = True
            self._ready.set()
            msg = wintypes.MSG()
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                pass
        except Exception:  # noqa: BLE001
            self.active = False
            self._ready.set()
        finally:
            self.active = False
            if hhook:
                try:
                    _user32.UnhookWindowsHookEx(hhook)
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
            tid = self._thread_id
        if IS_WIN and tid:
            try:
                _user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:  # noqa: BLE001
                pass


class RealRuntime(Runtime):
    mode = "real"
    supports_takeover_abort = True
    supports_dispatch_guard = True
    SUPPORTED_ACTIONS = frozenset(CANONICAL_ACTION_TYPES)
    OVERLAY_ACTIONS = frozenset({
        "annotate", "ink", "ink_move", "ink_down", "ink_up", "stroke", "hold",
        "append", "fill", "canvas", "canvas_list", "clear",
    })
    CONTROL_ACTIONS = frozenset({
        "inspect", "review", "confirm", "confirm_cancel", "stop", "hangup",
        "task_activate", "task_dismiss", "task_finish", "ask", "done", "noop",
    })

    def __init__(self) -> None:
        _enable_dpi_awareness()
        self._thread_local = threading.local()
        self._overlay: ScreenOverlay | None = None
        self._overlay_layout: Layout | None = None
        self._overlay_lock = threading.Lock()
        self._held_vks: list[int] = []
        self._held_mouse: list[str] = []
        self._implicit_shift: set[int] | None = None
        self._task_states: dict[int, dict[str, Any]] = {}
        self._linux_session = None if IS_WIN or IS_MAC else linux_session()
        # Windows metrics are read at observation time. A locked or changing
        # display should not prevent the settings UI from starting.
        self._size = (0, 0) if IS_WIN else self._detect_size()
        self._esc_stop: threading.Event | None = None
        self._mouse_hook: _PhysicalMouseHook | mac_native.PointerMonitor | None = None
        self._mouse_hook_retry = 0.0
        self._mouse_hook_lock = threading.Lock()
        self._dxcam: Any = None
        self._camera_layout: Layout | None = None
        self._dxcam_failed = False
        self._dxcam_lock = threading.Lock()
        if IS_WIN:
            from .windows_uia import WindowsControls
            self._isolated = WindowsCapture()
            self.controls = WindowsControls(self._foreground_identity, self._top_window, self._taskbar_identity,
                                            keyboard_focus=self._keyboard_focus)
        elif IS_MAC:
            from .mac_ax import MacControls
            self.controls = MacControls(self._foreground_identity_mac, self._solid_windows_mac,
                                        lambda: mac_access()["accessibility"] is True)

    # ------------------------------------------------------------------ basics
    def _detect_size(self) -> tuple[int, int]:
        if IS_WIN:
            w = int(_user32.GetSystemMetrics(0))
            h = int(_user32.GetSystemMetrics(1))
            if w <= 0 or h <= 0:
                raise DisplayUnavailable()
            return (w, h)
        if IS_MAC:
            return mac_size() or (1280, 720)
        # Do not take a screenshot to initialize the runtime. The first
        # requested Linux observation supplies the actual dimensions.
        return (1280, 720)

    @property
    def size(self) -> tuple[int, int]:
        if IS_WIN:
            self._size = self._detect_size()
        return self._size

    # ----------------------------------------------------------------- capture
    def display_layout(self) -> Layout | None:
        return current_layout() if IS_WIN else None

    async def capture(self) -> Image.Image:
        return await asyncio.to_thread(self._capture_sync)

    def _capture_sync(self) -> Image.Image:
        if IS_WIN:
            layout = self.display_layout()
            if layout is None:
                raise DisplayUnavailable()
            pid = _shell_pid()
            if pid:
                return self._capture_shell(layout, pid)
            if "OPENSKYDIVE_SHELL_PID" in os.environ:
                raise CaptureFailed()
            self._bind_capture(layout)
            image = self._capture_windows()
            if image.size != layout.size or self.display_layout() != layout:
                raise DisplayUnavailable()
            return image
        if IS_MAC:
            return self._capture_mac()
        if self._linux_session != linux_session():
            raise RuntimeError("Display session changed. Restart the client before capturing.")
        image = self._capture_linux()
        if self._linux_session != linux_session():
            raise RuntimeError("Display session changed during capture.")
        self._size = image.size
        return image

    def _capture_shell(self, layout: Layout, pid: int) -> Image.Image:
        """Keep the same exclusion boundary for models, local previews and recorders."""
        before = self._shell_windows()
        for attempt in range(3):
            image = self._isolated.grab(layout, pid, before.handles)
            after = self._shell_windows()
            if (_shell_pid() != pid or self.display_layout() != layout
                    or (image is not None and image.size != layout.size)):
                raise DisplayUnavailable()
            if (image is not None and before.handles == after.handles
                    and set(before.masks) == set(after.masks) and before.overlay_visible == after.overlay_visible):
                # The key distinguishes an isolated capture even with an empty list.
                # A visible pixel can still be covered for physical pointer input.
                image.info["_client_obstructions"] = after.masks
                return image
            before = after
            if attempt < 2:
                time.sleep(0.03)
        raise DisplayUnavailable(client_moving=True)

    @staticmethod
    def _capture_visible(hwnd: int) -> bool:
        # The tray can change affinity after startup. Eligibility for capture
        # does not imply that the desktop already contains the latest paint.
        affinity = wintypes.DWORD()
        if not _user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity)):
            return True  # No reliable proof of OS protection.
        return affinity.value == 0  # WDA_NONE

    def _shell_windows(self, *, include_protected_hud: bool = False) -> _ShellWindows:
        """Filter only the launching shell, including non-foreground or localized windows."""
        pid = _shell_pid()
        if not pid:
            return _ShellWindows()
        if not IS_WIN:
            return self._shell_windows_mac(pid, include_protected_hud)
        width, height = self.size
        controls: list[_Box] = []
        handles: list[int] = []
        hud = None
        overlay_visible = False

        def inspect(hwnd: int, _lparam: int) -> bool:
            nonlocal hud, overlay_visible
            try:
                if (not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd)
                        or self._window_identity(hwnd)[1] != pid):
                    return True
                # Include every visible shell window, even the click-through renderer,
                # private dialogs and windows outside the primary display. Titles and
                # affinity affect local obstruction checks only.
                handles.append(hwnd)
                title = self._window_title_win(hwnd)
                if not (include_protected_hud and title == "OpenSkydive HUD") and not self._capture_visible(hwnd):
                    return True
                if title == "OpenSkydive Overlay":
                    overlay_visible = True
                    return True
                rect = wintypes.RECT()
                if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                    return False
                left, top = max(0, rect.left), max(0, rect.top)
                right, bottom = min(width, rect.right), min(height, rect.bottom)
                if left < right and top < bottom:
                    box = (left, top, right, bottom)
                    if title == "OpenSkydive HUD" and hud is None:
                        hud = box
                    else:
                        controls.append(box)
                return True
            except Exception:
                # ctypes callbacks cannot propagate exceptions to their caller.
                return False

        if not _user32.EnumWindows(_ENUMWINDOWSPROC(inspect), 0):
            raise DisplayUnavailable()
        return _ShellWindows(hud, tuple(controls), overlay_visible, tuple(sorted(handles)))

    def hud_bounds(self, *, for_input: bool = False) -> _Box | None:
        return self._shell_windows(include_protected_hud=for_input).hud

    def _shell_receives_pointer(self, x: int, y: int, pid: int) -> bool:
        """A window omitted from the screenshot can still receive physical input."""
        hwnd, owner = self._window_identity(self._top_window(x, y))
        if not hwnd or not owner:
            return True
        if owner != pid:
            return False
        return (self._window_title_win(hwnd) != "OpenSkydive Overlay"
                or not (_user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TRANSPARENT))

    def input_obscured(self, action: Action, frame: Image.Image | None = None) -> bool:
        if not getattr(self, "safety_guards_enabled", True):
            return False
        anchor = mark_anchor(action)
        if anchor is None and action.type not in {
            "click", "right_click", "double_click", "middle_click",
            "mouse_down", "mouse_up", "drag", "move", "scroll",
        }:
            return False
        points: list[tuple[int | float | None, int | float | None]] = [anchor] if anchor else [
            (action.x, action.y),
            (action.to_x, action.to_y),
        ]
        if action.path:
            for pt in action.path:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    points.append((pt[0], pt[1]))
        info = frame.info if frame is not None else {}
        recorded = info.get("_client_obstructions", info.get("_client_masks", ()))
        try:
            current = self._shell_windows().masks
        except DisplayUnavailable:
            return True
        masks = (*recorded, *current)
        pid = _shell_pid() if anchor is None else 0
        if pid and action.x is None and action.type in {"scroll", "mouse_down", "move"}:
            cursor = self.cursor_pos()
            if cursor is None:
                return True
            x, y = cursor
            if action.type == "move" and action.dx is not None and action.dy is not None:
                width, height = self.size
                x = max(0, min(width - 1, x + int(action.dx)))
                y = max(0, min(height - 1, y + int(action.dy)))
            points.append((x, y))
        if pid and not IS_WIN and self._shell_covers_mac(points):
            return True
        for x, y in points:
            if x is None or y is None:
                continue
            if any(left <= x < right and top <= y < bottom for left, top, right, bottom in masks):
                return True
            if pid and IS_WIN and self._shell_receives_pointer(int(x), int(y), pid):
                return True
        return False

    def _bind_capture(self, layout: Layout) -> None:
        # A cached output can retain the old primary even if its size matches.
        local = self._thread_local
        if getattr(local, "layout", None) != layout:
            previous = getattr(local, "mss", None)
            local.layout = layout
            local.mss = None
            if previous is not None:
                previous.close()
        with self._dxcam_lock:
            if self._camera_layout is not None and self._camera_layout != layout:
                # An output-indexed camera may be cached by the library too.
                # Keep using primary-coordinate capture until runtime restart.
                self._dxcam_failed = True
                cam, self._dxcam = self._dxcam, None
                if cam is not None:
                    cam.release()
            self._camera_layout = layout

    def _capture_windows_dxgi(self) -> Image.Image | None:
        # Guard against unit tests constructing RealRuntime via object.__new__ to test mss decoding.
        dxcam_lock = getattr(self, "_dxcam_lock", None)
        if dxcam_lock is None or getattr(self, "_dxcam_failed", False):
            return None
        backend = (os.environ.get("OPENSKYDIVE_CAPTURE_BACKEND") or "auto").strip().lower()
        if backend not in {"auto", "dxgi", "dxcam"}:
            return None
        with dxcam_lock:
            if self._dxcam_failed:
                return None
            try:
                if self._dxcam is None:
                    import dxcam  # type: ignore

                    cam = dxcam.create(output_color="BGRA", processor_backend="numpy")
                    if cam is None:
                        self._dxcam_failed = True
                        return None
                    self._dxcam = cam
                frame = self._dxcam.grab(new_frame_only=False)
                if frame is None:
                    return None
                h, w = int(frame.shape[0]), int(frame.shape[1])
                # "BGRX" -> "RGB" unpacks into a freshly allocated RGB image buffer (no extra .copy() needed).
                return Image.frombuffer("RGB", (w, h), frame, "raw", "BGRX", 0, 1)
            except Exception:  # noqa: BLE001
                # Fall back cleanly to mss on unsupported displays, UAC/secure desktop, or missing dxcam.
                cam = self._dxcam
                self._dxcam = None
                if cam is not None:
                    try:
                        cam.release()
                    except Exception:  # noqa: BLE001
                        pass
                self._dxcam_failed = True
                return None

    def _capture_windows(self) -> Image.Image:
        # Raw desktop capture is only available to a standalone runtime.
        if "OPENSKYDIVE_SHELL_PID" in os.environ:
            raise CaptureFailed()
        # The Win32 input origin and the overlay are bound to the primary
        # monitor. DXGI output zero and the first enumerated MSS display can
        # both be secondary monitors, including ones at negative origins.
        size = self.size if hasattr(self, "_size") else None
        multiple = IS_WIN and _user32.GetSystemMetrics(80) > 1  # SM_CMONITORS
        img = None if multiple else self._capture_windows_dxgi()
        if img is not None and img.size == size:
            return img
        try:
            import mss  # type: ignore

            mss_obj = getattr(self._thread_local, "mss", None)
            if mss_obj is None:
                mss_obj = mss.mss()
                self._thread_local.mss = mss_obj
            mon = ({"left": 0, "top": 0, "width": size[0], "height": size[1]}
                   if size else mss_obj.monitors[0])
            shot = mss_obj.grab(mon)
            # Let Pillow unpack BGRX directly from the buffer without a 33 MB bytes() copy.
            bgra = getattr(shot, "bgra", None)
            if isinstance(bgra, (bytes, bytearray, memoryview)):
                return Image.frombuffer("RGB", shot.size, bgra, "raw", "BGRX", 0, 1)
            return Image.frombytes("RGB", shot.size, shot.rgb)
        except Exception:  # noqa: BLE001
            return ImageGrab.grab().convert("RGB")

    def _capture_mac(self) -> Image.Image:
        if not mac_capture():
            raise RuntimeError("Screen Recording permission is missing or unavailable.")
        logical = mac_size()
        if not logical:
            raise RuntimeError("Cannot verify the main display dimensions.")
        if getattr(self, "_grabber", None) is None:
            self._grabber = mac_native.ScreenGrabber()
        image = self._grabber.grab(logical, _shell_pid())
        self._shell_in_frame = image is None
        if image is None:
            image = self._screencapture_mac(logical)
        if not mac_capture() or logical != mac_size():
            raise RuntimeError("The screen or capture permission changed during observation.")
        self._size = logical
        return image

    def _screencapture_mac(self, logical: tuple[int, int]) -> Image.Image:
        """The command line tool cannot leave the client out, so hide its windows in the image."""
        before = self._shell_windows()
        fd, path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            subprocess.run(["screencapture", "-m", "-x", "-t", "jpg", path], check=True, timeout=10, capture_output=True)
            with Image.open(path) as im:
                img = im.convert("RGB")
        except FileNotFoundError as exc:
            raise RuntimeError("screencapture not found — real capture is unavailable on this host.") from exc
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if img.size != logical:
            # Reject composite displays or a mismatched aspect ratio.
            scale = img.width / logical[0]
            if not (1 <= scale <= 3 and abs(img.height - logical[1] * scale) <= 1):
                raise RuntimeError("The screenshot does not match the main display.")
            img = img.resize(logical, Image.Resampling.LANCZOS)
        after = self._shell_windows()
        if before.overlay_visible or after.overlay_visible:
            img.info["_client_overlay_visible"] = True
        regions = tuple(dict.fromkeys((*before.masks, *after.masks)))
        for box in regions:
            img.paste((40, 40, 40), box)
        if regions:
            img.info["_client_masks"] = regions
        return img

    def _solid_windows_mac(self) -> list[mac_native.Window]:
        """Windows that can take a click. The Dock and the client's annotations span the
        whole display and let clicks through."""
        display = (0, 0, *self.size)
        return [w for w in mac_native.windows() if w.box != display and w.name != "OpenSkydive Overlay"]

    def _shell_windows_mac(self, pid: int, include_hud: bool) -> _ShellWindows:
        """The usual capture leaves the client out, so its windows then concern only pointer input."""
        in_frame = getattr(self, "_shell_in_frame", False)
        if not (include_hud or in_frame):
            return _ShellWindows()
        width, height = self.size
        hud, controls = None, []
        solid = self._solid_windows_mac()
        for window in solid:
            box = (max(0, window.box[0]), max(0, window.box[1]), min(width, window.box[2]), min(height, window.box[3]))
            if window.pid != pid or box[0] >= box[2] or box[1] >= box[3]:
                continue
            if window.name == "OpenSkydive HUD" and hud is None:
                hud = box
            elif in_frame:
                controls.append(box)
        overlay = in_frame and any(w.pid == pid and w not in solid for w in mac_native.windows())
        return _ShellWindows(hud, tuple(controls), overlay)

    def _shell_covers_mac(self, points: list[tuple[int | float | None, int | float | None]]) -> bool:
        pid = _shell_pid()
        points = [(x, y) for x, y in points if x is not None and y is not None]
        if not pid or not points:
            return False
        solid = self._solid_windows_mac()
        return any(next((w.pid for w in solid if w.contains(x, y)), 0) == pid for x, y in points)

    def _linux_environment(self, *, capture: bool = False) -> dict[str, str]:
        # Check the very copy passed to the child. An environment change
        # after a preflight must never redirect a helper to a different display.
        env = os.environ.copy()
        session = linux_session(env)
        if session != self._linux_session or (not capture and session.kind != "x11"):
            raise _DesktopAccessLost("Display session changed. Restart the client before continuing.")
        if capture:
            env["GDK_BACKEND"] = session.kind
            env.pop("DISPLAY" if session.kind == "wayland" else "WAYLAND_DISPLAY", None)
        return env

    def _capture_linux(self) -> Image.Image:
        errors: list[str] = []
        tools = self._linux_session.capture_tools
        if not tools:
            raise RuntimeError("Cannot identify an X11 or Wayland display session.")
        grim = shutil.which("grim") if "grim" in tools else None
        if grim:
            env = self._linux_environment(capture=True)
            try:
                data = subprocess.check_output([grim, "-t", "png", "-"], timeout=10,
                                               stderr=subprocess.DEVNULL, env=env)
                with Image.open(BytesIO(data)) as im:
                    return im.convert("RGB")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"grim: {type(exc).__name__}")
        for tool, args in (
            ("gnome-screenshot", ["-f"]),
            ("scrot", ["--overwrite"]),
            ("import", ["-window", "root", "jpg:-"]),
        ):
            if tool not in tools:
                continue
            exe = shutil.which(tool)
            if not exe:
                continue
            env = self._linux_environment(capture=True)
            tmp: str | None = None
            try:
                if tool == "import":
                    data = subprocess.check_output([exe, "-window", "root", "jpg:-"], timeout=10,
                                                   stderr=subprocess.DEVNULL, env=env)
                    with Image.open(BytesIO(data)) as im:
                        return im.convert("RGB")
                fd, tmp = tempfile.mkstemp(suffix=".jpg")
                os.close(fd)
                subprocess.run([exe, *args, tmp], check=True, timeout=10, capture_output=True, env=env)
                with Image.open(tmp) as im:
                    return im.convert("RGB")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{tool}: {type(exc).__name__}")
            finally:
                if tmp:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
        raise RuntimeError(
            f"Screen capture unavailable for {self._linux_session.kind}. Check permissions and {', '.join(tools)}."
            + (f" Tried: {'; '.join(errors)}" if errors else "")
        )

    # ----------------------------------------------------------------- execute
    async def execute(
        self,
        action: Action,
        *,
        cursor_speed: int = 1800,
        annotate_ttl_ms: int = 4000,
        takeover_guard: bool = False,
        target_guard: Callable[[], bool] | None = None,
        document_range: NotepadRange | None = None,
        dispatch_guard: Callable[[], bool] | None = None,
    ) -> ActionResult:
        args = (action, cursor_speed, annotate_ttl_ms, takeover_guard, target_guard, document_range)
        if (action.type == "wait" or action.type in self.OVERLAY_ACTIONS
                or (action.type in self.CONTROL_ACTIONS and action.type not in {"stop", "hangup"})):
            return await asyncio.to_thread(self._execute_sync, *args)

        async with self._input_lock():
            return await self._input_worker(
                lambda allowed: self._execute_sync(*args, dispatch_guard=allowed), dispatch_guard,
            )

    def _input_lock(self) -> asyncio.Lock:
        if not hasattr(self, "_dispatch_lock"):
            self._dispatch_lock = asyncio.Lock()
        return self._dispatch_lock

    def held_inputs(self) -> tuple[tuple[str, ...], bool]:
        if IS_WIN:
            keys, buttons = self._held_state()
            # An ordinary key is sufficient to exclude a compound gesture.
            modifiers = {0x10: "shift", 0x11: "ctrl", 0x12: "alt", 0x5B: "meta"}
            return tuple(modifiers.get(vk, "main") for vk in keys), bool(buttons)
        holds = self._unix_holds()
        return (tuple(k for device, k in holds if device.endswith("key")),
                any(not device.endswith("key") for device, _ in holds))

    async def release_inputs(self) -> None:
        async with self._input_lock():
            if IS_WIN and any(self._held_state()):
                await self._input_worker(lambda _: self._release_win_inputs(), None)
            elif not IS_WIN and self._unix_holds():
                await self._input_worker(lambda _: self._release_unix(), None)

    @staticmethod
    async def _input_worker(run: Callable[[Callable[[], bool]], ActionResult],
                            dispatch_guard: Callable[[], bool] | None) -> ActionResult:
        # Cancelling the asyncio waiter alone leaves its input thread running.
        withdrawn = threading.Event()

        def allowed() -> bool:
            return not withdrawn.is_set() and (dispatch_guard is None or dispatch_guard())

        worker = asyncio.create_task(asyncio.to_thread(run, allowed))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            withdrawn.set()
            # A press may have reached the OS. Drain its paired release before
            # another task is allowed to use the same input device.
            drained = asyncio.gather(worker, return_exceptions=True)
            while not drained.done():
                try:
                    await asyncio.shield(drained)
                except asyncio.CancelledError:
                    continue
            raise

    def _execute_sync(
        self,
        action: Action,
        cursor_speed: int,
        annotate_ttl_ms: int,
        takeover_guard: bool = False,
        target_guard: Callable[[], bool] | None = None,
        document_range: NotepadRange | None = None,
        dispatch_guard: Callable[[], bool] | None = None,
    ) -> ActionResult:
        t = action.type
        if t == "wait":
            return self._wait_action(action)
        if t in self.OVERLAY_ACTIONS:
            return self._overlay_apply(action, annotate_ttl_ms)
        if t == "release":
            result = self._release_win_inputs() if IS_WIN else self._release_unix()
            if getattr(self, "_overlay", None) is not None:
                self._overlay_apply(action, annotate_ttl_ms)
            return result
        if t in self.CONTROL_ACTIONS:
            return self._execute_control(action)
        if IS_WIN:
            return self._execute_windows(action, cursor_speed, takeover_guard=takeover_guard,
                                         target_guard=target_guard, document_range=document_range,
                                         dispatch_guard=dispatch_guard)
        if IS_MAC:
            return self._execute_mac(action, cursor_speed, takeover_guard=takeover_guard,
                                     target_guard=target_guard, dispatch_guard=dispatch_guard)
        return self._execute_linux(action, cursor_speed, dispatch_guard=dispatch_guard)

    def _wait_action(self, action: Action) -> ActionResult:
        if action.until_monotonic is not None:
            clock = getattr(time, "monotonic", None)
            if clock is None:
                return ActionResult(False, "unsupported_action: monotonic clock unavailable", code="unsupported_action")
            remaining = float(action.until_monotonic) - float(clock())
            if remaining > 0:
                time.sleep(remaining)
            return ActionResult(True, f"Waited until monotonic {action.until_monotonic:.3f}.")
        ms = int(action.duration_ms or 0)
        if ms > 0:
            time.sleep(ms / 1000.0)
        return ActionResult(True, f"Waited {ms} ms.")

    def _overlay_apply(self, action: Action, annotate_ttl_ms: int) -> ActionResult:
        overlay = self._get_overlay()
        if overlay is None or not overlay.available:
            return ActionResult(False, "Desktop overlay is unavailable.", code="unsupported_action")
        ttl = action.ttl_ms or annotate_ttl_ms
        try:
            apply = getattr(overlay, "apply", None)
            if apply is not None:
                result = apply(action, ttl_ms=ttl)
                if not result.ok:
                    return ActionResult(False, result.detail, code="invalid_action")
                return ActionResult(True, result.detail or f"Applied overlay action {action.type}.")
            if action.type == "annotate":
                overlay.show(action.to_dict(), ttl)
                return ActionResult(True, f"Drew {action.shape} annotation on screen.")
            if action.type == "clear":
                overlay.clear()
                return ActionResult(True, "Cleared annotations.")
            return ActionResult(False, f"Overlay action '{action.type}' is unavailable.", code="unsupported_action")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"{type(exc).__name__}: {exc}", code="invalid_action")

    def _execute_control(self, action: Action) -> ActionResult:
        t = action.type
        if t == "inspect":
            return ActionResult(True, "Fresh inspection requested.")
        if t in {"confirm", "review"}:
            return ActionResult(
                False,
                f"{t} requires client-side approval; it cannot approve itself.",
                code="confirmation_required",
            )
        if t == "confirm_cancel":
            return ActionResult(True, "Cancelled any pending confirmation.")
        if t in {"stop", "hangup"}:
            if IS_WIN:
                self._release_win_inputs()
            else:
                self._release_unix()
            if getattr(self, "_overlay", None) is not None:
                self._overlay_apply(Action(type="release"), 0)
            return ActionResult(True, f"{t} requested.")
        if t in {"task_activate", "task_dismiss", "task_finish"}:
            states = getattr(self, "_task_states", None)
            if states is None:
                states = self._task_states = {}
            tid = int(action.task_id or 0)
            if tid <= 0:
                return ActionResult(False, "task_id must be positive.", code="invalid_action")
            if t == "task_activate":
                states.setdefault(tid, {})["state"] = "active"
                return ActionResult(True, f"Activated task {tid}.")
            if t == "task_dismiss":
                states[tid] = {"state": "dismissed"}
                return ActionResult(True, f"Dismissed task {tid}.")
            states.setdefault(tid, {})["state"] = "finished"
            if action.text is not None:
                states[tid]["summary"] = action.text
            return ActionResult(True, f"Finished task {tid}.")
        return ActionResult(True, f"Recorded {t}.")

    def _held_state(self) -> tuple[list[int], list[str]]:
        if not hasattr(self, "_held_vks"):
            self._held_vks = []
        if not hasattr(self, "_held_mouse"):
            self._held_mouse = []
        return self._held_vks, self._held_mouse

    def _win_button_flags(self, button: str | None) -> tuple[int, int]:
        if button == "right":
            return MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        if button == "middle":
            return MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        return MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

    def _win_button_down(self, button: str, allowed: Callable[[], bool] | None) -> None:
        _, held = self._held_state()
        if button in held:
            raise ValueError("Mouse button is already held.")
        down, _ = self._win_button_flags(button)
        _check_dispatch(allowed)
        _send_inputs([_mouse_input(down)])
        held.append(button)

    def _win_button_up(self, button: str) -> None:
        _, held = self._held_state()
        if button in held:
            _, up = self._win_button_flags(button)
            _send_inputs([_mouse_input(up)])
            held.remove(button)

    def _release_win_inputs(self) -> ActionResult:
        _, buttons = self._held_state()
        failed = None
        for button in reversed(buttons.copy()):
            try:
                self._win_button_up(button)
            except Exception as exc:
                failed = failed or exc
        try:
            self._win_key_up()
        except Exception as exc:
            failed = failed or exc
        if failed is not None:
            raise failed
        return ActionResult(True, "Released held inputs.")

    def _win_key_down(self, combo: str, dispatch_guard: Callable[[], bool] | None = None) -> list[int]:
        held, _ = self._held_state()
        vks = [self._resolve_vk(tok.strip()) for tok in combo.replace(" ", "+").split("+") if tok.strip()]
        pressed: list[int] = []

        def press(vk: int) -> None:
            flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
            _check_dispatch(dispatch_guard)
            _send_inputs([_key_input(vk=vk, flags=flags)])
            held.append(vk)
            pressed.append(vk)

        try:
            for vk, needs_shift in vks:
                if vk in held:
                    continue
                if needs_shift and 0x10 not in held:
                    press(0x10)
                    self._implicit_shift = set()
                    time.sleep(0.008)
                press(vk)
                if needs_shift and getattr(self, "_implicit_shift", None) is not None:
                    self._implicit_shift.add(vk)
                time.sleep(0.012)
                _check_dispatch(dispatch_guard)
        except Exception:
            self._release_win_keys(pressed)
            raise
        return pressed

    def _win_key_up(self, combo: str | None = None) -> None:
        held, _ = self._held_state()
        targets = ([self._resolve_vk(tok.strip())[0] for tok in combo.replace(" ", "+").split("+") if tok.strip()]
                   if combo else held.copy())
        self._release_win_keys(targets)

    def _release_win_keys(self, targets: list[int]) -> None:
        """Remove each key only after SendInput acknowledges the matching up."""
        held, _ = self._held_state()
        auto = getattr(self, "_implicit_shift", None)
        if auto and auto.issubset(targets) and 0x10 not in targets:
            targets = [0x10, *targets]
        failed = None
        for vk in reversed(targets):
            if vk not in held:
                continue
            flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
            try:
                _send_inputs([_key_input(vk=vk, flags=flags | KEYEVENTF_KEYUP)])
            except Exception as exc:
                failed = failed or exc
                continue
            held.remove(vk)
            if vk == 0x10:
                self._implicit_shift = None
            elif auto is not None:
                auto.discard(vk)
            time.sleep(0.008)
        if failed is not None:
            raise failed

    # ---------------------------------------------------------- Windows input
    def _cursor_pos_win(self) -> tuple[int, int] | None:
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return None

    def _mouse_button_down_win(self) -> bool:
        fn = getattr(_user32, "GetAsyncKeyState", None)
        if fn is None:
            return False
        # GetAsyncKeyState also reports our own injected presses. The physical
        # hook still detects a new user press, even on the same button.
        _, held = self._held_state()
        for vk, button in ((0x01, "left"), (0x02, "right"), (0x04, "middle"), (0x05, "x1"), (0x06, "x2")):
            if button in held:
                continue
            try:
                if int(fn(vk)) & 0x8000:
                    return True
            except Exception:  # noqa: BLE001
                return False
        return False

    def user_typing_win(self) -> bool:
        """Return True if a physical keyboard key is held, ignoring Windows gamepad VK states (0xC3..0xDA)."""
        fn = getattr(_user32, "GetAsyncKeyState", None)
        if fn is None:
            return False
        for vk in range(0x08, 0xDF):
            if 0xC3 <= vk <= 0xDA:
                # VK_GAMEPAD_A .. VK_GAMEPAD_RIGHT_THUMBSTICK_LEFT: avoid controller drift false positives.
                continue
            try:
                if int(fn(vk)) & 0x8000:
                    return True
            except Exception:  # noqa: BLE001
                return False
        return False

    def cursor_pos(self) -> tuple[int, int] | None:
        if IS_WIN:
            return self._cursor_pos_win()
        return mac_native.cursor() if IS_MAC else None

    def mouse_button_down(self) -> bool:
        if IS_WIN:
            return self._mouse_button_down_win()
        # The system also reports a button that this runtime is holding.
        return IS_MAC and not self.held_inputs()[1] and mac_native.button_down()

    def _pointer_monitor_mac(self) -> mac_native.PointerMonitor | None:
        lock = getattr(self, "_mouse_hook_lock", None)
        if lock is None:
            return None
        with lock:
            hook = self._mouse_hook
            if (hook is None or not hook.active) and time.monotonic() >= self._mouse_hook_retry:
                # The user can grant access while the client is running.
                self._mouse_hook_retry = time.monotonic() + 3.0
                if mac_access()["accessibility"]:
                    fresh = mac_native.PointerMonitor()
                    fresh.seq = hook.seq if hook is not None else 0
                    fresh.start()
                    self._mouse_hook = hook = fresh
            return hook

    def physical_mouse_seq(self) -> int:
        if IS_MAC:
            monitor = self._pointer_monitor_mac()
            return monitor.seq if monitor is not None and monitor.active else 0
        if not IS_WIN:
            return 0
        # Guard against tests constructing RealRuntime via object.__new__ or patching _user32.
        lock = getattr(self, "_mouse_hook_lock", None)
        if lock is None or not hasattr(_user32, "SetWindowsHookExW"):
            return 0
        hook = getattr(self, "_mouse_hook", None)
        if hook is None:
            with lock:
                hook = getattr(self, "_mouse_hook", None)
                if hook is None:
                    hook = _PhysicalMouseHook()
                    hook.start()
                    self._mouse_hook = hook
        return int(hook.seq) if hook.active else 0

    def pointer_press_count(self) -> int | None:
        hook = self._mouse_hook
        return hook.press_count if hook and hook.active else None

    def approval_click_seq(self, previous_presses: int) -> int | None:
        """A renderer flag cannot by itself turn a physical takeover into an approval."""
        hook = self._mouse_hook
        if not hook or not hook.active or not hook.last_pos:
            return None
        seq = hook.seq
        if not seq or hook.left_press_seq != seq or hook.press_count != previous_presses + 1:
            return None
        # The confirmation stays visible until the server acknowledges it. An
        # independently launched daemon has no shell identity and falls back to pause.
        if IS_MAC:
            on_shell = self._shell_covers_mac([hook.last_pos])
        else:
            _, pid = self._window_identity(self._top_window(*hook.last_pos))
            on_shell = bool(pid) and str(pid) == os.environ.get("OPENSKYDIVE_SHELL_PID")
        if not on_shell or self.mouse_button_down():
            return None
        return seq if hook.active and hook.seq == seq else None

    def foreground_window_id(self) -> int | None:
        if IS_WIN:
            return int(_user32.GetForegroundWindow() or 0)
        if IS_MAC:
            window = self._foreground_identity_mac()
            return window[0] if window else None
        return None

    @staticmethod
    def _foreground_identity_mac() -> tuple[int, int] | None:
        front = mac_native.foreground()
        # An application without a window still receives keys. Identify it by its process.
        return (front.window or -front.pid, front.pid) if front.pid else None

    def set_shell_focus(self, focused: bool, *, hand_off: bool = False) -> None:
        self._shell_focused = focused
        if hand_off and IS_MAC and _shell_pid() and mac_native.focus_pid() == _shell_pid():
            # Hiding Settings leaves the client active without a window. Windows would
            # continue with the next window, so do the same here.
            others = [w for w in mac_native.windows(desktop=True) if w.pid != _shell_pid()]
            pid = next((w.pid for w in others if w.layer == 0), 0) or next(
                (w.pid for w in others if mac_native.app_name(w.pid) == "Finder"), 0)
            if pid:
                self._activate_mac(pid)

    @staticmethod
    def _activate_mac(pid: int) -> bool:
        if not mac_native.activate(pid):
            return False
        for _ in range(12):
            if mac_native.focus_pid() == pid:
                return True
            time.sleep(0.02)
        return False

    def _shell_has_keyboard_mac(self, pid: int) -> bool:
        # The orb takes keys without becoming the active application, so it reports that itself.
        return bool(_shell_pid()) and (pid == _shell_pid() or getattr(self, "_shell_focused", False))

    @staticmethod
    def _title_mac(front: mac_native.Foreground) -> str:
        from ..client.documents import client_settings_visible

        # Many applications show only a file name. The caller discards this path and stops.
        path = unquote(urlsplit(front.document).path) if front.document else ""
        if client_settings_visible(path):
            return path
        # Windows captions usually end with the application's name. Local checks rely on it.
        name = mac_native.app_name(front.pid)
        if not front.title or not name or name.casefold() in front.title.casefold():
            return front.title or name
        return f"{front.title} — {name}"

    def foreground_bounds(self) -> tuple[int, int, int, int] | None:
        """Physical pixels on the captured primary monitor. An uncertain window uses the full screen."""
        if IS_MAC:
            return mac_native.foreground().box
        if not IS_WIN:
            return None
        hwnd = self.foreground_window_id()
        rect = wintypes.RECT()
        if not hwnd or not _user32.GetWindowRect(hwnd, ctypes.byref(rect)) or self.foreground_window_id() != hwnd:
            return None
        return rect.left, rect.top, rect.right, rect.bottom

    def capture_foreground(self) -> tuple[str, bool | None]:
        if IS_MAC and _shell_pid():
            front = mac_native.foreground()
            return self._title_mac(front), self._shell_has_keyboard_mac(front.pid) if front.pid else None
        shell_pid = os.environ.get("OPENSKYDIVE_SHELL_PID", "")
        if not IS_WIN or not shell_pid.isdecimal() or not int(shell_pid):
            return super().capture_foreground()
        # Read the caption and owner from the same HWND even during a focus change.
        hwnd, pid = self._foreground_identity()
        return self._window_title_win(hwnd), str(pid) == shell_pid if pid else None

    def restore_window_focus(self, hwnd: int) -> bool:
        """Hand focus back to *hwnd* only if OpenSkydive's own HUD currently owns foreground."""
        if IS_MAC:
            return self._restore_focus_mac(hwnd)
        if not IS_WIN or not isinstance(hwnd, int) or hwnd <= 0:
            return False
        _, owned = self.capture_foreground()
        if owned is not True:
            return False
        try:
            fg = _user32.GetForegroundWindow()
            if fg == hwnd or not _user32.IsWindowVisible(hwnd):
                return fg == hwnd
            cur_tid = int(_kernel32.GetCurrentThreadId())
            fg_tid = int(_user32.GetWindowThreadProcessId(fg, None)) if fg else 0
            tgt_tid = int(_user32.GetWindowThreadProcessId(hwnd, None))
            attached_fg = bool(fg_tid and fg_tid != cur_tid and _user32.AttachThreadInput(cur_tid, fg_tid, True))
            attached_tgt = bool(tgt_tid and tgt_tid != cur_tid and _user32.AttachThreadInput(cur_tid, tgt_tid, True))
            try:
                _user32.BringWindowToTop(hwnd)
                _user32.SetForegroundWindow(hwnd)
            finally:
                if attached_tgt:
                    _user32.AttachThreadInput(cur_tid, tgt_tid, False)
                if attached_fg:
                    _user32.AttachThreadInput(cur_tid, fg_tid, False)
            time.sleep(0.03)
            return int(_user32.GetForegroundWindow() or 0) == hwnd
        except Exception:  # noqa: BLE001
            return False

    def _restore_focus_mac(self, window: int) -> bool:
        if self.capture_foreground()[1] is not True:
            return False
        pid = next((w.pid for w in mac_native.windows() if w.id == window), 0)
        return bool(pid) and self._activate_mac(pid)

    def foreground_window_title(self) -> str:
        if IS_MAC:
            return self._title_mac(mac_native.foreground())
        if IS_WIN:
            try:
                hwnd = _user32.GetForegroundWindow()
                length = _user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    _user32.GetWindowTextW(hwnd, buf, length + 1)
                    return str(buf.value)
            except Exception:  # noqa: BLE001
                return ""
        return ""

    def _check_cursor_takeover_win(
        self,
        expected: tuple[int, int] | None,
        *,
        threshold: int = 12,
        start_phys_seq: int | None = None,
    ) -> None:
        if start_phys_seq is not None and start_phys_seq >= 0:
            cur_seq = self.physical_mouse_seq()
            if cur_seq > start_phys_seq:
                raise _MouseTakeoverError("Mouse takeover detected (physical mouse input).")
        if self._mouse_button_down_win():
            raise _MouseTakeoverError("Mouse takeover detected (physical mouse button held).")
        if expected is None:
            return
        actual = self._cursor_pos_win()
        if actual is not None and (
            abs(actual[0] - expected[0]) > threshold or abs(actual[1] - expected[1]) > threshold
        ):
            raise _MouseTakeoverError("Mouse takeover detected during cursor movement.")

    def _move_to_win(
        self,
        x: int,
        y: int,
        speed: int,
        *,
        takeover_guard: bool = False,
        takeover_threshold: int = 12,
        dispatch_guard: Callable[[], bool] | None = None,
    ) -> None:
        def move(px: int, py: int) -> None:
            _check_dispatch(dispatch_guard)
            _set_cursor_pos(px, py)

        x, y = int(x), int(y)
        start_seq = self.physical_mouse_seq() if takeover_guard else None
        if takeover_guard:
            self._check_cursor_takeover_win(
                None,
                threshold=takeover_threshold,
                start_phys_seq=start_seq,
            )
        if speed <= 0:
            move(x, y)
            return
        cur = self._cursor_pos_win()
        if cur is None:
            move(x, y)
            return
        dx, dy = x - cur[0], y - cur[1]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < 2:
            move(x, y)
            return
        duration = max(0.02, min(0.45, dist / float(speed)))
        steps = max(1, min(60, int(duration / 0.008)))
        expected = cur
        for i in range(1, steps + 1):
            frac = i / steps
            tx = int(round(cur[0] + dx * frac))
            ty = int(round(cur[1] + dy * frac))
            move(tx, ty)
            expected = (tx, ty)
            time.sleep(duration / steps)
            if takeover_guard:
                self._check_cursor_takeover_win(
                    expected,
                    threshold=takeover_threshold,
                    start_phys_seq=start_seq,
                )
        if takeover_guard:
            self._check_cursor_takeover_win(
                expected,
                threshold=takeover_threshold,
                start_phys_seq=start_seq,
            )
        move(x, y)

    def _window_title_win(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        try:
            length = int(_user32.GetWindowTextLengthW(hwnd))
            if length <= 0:
                return ""
            buf = ctypes.create_unicode_buffer(length + 1)
            _user32.GetWindowTextW(hwnd, buf, length + 1)
            return buf.value
        except Exception:  # noqa: BLE001
            return ""

    def _focus_window_win(self, query_variants: list[str], *,
                          dispatch_guard: Callable[[], bool] | None = None,
                          candidate_guard: Callable[[int], bool] | None = None) -> str | None:
        """Find a visible top-level window matching *query_variants* and bring it to foreground."""
        if not IS_WIN or not query_variants:
            return None
        needles = [q.strip().lower() for q in query_variants if q and q.strip()]
        if not needles:
            return None
        matches: list[tuple[int, int, str]] = []

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            try:
                if not _user32.IsWindowVisible(hwnd):
                    return True
                title = self._window_title_win(hwnd).strip()
                if not title:
                    return True
                t_low = title.lower()
                if "openskydive" in t_low:
                    return True
                for n in needles:
                    if t_low == n:
                        matches.append((100, int(hwnd), title))
                        return False
                    if n in t_low:
                        score = 80 - min(40, abs(len(t_low) - len(n)))
                        matches.append((score, int(hwnd), title))
                        break
            except Exception:  # noqa: BLE001
                pass
            return True

        try:
            _user32.EnumWindows(_ENUMWINDOWSPROC(_enum_cb), 0)
        except Exception:  # noqa: BLE001
            return None
        if not matches:
            return None
        matches.sort(key=lambda item: item[0], reverse=True)
        _, hwnd, title = matches[0]
        try:
            if candidate_guard and (len(matches) != 1 or not candidate_guard(hwnd)):
                return None
            fg = _user32.GetForegroundWindow()
            cur_tid = int(_kernel32.GetCurrentThreadId())
            fg_tid = int(_user32.GetWindowThreadProcessId(fg, None)) if fg else 0
            tgt_tid = int(_user32.GetWindowThreadProcessId(hwnd, None))
            _check_dispatch(dispatch_guard)
            attached_fg = bool(fg_tid and fg_tid != cur_tid and _user32.AttachThreadInput(cur_tid, fg_tid, True))
            attached_tgt = bool(tgt_tid and tgt_tid != cur_tid and _user32.AttachThreadInput(cur_tid, tgt_tid, True))
            try:
                show = SW_RESTORE if _user32.IsIconic(hwnd) else SW_SHOW
                _check_dispatch(dispatch_guard)
                _user32.ShowWindow(hwnd, show)
                _check_dispatch(dispatch_guard)
                _user32.BringWindowToTop(hwnd)
                _check_dispatch(dispatch_guard)
                _user32.SetForegroundWindow(hwnd)
            finally:
                if attached_tgt:
                    _user32.AttachThreadInput(cur_tid, tgt_tid, False)
                if attached_fg:
                    _user32.AttachThreadInput(cur_tid, fg_tid, False)
            _input_delay(0.05, dispatch_guard)
            return title
        except _TargetChangedError:
            raise
        except Exception:  # noqa: BLE001
            return None

    def _click_win(
        self,
        x: int,
        y: int,
        button: str,
        count: int,
        speed: int,
        *,
        takeover_guard: bool = False,
        restore_cursor: bool = False,
        target_guard: Callable[[], bool] | None = None,
        dispatch_guard: Callable[[], bool] | None = None,
    ) -> None:
        saved_pos = self._cursor_pos_win() if restore_cursor else None
        start_seq = self.physical_mouse_seq() if (takeover_guard or restore_cursor) else 0
        self._move_to_win(x, y, speed, takeover_guard=takeover_guard, dispatch_guard=dispatch_guard)
        _input_delay(0.015, dispatch_guard)
        _check_dispatch(dispatch_guard)
        target = Action(type="click", x=x, y=y)
        try:
            for _ in range(max(1, count)):
                _check_dispatch(dispatch_guard)
                if target_guard is not None:
                    if not target_guard():
                        raise _TargetChangedError("The target changed during pointer movement.")
                    if takeover_guard:
                        self._check_cursor_takeover_win(None, start_phys_seq=start_seq)
                    actual = self._cursor_pos_win()
                    if actual is not None and (abs(actual[0] - x) > 2 or abs(actual[1] - y) > 2):
                        raise _TargetChangedError("The pointer did not reach the verified target.")
                if self.input_obscured(target):
                    raise _TargetChangedError("The desktop controller moved over the target.")
                self._win_button_down(button, dispatch_guard)
                try:
                    time.sleep(0.015)
                finally:
                    self._win_button_up(button)
                if count > 1:
                    _input_delay(.04, dispatch_guard)
        finally:
            if (saved_pos is not None and self.physical_mouse_seq() == start_seq
                    and (dispatch_guard is None or dispatch_guard())):
                try:
                    _set_cursor_pos(saved_pos[0], saved_pos[1])
                except Exception:  # noqa: BLE001
                    pass

    def _resolve_vk(self, token: str) -> tuple[int, bool]:
        """Return (virtual_key, needs_shift) for a chord token."""
        tok = token.strip().lower()
        if tok in _VK:
            return _VK[tok], False
        if len(tok) == 1:
            if "a" <= tok <= "z" or "0" <= tok <= "9":
                return ord(tok.upper()), False
            res = int(_user32.VkKeyScanW(tok))
            if res != -1:
                return res & 0xFF, bool((res >> 8) & 1)
        raise ValueError(f"Unknown key '{token}'")

    def _press_chord_win(self, combo: str, dispatch_guard: Callable[[], bool] | None = None) -> None:
        pressed = self._win_key_down(combo, dispatch_guard)
        try:
            time.sleep(0.008)
        finally:
            self._release_win_keys(pressed)

    def _type_win(self, text: str, target_guard: Callable[[], bool] | None = None, *,
                  interval_ms: float | None = None, document_range: NotepadRange | None = None,
                  dispatch_guard: Callable[[], bool] | None = None) -> None:
        # Notepad with a Chinese input method could replace or lose Unicode
        # packets at 1 ms even after SendInput acknowledged every key pair.
        if interval_ms is None:
            interval_ms = 16 if self.editor_window_role(self._foreground_identity(), "notepad") == "editor" else 1
        get_fg = getattr(_user32, "GetForegroundWindow", None)
        start_hwnd = 0
        if callable(get_fg):
            try:
                start_hwnd = int(get_fg() or 0)
            except Exception:  # noqa: BLE001
                start_hwnd = 0
        for idx, ch in enumerate(text):
            _check_dispatch(dispatch_guard)
            if (target_guard is not None and not target_guard()) or (
                start_hwnd and idx > 0 and int(get_fg() or 0) != start_hwnd
            ):
                raise _TargetChangedError("Input interrupted. Check the destination before retrying.")
            _check_dispatch(dispatch_guard)
            if ch == "\n":
                self._press_chord_win("enter", dispatch_guard)
                continue
            if ch == "\r":
                continue
            if ch == "\t":
                self._press_chord_win("tab", dispatch_guard)
                continue
            encoded = ch.encode("utf-16-le", errors="ignore")
            for i in range(0, len(encoded), 2):
                unit = int.from_bytes(encoded[i : i + 2], "little")
                _send_inputs(
                    [
                        _key_input(scan=unit, flags=KEYEVENTF_UNICODE),
                        _key_input(scan=unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                    ]
                )
            _input_delay(max(0.0, interval_ms / 1000.0), dispatch_guard)

    def _open_app_win(self, target: str, *, dispatch_guard: Callable[[], bool] | None = None) -> ActionResult:
        """Open an application, known folder, or URL on Windows via aliases, Start Menu .lnk index, or PATH."""
        raw = (target or "").strip()
        if not raw:
            return ActionResult(False, "Missing app name for open_app.")
        low = raw.lower()

        # 1. Direct HTTP(S) URLs or URI schemes (ms-settings:, mailto:, spotify:, etc.)
        if low.startswith(("http://", "https://", "ms-settings:", "mailto:", "spotify:", "slack:", "outlookcal:")):
            _check_dispatch(dispatch_guard)
            os.startfile(raw)
            _input_delay(0.35, dispatch_guard)
            return ActionResult(True, f"Opened {raw}.")

        # 2. Known user folders
        home = Path.home()
        folder_map = {
            "desktop": home / "Desktop",
            "downloads": home / "Downloads",
            "documents": home / "Documents",
            "pictures": home / "Pictures",
            "videos": home / "Videos",
        }
        clean_key = low.replace(" folder", "").strip()
        if clean_key in folder_map and folder_map[clean_key].exists():
            _check_dispatch(dispatch_guard)
            os.startfile(str(folder_map[clean_key]))
            _input_delay(0.35, dispatch_guard)
            return ActionResult(True, f"Opened folder {folder_map[clean_key].name}.")

        # 3. Direct existing file path (block UNC network shares to prevent NTLM leaks / remote exec).
        if raw.startswith(("\\\\", "//")):
            return ActionResult(False, "Network share paths are blocked for open_app.")
        if Path(raw).exists():
            _check_dispatch(dispatch_guard)
            os.startfile(raw)
            _input_delay(0.35, dispatch_guard)
            return ActionResult(True, f"Opened {raw}.")

        # 3b. Focus an already-open matching window immediately (<15 ms) instead of
        # re-launching a single-instance app that Windows foreground lock leaves behind Search/etc.
        bilingual_synonyms: dict[str, tuple[str, ...]] = {
            "wechat": ("wechat", "weixin", "微信"),
            "微信": ("微信", "weixin", "wechat"),
            "firefox": ("firefox", "mozilla firefox", "火狐"),
            "火狐": ("火狐", "firefox", "mozilla firefox"),
            "chrome": ("google chrome", "chrome"),
            "google chrome": ("google chrome", "chrome"),
            "browser": ("google chrome", "chrome", "mozilla firefox", "microsoft edge", "edge"),
            "浏览器": ("google chrome", "chrome", "microsoft edge", "edge", "浏览器"),
            "edge": ("microsoft edge", "edge"),
            "vscode": ("visual studio code", "vscode"),
            "vs code": ("visual studio code", "vscode"),
            "sublime": ("sublime text", "sublime"),
            "sublime text": ("sublime text", "sublime"),
            "notepad": ("notepad", "记事本"),
            "记事本": ("记事本", "notepad"),
            "calculator": ("calculator", "计算器"),
            "计算器": ("计算器", "calculator"),
            "settings": ("settings", "设置"),
            "设置": ("设置", "settings"),
        }
        query_variants = list(bilingual_synonyms.get(low, (low,)))
        focused_title = self._focus_window_win(query_variants, dispatch_guard=dispatch_guard)
        if focused_title:
            return ActionResult(True, f"Focused existing window '{focused_title}'.")

        # 4. Built-in & popular Windows app aliases
        alias_map: dict[str, list[str]] = {
            "notepad": list(_EDITOR_IMAGES["notepad"]),
            "notes": ["notepad.exe"],
            "记事本": ["notepad.exe"],
            "calculator": ["calc.exe"],
            "calc": ["calc.exe"],
            "计算器": ["calc.exe"],
            "explorer": ["explorer.exe"],
            "files": ["explorer.exe"],
            "文件资源管理器": ["explorer.exe"],
            "settings": ["ms-settings:"],
            "设置": ["ms-settings:"],
            "paint": ["mspaint.exe"],
            "画图": ["mspaint.exe"],
            "cmd": ["cmd.exe"],
            "terminal": ["wt.exe", "powershell.exe", "cmd.exe"],
            "powershell": ["powershell.exe"],
            "chrome": ["chrome.exe"],
            "google chrome": ["chrome.exe"],
            "browser": ["chrome.exe", "msedge.exe"],
            "浏览器": ["chrome.exe", "msedge.exe", "firefox.exe"],
            "edge": ["msedge.exe"],
            "firefox": ["firefox.exe"],
            "vscode": ["code.cmd", "code.exe", "code"],
            "vs code": ["code.cmd", "code.exe", "code"],
            "visual studio code": ["code.cmd", "code.exe", "code"],
            "sublime": list(_EDITOR_IMAGES["sublime text"]),
            "sublime text": list(_EDITOR_IMAGES["sublime text"]),
            "word": list(_EDITOR_IMAGES["word"]),
            "excel": ["excel.exe"],
            "powerpoint": ["powerpnt.exe"],
            "wechat": ["WeChat.exe"],
            "微信": ["WeChat.exe"],
        }
        candidates = list(alias_map.get(low, []))
        if not candidates:
            candidates.append(raw)
            if not low.endswith(".exe"):
                candidates.append(raw + ".exe")

        # 5. Check PATH and common install locations
        program_dirs = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
            Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local"))),
        ]
        def wait_for_focus(timeout_s: float = 3.0) -> None:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                _input_delay(0.1, dispatch_guard)
                if self._focus_window_win(query_variants, dispatch_guard=dispatch_guard):
                    return

        for cand in candidates:
            if cand.endswith(":"):
                _check_dispatch(dispatch_guard)
                os.startfile(cand)
                _input_delay(0.35, dispatch_guard)
                return ActionResult(True, f"Opened {raw}.")
            found = shutil.which(cand)
            if found:
                _check_dispatch(dispatch_guard)
                subprocess.Popen([found], close_fds=True)
                wait_for_focus()
                return ActionResult(True, f"Launched {raw} ({Path(found).name}).")
            # Try os.startfile for Windows App Paths registry entries (e.g. chrome.exe, notepad.exe, winword.exe)
            if cand.lower().endswith(".exe"):
                try:
                    _check_dispatch(dispatch_guard)
                    os.startfile(cand)
                    wait_for_focus()
                    return ActionResult(True, f"Launched {raw} ({cand}).")
                except OSError:
                    pass

        # 6. Search Start Menu shortcuts (.lnk) (cached 60s; Desktop scanned top-level only so
        # large folders on Desktop never cause multi-second stalls).
        token_sets = [
            [tok for tok in "".join(c if c.isalnum() else " " for c in q).split() if tok]
            for q in query_variants
        ]
        now_t = time.monotonic()
        cached_lnks: list[Path] | None = getattr(self, "_win_lnk_cache", None)
        cache_ts: float = float(getattr(self, "_win_lnk_cache_ts", 0.0) or 0.0)
        if cached_lnks is None or (now_t - cache_ts) > 60.0:
            found_lnks: list[Path] = []
            start_dirs = [
                Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
                Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming"))) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            ]
            for root in start_dirs:
                if not root.exists():
                    continue
                try:
                    found_lnks.extend(root.rglob("*.lnk"))
                except OSError:
                    continue
            desktop_dir = home / "Desktop"
            if desktop_dir.exists():
                try:
                    found_lnks.extend(desktop_dir.glob("*.lnk"))
                except OSError:
                    pass
            self._win_lnk_cache = found_lnks
            self._win_lnk_cache_ts = now_t
            cached_lnks = found_lnks

        best_lnk: tuple[int, Path] | None = None
        for lnk in cached_lnks:
            stem_low = lnk.stem.lower()
            if "uninstall" in stem_low or "卸载" in stem_low:
                continue
            if stem_low in query_variants:
                best_lnk = (100, lnk)
                break
            for q_str, tokens in zip(query_variants, token_sets):
                if tokens and all(tok in stem_low for tok in tokens):
                    score = 80 - abs(len(stem_low) - len(q_str))
                    if best_lnk is None or score > best_lnk[0]:
                        best_lnk = (score, lnk)
        search_tokens = token_sets[0] if token_sets else []
        if best_lnk is not None:
            _check_dispatch(dispatch_guard)
            os.startfile(str(best_lnk[1]))
            _input_delay(0.45, dispatch_guard)
            return ActionResult(True, f"Launched {best_lnk[1].stem}.")

        # Direct exe fallback in Program Files (e.g. C:\Program Files\Sublime Text\sublime_text.exe)
        for pdir in program_dirs:
            if not pdir.exists():
                continue
            try:
                for sub in pdir.iterdir():
                    if not sub.is_dir():
                        continue
                    sname = sub.name.lower()
                    if search_tokens and all(tok in sname for tok in search_tokens):
                        for cand in candidates:
                            if cand.lower().endswith(".exe"):
                                exe_path = sub / cand
                                if exe_path.exists():
                                    _check_dispatch(dispatch_guard)
                                    subprocess.Popen([str(exe_path)], close_fds=True)
                                    _input_delay(0.45, dispatch_guard)
                                    return ActionResult(True, f"Launched {raw} ({exe_path.name}).")
            except OSError:
                continue

        return ActionResult(
            False,
            f"Could not find installed application '{raw}'. Try pressing Win key to search for it.",
        )

    def _win_click_target(self, action: Action, speed: int) -> tuple[str, int, int]:
        t = action.type
        if t == "click":
            return action.button or "left", int(action.click_count or 1), int(round(action.speed)) if action.speed else speed
        if t == "right_click":
            return "right", 1, speed
        if t == "middle_click":
            return "middle", 1, speed
        return "left", 2, speed

    def _check_uipi_win(self, action: Action) -> ActionResult | None:
        t = action.type
        msg = (
            "Target window is running as administrator (Windows UIPI blocks input). "
            "Restart OpenSkydive as administrator or handle that window manually."
        )
        if t in {"click", "double_click", "right_click", "middle_click", "mouse_down", "drag", "scroll"}:
            if action.x is not None and action.y is not None and win_point_elevated(int(action.x), int(action.y)):
                return ActionResult(False, msg, code="uipi_elevation_required")
        elif t in {"type", "key", "key_down"}:
            get_fg = getattr(_user32, "GetForegroundWindow", None)
            if callable(get_fg):
                try:
                    fg = int(get_fg() or 0)
                except Exception:  # noqa: BLE001
                    fg = 0
                if fg and win_window_elevated(fg):
                    return ActionResult(False, msg, code="uipi_elevation_required")
        return None

    def _execute_windows(
        self,
        action: Action,
        speed: int,
        *,
        takeover_guard: bool = False,
        target_guard: Callable[[], bool] | None = None,
        document_range: NotepadRange | None = None,
        dispatch_guard: Callable[[], bool] | None = None,
    ) -> ActionResult:
        def move(x: int, y: int, rate: int) -> None:
            self._move_to_win(x, y, rate, takeover_guard=takeover_guard, dispatch_guard=dispatch_guard)

        def wheel(flag: int, delta: int, count: int) -> None:
            for _ in range(count):
                _check_dispatch(dispatch_guard)
                _send_inputs([_mouse_input(flag, data=delta)])
                time.sleep(.012)

        t = action.type
        try:
            _check_dispatch(dispatch_guard)
            if self.input_obscured(action):
                raise _TargetChangedError("Move the desktop controller away from the target.")
            if t == "open_app":
                return self._open_app_win(action.text or "", dispatch_guard=dispatch_guard)
            if t != "move":
                uipi = self._check_uipi_win(action)
                if uipi is not None:
                    return uipi
            if t in {"click", "double_click", "right_click", "middle_click"}:
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                button, count, click_speed = self._win_click_target(action, speed)
                restore = False
                self._click_win(
                    action.x,
                    action.y,
                    button,
                    count,
                    click_speed,
                    takeover_guard=takeover_guard,
                    restore_cursor=restore,
                    target_guard=target_guard,
                    dispatch_guard=dispatch_guard,
                )
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                move_speed = int(round(action.speed)) if action.speed else speed
                if action.x is not None and action.y is not None:
                    x, y = int(action.x), int(action.y)
                elif action.dx is not None and action.dy is not None:
                    cur = self._cursor_pos_win() or (0, 0)
                    w, h = self.size
                    x = max(0, min(max(0, w - 1), cur[0] + int(action.dx)))
                    y = max(0, min(max(0, h - 1), cur[1] + int(action.dy)))
                else:
                    return ActionResult(False, "Missing move coordinates.")
                move(x, y, move_speed)
                return ActionResult(True, f"Moved cursor to ({x}, {y}).")
            if t == "drag":
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                button = action.button or "left"
                drag_speed = int(round(action.speed)) if action.speed else speed
                move(action.x, action.y, drag_speed)
                if self.input_obscured(action):
                    raise _TargetChangedError("The desktop controller moved over the drag target.")
                start_phys_seq = self.physical_mouse_seq() if takeover_guard else None
                self._win_button_down(button, dispatch_guard)
                try:
                    waypoints: list[tuple[int, int]] = []
                    if action.path:
                        waypoints = [(int(pt[0]), int(pt[1])) for pt in action.path]
                        if not waypoints or waypoints[0] != (int(action.x), int(action.y)):
                            waypoints.insert(0, (int(action.x), int(action.y)))
                        if waypoints[-1] != (int(action.to_x), int(action.to_y)):
                            waypoints.append((int(action.to_x), int(action.to_y)))
                    else:
                        cur = self._cursor_pos_win() or (action.x, action.y)
                        dx, dy = action.to_x - cur[0], action.to_y - cur[1]
                        dist = (dx * dx + dy * dy) ** 0.5
                        duration = max(0.05, min(0.6, dist / float(max(drag_speed, 400))))
                        steps = max(2, min(60, int(duration / 0.01)))
                        waypoints = [
                            (
                                int(round(cur[0] + dx * (i / steps))),
                                int(round(cur[1] + dy * (i / steps))),
                            )
                            for i in range(1, steps + 1)
                        ]
                    for tx, ty in waypoints:
                        _check_dispatch(dispatch_guard)
                        _set_cursor_pos(tx, ty)
                        time.sleep(0.012)
                        if takeover_guard:
                            self._check_cursor_takeover_win(
                                (tx, ty),
                                threshold=16,
                                start_phys_seq=start_phys_seq,
                            )
                finally:
                    self._win_button_up(button)
                return ActionResult(True, f"Dragged ({action.x}, {action.y}) → ({action.to_x}, {action.to_y}).")
            if t in {"mouse_down", "mouse_up"}:
                _, held_mouse = self._held_state()
                button = action.button or "left"
                if t == "mouse_down":
                    if button in held_mouse:
                        return ActionResult(False, f"Mouse button '{button}' is already held.", code="invalid_action")
                    if action.x is not None and action.y is not None:
                        move(action.x, action.y, speed)
                    if self.input_obscured(action):
                        raise _TargetChangedError("The desktop controller moved over the mouse_down target.")
                    self._win_button_down(button, dispatch_guard)
                    return ActionResult(True, f"Mouse down {button}.")
                self._win_button_up(button)
                return ActionResult(True, f"Mouse up {button}.")
            if t == "scroll":
                if action.x is not None and action.y is not None:
                    move(action.x, action.y, speed)
                if self.input_obscured(action):
                    raise _TargetChangedError("The desktop controller moved over the scroll target.")
                fingers = action.fingers if action.fingers is not None else 2
                if fingers not in (1, 2):
                    return ActionResult(
                        False, f"Unsupported {fingers}-finger scroll gesture on this backend.", code="unsupported_action"
                    )
                if action.dx is not None or action.dy is not None:
                    if action.amount is not None or action.axis is not None or action.fingers is not None:
                        return ActionResult(False, "Pixel scroll cannot mix notch fields.", code="invalid_action")
                    for delta, horizontal in ((int(action.dx or 0), True), (int(action.dy or 0), False)):
                        if delta == 0:
                            continue
                        steps = max(1, int(round(abs(delta) / 100.0)))
                        flag = MOUSEEVENTF_HWHEEL if horizontal else MOUSEEVENTF_WHEEL
                        # Windows wheel units: positive = right/up; protocol dy positive = down.
                        unit = 120 if (horizontal and delta > 0) or (not horizontal and delta < 0) else -120
                        wheel(flag, unit, steps)
                    return ActionResult(True, f"Scrolled pixels dx={int(action.dx or 0):+d}, dy={int(action.dy or 0):+d}.")
                amount = int(action.amount or 0)
                if amount == 0:
                    return ActionResult(True, "Scrolled 0.")
                if (action.axis or "vertical") == "horizontal":
                    delta = 120 if amount > 0 else -120  # positive = scroll right
                    wheel(MOUSEEVENTF_HWHEEL, delta, abs(amount))
                    return ActionResult(True, f"Scrolled horizontally {amount:+d}.")
                direction = -120 if amount > 0 else 120  # positive action.amount = scroll down
                wheel(MOUSEEVENTF_WHEEL, direction, abs(amount))
                return ActionResult(True, f"Scrolled {amount:+d}.")
            if t == "type":
                interval = action.interval_ms if action.mode == "keystrokes" and action.interval_ms is not None else None
                self._type_win(action.text or "", target_guard=target_guard, interval_ms=interval,
                               document_range=document_range, dispatch_guard=dispatch_guard)
                return ActionResult(True, f"Typed {len(action.text or '')} characters.")
            if t == "key":
                if target_guard is not None and not target_guard():
                    raise _TargetChangedError("The foreground changed before the key chord.")
                if action.hold_ms and action.hold_ms > 0:
                    pressed = self._win_key_down(action.keys or "", dispatch_guard)
                    try:
                        _input_delay(min(30.0, action.hold_ms / 1000.0), dispatch_guard)
                    finally:
                        self._release_win_keys(pressed)
                else:
                    self._press_chord_win(action.keys or "", dispatch_guard)
                return ActionResult(True, f"Pressed {action.keys}.")
            if t == "key_down":
                if target_guard is not None and not target_guard():
                    raise _TargetChangedError("The foreground changed before the key chord.")
                self._win_key_down(action.keys or "", dispatch_guard)
                return ActionResult(True, f"Holding {action.keys}.")
            if t == "key_up":
                # Always allow releasing owned keys even if focus changed, to avoid stuck modifiers.
                self._win_key_up(action.keys)
                return ActionResult(True, f"Released {action.keys or 'all held keys'}.")
        except (_MouseTakeoverError, _TargetChangedError) as exc:
            return ActionResult(False, str(exc), cancelled=True)
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed: {type(exc).__name__}: {exc}")
        return ActionResult(False, f"Unsupported action: {t}", code="unsupported_action")

    # ------------------------------------------------------- macOS / Linux shared
    def _check_input(self) -> None:
        if IS_MAC:
            if not all(mac_access().values()):
                raise _DesktopAccessLost("Check Screen Recording and Accessibility permission before continuing.")
            if mac_size() != self._size:
                raise _DesktopAccessLost("The main display changed. Observe it again.")
        else:
            session = linux_session()
            if session.kind != "x11" or session != self._linux_session:
                raise _DesktopAccessLost("Input requires the original X11 display. Check the desktop session.")

    def _run(self, cmd: list[str], *, timeout: int = 10,
             dispatch_guard: Callable[[], bool] | None = None) -> subprocess.CompletedProcess:
        # Re-check each helper invocation. A move, character or delay may
        # separate the previous check from the operation that changes state.
        self._check_input()
        _check_dispatch(dispatch_guard)
        env = None if IS_MAC else self._linux_environment()
        return subprocess.run(cmd, check=True, timeout=timeout, capture_output=True, env=env)

    def _unix_holds(self) -> list[tuple[str, str]]:
        if not hasattr(self, "_held_unix"):
            self._held_unix: list[tuple[str, str]] = []
        return self._held_unix

    def _release_unix(self, targets: list[tuple[str, str]] | None = None, *, clicks: int = 1) -> ActionResult:
        held = self._unix_holds()
        failed = None
        for entry in reversed(held.copy() if targets is None else targets):
            if entry not in held:
                continue
            device, value = entry
            try:
                # These are releases owed to the original display. A cancelled
                # task cannot block them, but a display or permission change can.
                if device in {"mac_key", "mac_button"}:
                    self._check_input()
                    self._lift_mac(device, value, clicks)
                else:
                    self._run([self._require("xdotool"), device + "up", value])
                held.remove(entry)
            except Exception as exc:
                failed = failed or exc
        if failed is not None:
            raise failed
        return ActionResult(True, "Released held inputs.")

    def _require(self, tool: str) -> str:
        exe = shutil.which(tool)
        if not exe:
            raise RuntimeError(f"'{tool}' is required for real desktop control on this platform (install it and retry).")
        return exe

    # ------------------------------------------------------- macOS
    def _events_mac(self) -> mac_native.Events:
        if getattr(self, "_mac_events", None) is None:
            self._mac_events = mac_native.Events()
        return self._mac_events

    def _flags_mac(self) -> int:
        return sum(mac_native.FLAGS.get(name, 0) for device, name in self._unix_holds() if device == "mac_key")

    def _lift_mac(self, device: str, value: str, clicks: int = 1) -> None:
        """Post the release that belongs to an earlier press. Forget the press only afterwards."""
        events = self._events_mac()
        if device == "mac_button":
            x, y = mac_native.cursor() or (0, 0)
            events.button(value, False, x, y, clicks=clicks, flags=self._flags_mac())
        else:
            code, extra = mac_native.key_code(value)
            events.key(code, False, (self._flags_mac() & ~mac_native.FLAGS.get(value, 0)) | extra)
        time.sleep(0.008)

    def _press_button_mac(self, button: str, x: int, y: int, clicks: int = 1) -> tuple[str, str]:
        self._events_mac().button(button, True, x, y, clicks=clicks, flags=self._flags_mac())
        entry = ("mac_button", button)
        self._unix_holds().append(entry)
        return entry

    def _glide_mac(self, x: int, y: int, speed: int, check: Callable[..., None]) -> None:
        """Move at the configured speed so that the user can follow and interrupt the pointer."""
        events, flags = self._events_mac(), self._flags_mac()
        held = next((value for device, value in self._unix_holds() if device == "mac_button"), None)
        start = mac_native.cursor() or (x, y)
        dx, dy = x - start[0], y - start[1]
        distance = (dx * dx + dy * dy) ** 0.5
        duration = max(0.02, min(0.45, distance / speed)) if speed > 0 and distance >= 2 else 0.0
        steps = max(1, min(60, int(duration / 0.008)))
        for i in range(1, steps + 1):
            check(full=i == 1)
            events.move(round(start[0] + dx * i / steps), round(start[1] + dy * i / steps), held=held, flags=flags)
            if duration:
                time.sleep(duration / steps)

    def _drag_mac(self, action: Action, speed: int, check: Callable[..., None]) -> None:
        points = [(int(p[0]), int(p[1])) for p in action.path or ()]
        start, end = (int(action.x), int(action.y)), (int(action.to_x), int(action.to_y))
        if not points or points[0] != start:
            points.insert(0, start)
        if points[-1] != end:
            points.append(end)
        if not action.path:
            # Most applications start a drag only after several movements.
            distance = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
            steps = max(4, min(60, int(distance / max(speed, 400) / 0.01)))
            points = [(round(start[0] + (end[0] - start[0]) * i / steps),
                       round(start[1] + (end[1] - start[1]) * i / steps)) for i in range(steps + 1)]
        button = action.button or "left"
        self._glide_mac(*start, speed, check)
        self._refuse_obscured_mac(action)
        check()
        entry = self._press_button_mac(button, *start)
        try:
            time.sleep(0.04)
            for x, y in points[1:]:
                check(full=False)
                self._events_mac().move(x, y, held=button, flags=self._flags_mac())
                time.sleep(0.012)
            # A drop target needs a moment to accept the item.
            time.sleep(0.04)
        finally:
            self._release_unix([entry])

    def _refuse_obscured_mac(self, action: Action) -> None:
        if self.input_obscured(action):
            raise _TargetChangedError("The desktop controller moved over the target.")

    def _keyboard_owner_mac(self) -> int:
        pid = mac_native.focus_pid()
        if self._shell_has_keyboard_mac(pid):
            raise _TargetChangedError("The desktop controller has the keyboard focus.")
        return pid

    def _type_mac(self, action: Action, check: Callable[..., None], dispatch_guard: Callable[[], bool] | None) -> None:
        single = action.mode == "keystrokes"
        delay = max(0.0, float(action.interval_ms or 0)) / 1000.0 if single else 0.008
        owner = self._keyboard_owner_mac()
        events = self._events_mac()
        for chunk in mac_native.text_chunks(action.text or "", 1 if single else 20):
            check()
            if self._keyboard_owner_mac() != owner:
                raise _TargetChangedError("Another application took the keyboard focus while typing.")
            if chunk in "\n\t":
                code = mac_native.KEY_CODES["enter" if chunk == "\n" else "tab"]
                events.key(code, True)
                events.key(code, False)
            else:
                events.text(chunk)
            _input_delay(delay or 0.004, dispatch_guard)

    def _press_keys_mac(self, names: list[str], check: Callable[..., None]) -> list[tuple[str, str]]:
        """Press modifiers first. On failure lift only the keys pressed here."""
        ordered = sorted(names, key=lambda name: name not in mac_native.MODIFIER_CODES)
        codes = [(name, *mac_native.key_code(name)) for name in ordered]
        held, pressed = self._unix_holds(), []
        self._keyboard_owner_mac()
        try:
            for name, code, extra in codes:
                entry = ("mac_key", name)
                if entry in held:
                    continue
                check(full=not pressed)
                self._events_mac().key(code, True, self._flags_mac() | mac_native.FLAGS.get(name, 0) | extra)
                held.append(entry)
                pressed.append(entry)
                time.sleep(0.008)
        except Exception:
            self._release_unix(pressed)
            raise
        return pressed

    @staticmethod
    def _key_names(combo: str) -> list[str]:
        tokens = [combo.strip()] if combo.strip() == "+" else combo.lower().replace(" ", "+").split("+")
        return [MODIFIER_ALIASES.get(token, KEY_ALIASES.get(token, token)) for token in tokens if token]

    def _open_app_mac(self, raw: str, dispatch_guard: Callable[[], bool] | None) -> ActionResult:
        name = " ".join(raw.casefold().split())
        folder = _MAC_FOLDERS.get(name.removesuffix(" folder"))
        if raw.lower().startswith(("http://", "https://", "mailto:", "x-apple.systempreferences:")):
            command = ["open", raw]
        elif folder and (Path.home() / folder).is_dir():
            command = ["open", str(Path.home() / folder)]
        elif name in {"browser", "浏览器"} and (browser := mac_native.default_browser()):
            command = ["open", browser]
        else:
            command = ["open", "-a", _MAC_APPS.get(name, raw)]
        try:
            self._run(command, dispatch_guard=dispatch_guard)
        except subprocess.CalledProcessError:
            # Launch Services wants the name on disk. Spotlight also knows the name shown in the system language.
            found = self._find_app_mac(raw, dispatch_guard) if command[1] == "-a" else ""
            if not found:
                return ActionResult(False, f"Could not find installed application '{raw}'. Try Spotlight to search for it.")
            self._run(["open", found], dispatch_guard=dispatch_guard)
        _input_delay(0.35, dispatch_guard)
        return ActionResult(True, f"Opened {raw}.")

    def _find_app_mac(self, name: str, dispatch_guard: Callable[[], bool] | None) -> str:
        if any(c in name for c in '"\\*') or not name.isprintable():
            return ""
        query = f'kMDItemContentType == "com.apple.application-bundle" && kMDItemDisplayName == "{name}"cd'
        found = self._run(["mdfind", query], timeout=3, dispatch_guard=dispatch_guard).stdout
        paths = [p for p in found.decode("utf-8", "replace").splitlines() if p.endswith(".app")]
        return min(paths, key=len, default="")

    def _execute_mac(self, action: Action, speed: int, *, takeover_guard: bool = False,
                     target_guard: Callable[[], bool] | None = None,
                     dispatch_guard: Callable[[], bool] | None = None) -> ActionResult:
        t = action.type
        held = self._unix_holds()
        started = self.physical_mouse_seq() if takeover_guard else 0

        def check(*, full: bool = True) -> None:
            # The permission preflights take several milliseconds, so skip them between
            # the small movements of one gesture. Every press and typed chunk runs them.
            if full:
                self._check_input()
            elif mac_size() != self._size:
                raise _DesktopAccessLost("The main display changed. Observe it again.")
            _check_dispatch(dispatch_guard)
            if takeover_guard and self.physical_mouse_seq() > started:
                raise _MouseTakeoverError("Mouse takeover detected (physical pointer input).")

        try:
            self._check_input()
            rate = int(round(action.speed)) if action.speed else speed
            if t == "open_app":
                raw = (action.text or "").strip()
                return self._open_app_mac(raw, dispatch_guard) if raw else ActionResult(False, "Missing app name for open_app.")
            if t in {"click", "double_click", "right_click", "middle_click"}:
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                button = {"right_click": "right", "middle_click": "middle"}.get(t, action.button or "left")
                if ("mac_button", button) in held:
                    return ActionResult(False, f"Mouse button '{button}' is already held.", code="invalid_action")
                count = 2 if t == "double_click" else max(1, int(action.click_count or 1)) if t == "click" else 1
                x, y = int(action.x), int(action.y)
                self._glide_mac(x, y, rate, check)
                time.sleep(0.015)
                # Look at the target before the first press only. That press can change it.
                if target_guard is not None and not target_guard():
                    raise _TargetChangedError("The target changed during pointer movement.")
                for n in range(1, count + 1):
                    self._refuse_obscured_mac(action)
                    check(full=n == 1)
                    entry = self._press_button_mac(button, x, y, n)
                    try:
                        time.sleep(0.015)
                    finally:
                        self._release_unix([entry], clicks=n)
                    if n < count:
                        _input_delay(0.03, dispatch_guard)
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                if action.x is not None and action.y is not None:
                    x, y = int(action.x), int(action.y)
                elif action.dx is not None and action.dy is not None:
                    cur, (w, h) = mac_native.cursor() or (0, 0), self.size
                    x = max(0, min(max(0, w - 1), cur[0] + int(action.dx)))
                    y = max(0, min(max(0, h - 1), cur[1] + int(action.dy)))
                else:
                    return ActionResult(False, "Missing move coordinates.")
                self._glide_mac(x, y, rate, check)
                return ActionResult(True, f"Moved cursor to ({x}, {y}).")
            if t == "drag":
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                if ("mac_button", action.button or "left") in held:
                    return ActionResult(False, "Button is already held.", code="invalid_action")
                self._drag_mac(action, rate, check)
                return ActionResult(True, f"Dragged to ({action.to_x}, {action.to_y}).")
            if t in {"mouse_down", "mouse_up"}:
                button = action.button or "left"
                entry = ("mac_button", button)
                if t == "mouse_up":
                    self._release_unix([entry])
                    return ActionResult(True, f"Mouse up {button}.")
                if entry in held:
                    return ActionResult(False, f"Mouse button '{button}' is already held.", code="invalid_action")
                x, y = mac_native.cursor() or (0, 0)
                if action.x is not None and action.y is not None:
                    x, y = int(action.x), int(action.y)
                    self._glide_mac(x, y, rate, check)
                self._refuse_obscured_mac(action)
                check()
                self._press_button_mac(button, x, y)
                return ActionResult(True, f"Mouse down {button}.")
            if t == "scroll":
                return self._scroll_mac(action, rate, check)
            if t == "type":
                self._type_mac(action, check, dispatch_guard)
                return ActionResult(True, f"Typed {len(action.text or '')} characters.")
            if t in {"key", "key_down", "key_up"}:
                names = self._key_names(action.keys or "")
                if t == "key_up":
                    self._release_unix([("mac_key", name) for name in names] if names else
                                       [entry for entry in held if entry[0] == "mac_key"])
                    return ActionResult(True, f"Released {action.keys or 'all held keys'}.")
                if not names:
                    return ActionResult(False, "Invalid key sequence.", code="invalid_action")
                if len(names) == 1 and names[0] in mac_native.MEDIA_KEYS:
                    check()
                    self._events_mac().media(names[0])
                    return ActionResult(True, f"Pressed {action.keys}.")
                pressed = self._press_keys_mac(names, check)
                if t == "key_down":
                    return ActionResult(True, f"Holding {action.keys}.")
                try:
                    _input_delay(min(30.0, (action.hold_ms or 0) / 1000.0) or 0.012, dispatch_guard)
                finally:
                    self._release_unix(pressed)
                return ActionResult(True, f"Pressed {action.keys}.")
        except (_MouseTakeoverError, _TargetChangedError) as exc:
            return ActionResult(False, str(exc), cancelled=True)
        except _DesktopAccessLost as exc:
            return ActionResult(False, str(exc), cancelled=True, code="permission_denied")
        except ValueError as exc:
            return ActionResult(False, str(exc), code="invalid_action")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed ({type(exc).__name__}).", code="input_failed")
        return ActionResult(False, f"Unsupported action: {t}", code="unsupported_action")

    def _scroll_mac(self, action: Action, speed: int, check: Callable[..., None]) -> ActionResult:
        fingers = action.fingers if action.fingers is not None else 2
        if fingers not in (1, 2):
            return ActionResult(False, f"Unsupported {fingers}-finger scroll gesture on this backend.", code="unsupported_action")
        pixels = action.dx is not None or action.dy is not None
        if pixels and (action.amount is not None or action.axis is not None or action.fingers is not None):
            return ActionResult(False, "Pixel scroll cannot mix notch fields.", code="invalid_action")
        if pixels:
            dx, dy = int(action.dx or 0), int(action.dy or 0)
            done = f"Scrolled pixels dx={dx:+d}, dy={dy:+d}."
        else:
            # One wheel notch is 100 pixels, as on the other systems.
            amount = int(action.amount or 0)
            sideways = action.axis == "horizontal"
            dx, dy = (amount * 100, 0) if sideways else (0, amount * 100)
            done = f"Scrolled {'horizontally ' if sideways else ''}{amount:+d}."
        if action.x is not None and action.y is not None:
            self._glide_mac(int(action.x), int(action.y), speed, check)
        self._refuse_obscured_mac(action)
        steps = -(-max(abs(dx), abs(dy)) // 100)
        sent_x = sent_y = 0
        for i in range(1, steps + 1):
            check(full=i == 1)
            next_x, next_y = round(dx * i / steps), round(dy * i / steps)
            self._events_mac().scroll(next_x - sent_x, next_y - sent_y, flags=self._flags_mac())
            sent_x, sent_y = next_x, next_y
            time.sleep(0.012)
        return ActionResult(True, done)

    @staticmethod
    def _linux_button(button: str | None) -> int:
        return {"left": 1, "middle": 2, "right": 3}.get(button or "left", 1)

    def _execute_linux(self, action: Action, speed: int, *,
                       dispatch_guard: Callable[[], bool] | None = None) -> ActionResult:
        t = action.type
        run = partial(self._run, dispatch_guard=dispatch_guard) if dispatch_guard else self._run
        held = self._unix_holds()
        try:
            self._check_input()
            if t == "open_app":
                raw = (action.text or "").strip()
                if not raw:
                    return ActionResult(False, "Missing app name for open_app.")
                if raw.startswith("-"):
                    return ActionResult(False, "Invalid app name for open_app.")
                exe = shutil.which(raw)
                if exe:
                    self._check_input()
                    _check_dispatch(dispatch_guard)
                    subprocess.Popen([exe], close_fds=True, env=self._linux_environment())
                else:
                    run([self._require("xdg-open"), "--", raw])
                _input_delay(0.35, dispatch_guard)
                return ActionResult(True, f"Opened {raw}.")
            xdotool = self._require("xdotool")
            if t in {"click", "double_click", "right_click", "middle_click"}:
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                if t == "click":
                    button = self._linux_button(action.button)
                    repeat = int(action.click_count or 1)
                elif t == "right_click":
                    button, repeat = 3, 1
                elif t == "middle_click":
                    button, repeat = 2, 1
                else:
                    button, repeat = 1, 2
                run([xdotool, "mousemove", "--sync", str(action.x), str(action.y)])
                run([xdotool, "click", "--repeat", str(max(1, repeat)), "--delay", "60", str(button)])
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                if action.x is not None and action.y is not None:
                    x, y = int(action.x), int(action.y)
                elif action.dx is not None and action.dy is not None:
                    out = run([xdotool, "getmouselocation", "--shell"]).stdout.decode("utf-8", "ignore")
                    cur = [0, 0]
                    for line in out.splitlines():
                        if line.startswith("X="):
                            cur[0] = int(line.split("=", 1)[1])
                        elif line.startswith("Y="):
                            cur[1] = int(line.split("=", 1)[1])
                    x, y = cur[0] + int(action.dx), cur[1] + int(action.dy)
                else:
                    return ActionResult(False, "Missing move coordinates.")
                w, h = self.size
                x = max(0, min(max(0, w - 1), x))
                y = max(0, min(max(0, h - 1), y))
                run([xdotool, "mousemove", "--sync", "--", str(x), str(y)])
                return ActionResult(True, f"Moved cursor to ({x}, {y}).")
            if t == "drag":
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                button = str(self._linux_button(action.button))
                entry = ("mouse", button)
                if entry in held:
                    return ActionResult(False, "Button is already held.", code="invalid_action")
                points = action.path or [[action.x, action.y], [action.to_x, action.to_y]]
                run([xdotool, "mousemove", "--sync", str(int(points[0][0])), str(int(points[0][1]))])
                run([xdotool, "mousedown", button])
                held.append(entry)
                try:
                    for pt in points[1:]:
                        run([xdotool, "mousemove", "--sync", str(int(pt[0])), str(int(pt[1]))])
                    if tuple(points[-1]) != (action.to_x, action.to_y):
                        run([xdotool, "mousemove", "--sync", str(int(action.to_x)), str(int(action.to_y))])
                finally:
                    self._release_unix([entry])
                return ActionResult(True, f"Dragged to ({action.to_x}, {action.to_y}).")
            if t == "release":
                return self._release_unix()
            if t in {"mouse_down", "mouse_up"}:
                button = str(self._linux_button(action.button))
                entry = ("mouse", button)
                if t == "mouse_down":
                    if entry in held:
                        return ActionResult(False, "Button is already held.", code="invalid_action")
                    if action.x is not None and action.y is not None:
                        run([xdotool, "mousemove", "--sync", str(action.x), str(action.y)])
                    run([xdotool, "mousedown", button])
                    held.append(entry)
                    return ActionResult(True, f"Mouse down button {button}.")
                self._release_unix([entry])
                return ActionResult(True, f"Mouse up button {button}.")
            if t == "scroll":
                if action.x is not None and action.y is not None:
                    run([xdotool, "mousemove", "--sync", str(action.x), str(action.y)])
                fingers = action.fingers if action.fingers is not None else 2
                if fingers not in (1, 2):
                    return ActionResult(False, f"Unsupported {fingers}-finger scroll gesture on this backend.", code="unsupported_action")
                if action.dx is not None or action.dy is not None:
                    if action.amount is not None or action.axis is not None or action.fingers is not None:
                        return ActionResult(False, "Pixel scroll cannot mix notch fields.", code="invalid_action")
                    for delta, horizontal in ((int(action.dx or 0), True), (int(action.dy or 0), False)):
                        if delta == 0:
                            continue
                        steps = max(1, int(round(abs(delta) / 100.0)))
                        if horizontal:
                            button = 7 if delta > 0 else 6
                        else:
                            button = 5 if delta > 0 else 4
                        for _ in range(steps):
                            run([xdotool, "click", str(button)])
                    return ActionResult(True, f"Scrolled pixels dx={int(action.dx or 0):+d}, dy={int(action.dy or 0):+d}.")
                amount = int(action.amount or 0)
                if amount == 0:
                    return ActionResult(True, "Scrolled 0.")
                if (action.axis or "vertical") == "horizontal":
                    button = 7 if amount > 0 else 6  # X11 wheel right/left
                else:
                    button = 5 if amount > 0 else 4
                for _ in range(abs(amount)):
                    run([xdotool, "click", str(button)])
                return ActionResult(True, f"Scrolled {amount:+d}.")
            if t == "type":
                text = action.text or ""
                if text:
                    if action.mode == "keystrokes":
                        delay = max(0.0, float(action.interval_ms or 0)) / 1000
                        for ch in text:
                            run([xdotool, "type", "--clearmodifiers", "--delay", "0", "--", ch])
                            if delay:
                                _input_delay(delay, dispatch_guard)
                    else:
                        run([xdotool, "type", "--clearmodifiers", "--delay", "3", "--", text], timeout=30)
                return ActionResult(True, f"Typed {len(text)} characters.")
            if t in {"key", "key_down", "key_up"}:
                tokens = [tok.strip().lower() for tok in (action.keys or "").replace(" ", "+").split("+") if tok.strip()]
                alias = {
                    "ctrl": "ctrl", "control": "ctrl", "meta": "Super_L", "win": "Super_L", "super": "Super_L",
                    "enter": "Return", "return": "Return", "esc": "Escape", "escape": "Escape",
                    "delete": "Delete", "del": "Delete", "backspace": "BackSpace", "tab": "Tab",
                    "space": "space", "up": "Up", "down": "Down", "left": "Left", "right": "Right",
                    "home": "Home", "end": "End", "insert": "Insert",
                    "pageup": "Page_Up", "page_up": "Page_Up", "pagedown": "Page_Down", "page_down": "Page_Down",
                    **{f"f{i}": f"F{i}" for i in range(1, 13)},
                }
                keys = [alias.get(tok, tok) for tok in tokens]
                if t == "key_up":
                    targets = ([("key", k) for k in keys] if keys else
                               [entry for entry in held if entry[0] == "key"])
                    return self._release_unix(targets)
                if not keys or any(k.startswith("-") for k in keys):
                    return ActionResult(False, "Invalid key sequence.", code="invalid_action")
                if t == "key_down" or action.hold_ms or any(d == "key" for d, _ in held):
                    pressed = []
                    keep = False
                    try:
                        for key in keys:
                            entry = ("key", key)
                            if entry not in held:
                                run([xdotool, "keydown", key])
                                held.append(entry)
                                pressed.append(entry)
                        if t == "key_down":
                            _check_dispatch(dispatch_guard)
                            keep = True
                            return ActionResult(True, f"Holding {action.keys}.")
                        if action.hold_ms:
                            _input_delay(min(30.0, action.hold_ms / 1000.0), dispatch_guard)
                    finally:
                        if not keep:
                            self._release_unix(pressed)
                else:
                    run([xdotool, "key", "--clearmodifiers", "+".join(keys)])
                return ActionResult(True, f"Pressed {action.keys}.")
        except _TargetChangedError as exc:
            return ActionResult(False, str(exc), cancelled=True)
        except _DesktopAccessLost as exc:
            return ActionResult(False, str(exc), cancelled=True, code="permission_denied")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed ({type(exc).__name__}).", code="input_failed")
        return ActionResult(False, f"Unsupported action: {t}", code="unsupported_action")

    # ------------------------------------------------------- overlay & utils
    def _get_overlay(self) -> ScreenOverlay | None:
        with self._overlay_lock:
            layout = self.display_layout()
            if self._overlay is not None and self._overlay_layout != layout:
                self._overlay.close()
                self._overlay = None
            if self._overlay is None:
                try:
                    self._overlay = ScreenOverlay(*(layout.size if layout else self.size))
                    self._overlay_layout = layout
                except Exception:  # noqa: BLE001
                    self._overlay = None
            return self._overlay

    def clear_annotations(self) -> None:
        if self._overlay is not None:
            self._overlay.clear()

    def drawing_overlay(self) -> OverlayEngine | None:
        overlay = self._get_overlay()
        return overlay.engine if overlay and overlay.available else None

    def overlay_snapshot(self) -> dict | None:
        overlay = getattr(self, "_overlay", None)
        if overlay is None:
            return None
        try:
            snapshot = overlay.engine.snapshot()
        except Exception:  # noqa: BLE001
            return None
        return sanitize_overlay_snapshot(snapshot)

    def metadata(self) -> dict[str, Any]:
        info: dict[str, Any] = {"mode": "real"}
        if IS_MAC:
            title = self.foreground_window_title()
            if title:
                info["active_window"] = title
        if IS_WIN:
            try:
                hwnd = _user32.GetForegroundWindow()
                length = _user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    _user32.GetWindowTextW(hwnd, buf, length + 1)
                    info["active_window"] = buf.value
            except Exception:  # noqa: BLE001
                pass
        return info

    @staticmethod
    def _window_identity(hwnd: int) -> tuple[int, int]:
        pid = wintypes.DWORD()
        if hwnd:
            _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(hwnd or 0), int(pid.value)

    @staticmethod
    def _foreground_identity() -> tuple[int, int]:
        return RealRuntime._window_identity(_user32.GetForegroundWindow())

    @staticmethod
    def _keyboard_focus(window: tuple[int, int]) -> int:
        """Pin the receiving child window without attaching to another thread's input queue."""
        info = _GUITHREADINFO()
        info.cbSize = ctypes.sizeof(info)
        if not _user32.GetGUIThreadInfo(0, ctypes.byref(info)) or info.hwndActive != window[0]:
            return 0
        hwnd = info.hwndFocus
        if (not hwnd or info.hwndMenuOwner or info.hwndMoveSize
                or _user32.GetAncestor(hwnd, GA_ROOT) != window[0]
                or RealRuntime._window_identity(hwnd)[1] != window[1]):
            return 0
        return int(hwnd)

    def notepad_selection(self, window: tuple[int, int]) -> NotepadRange | None:
        if self.editor_window_role(window, "notepad") != "editor":
            return None
        handle, title = self._keyboard_focus(window), self.foreground_window_title()
        if not handle or not title:
            return None
        result = notepad_range(_user32, window, handle, title)
        if (window != self._foreground_identity() or self._keyboard_focus(window) != handle
                or self.foreground_window_title() != title):
            return None
        return result

    def checked_notepad_text(self, selection: NotepadRange) -> str | None:
        """Only the confirmed, local short-edit path may call this probe."""
        if self.notepad_selection(selection.window) != selection:
            return None
        value = short_document_text(_user32, selection)
        return value if self.notepad_selection(selection.window) == selection else None

    def editor_window_role(self, window: tuple[int, int], editor: str) -> str:
        """Classify only the observed foreground process. Keep its path local."""
        if not IS_WIN or not all(window) or self._foreground_identity() != window:
            return "unknown"
        process = _kernel32.OpenProcess(0x1000, False, window[1])  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return "unknown"
        try:
            path = ctypes.create_unicode_buffer(32768)
            length = wintypes.DWORD(len(path))
            if not _kernel32.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(length)):
                return "unknown"
            image = Path(path.value).name.casefold()
        finally:
            _kernel32.CloseHandle(process)
        if self._foreground_identity() != window:
            return "unknown"
        if image in _EDITOR_IMAGES.get(editor, ()):
            return "editor"
        return "search" if image in _SEARCH_IMAGES else "other"

    @staticmethod
    def _taskbar_identity() -> tuple[int, int] | None:
        hwnd = _user32.FindWindowW("Shell_TrayWnd", None)
        if not hwnd or not _user32.IsWindowVisible(hwnd):
            return None
        window = RealRuntime._window_identity(hwnd)
        shell = RealRuntime._window_identity(_user32.GetShellWindow())
        return window if shell[1] and window[1] == shell[1] else None

    @staticmethod
    def _top_window(x: int, y: int) -> int:
        hwnd = _user32.WindowFromPoint(wintypes.POINT(x, y))
        return int((_user32.GetAncestor(hwnd, GA_ROOT) or hwnd) if hwnd else 0)

    def start_esc_watcher(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Call *callback* (from a watcher thread) when Esc is pressed twice within 1s."""
        if IS_WIN:
            def escape_down() -> bool:
                return bool(_user32.GetAsyncKeyState(0x1B) & 0x8000)
        elif IS_MAC:
            escape_down = mac_native.escape_down
        else:
            return lambda: None
        stop = threading.Event()

        def run() -> None:
            presses: list[float] = []
            prev_down = False
            while not stop.wait(0.03):
                try:
                    down = escape_down()
                except Exception:  # noqa: BLE001
                    return
                if down and not prev_down:
                    now = time.monotonic()
                    presses = [t for t in presses if now - t <= 1.0]
                    presses.append(now)
                    if len(presses) >= 2:
                        presses.clear()
                        try:
                            callback()
                        except Exception:  # noqa: BLE001
                            pass
                prev_down = down

        thread = threading.Thread(target=run, name="openskydive-esc-watcher", daemon=True)
        thread.start()
        self._esc_stop = stop

        def stopper() -> None:
            stop.set()

        return stopper

    def close(self) -> None:
        try:
            if IS_WIN:
                self._release_win_inputs()
            else:
                self._release_unix()
        except Exception:  # noqa: BLE001
            pass
        # Release held input before waiting for a native observation to finish.
        if getattr(self, "_isolated", None) is not None:
            self._isolated.close()
        if getattr(self, "controls", None) is not None:
            self.controls.close()
        if self._esc_stop is not None:
            self._esc_stop.set()
        hook = getattr(self, "_mouse_hook", None)
        if hook is not None:
            hook.close()
            self._mouse_hook = None
        if getattr(self, "_grabber", None) is not None:
            self._grabber.close()
        if self._overlay is not None:
            self._overlay.close()
            self._overlay = None
        dxcam_lock = getattr(self, "_dxcam_lock", None)
        if dxcam_lock is not None:
            with dxcam_lock:
                cam = getattr(self, "_dxcam", None)
                self._dxcam = None
                if cam is not None:
                    try:
                        cam.release()
                    except Exception:  # noqa: BLE001
                        pass
