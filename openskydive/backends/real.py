"""Real desktop runtime.

Windows is first-class: capture uses ``mss`` when installed (fast DXGI/GDI
grab) with Pillow ``ImageGrab`` as fallback; input uses Win32 ``SendInput`` /
``SetCursorPos`` through ctypes; annotations use a click-through Tk overlay; a
background thread watches for a global double-Esc stop gesture.

macOS and Linux are supported on a best-effort basis through standard OS tools
(``screencapture`` + ``cliclick``/``osascript``; ``grim``/``scrot`` + ``xdotool``).
"""

from __future__ import annotations

import asyncio
import ctypes
import ctypes.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from io import BytesIO
from typing import Any, Callable

from PIL import Image, ImageGrab

from ..actions import Action
from .base import ActionResult, Runtime
from .overlay import ScreenOverlay

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"
_X11_THREADS_INIT = False
_X11_INIT_LOCK = threading.Lock()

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

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    _user32 = ctypes.windll.user32
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    _user32.SendInput.restype = wintypes.UINT
    _user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    _user32.SetCursorPos.restype = wintypes.BOOL
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.VkKeyScanW.argtypes = [wintypes.WCHAR]
    _user32.VkKeyScanW.restype = ctypes.c_short
    _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _user32.GetAsyncKeyState.restype = ctypes.c_short
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int

    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_MIDDLEDOWN = 0x0020
    MOUSEEVENTF_MIDDLEUP = 0x0040
    MOUSEEVENTF_WHEEL = 0x0800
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
    }
    for _i in range(1, 13):
        _VK[f"f{_i}"] = 0x6F + _i

    _EXTENDED_VKS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D}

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


def _enable_dpi_awareness() -> None:
    if not IS_WIN:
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


class RealRuntime(Runtime):
    mode = "real"

    def __init__(self) -> None:
        _enable_dpi_awareness()
        self._thread_local = threading.local()
        self._overlay: ScreenOverlay | None = None
        self._overlay_lock = threading.Lock()
        self._x11_lock = threading.Lock()
        self._x11: Any = None
        self._x11_dpy: Any = None
        self._x11_esc_keycode: int = 9
        self._injecting_input = threading.Event()
        self._size = self._detect_size()
        self._esc_stop: threading.Event | None = None

    # ------------------------------------------------------------------ basics
    def _detect_size(self) -> tuple[int, int]:
        if IS_WIN:
            w = int(_user32.GetSystemMetrics(0)) or 1280
            h = int(_user32.GetSystemMetrics(1)) or 720
            return (w, h)
        if IS_MAC:
            try:
                out = subprocess.check_output(
                    ["osascript", "-e", 'tell application "Finder" to get bounds of window of desktop'],
                    timeout=5,
                    text=True,
                )
                parts = [int(p.strip()) for p in out.split(",")]
                if len(parts) == 4:
                    return (max(1, parts[2]), max(1, parts[3]))
            except Exception:  # noqa: BLE001
                pass
        try:
            img = self._capture_linux() if not IS_MAC else self._capture_mac()
            return img.size
        except Exception:  # noqa: BLE001
            return (1280, 720)

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    # ----------------------------------------------------------------- capture
    async def capture(self) -> Image.Image:
        return await asyncio.to_thread(self._capture_sync)

    def _capture_sync(self) -> Image.Image:
        if IS_WIN:
            return self._capture_windows()
        if IS_MAC:
            return self._capture_mac()
        return self._capture_linux()

    def _capture_windows(self) -> Image.Image:
        try:
            import mss  # type: ignore

            mss_obj = getattr(self._thread_local, "mss", None)
            if mss_obj is None:
                mss_obj = mss.mss()
                self._thread_local.mss = mss_obj
            mon = mss_obj.monitors[1] if len(mss_obj.monitors) > 1 else mss_obj.monitors[0]
            shot = mss_obj.grab(mon)
            # Let Pillow unpack BGRX in native code. The fourth byte is not reliable alpha.
            bgra = getattr(shot, "bgra", None)
            if isinstance(bgra, (bytes, bytearray, memoryview)):
                return Image.frombytes("RGB", shot.size, bytes(bgra), "raw", "BGRX")
            return Image.frombytes("RGB", shot.size, shot.rgb)
        except Exception:  # noqa: BLE001
            return ImageGrab.grab().convert("RGB")

    def _capture_mac(self) -> Image.Image:
        fd, path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            subprocess.run(["screencapture", "-x", "-t", "jpg", path], check=True, timeout=10, capture_output=True)
            with Image.open(path) as im:
                img = im.convert("RGB")
            if img.size != self._size and self._size[0] > 0:
                # Retina captures are 2x logical points; scale to logical coordinates.
                ratio = self._size[0] / float(img.width)
                if 0.5 <= ratio <= 1.0:
                    img = img.resize(self._size, Image.LANCZOS)
            return img
        except FileNotFoundError as exc:
            raise RuntimeError("screencapture not found — real capture is unavailable on this host.") from exc
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _capture_linux(self) -> Image.Image:
        errors: list[str] = []
        has_display = bool(os.environ.get("DISPLAY"))
        has_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))

        def _try_grim() -> Image.Image | None:
            grim = shutil.which("grim")
            if not grim:
                return None
            try:
                data = subprocess.check_output([grim, "-t", "jpeg", "-"], timeout=10, stderr=subprocess.DEVNULL)
                with Image.open(BytesIO(data)) as im:
                    return im.convert("RGB")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"grim: {exc}")
                return None

        if has_wayland:
            img = _try_grim()
            if img is not None:
                return img

        if has_display:
            self._load_libx11()
            try:
                import mss  # type: ignore

                mss_obj = getattr(self._thread_local, "mss", None)
                if mss_obj is None:
                    mss_obj = mss.mss()
                    self._thread_local.mss = mss_obj
                mon = mss_obj.monitors[1] if len(mss_obj.monitors) > 1 else mss_obj.monitors[0]
                shot = mss_obj.grab(mon)
                return Image.frombytes("RGB", shot.size, shot.rgb)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"mss: {exc}")

        for tool, args in (
            ("import", ["-window", "root", "jpg:-"]),
            ("scrot", []),
            ("gnome-screenshot", ["-f"]),
        ):
            exe = shutil.which(tool)
            if not exe:
                continue
            try:
                if tool == "import":
                    data = subprocess.check_output([exe, *args], timeout=10, stderr=subprocess.DEVNULL)
                    with Image.open(BytesIO(data)) as im:
                        return im.convert("RGB")
                with tempfile.TemporaryDirectory(prefix="openskydive-shot-") as tmpdir:
                    # Use a non-existent filename inside a fresh directory so scrot 1.10+ writes cleanly.
                    tmp = os.path.join(tmpdir, "shot.jpg")
                    subprocess.run([exe, *args, tmp], check=True, timeout=10, capture_output=True)
                    with Image.open(tmp) as im:
                        return im.convert("RGB")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{tool}: {exc}")

        if not has_wayland:
            img = _try_grim()
            if img is not None:
                return img

        raise RuntimeError(
            "No supported screen-capture tool found on Linux (install mss/X11, ImageMagick import, scrot, gnome-screenshot or grim)."
            + (f" Tried: {'; '.join(errors)}" if errors else "")
        )

    # ----------------------------------------------------------------- execute
    async def execute(self, action: Action, *, cursor_speed: int = 1800, annotate_ttl_ms: int = 4000) -> ActionResult:
        return await asyncio.to_thread(self._execute_sync, action, cursor_speed, annotate_ttl_ms)

    def _execute_sync(self, action: Action, cursor_speed: int, annotate_ttl_ms: int) -> ActionResult:
        t = action.type
        if t == "annotate":
            overlay = self._get_overlay()
            if overlay is None or not overlay.available:
                return ActionResult(True, "Annotation recorded (desktop overlay unavailable; mirrored in console).")
            ttl = action.ttl_ms or annotate_ttl_ms
            overlay.show(action.to_dict(), ttl)
            return ActionResult(True, f"Drew {action.shape} annotation on screen.")
        if t == "wait":
            return ActionResult(True, "Waited.")
        if IS_WIN:
            return self._execute_windows(action, cursor_speed)
        if IS_MAC:
            return self._execute_mac(action, cursor_speed)
        return self._execute_linux(action, cursor_speed)

    # ---------------------------------------------------------- Windows input
    def _cursor_pos_win(self) -> tuple[int, int] | None:
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return None

    def cursor_pos(self) -> tuple[int, int] | None:
        if IS_WIN:
            return self._cursor_pos_win()
        if not IS_MAC:
            return self._cursor_pos_linux()
        return None

    # ------------------------------------------------------- Linux X11 helpers
    @staticmethod
    def _load_libx11() -> Any | None:
        global _X11_THREADS_INIT
        if IS_WIN or IS_MAC or not os.environ.get("DISPLAY"):
            return None
        lib_name = ctypes.util.find_library("X11") or "libX11.so.6"
        try:
            x11 = ctypes.CDLL(lib_name)
        except OSError:
            return None
        if not _X11_THREADS_INIT:
            with _X11_INIT_LOCK:
                if not _X11_THREADS_INIT:
                    try:
                        x11.XInitThreads.argtypes = []
                        x11.XInitThreads.restype = ctypes.c_int
                        x11.XInitThreads()
                    except Exception:  # noqa: BLE001
                        pass
                    _X11_THREADS_INIT = True
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XCloseDisplay.restype = ctypes.c_int
        x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        x11.XDefaultRootWindow.restype = ctypes.c_ulong
        x11.XQueryPointer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint),
        ]
        x11.XQueryPointer.restype = ctypes.c_int
        x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
        x11.XQueryKeymap.restype = ctypes.c_int
        x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        return x11

    def _ensure_x11_locked(self) -> tuple[Any, Any] | None:
        if self._x11_dpy is not None and self._x11 is not None:
            return self._x11, self._x11_dpy
        x11 = self._x11 or self._load_libx11()
        if x11 is None:
            return None
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return None
        self._x11 = x11
        self._x11_dpy = dpy
        try:
            kc = int(x11.XKeysymToKeycode(dpy, 0xFF1B))
            if kc > 0:
                self._x11_esc_keycode = kc
        except Exception:  # noqa: BLE001
            pass
        return x11, dpy

    def _x11_query_pointer(self) -> tuple[int, int] | None:
        if not os.environ.get("DISPLAY"):
            return None
        with self._x11_lock:
            pair = self._ensure_x11_locked()
            if pair is None:
                return None
            x11, dpy = pair
            try:
                root = x11.XDefaultRootWindow(dpy)
                root_ret = ctypes.c_ulong()
                child_ret = ctypes.c_ulong()
                root_x = ctypes.c_int()
                root_y = ctypes.c_int()
                win_x = ctypes.c_int()
                win_y = ctypes.c_int()
                mask = ctypes.c_uint()
                ok = x11.XQueryPointer(
                    dpy,
                    root,
                    ctypes.byref(root_ret),
                    ctypes.byref(child_ret),
                    ctypes.byref(root_x),
                    ctypes.byref(root_y),
                    ctypes.byref(win_x),
                    ctypes.byref(win_y),
                    ctypes.byref(mask),
                )
                if ok:
                    return (int(root_x.value), int(root_y.value))
            except Exception:  # noqa: BLE001
                return None
        return None

    def _x11_query_keymap(self) -> bytes | None:
        if not os.environ.get("DISPLAY"):
            return None
        with self._x11_lock:
            pair = self._ensure_x11_locked()
            if pair is None:
                return None
            x11, dpy = pair
            try:
                buf = (ctypes.c_char * 32)()
                x11.XQueryKeymap(dpy, buf)
                return bytes(buf)
            except Exception:  # noqa: BLE001
                return None

    def _cursor_pos_linux(self) -> tuple[int, int] | None:
        if not os.environ.get("DISPLAY"):
            return None
        pos = self._x11_query_pointer()
        if pos is not None:
            return pos
        xdotool = shutil.which("xdotool")
        if not xdotool:
            return None
        try:
            out = subprocess.check_output(
                [xdotool, "getmouselocation", "--shell"],
                timeout=2,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            mx = re.search(r"(?:^|\s)X=(-?\d+)", out)
            my = re.search(r"(?:^|\s)Y=(-?\d+)", out)
            if mx and my:
                return (int(mx.group(1)), int(my.group(1)))
        except Exception:  # noqa: BLE001
            pass
        return None

    def human_keyboard_active(self) -> bool:
        if IS_WIN or IS_MAC or self._injecting_input.is_set() or not os.environ.get("DISPLAY"):
            return False
        keymap = self._x11_query_keymap()
        if not keymap or len(keymap) < 32:
            return False
        esc_kc = int(getattr(self, "_x11_esc_keycode", 9) or 9)
        esc_byte = esc_kc >> 3
        esc_mask = ~(1 << (esc_kc & 7)) & 0xFF
        for idx, b in enumerate(keymap[:32]):
            val = b & esc_mask if idx == esc_byte else b
            if val != 0:
                return True
        return False

    def _active_window_linux(self) -> str | None:
        if not os.environ.get("DISPLAY"):
            return None
        xdotool = shutil.which("xdotool")
        if not xdotool:
            return None
        try:
            out = subprocess.check_output(
                [xdotool, "getactivewindow", "getwindowname"],
                timeout=1.5,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            title = out.strip()
            return title or None
        except Exception:  # noqa: BLE001
            return None

    def _make_linux_esc_poller(self) -> tuple[Callable[[], bool], Callable[[], None]] | None:
        x11 = self._load_libx11()
        if x11 is None:
            return None
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return None
        kc = int(x11.XKeysymToKeycode(dpy, 0xFF1B)) or 9
        byte_idx = kc >> 3
        bit_mask = 1 << (kc & 7)
        buf = (ctypes.c_char * 32)()

        def is_esc_down() -> bool:
            x11.XQueryKeymap(dpy, buf)
            return bool(bytes(buf)[byte_idx] & bit_mask)

        def cleanup() -> None:
            try:
                x11.XCloseDisplay(dpy)
            except Exception:  # noqa: BLE001
                pass

        return is_esc_down, cleanup

    def _move_to_win(self, x: int, y: int, speed: int) -> None:
        x, y = int(x), int(y)
        if speed <= 0:
            _set_cursor_pos(x, y)
            return
        cur = self._cursor_pos_win()
        if cur is None:
            _set_cursor_pos(x, y)
            return
        dx, dy = x - cur[0], y - cur[1]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < 2:
            _set_cursor_pos(x, y)
            return
        duration = max(0.02, min(0.45, dist / float(speed)))
        steps = max(1, min(60, int(duration / 0.008)))
        for i in range(1, steps + 1):
            frac = i / steps
            _set_cursor_pos(int(round(cur[0] + dx * frac)), int(round(cur[1] + dy * frac)))
            time.sleep(duration / steps)
        _set_cursor_pos(x, y)

    def _click_win(self, x: int, y: int, button: str, count: int, speed: int) -> None:
        self._move_to_win(x, y, speed)
        if button == "right":
            down, up = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        elif button == "middle":
            down, up = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        else:
            down, up = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP
        for _ in range(max(1, count)):
            _send_inputs([_mouse_input(down)])
            try:
                time.sleep(0.02)
            finally:
                _send_inputs([_mouse_input(up)])
            if count > 1:
                time.sleep(0.05)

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

    def _press_vk_win(self, vk: int) -> None:
        flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
        _send_inputs([_key_input(vk=vk, flags=flags), _key_input(vk=vk, flags=flags | KEYEVENTF_KEYUP)])

    def _press_chord_win(self, combo: str) -> None:
        tokens = [tok.strip() for tok in combo.replace(" ", "+").split("+") if tok.strip()]
        if not tokens:
            return
        vks: list[tuple[int, bool]] = [self._resolve_vk(tok) for tok in tokens]
        pressed: list[int] = []
        try:
            for vk, needs_shift in vks[:-1]:
                flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
                _send_inputs([_key_input(vk=vk, flags=flags)])
                pressed.append(vk)
                if needs_shift and 0x10 not in pressed:
                    _send_inputs([_key_input(vk=0x10)])
                    pressed.append(0x10)
                time.sleep(0.012)
            final_vk, final_shift = vks[-1]
            if final_shift and 0x10 not in pressed:
                _send_inputs([_key_input(vk=0x10)])
                pressed.append(0x10)
            flags = KEYEVENTF_EXTENDEDKEY if final_vk in _EXTENDED_VKS else 0
            _send_inputs([_key_input(vk=final_vk, flags=flags)])
            pressed.append(final_vk)
            time.sleep(0.02)
        finally:
            release_error: Exception | None = None
            for vk in reversed(pressed):
                flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
                try:
                    _send_inputs([_key_input(vk=vk, flags=flags | KEYEVENTF_KEYUP)])
                except Exception as exc:  # noqa: BLE001 - keep releasing remaining keys
                    if release_error is None:
                        release_error = exc
                time.sleep(0.008)
            if release_error is not None and sys.exc_info()[0] is None:
                raise release_error

    def _type_win(self, text: str) -> None:
        for ch in text:
            if ch == "\n":
                self._press_vk_win(0x0D)
                continue
            if ch == "\r":
                continue
            if ch == "\t":
                self._press_vk_win(0x09)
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
            time.sleep(0.001)

    def _execute_windows(self, action: Action, speed: int) -> ActionResult:
        t = action.type
        try:
            if t in {"click", "double_click", "right_click"}:
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                button = "right" if t == "right_click" else "left"
                count = 2 if t == "double_click" else 1
                self._click_win(action.x, action.y, button, count, speed)
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing move coordinates.")
                self._move_to_win(action.x, action.y, speed)
                return ActionResult(True, f"Moved cursor to ({action.x}, {action.y}).")
            if t == "drag":
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                self._move_to_win(action.x, action.y, speed)
                _send_inputs([_mouse_input(MOUSEEVENTF_LEFTDOWN)])
                try:
                    cur = self._cursor_pos_win() or (action.x, action.y)
                    dx, dy = action.to_x - cur[0], action.to_y - cur[1]
                    dist = (dx * dx + dy * dy) ** 0.5
                    duration = max(0.05, min(0.6, dist / float(max(speed, 400))))
                    steps = max(2, min(60, int(duration / 0.01)))
                    for i in range(1, steps + 1):
                        frac = i / steps
                        _set_cursor_pos(int(round(cur[0] + dx * frac)), int(round(cur[1] + dy * frac)))
                        time.sleep(duration / steps)
                finally:
                    _send_inputs([_mouse_input(MOUSEEVENTF_LEFTUP)])
                return ActionResult(True, f"Dragged ({action.x}, {action.y}) → ({action.to_x}, {action.to_y}).")
            if t == "scroll":
                if action.x is not None and action.y is not None:
                    self._move_to_win(action.x, action.y, speed)
                amount = int(action.amount or 0)
                if amount == 0:
                    return ActionResult(True, "Scrolled 0.")
                direction = -120 if amount > 0 else 120  # positive action.amount = scroll down
                for _ in range(abs(amount)):
                    _send_inputs([_mouse_input(MOUSEEVENTF_WHEEL, data=direction)])
                    time.sleep(0.012)
                return ActionResult(True, f"Scrolled {amount:+d}.")
            if t == "type":
                self._type_win(action.text or "")
                return ActionResult(True, f"Typed {len(action.text or '')} characters.")
            if t == "key":
                self._press_chord_win(action.keys or "")
                return ActionResult(True, f"Pressed {action.keys}.")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed: {type(exc).__name__}: {exc}")
        return ActionResult(False, f"Unsupported action: {t}")

    # ------------------------------------------------------- macOS / Linux
    @staticmethod
    def _run(cmd: list[str], *, timeout: int = 10) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, check=True, timeout=timeout, capture_output=True)

    @staticmethod
    def _applescript_escape(text: str) -> str:
        return (
            text.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\r\n", "\\n")
            .replace("\r", "\\n")
            .replace("\n", "\\n")
        )

    def _require(self, tool: str) -> str:
        exe = shutil.which(tool)
        if not exe:
            raise RuntimeError(f"'{tool}' is required for real desktop control on this platform (install it and retry).")
        return exe

    def _execute_mac(self, action: Action, speed: int) -> ActionResult:
        t = action.type
        try:
            if t in {"click", "double_click", "right_click"}:
                cliclick = self._require("cliclick")
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                cp = f"{int(action.x)},{int(action.y)}"
                if t == "right_click":
                    cmd = f"rc:{cp}"
                elif t == "double_click":
                    cmd = f"dc:{cp}"
                else:
                    cmd = f"c:{cp}"
                self._run([cliclick, "w:120", "m:" + cp, cmd])
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                cliclick = self._require("cliclick")
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing move coordinates.")
                self._run([cliclick, f"m:{int(action.x)},{int(action.y)}"])
                return ActionResult(True, f"Moved cursor to ({action.x}, {action.y}).")
            if t == "drag":
                cliclick = self._require("cliclick")
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                try:
                    self._run(
                        [
                            cliclick,
                            f"m:{int(action.x)},{int(action.y)}",
                            "dd:.",
                            f"m:{int(action.to_x)},{int(action.to_y)}",
                            "du:.",
                        ]
                    )
                except Exception:
                    try:
                        self._run([cliclick, "du:."])
                    except Exception:  # noqa: BLE001
                        pass
                    raise
                return ActionResult(True, f"Dragged to ({action.to_x}, {action.to_y}).")
            if t == "scroll":
                cliclick = self._require("cliclick")
                if action.x is not None and action.y is not None:
                    self._run([cliclick, f"m:{int(action.x)},{int(action.y)}"])
                amount = int(action.amount or 0)
                if amount == 0:
                    return ActionResult(True, "Scrolled 0.")
                direction = "d" if amount > 0 else "u"  # cliclick: w: wait, kd/ku; scrolling via "w" unsupported
                # cliclick has no scroll verb; fall back to System Events arrow/wheel via osascript.
                script = f'tell application "System Events" to scroll {direction} {abs(amount)}'
                self._run(["osascript", "-e", script])
                return ActionResult(True, f"Scrolled {amount:+d}.")
            if t == "type":
                text = action.text or ""
                escaped = self._applescript_escape(text)
                self._run(["osascript", "-e", f'tell application "System Events" to keystroke "{escaped}"'])
                return ActionResult(True, f"Typed {len(text)} characters.")
            if t == "key":
                self._press_chord_mac(action.keys or "")
                return ActionResult(True, f"Pressed {action.keys}.")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed: {type(exc).__name__}: {exc}")
        return ActionResult(False, f"Unsupported action: {t}")

    def _press_chord_mac(self, combo: str) -> None:
        tokens = [tok.strip().lower() for tok in combo.replace(" ", "+").split("+") if tok.strip()]
        mods = {"ctrl": "control down", "control": "control down", "shift": "shift down", "alt": "option down", "option": "option down", "cmd": "command down", "command": "command down"}
        using = [mods[tok] for tok in tokens[:-1] if tok in mods]
        key = tokens[-1] if tokens else ""
        special = {"enter": "return", "return": "return", "esc": "escape", "escape": "escape", "tab": "tab", "space": "space", "delete": "delete", "backspace": "delete", "up": "up arrow", "down": "down arrow", "left": "left arrow", "right": "right arrow"}
        key_map = {"up arrow": 126, "down arrow": 125, "left arrow": 123, "right arrow": 124, "return": 36, "escape": 53, "tab": 48, "space": 49, "delete": 51}
        key_name = special.get(key, key)
        if key_name in key_map:
            script = f'tell application "System Events" to key code {key_map[key_name]}' + (f" using {{{', '.join(using)}}}" if using else "")
        else:
            escaped_key = self._applescript_escape(key_name)
            script = f'tell application "System Events" to keystroke "{escaped_key}"' + (f" using {{{', '.join(using)}}}" if using else "")
        self._run(["osascript", "-e", script])

    @staticmethod
    def _is_terminal_window(title: str | None) -> bool:
        if not title:
            return False
        low = title.lower()
        return any(tok in low for tok in ("terminal", "xterm", "konsole", "alacritty", "kitty", "wezterm", "urxvt", "tmux"))

    def _type_linux(self, xdotool: str, text: str) -> str:
        if not text:
            return "Typed 0 characters."
        if text.isascii():
            self._run([xdotool, "type", "--clearmodifiers", "--delay", "12", "--", text], timeout=30)
            return f"Typed {len(text)} characters."
        # Non-ASCII / CJK (e.g. Chinese) on X11 is unreliable with xdotool type; use clipboard paste when available.
        xclip = shutil.which("xclip")
        xsel = shutil.which("xsel")
        if xclip or xsel:
            cmd = [xclip, "-selection", "clipboard", "-in"] if xclip else [xsel, "--clipboard", "--input"]
            # Redirect stdout/stderr to DEVNULL so xclip's background selection owner never hangs subprocess.run.
            subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=5,
            )
            time.sleep(0.04)
            paste_chord = "ctrl+shift+v" if self._is_terminal_window(self._active_window_linux()) else "ctrl+v"
            self._run([xdotool, "key", "--clearmodifiers", paste_chord], timeout=10)
            time.sleep(0.04)
            return f"Pasted {len(text)} Unicode characters via clipboard ({paste_chord})."
        self._run([xdotool, "type", "--clearmodifiers", "--delay", "20", "--", text], timeout=30)
        return f"Typed {len(text)} characters (xclip/xsel missing; fallback xdotool type)."

    def _press_chord_linux(self, xdotool: str, raw_keys: str) -> None:
        tokens = [tok.strip().lower() for tok in raw_keys.replace(" ", "+").split("+") if tok.strip()]
        alias = {
            "ctrl": "ctrl",
            "control": "ctrl",
            "alt": "Alt_L",
            "option": "Alt_L",
            "shift": "Shift_L",
            "super": "Super_L",
            "meta": "Super_L",
            "win": "Super_L",
            "cmd": "Super_L",
            "command": "Super_L",
            "enter": "Return",
            "return": "Return",
            "esc": "Escape",
            "escape": "Escape",
            "delete": "Delete",
            "del": "Delete",
            "backspace": "BackSpace",
            "bksp": "BackSpace",
            "tab": "Tab",
            "space": "space",
            "up": "Up",
            "down": "Down",
            "left": "Left",
            "right": "Right",
            "home": "Home",
            "end": "End",
            "pageup": "Page_Up",
            "pgup": "Page_Up",
            "pagedown": "Page_Down",
            "pgdn": "Page_Down",
            "insert": "Insert",
            "ins": "Insert",
        }
        for i in range(1, 13):
            alias[f"f{i}"] = f"F{i}"
        combo = "+".join(alias.get(tok, tok) for tok in tokens)
        if combo:
            self._run([xdotool, "key", "--clearmodifiers", combo])

    def _execute_linux(self, action: Action, speed: int) -> ActionResult:
        t = action.type
        self._injecting_input.set()
        try:
            xdotool = self._require("xdotool")
            if t in {"click", "double_click", "right_click"}:
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                button = 3 if t == "right_click" else 1
                repeat = 2 if t == "double_click" else 1
                self._run([xdotool, "mousemove", "--sync", str(action.x), str(action.y)])
                self._run([xdotool, "click", "--repeat", str(repeat), "--delay", "60", str(button)])
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing move coordinates.")
                self._run([xdotool, "mousemove", "--sync", str(int(action.x)), str(int(action.y))])
                return ActionResult(True, f"Moved cursor to ({action.x}, {action.y}).")
            if t == "drag":
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                self._run([xdotool, "mousemove", "--sync", str(int(action.x)), str(int(action.y))])
                self._run([xdotool, "mousedown", "1"])
                try:
                    self._run([xdotool, "mousemove", "--sync", str(int(action.to_x)), str(int(action.to_y))])
                except Exception:
                    try:
                        self._run([xdotool, "mouseup", "1"])
                    except Exception:  # noqa: BLE001
                        pass
                    raise
                self._run([xdotool, "mouseup", "1"])
                return ActionResult(True, f"Dragged to ({action.to_x}, {action.to_y}).")
            if t == "scroll":
                if action.x is not None and action.y is not None:
                    self._run([xdotool, "mousemove", "--sync", str(action.x), str(action.y)])
                amount = int(action.amount or 0)
                if amount == 0:
                    return ActionResult(True, "Scrolled 0.")
                button = 5 if amount > 0 else 4
                for _ in range(abs(amount)):
                    self._run([xdotool, "click", str(button)])
                return ActionResult(True, f"Scrolled {amount:+d}.")
            if t == "type":
                detail = self._type_linux(xdotool, action.text or "")
                return ActionResult(True, detail)
            if t == "key":
                self._press_chord_linux(xdotool, action.keys or "")
                return ActionResult(True, f"Pressed {action.keys}.")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed: {type(exc).__name__}: {exc}")
        finally:
            self._injecting_input.clear()
        return ActionResult(False, f"Unsupported action: {t}")

    # ------------------------------------------------------- overlay & utils
    def _get_overlay(self) -> ScreenOverlay | None:
        if self._overlay is not None:
            return self._overlay
        with self._overlay_lock:
            if self._overlay is None:
                try:
                    self._overlay = ScreenOverlay(*self._size)
                except Exception:  # noqa: BLE001
                    self._overlay = None
            return self._overlay

    def clear_annotations(self) -> None:
        if self._overlay is not None:
            self._overlay.clear()

    def metadata(self) -> dict[str, Any]:
        info: dict[str, Any] = {"mode": "real"}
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
        elif not IS_MAC:
            title = self._active_window_linux()
            if title:
                info["active_window"] = title
        return info

    # ------------------------------------------------- global double-Esc stop
    def start_esc_watcher(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Call *callback* (from a watcher thread) when Esc is pressed twice within 1s."""
        if IS_MAC:
            return lambda: None
        if not IS_WIN:
            poller = self._make_linux_esc_poller()
            if poller is None:
                return lambda: None
            is_esc_down, cleanup = poller
            stop = threading.Event()

            def run_linux() -> None:
                presses: list[float] = []
                prev_down = False
                try:
                    while not stop.wait(0.03):
                        try:
                            down = bool(is_esc_down())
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
                finally:
                    cleanup()

            thread = threading.Thread(target=run_linux, name="openskydive-esc-watcher", daemon=True)
            thread.start()
            self._esc_stop = stop
            return stop.set

        stop = threading.Event()

        def run() -> None:
            presses: list[float] = []
            prev_down = False
            while not stop.wait(0.03):
                try:
                    down = bool(_user32.GetAsyncKeyState(0x1B) & 0x8000)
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
        if self._esc_stop is not None:
            self._esc_stop.set()
        if self._overlay is not None:
            self._overlay.close()
            self._overlay = None
        if hasattr(self, "_x11_lock"):
            with self._x11_lock:
                if self._x11_dpy is not None and self._x11 is not None:
                    try:
                        self._x11.XCloseDisplay(self._x11_dpy)
                    except Exception:  # noqa: BLE001
                        pass
                self._x11_dpy = None
