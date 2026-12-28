"""macOS system calls for input, window identity, takeover detection and capture.

Everything here goes through ctypes, so the client needs no extra package and no
helper process. Nothing in this module asks for a permission: callers check the
passive preflights in :mod:`.permissions` first. Coordinates are logical points
on the main display, whose origin is the top left corner of the desktop.
"""

from __future__ import annotations

import ctypes
import threading
import time
import unicodedata
from ctypes import POINTER, byref, c_bool, c_char_p, c_double, c_int, c_int32, c_int64
from ctypes import c_long, c_size_t, c_uint8, c_uint16, c_uint32, c_uint64, c_ulong, c_void_p
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Iterator

from PIL import Image

_FRAMEWORKS = "/System/Library/Frameworks/{0}.framework/{0}"
# Stamped on every event this client posts. Hardware and other programs leave it unset.
EVENT_MARK = 0x0D17E5

LEFT, RIGHT, MIDDLE = "left", "right", "middle"
# Button number, then the CGEventType values for down, up and dragged.
_BUTTONS = {LEFT: (0, 1, 2, 6), RIGHT: (1, 3, 4, 7), MIDDLE: (2, 25, 26, 27)}
_MOVED, _SCROLL = 5, 22
_DOWN_EVENTS = (1, 3, 25)
_MOVE_EVENTS = (_MOVED, 6, 7, 27)
_TAP_DISABLED = (0xFFFFFFFE, 0xFFFFFFFF)

# CGEventField
_CLICK_STATE, _USER_DATA = 1, 42
_SCROLL_DELTAS = (96, 97)
_MOMENTUM_PHASE = 123

FLAGS = {"shift": 0x20000, "ctrl": 0x40000, "alt": 0x80000, "meta": 0x100000}
_FN, _NUMERIC_PAD = 0x800000, 0x200000
MODIFIER_CODES = {"meta": 55, "shift": 56, "alt": 58, "ctrl": 59}

# Virtual key codes name positions on the keyboard, not characters.
KEY_CODES = {
    "enter": 36, "tab": 48, "space": 49, "backspace": 51, "esc": 53, "capslock": 57,
    "delete": 51, "forwarddelete": 117, "insert": 114, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
    "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
}
# A real keyboard sets these flags too. System shortcuts such as Mission Control compare them.
_KEY_FLAGS = {
    **{name: _FN for name in ("forwarddelete", "insert", "home", "end", "pageup", "pagedown")},
    **{name: _FN | _NUMERIC_PAD for name in ("left", "right", "up", "down")},
    **{f"f{i}": _FN for i in range(1, 13)},
}
_NAMED_CHARACTERS = {
    "minus": "-", "equal": "=", "plus": "+", "comma": ",", "period": ".", "slash": "/", "backslash": "\\",
    "semicolon": ";", "quote": "'", "backquote": "`", "bracketleft": "[", "bracketright": "]",
}
_ANSI_CODES = {
    **dict(zip("asdfhgzxcv", range(10))), **dict(zip("bqweryt", range(11, 18))),
    "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29,
    "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41,
    "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "`": 50,
}
_ANSI_SHIFTED = dict(zip('~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./"))
MEDIA_KEYS = {"media_play_pause": 16, "playpause": 16}


class _Point(ctypes.Structure):
    _fields_ = [("x", c_double), ("y", c_double)]


class _Rect(ctypes.Structure):
    _fields_ = [("x", c_double), ("y", c_double), ("width", c_double), ("height", c_double)]


class _ProcessSerialNumber(ctypes.Structure):
    _fields_ = [("high", c_uint32), ("low", c_uint32)]


_TapCallback = ctypes.CFUNCTYPE(c_void_p, c_void_p, c_uint32, c_void_p, c_void_p)


def _bind(library: ctypes.CDLL, signatures: dict[str, tuple[Any, list[Any]]]) -> SimpleNamespace:
    bound = {}
    for name, (result, arguments) in signatures.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
        bound[name] = function
    return SimpleNamespace(**bound)


@lru_cache(maxsize=1)
def _cf() -> SimpleNamespace:
    library = ctypes.CDLL(_FRAMEWORKS.format("CoreFoundation"))
    api = _bind(library, {
        "CFRelease": (None, [c_void_p]),
        "CFRetain": (c_void_p, [c_void_p]),
        "CFEqual": (c_bool, [c_void_p, c_void_p]),
        "CFHash": (c_ulong, [c_void_p]),
        "CFGetTypeID": (c_ulong, [c_void_p]),
        "CFStringGetTypeID": (c_ulong, []),
        "CFStringCreateWithCString": (c_void_p, [c_void_p, c_char_p, c_uint32]),
        "CFStringGetLength": (c_long, [c_void_p]),
        "CFStringGetCString": (c_bool, [c_void_p, c_char_p, c_long, c_uint32]),
        "CFArrayCreate": (c_void_p, [c_void_p, POINTER(c_void_p), c_long, c_void_p]),
        "CFArrayGetTypeID": (c_ulong, []),
        "CFArrayGetCount": (c_long, [c_void_p]),
        "CFArrayGetValueAtIndex": (c_void_p, [c_void_p, c_long]),
        "CFDictionaryGetValue": (c_void_p, [c_void_p, c_void_p]),
        "CFNumberGetTypeID": (c_ulong, []),
        "CFNumberGetValue": (c_bool, [c_void_p, c_int, c_void_p]),
        "CFBooleanGetTypeID": (c_ulong, []),
        "CFBooleanGetValue": (c_bool, [c_void_p]),
        "CFDataGetLength": (c_long, [c_void_p]),
        "CFDataGetBytePtr": (c_void_p, [c_void_p]),
        "CFMachPortCreateRunLoopSource": (c_void_p, [c_void_p, c_void_p, c_long]),
        "CFMachPortInvalidate": (None, [c_void_p]),
        "CFRunLoopGetCurrent": (c_void_p, []),
        "CFRunLoopAddSource": (None, [c_void_p, c_void_p, c_void_p]),
        "CFRunLoopRunInMode": (c_int32, [c_void_p, c_double, c_bool]),
    })
    api.default_mode = c_void_p.in_dll(library, "kCFRunLoopDefaultMode")
    api.true = c_void_p.in_dll(library, "kCFBooleanTrue")
    api.array_callbacks = ctypes.addressof(c_void_p.in_dll(library, "kCFTypeArrayCallBacks"))
    return api


@lru_cache(maxsize=1)
def _cg() -> SimpleNamespace:
    library = ctypes.CDLL(_FRAMEWORKS.format("CoreGraphics"))
    api = _bind(library, {
        "CGMainDisplayID": (c_uint32, []),
        "CGEventSourceCreate": (c_void_p, [c_int32]),
        "CGEventSourceSetUserData": (None, [c_void_p, c_int64]),
        "CGEventSourceSetLocalEventsSuppressionInterval": (None, [c_void_p, c_double]),
        "CGEventSourceButtonState": (c_bool, [c_int32, c_uint32]),
        "CGEventSourceKeyState": (c_bool, [c_int32, c_uint16]),
        "CGEventCreate": (c_void_p, [c_void_p]),
        "CGEventGetLocation": (_Point, [c_void_p]),
        "CGEventCreateMouseEvent": (c_void_p, [c_void_p, c_uint32, _Point, c_uint32]),
        "CGEventCreateKeyboardEvent": (c_void_p, [c_void_p, c_uint16, c_bool]),
        # The older constructor is variadic, which ctypes cannot call correctly on Apple silicon.
        "CGEventCreateScrollWheelEvent2": (c_void_p, [c_void_p, c_uint32, c_uint32, c_int32, c_int32, c_int32]),
        "CGEventKeyboardSetUnicodeString": (None, [c_void_p, c_ulong, POINTER(c_uint16)]),
        "CGEventKeyboardGetUnicodeString": (None, [c_void_p, c_ulong, POINTER(c_ulong), POINTER(c_uint16)]),
        "CGEventSetFlags": (None, [c_void_p, c_uint64]),
        "CGEventSetIntegerValueField": (None, [c_void_p, c_uint32, c_int64]),
        "CGEventGetIntegerValueField": (c_int64, [c_void_p, c_uint32]),
        "CGEventPost": (None, [c_uint32, c_void_p]),
        "CGEventTapCreate": (c_void_p, [c_uint32, c_uint32, c_uint32, c_uint64, _TapCallback, c_void_p]),
        "CGEventTapEnable": (None, [c_void_p, c_bool]),
        "CGWindowListCopyWindowInfo": (c_void_p, [c_uint32, c_uint32]),
        "CGRectMakeWithDictionaryRepresentation": (c_bool, [c_void_p, POINTER(_Rect)]),
        "CGImageGetWidth": (c_size_t, [c_void_p]),
        "CGImageGetHeight": (c_size_t, [c_void_p]),
        "CGImageGetBytesPerRow": (c_size_t, [c_void_p]),
        "CGImageGetBitsPerPixel": (c_size_t, [c_void_p]),
        "CGImageGetBitmapInfo": (c_uint32, [c_void_p]),
        "CGImageGetDataProvider": (c_void_p, [c_void_p]),
        "CGDataProviderCopyData": (c_void_p, [c_void_p]),
    })
    api.key = SimpleNamespace(**{
        name: c_void_p.in_dll(library, "kCGWindow" + name)
        for name in ("Number", "OwnerPID", "Layer", "Bounds", "Name")
    })
    api.srgb = c_void_p.in_dll(library, "kCGColorSpaceSRGB")
    return api


@lru_cache(maxsize=1)
def _ax() -> SimpleNamespace:
    return _bind(ctypes.CDLL(_FRAMEWORKS.format("ApplicationServices")), {
        "AXUIElementCreateSystemWide": (c_void_p, []),
        "AXUIElementCreateApplication": (c_void_p, [c_int32]),
        "AXUIElementCopyAttributeValue": (c_int32, [c_void_p, c_void_p, POINTER(c_void_p)]),
        "AXUIElementCopyAttributeValues": (c_int32, [c_void_p, c_void_p, c_long, c_long, POINTER(c_void_p)]),
        "AXUIElementCopyMultipleAttributeValues": (c_int32, [c_void_p, c_void_p, c_uint32, POINTER(c_void_p)]),
        "AXUIElementCopyElementAtPosition": (c_int32, [c_void_p, ctypes.c_float, ctypes.c_float, POINTER(c_void_p)]),
        "AXUIElementSetAttributeValue": (c_int32, [c_void_p, c_void_p, c_void_p]),
        "AXUIElementSetMessagingTimeout": (c_int32, [c_void_p, ctypes.c_float]),
        "AXUIElementGetPid": (c_int32, [c_void_p, POINTER(c_int32)]),
        "AXUIElementGetTypeID": (c_ulong, []),
        "AXValueGetTypeID": (c_ulong, []),
        "AXValueGetValue": (c_bool, [c_void_p, c_uint32, c_void_p]),
        "GetFrontProcess": (c_int32, [POINTER(_ProcessSerialNumber)]),
        "GetProcessPID": (c_int32, [POINTER(_ProcessSerialNumber), POINTER(c_int32)]),
    })


@lru_cache(maxsize=1)
def _proc_pidpath() -> Any:
    function = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidpath
    function.restype, function.argtypes = c_int, [c_int, c_char_p, c_uint32]
    return function


@lru_cache(maxsize=128)
def _cfstr(text: str) -> int:
    """Attribute names live for the whole process."""
    return _cf().CFStringCreateWithCString(None, text.encode(), 0x08000100)


def _text(value: int | None) -> str:
    cf = _cf()
    if not value or cf.CFGetTypeID(value) != cf.CFStringGetTypeID():
        return ""
    size = cf.CFStringGetLength(value) * 4 + 1
    buffer = ctypes.create_string_buffer(size)
    return buffer.value.decode("utf-8", "replace") if cf.CFStringGetCString(value, buffer, size, 0x08000100) else ""


def _number(value: int | None) -> int:
    number = c_int64()
    return number.value if value and _cf().CFNumberGetValue(value, 4, byref(number)) else 0


# ---------------------------------------------------------------- windows and focus
@dataclass(frozen=True)
class Window:
    id: int
    pid: int
    layer: int
    box: tuple[int, int, int, int]
    name: str = ""

    def contains(self, x: float, y: float) -> bool:
        left, top, right, bottom = self.box
        return left <= x < right and top <= y < bottom


@dataclass(frozen=True)
class Foreground:
    pid: int
    window: int = 0
    title: str = ""
    document: str = ""
    box: tuple[int, int, int, int] | None = None


def windows(*, desktop: bool = False) -> list[Window]:
    """Visible windows, front to back. Names stay empty without Screen Recording permission."""
    cf, cg = _cf(), _cg()
    listing = cg.CGWindowListCopyWindowInfo(1 if desktop else 1 | 16, 0)  # 16 leaves the wallpaper and icons out.
    if not listing:
        return []
    try:
        found = []
        for i in range(cf.CFArrayGetCount(listing)):
            info = cf.CFArrayGetValueAtIndex(listing, i)
            rect = _Rect()
            bounds = cf.CFDictionaryGetValue(info, cg.key.Bounds)
            if not bounds or not cg.CGRectMakeWithDictionaryRepresentation(bounds, byref(rect)):
                continue
            found.append(Window(
                _number(cf.CFDictionaryGetValue(info, cg.key.Number)),
                _number(cf.CFDictionaryGetValue(info, cg.key.OwnerPID)),
                _number(cf.CFDictionaryGetValue(info, cg.key.Layer)),
                (round(rect.x), round(rect.y), round(rect.x + rect.width), round(rect.y + rect.height)),
                _text(cf.CFDictionaryGetValue(info, cg.key.Name)),
            ))
        return found
    finally:
        cf.CFRelease(listing)


def _attribute(element: int, name: str) -> int | None:
    """Return a retained value. The caller releases it."""
    value = c_void_p()
    if _ax().AXUIElementCopyAttributeValue(element, _cfstr(name), byref(value)) != 0:
        return None
    return value.value


def _attribute_text(element: int, name: str) -> str:
    value = _attribute(element, name)
    try:
        return _text(value)
    finally:
        if value:
            _cf().CFRelease(value)


def _attribute_struct(element: int, name: str, kind: int, result: ctypes.Structure) -> bool:
    value = _attribute(element, name)
    if not value:
        return False
    try:
        return bool(_ax().AXValueGetValue(value, kind, byref(result)))
    finally:
        _cf().CFRelease(value)


def focus_pid() -> int:
    """The process that receives keyboard input. Zero when it is unknown."""
    ax, pid = _ax(), c_int32()
    system = ax.AXUIElementCreateSystemWide()
    try:
        ax.AXUIElementSetMessagingTimeout(system, 0.25)
        app = _attribute(system, "AXFocusedApplication")
        if app:
            try:
                if ax.AXUIElementGetPid(app, byref(pid)) == 0 and pid.value > 0:
                    return pid.value
            finally:
                _cf().CFRelease(app)
    finally:
        _cf().CFRelease(system)
    serial = _ProcessSerialNumber()
    if ax.GetFrontProcess(byref(serial)) == 0 and ax.GetProcessPID(byref(serial), byref(pid)) == 0:
        return max(0, pid.value)
    return 0


def _near(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return all(abs(x - y) <= 2 for x, y in zip(a, b))


def foreground() -> Foreground:
    """Read the owner, title and frame of the focused window from the same process."""
    pid = focus_pid()
    if not pid:
        return Foreground(0)
    ax, cf = _ax(), _cf()
    title = document = ""
    box = None
    app = ax.AXUIElementCreateApplication(pid)
    try:
        ax.AXUIElementSetMessagingTimeout(app, 0.25)
        focused = _attribute(app, "AXFocusedWindow")
        if focused:
            try:
                title = _attribute_text(focused, "AXTitle")
                document = _attribute_text(focused, "AXDocument")
                origin, size = _Point(), _Point()
                if (_attribute_struct(focused, "AXPosition", 1, origin)
                        and _attribute_struct(focused, "AXSize", 2, size)):
                    box = (round(origin.x), round(origin.y), round(origin.x + size.x), round(origin.y + size.y))
            finally:
                cf.CFRelease(focused)
    finally:
        cf.CFRelease(app)
    own = [w for w in windows() if w.pid == pid and w.layer == 0]
    # An autocomplete list can sit in front of the window that owns the focus.
    match = next((w for w in own if box and _near(w.box, box)), own[0] if own else None)
    return Foreground(pid, match.id if match else 0, title or (match.name if match else ""), document,
                      box or (match.box if match else None))


def app_name(pid: int) -> str:
    """The bundle's file name, which does not change with the system language."""
    buffer = ctypes.create_string_buffer(4096)
    if pid <= 0 or _proc_pidpath()(pid, buffer, 4096) <= 0:
        return ""
    parts = buffer.value.decode("utf-8", "replace").split("/")
    return next((part[:-4] for part in parts if part.endswith(".app")), parts[-1])


def activate(pid: int) -> bool:
    """Bring an application to the front through its accessibility element."""
    app = _ax().AXUIElementCreateApplication(pid)
    try:
        _ax().AXUIElementSetMessagingTimeout(app, 0.25)
        return _ax().AXUIElementSetAttributeValue(app, _cfstr("AXFrontmost"), _cf().true) == 0
    finally:
        _cf().CFRelease(app)


# ---------------------------------------------------------------- pointer and keyboard
def cursor() -> tuple[int, int] | None:
    event = _cg().CGEventCreate(None)
    if not event:
        return None
    try:
        point = _cg().CGEventGetLocation(event)
        return round(point.x), round(point.y)
    finally:
        _cf().CFRelease(event)


def button_down() -> bool:
    return any(_cg().CGEventSourceButtonState(1, number) for number in range(5))


def escape_down() -> bool:
    """Read this one key. The client never listens to other keyboard input."""
    return bool(_cg().CGEventSourceKeyState(1, KEY_CODES["esc"]))


def _layout_codes() -> dict[str, int]:
    """Characters on the active layout, so that cmd+a also works on AZERTY and Dvorak."""
    cf, cg = _cf(), _cg()
    source, codes = cg.CGEventSourceCreate(-1), {}
    buffer, length = (c_uint16 * 4)(), c_ulong()
    try:
        for code in range(51):
            event = cg.CGEventCreateKeyboardEvent(source, code, True)
            if not event:
                continue
            cg.CGEventSetFlags(event, 0)
            cg.CGEventKeyboardGetUnicodeString(event, 4, byref(length), buffer)
            cf.CFRelease(event)
            if length.value == 1 and buffer[0] > 32:
                codes.setdefault(chr(buffer[0]), code)
    finally:
        if source:
            cf.CFRelease(source)
    return codes


def key_code(name: str) -> tuple[int, int]:
    """Return the key position and the flags it needs. Raise ValueError for an unknown key."""
    if name in MODIFIER_CODES:
        return MODIFIER_CODES[name], 0
    if name in KEY_CODES:
        return KEY_CODES[name], _KEY_FLAGS.get(name, 0)
    character = _NAMED_CHARACTERS.get(name, name)
    if len(character) == 1:
        layout = _layout_codes()
        if character in layout:
            return layout[character], 0
        shifted = _ANSI_SHIFTED.get(character)
        base = shifted or character
        if base in layout or base in _ANSI_CODES:
            return layout.get(base, _ANSI_CODES.get(base, 0)), FLAGS["shift"] if shifted else 0
    raise ValueError(f"Unknown key '{name}'.")


def _extends(previous: str, character: str) -> bool:
    code = ord(character)
    if (unicodedata.category(character) in {"Mn", "Me", "Mc"} or code == 0x200D
            or 0x1F3FB <= code <= 0x1F3FF or 0xE0020 <= code <= 0xE007F or previous.endswith("\u200d")):
        return True
    flags = [0x1F1E6 <= ord(c) <= 0x1F1FF for c in previous]
    return 0x1F1E6 <= code <= 0x1F1FF and all(flags) and len(flags) % 2 == 1


def text_chunks(text: str, limit: int = 20) -> Iterator[str]:
    """Split text for single events. Never cut an emoji or an accent. Newline and tab stand alone."""
    clusters: list[str] = []
    for character in text.replace("\r\n", "\n").replace("\r", "\n"):
        if clusters and clusters[-1] not in "\n\t" and _extends(clusters[-1], character):
            clusters[-1] += character
        else:
            clusters.append(character)
    chunk, used = "", 0
    for cluster in clusters:
        units = len(cluster.encode("utf-16-le")) // 2
        if chunk and (cluster in "\n\t" or chunk in "\n\t" or used + units > limit):
            yield chunk
            chunk, used = "", 0
        chunk, used = chunk + cluster, used + units
    if chunk:
        yield chunk


class Events:
    """Build and post marked events. A private source ignores keys that the user is holding."""

    def __init__(self) -> None:
        cg = _cg()
        self._source = cg.CGEventSourceCreate(-1)
        if not self._source:
            raise OSError("Cannot create an input source.")
        cg.CGEventSourceSetUserData(self._source, EVENT_MARK)
        # The default holds back the physical mouse for 250 ms, which would hide a takeover.
        cg.CGEventSourceSetLocalEventsSuppressionInterval(self._source, 0.0)

    def _post(self, event: int | None) -> None:
        if not event:
            raise OSError("Cannot create an input event.")
        try:
            _cg().CGEventPost(0, event)
        finally:
            _cf().CFRelease(event)

    def _mouse(self, kind: int, number: int, x: int, y: int, flags: int, clicks: int = 0) -> None:
        event = _cg().CGEventCreateMouseEvent(self._source, kind, _Point(x, y), number)
        if event:
            _cg().CGEventSetFlags(event, flags)
            if clicks:
                _cg().CGEventSetIntegerValueField(event, _CLICK_STATE, clicks)
        self._post(event)

    def move(self, x: int, y: int, *, held: str | None = None, flags: int = 0) -> None:
        number, _, _, dragged = _BUTTONS[held] if held else (0, 0, 0, _MOVED)
        self._mouse(dragged, number, x, y, flags)

    def button(self, name: str, down: bool, x: int, y: int, *, clicks: int = 1, flags: int = 0) -> None:
        number, press, lift, _ = _BUTTONS[name]
        self._mouse(press if down else lift, number, x, y, flags, clicks)

    def scroll(self, dx: int, dy: int, *, flags: int = 0) -> None:
        """Scroll by logical pixels. Positive values go right and down, as in the action protocol."""
        event = _cg().CGEventCreateScrollWheelEvent2(self._source, 0, 2, -int(dy), -int(dx), 0)
        if event:
            _cg().CGEventSetFlags(event, flags)
        self._post(event)

    def key(self, code: int, down: bool, flags: int = 0) -> None:
        event = _cg().CGEventCreateKeyboardEvent(self._source, code, down)
        if event:
            _cg().CGEventSetFlags(event, flags)
        self._post(event)

    def text(self, chunk: str) -> None:
        """Insert characters directly. They need no key on the current layout."""
        raw = chunk.encode("utf-16-le")
        units = (c_uint16 * (len(raw) // 2)).from_buffer_copy(raw)
        for down in (True, False):
            event = _cg().CGEventCreateKeyboardEvent(self._source, 0, down)
            if event:
                _cg().CGEventSetFlags(event, 0)
                _cg().CGEventKeyboardSetUnicodeString(event, len(units), units)
            self._post(event)

    def media(self, name: str) -> None:
        key = MEDIA_KEYS[name]
        with _pool():
            for state in (0xA, 0xB):
                event = _send(
                    c_void_p, [c_ulong, _Point, c_ulong, c_double, c_long, c_void_p, ctypes.c_short, c_long, c_long],
                    _class("NSEvent"),
                    "otherEventWithType:location:modifierFlags:timestamp:windowNumber:context:subtype:data1:data2:",
                    14, _Point(0, 0), state << 8, 0.0, 0, None, 8, key << 16 | state << 8, -1)
                native = _send(c_void_p, [], event, "CGEvent") if event else None
                if native:
                    _cg().CGEventSetIntegerValueField(native, _USER_DATA, EVENT_MARK)
                    _cf().CFRetain(native)
                self._post(native)


class PointerMonitor:
    """Listen for pointer input that this client did not post, including remote control.

    The interface matches the Windows hook. The listener cannot delay or change an
    event. It ignores trackpad momentum, which continues after the fingers lift.
    """

    def __init__(self, move_deadzone: int = 32) -> None:
        self._deadzone = max(1, int(move_deadzone))
        self.seq = 0
        self.press_count = 0
        self.left_press_seq = 0
        self.last_pos: tuple[int, int] | None = None
        self.active = False
        self._anchor: tuple[int, int] | None = None
        self._tap: int | None = None
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._callback = _TapCallback(self._event)

    def start(self) -> bool:
        threading.Thread(target=self._run, name="openskydive-pointer-monitor", daemon=True).start()
        self._ready.wait(timeout=0.5)
        return self.active

    def _event(self, _proxy: int, kind: int, event: int, _context: int) -> int | None:
        try:
            if kind in _TAP_DISABLED:
                if self._tap and not self._closed.is_set():
                    _cg().CGEventTapEnable(self._tap, True)
            elif _cg().CGEventGetIntegerValueField(event, _USER_DATA) != EVENT_MARK:
                self._user_event(kind, event)
        except Exception:  # noqa: BLE001 - never raise through the system's callback
            pass
        return event

    def _user_event(self, kind: int, event: int) -> None:
        field = _cg().CGEventGetIntegerValueField
        if kind == _SCROLL and (field(event, _MOMENTUM_PHASE) or not any(field(event, f) for f in _SCROLL_DELTAS)):
            return
        point = _cg().CGEventGetLocation(event)
        pos = round(point.x), round(point.y)
        if kind in _DOWN_EVENTS or kind == _SCROLL:
            self.seq += 1
            self.press_count += 1
            self.left_press_seq = self.seq if kind == 1 else 0
        elif kind in _MOVE_EVENTS:
            if self._anchor is None:
                self._anchor = self.last_pos = pos
                return
            if max(abs(pos[0] - self._anchor[0]), abs(pos[1] - self._anchor[1])) < self._deadzone:
                return
            self.seq += 1
        else:
            return
        self.last_pos = self._anchor = pos

    def _run(self) -> None:
        cf, cg = _cf(), _cg()
        source = None
        try:
            mask = sum(1 << kind for kind in (*_DOWN_EVENTS, *_MOVE_EVENTS, _SCROLL))
            self._tap = cg.CGEventTapCreate(1, 1, 1, mask, self._callback, None)  # Session, tail, listen only.
            if not self._tap:
                return
            source = cf.CFMachPortCreateRunLoopSource(None, self._tap, 0)
            cf.CFRunLoopAddSource(cf.CFRunLoopGetCurrent(), source, cf.default_mode)
            cg.CGEventTapEnable(self._tap, True)
            self.active = not self._closed.is_set()
            self._ready.set()
            while not self._closed.is_set():
                cf.CFRunLoopRunInMode(cf.default_mode, 0.5, False)
        finally:
            self.active = False
            tap, self._tap = self._tap, None
            if tap:
                cf.CFMachPortInvalidate(tap)
                cf.CFRelease(tap)
            if source:
                cf.CFRelease(source)
            self._ready.set()

    def close(self) -> None:
        self.active = False
        self._closed.set()


# ---------------------------------------------------------------- Objective-C
@lru_cache(maxsize=1)
def _objc() -> SimpleNamespace:
    ctypes.CDLL(_FRAMEWORKS.format("AppKit"))
    library = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    api = _bind(library, {
        "objc_getClass": (c_void_p, [c_char_p]),
        "sel_registerName": (c_void_p, [c_char_p]),
        "objc_autoreleasePoolPush": (c_void_p, []),
        "objc_autoreleasePoolPop": (None, [c_void_p]),
    })
    api.send = ctypes.cast(library.objc_msgSend, c_void_p).value
    return api


@lru_cache(maxsize=64)
def _selector(name: str) -> int:
    return _objc().sel_registerName(name.encode())


def _class(name: str) -> int | None:
    return _objc().objc_getClass(name.encode())


def _send(result: Any, types: list[Any], receiver: int, selector: str, *arguments: Any) -> Any:
    call = ctypes.CFUNCTYPE(result, c_void_p, c_void_p, *types)(_objc().send)
    return call(receiver, _selector(selector), *arguments)


class _pool:
    """Python threads have no autorelease pool of their own."""

    def __enter__(self) -> None:
        self._token = _objc().objc_autoreleasePoolPush()

    def __exit__(self, *_: Any) -> None:
        _objc().objc_autoreleasePoolPop(self._token)


def default_browser() -> str:
    """The path of the application that opens web pages."""
    with _pool():
        text = _send(c_void_p, [c_char_p], _class("NSString"), "stringWithUTF8String:", b"https://example.com")
        url = _send(c_void_p, [c_void_p], _class("NSURL"), "URLWithString:", text)
        workspace = _send(c_void_p, [], _class("NSWorkspace"), "sharedWorkspace")
        app = _send(c_void_p, [c_void_p], workspace, "URLForApplicationToOpenURL:", url)
        return _text(_send(c_void_p, [], app, "path")) if app else ""


class _BlockDescriptor(ctypes.Structure):
    _fields_ = [("reserved", c_ulong), ("size", c_ulong), ("signature", c_char_p)]


class _BlockLiteral(ctypes.Structure):
    _fields_ = [("isa", c_void_p), ("flags", c_int), ("reserved", c_int), ("invoke", c_void_p),
                ("descriptor", POINTER(_BlockDescriptor))]


_BlockInvoke = ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_void_p)
# A completion can arrive after its caller gave up, and still runs for a moment after it
# reports. Keep its memory until well after that.
_pending_blocks: dict[int, tuple[Any, ...]] = {}
_finished_blocks: dict[int, float] = {}


def _await(start: Callable[[Any], None], timeout: float) -> int | None:
    """Run a method that completes with (object, error). Return a retained object or None."""
    done, lock = threading.Event(), threading.Lock()
    state: dict[str, Any] = {"value": None, "waiting": True}

    def invoke(block: int, value: int | None, _error: int | None) -> None:
        with lock:
            if value and state["waiting"]:
                state["value"] = _cf().CFRetain(value)
        _finished_blocks[block] = time.monotonic()
        done.set()

    for address, finished in list(_finished_blocks.items()):
        if time.monotonic() - finished > 5:
            _finished_blocks.pop(address, None)
            _pending_blocks.pop(address, None)
    isa = ctypes.addressof((c_void_p * 32).in_dll(ctypes.CDLL(None), "_NSConcreteGlobalBlock"))
    function = _BlockInvoke(invoke)
    descriptor = _BlockDescriptor(0, ctypes.sizeof(_BlockLiteral), b"v24@?0@8@16")
    # Global and signed: the runtime neither copies nor frees it.
    literal = _BlockLiteral(isa, 1 << 28 | 1 << 30, 0, ctypes.cast(function, c_void_p).value,
                            ctypes.pointer(descriptor))
    address = ctypes.addressof(literal)
    _pending_blocks[address] = (literal, descriptor, function)
    start(address)
    done.wait(timeout)
    with lock:
        state["waiting"] = False
        return state["value"]


# ---------------------------------------------------------------- capture
class ScreenGrabber:
    """One-shot ScreenCaptureKit images of the main display, without this client's own windows.

    Recent macOS versions can ignore a window's request to stay out of captures, so the
    shell is left out by process instead. The system scales the image in hardware.
    """

    _FAILURES = 3

    def __init__(self) -> None:
        self._filter: int | None = None
        self._key: tuple[Any, ...] | None = None
        self._failures = 0
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        if self._failures >= self._FAILURES:
            return False
        try:
            ctypes.CDLL(_FRAMEWORKS.format("ScreenCaptureKit"))
            return bool(_class("SCScreenshotManager"))  # macOS 14
        except OSError:
            return False

    def grab(self, size: tuple[int, int], exclude_pid: int = 0, timeout: float = 2.0) -> Image.Image | None:
        """Return an image of exactly *size*, or None when the caller should use another method."""
        with self._lock:
            if not self.available:
                return None
            try:
                with _pool():
                    image = self._grab(size, exclude_pid, timeout)
            except (OSError, ValueError, AttributeError, ctypes.ArgumentError):
                image = None
            if image is None:
                self._failures += 1
                self._forget()
            else:
                self._failures = 0
            return image

    def _forget(self) -> None:
        if self._filter:
            _cf().CFRelease(self._filter)
        self._filter = self._key = None

    def _grab(self, size: tuple[int, int], exclude_pid: int, timeout: float) -> Image.Image | None:
        key = (_cg().CGMainDisplayID(), size, exclude_pid)
        if self._key != key:
            self._forget()
            complete = self._make_filter(key[0], exclude_pid, timeout)
            if self._filter is None:
                return None
            # Look again next time if the shell had no window to leave out yet.
            self._key = key if complete else None
        return capture_filter(self._filter, size, timeout)

    def _make_filter(self, display_id: int, exclude_pid: int, timeout: float) -> bool:
        content = _await(lambda block: _send(
            None, [c_bool, c_bool, c_void_p], _class("SCShareableContent"),
            "getShareableContentExcludingDesktopWindows:onScreenWindowsOnly:completionHandler:",
            False, True, block), timeout)
        if not content:
            return False
        try:
            display = next((d for d in _objects(_send(c_void_p, [], content, "displays"))
                            if _send(c_uint32, [], d, "displayID") == display_id), None)
            if not display:
                return False
            own = [a for a in _objects(_send(c_void_p, [], content, "applications"))
                   if exclude_pid and _send(c_int32, [], a, "processID") == exclude_pid]
            allocated = _send(c_void_p, [], _class("SCContentFilter"), "alloc")
            self._filter = _send(
                c_void_p, [c_void_p, c_void_p, c_void_p], allocated,
                "initWithDisplay:excludingApplications:exceptingWindows:", display, _array(own), _array([]))
            return bool(own) or not exclude_pid
        finally:
            _cf().CFRelease(content)

    def close(self) -> None:
        with self._lock:
            self._forget()


def _objects(array: int | None) -> list[int]:
    count = _send(c_ulong, [], array, "count") if array else 0
    return [_send(c_void_p, [c_ulong], array, "objectAtIndex:", i) for i in range(count)]


def _array(items: list[int]) -> int:
    values = (c_void_p * max(1, len(items)))(*items)
    return _send(c_void_p, [c_void_p, c_ulong], _class("NSArray"), "arrayWithObjects:count:", values, len(items))


def capture_filter(content_filter: int, size: tuple[int, int], timeout: float) -> Image.Image | None:
    settings = _send(c_void_p, [], _class("SCStreamConfiguration"), "new")
    try:
        _send(None, [c_size_t], settings, "setWidth:", size[0])
        _send(None, [c_size_t], settings, "setHeight:", size[1])
        _send(None, [c_bool], settings, "setScalesToFit:", True)
        _send(None, [c_bool], settings, "setShowsCursor:", False)
        _send(None, [c_void_p], settings, "setColorSpaceName:", _cg().srgb)
        image = _await(lambda block: _send(
            None, [c_void_p, c_void_p, c_void_p], _class("SCScreenshotManager"),
            "captureImageWithFilter:configuration:completionHandler:", content_filter, settings, block), timeout)
    finally:
        _cf().CFRelease(settings)
    if not image:
        return None
    try:
        return image_from_cg(image, size)
    finally:
        _cf().CFRelease(image)


def image_from_cg(image: int, size: tuple[int, int]) -> Image.Image | None:
    """Copy a 32-bit image. Reject any other size or pixel layout."""
    cf, cg = _cf(), _cg()
    if (cg.CGImageGetWidth(image), cg.CGImageGetHeight(image)) != size or cg.CGImageGetBitsPerPixel(image) != 32:
        return None
    info = cg.CGImageGetBitmapInfo(image)
    order, alpha = info & 0x7000, info & 0x1F
    # Little endian with alpha first is BGRA in memory. Big endian or default with alpha last is RGBA.
    mode = "BGRX" if order == 0x2000 and alpha in (2, 4, 6) else "RGBX" if order in (0, 0x4000) and alpha in (1, 3, 5) else ""
    data = cg.CGDataProviderCopyData(cg.CGImageGetDataProvider(image)) if mode else None
    if not data:
        return None
    try:
        stride = cg.CGImageGetBytesPerRow(image)
        length = cf.CFDataGetLength(data)
        if stride < size[0] * 4 or length < stride * (size[1] - 1) + size[0] * 4:
            return None
        pixels = (c_uint8 * length).from_address(cf.CFDataGetBytePtr(data))
        return Image.frombytes("RGB", size, memoryview(pixels).cast("B"), "raw", mode, stride, 1)
    finally:
        cf.CFRelease(data)

