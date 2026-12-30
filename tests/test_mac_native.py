"""The macOS call layer. Events are built and read back, never posted. Nothing captures the display."""

import asyncio
import ctypes
import importlib.util
import platform
import subprocess
import sys

import pytest

from openskydive import cli
from openskydive.backends import mac_native as native

from time_limits import HANG_S

mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="needs the macOS frameworks")


@pytest.mark.parametrize("text,limit,chunks", [
    ("abcdef", 4, ["abcd", "ef"]),
    ("a\tb\r\nc", 20, ["a", "\t", "b", "\n", "c"]),
    ("ab👨‍👩‍👧c", 4, ["ab", "👨‍👩‍👧", "c"]),
    ("🇫🇷🇯🇵", 4, ["🇫🇷", "🇯🇵"]),
    ("xe\u0301", 2, ["x", "e\u0301"]),
    ("👍🏽!", 1, ["👍🏽", "!"]),
    ("", 20, []),
])
def test_text_is_never_cut_inside_a_visible_character(text, limit, chunks):
    assert list(native.text_chunks(text, limit)) == chunks


def test_keys_follow_the_active_layout_and_fall_back_to_the_us_one(monkeypatch):
    monkeypatch.setattr(native, "_layout_codes", lambda: {"a": 12, "q": 0})  # AZERTY
    assert native.key_code("a") == (12, 0) and native.key_code("q") == (0, 0)
    assert native.key_code("minus") == (27, 0)
    assert native.key_code("?") == (44, native.FLAGS["shift"])
    assert native.key_code("enter") == (36, 0) and native.key_code("meta") == (55, 0)
    for unknown in ("nosuch", "", "é"):
        with pytest.raises(ValueError):
            native.key_code(unknown)


@pytest.fixture
def built(monkeypatch):
    """Collect events in place of posting them."""
    events = []
    monkeypatch.setattr(native.Events, "_post", lambda self, event: events.append(event))
    yield events
    for event in events:
        native._cf().CFRelease(event)


def field(event, number):
    return native._cg().CGEventGetIntegerValueField(event, number)


@mac_only
def test_events_carry_the_mark_the_click_count_and_the_direction(built):
    events = native.Events()
    events.button("middle", True, 5, 6)
    events.button("left", True, 5, 6, clicks=2)
    events.scroll(30, 100)
    events.key(0, True, native.FLAGS["meta"])
    events.text("你")
    events.media("media_play_pause")
    assert all(field(event, 42) == native.EVENT_MARK for event in built)
    assert field(built[0], 3) == 2 and field(built[1], 1) == 2
    assert (field(built[2], 97), field(built[2], 96)) == (-30, -100)
    buffer, length = (ctypes.c_uint16 * 4)(), ctypes.c_ulong()
    native._cg().CGEventKeyboardGetUnicodeString(built[4], 4, ctypes.byref(length), buffer)
    assert length.value == 1 and chr(buffer[0]) == "你"


@mac_only
def test_the_monitor_ignores_the_client_and_trackpad_momentum(built):
    monitor = native.PointerMonitor(move_deadzone=32)
    events = native.Events()
    for x in (0, 200, 400):
        events.move(x, 0)
    events.button("left", True, 5, 6)
    for event, kind in zip(built, (5, 5, 5, 1)):
        assert monitor._event(0, kind, event, 0) == event
    assert monitor.seq == monitor.press_count == 0

    def user(kind, event, **fields):
        for number, value in fields.items():
            native._cg().CGEventSetIntegerValueField(event, int(number[1:]), value)
        monitor._event(0, kind, event, 0)
        native._cf().CFRelease(event)

    def mouse(kind, x):
        return native._cg().CGEventCreateMouseEvent(None, kind, native._Point(x, 0), 0)

    def wheel():
        return native._cg().CGEventCreateScrollWheelEvent2(None, 0, 2, 5, 0, 0)

    user(5, mouse(5, 100))
    user(5, mouse(5, 120))
    assert monitor.seq == 0  # A nudge is not a takeover.
    user(5, mouse(5, 160))
    assert (monitor.seq, monitor.press_count) == (1, 0)
    user(1, mouse(1, 160))
    assert (monitor.seq, monitor.press_count, monitor.left_press_seq, monitor.last_pos) == (2, 1, 2, (160, 0))
    user(22, wheel(), f123=2)
    assert monitor.seq == 2
    user(22, wheel())
    assert (monitor.seq, monitor.left_press_seq) == (3, 0)


@mac_only
def test_passive_queries_need_no_permission():
    for window in native.windows():
        assert window.pid > 0 and window.box[0] <= window.box[2]
    assert native.foreground().pid >= 0
    assert native.app_name(0) == "" and native.app_name(2**30) == ""
    x, y = native.cursor()
    assert isinstance(x, int) and isinstance(y, int)


@mac_only
def test_a_completion_block_returns_its_object():
    """An array calls its block with (object, index, stop), which has the same shape."""
    with native._pool():
        text = native._send(ctypes.c_void_p, [ctypes.c_char_p], native._class("NSString"), "stringWithUTF8String:", b"seen")
        items = native._array([text])
        value = native._await(lambda block: native._send(
            None, [ctypes.c_void_p], items, "enumerateObjectsUsingBlock:", block), 1)
        assert native._text(value) == "seen"
        native._cf().CFRelease(value)
        assert native._await(lambda block: None, 0.01) is None


@mac_only
@pytest.mark.parametrize("info,pixel", [(0x2000 | 6, (30, 20, 10, 0)), (5, (10, 20, 30, 0))])
def test_captured_pixels_keep_their_colours_and_their_rows(info, pixel):
    graphics = ctypes.CDLL(native._FRAMEWORKS.format("CoreGraphics"))
    pointer = ctypes.c_void_p
    for name, result, arguments in (
        ("CGColorSpaceCreateDeviceRGB", pointer, []),
        ("CGBitmapContextCreate", pointer, [pointer, *[ctypes.c_size_t] * 4, pointer, ctypes.c_uint32]),
        ("CGBitmapContextCreateImage", pointer, [pointer]),
    ):
        function = getattr(graphics, name)
        function.restype, function.argtypes = result, arguments
    stride = 32  # Wider than three pixels, as the system pads its rows.
    row = bytes(pixel) + bytes(stride - 4)
    data = ctypes.create_string_buffer(row * 2, stride * 2)
    space = graphics.CGColorSpaceCreateDeviceRGB()
    context = graphics.CGBitmapContextCreate(data, 3, 2, 8, stride, space, info)
    image = graphics.CGBitmapContextCreateImage(context)
    try:
        assert native.image_from_cg(image, (4, 2)) is None
        converted = native.image_from_cg(image, (3, 2))
        assert converted.size == (3, 2)
        assert [converted.getpixel(p) for p in ((0, 0), (1, 0), (0, 1))] == [(10, 20, 30), (0, 0, 0), (10, 20, 30)]
    finally:
        for value in (image, context, space):
            native._cf().CFRelease(value)


@mac_only
def test_capture_calls_match_the_system_signatures():
    """A wrong selector would end the process, so check them without calling any."""
    if not native.ScreenGrabber().available:
        pytest.skip("needs macOS 14")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    objc.class_getInstanceMethod.restype = objc.class_getClassMethod.restype = ctypes.c_void_p
    objc.class_getInstanceMethod.argtypes = objc.class_getClassMethod.argtypes = [ctypes.c_void_p] * 2
    objc.method_getTypeEncoding.restype, objc.method_getTypeEncoding.argtypes = ctypes.c_char_p, [ctypes.c_void_p]
    # BOOL is a signed char on Intel and a bool on Apple silicon. Both take c_bool's 0 or 1.
    boolean = b"c" if platform.machine() == "x86_64" else b"B"
    for owner, selector, on_class, encoding in (
        ("SCShareableContent", "getShareableContentExcludingDesktopWindows:onScreenWindowsOnly:completionHandler:", True, b"v@:BB@?"),
        ("SCShareableContent", "displays", False, b"@@:"),
        ("SCShareableContent", "applications", False, b"@@:"),
        ("SCDisplay", "displayID", False, b"I@:"),
        ("SCRunningApplication", "processID", False, b"i@:"),
        ("SCContentFilter", "initWithDisplay:excludingApplications:exceptingWindows:", False, b"@@:@@@"),
        ("SCScreenshotManager", "captureImageWithFilter:configuration:completionHandler:", True, b"v@:@@@?"),
        ("SCStreamConfiguration", "setWidth:", False, b"v@:Q"),
        ("SCStreamConfiguration", "setHeight:", False, b"v@:Q"),
        ("SCStreamConfiguration", "setScalesToFit:", False, b"v@:B"),
        ("SCStreamConfiguration", "setShowsCursor:", False, b"v@:B"),
        ("SCStreamConfiguration", "setColorSpaceName:", False, b"v@:^{__CFString=}"),
    ):
        find = objc.class_getClassMethod if on_class else objc.class_getInstanceMethod
        method = find(native._class(owner), native._selector(selector))
        assert method, selector
        assert objc.method_getTypeEncoding(method).translate(None, b"0123456789") == encoding.replace(b"B", boolean), selector


def test_repeated_capture_failures_use_the_other_method(monkeypatch):
    calls = []
    monkeypatch.setattr(native.ScreenGrabber, "_grab", lambda *_args: calls.append(1))
    monkeypatch.setattr(native, "_class", lambda name: 1)
    monkeypatch.setattr(native, "_objc", lambda: type("Api", (), {
        "objc_autoreleasePoolPush": staticmethod(lambda: 0), "objc_autoreleasePoolPop": staticmethod(lambda _: None)}))
    monkeypatch.setattr(native.ctypes, "CDLL", lambda *_args: None)
    grabber = native.ScreenGrabber()
    assert [grabber.grab((4, 4)) for _ in range(5)] == [None] * 5
    assert len(calls) == 3 and not grabber.available


@mac_only
def test_the_daemon_ends_with_a_crashed_shell(monkeypatch):
    with subprocess.Popen(["sleep", "30"]) as shell:
        monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", str(shell.pid))

        async def scenario():
            waiting = asyncio.create_task(cli._wait_for_desktop_exit())
            await asyncio.sleep(0.1)
            assert not waiting.done()
            shell.kill()
            await asyncio.wait_for(waiting, HANG_S)
            await asyncio.wait_for(cli._wait_for_desktop_exit(), HANG_S)  # Already gone.

        try:
            asyncio.run(scenario())
        finally:
            shell.kill()


def test_mac_voice_shortcuts_never_send_a_windows_key(monkeypatch):
    spec = importlib.util.find_spec("openskydive.local_commands")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setattr(sys, "platform", "darwin")
    spec.loader.exec_module(module)
    keys = {phrase: chord for phrase, (chord, _label) in module._SHORTCUT_MAP.items()}
    assert not any("win" in chord or "alt+f4" in chord for chord in keys.values())
    assert keys["关闭窗口"] == "cmd+w" and keys["minimize window"] == keys["最小化"] == "cmd+m"
    assert keys["show desktop"] == keys["显示桌面"] == "f11" and "maximize" not in keys and "restore window" not in keys
    assert keys["暂停视频"] == "media_play_pause" and keys["refresh"] == "cmd+r"


def test_annotations_without_the_app_open_no_window_on_a_mac(monkeypatch):
    """A Tk window outside the main thread ends the process there."""
    from openskydive.backends import overlay

    monkeypatch.delenv("OPENSKYDIVE_SHELL_PID", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_TK_OVERLAY", raising=False)
    monkeypatch.setattr(overlay, "sys", type("Mac", (), {"platform": "darwin"}))
    screen = overlay.ScreenOverlay(400, 250)
    assert screen.available and not screen.displayed and screen._thread is None
