import ctypes
import types
from types import SimpleNamespace

import pytest

from openskydive.actions import Action
from openskydive.backends import real


pytestmark = pytest.mark.skipif(not real.IS_WIN, reason="Windows input path tests")


class FakeTime:
    def sleep(self, seconds):
        return None


class FakeUser32:
    def __init__(self, scan_map=None, cursor_result=1):
        self.scan_map = scan_map or {}
        self.cursor_result = cursor_result
        self.cursor_calls = []

    def VkKeyScanW(self, ch):
        return self.scan_map.get(ch, -1)

    def SetCursorPos(self, x, y):
        self.cursor_calls.append((x, y))
        return self.cursor_result


def make_runtime():
    return real.RealRuntime.__new__(real.RealRuntime)


def capture_inputs(monkeypatch, *, fail_at=None):
    calls = []

    def fake_send(inputs):
        snapshot = []
        for inp in inputs:
            if inp.type == 0:
                snapshot.append(("mouse", int(inp.mi.dwFlags), int(inp.mi.mouseData)))
            else:
                snapshot.append(("key", int(inp.ki.wVk), int(inp.ki.wScan), int(inp.ki.dwFlags)))
        calls.append(snapshot)
        if fail_at is not None and len(calls) == fail_at:
            raise OSError("injection blocked")

    monkeypatch.setattr(real, "_send_inputs", fake_send)
    return calls


def test_windows_input_struct_layout_matches_pointer_size():
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(real.MOUSEINPUT) == 32
        assert ctypes.sizeof(real.KEYBDINPUT) == 24
        assert ctypes.sizeof(real.HARDWAREINPUT) == 8
        assert ctypes.sizeof(real.INPUT) == 40
        assert real.MOUSEINPUT.dwExtraInfo.offset == 24
        assert real.KEYBDINPUT.dwExtraInfo.offset == 16
        assert real.INPUT.u.offset == 8
    else:
        assert ctypes.sizeof(real.INPUT) == 28


def test_send_inputs_checks_injected_count(monkeypatch):
    monkeypatch.setattr(real, "_user32", SimpleNamespace(SendInput=lambda n, arr, size: 0))
    with pytest.raises(OSError, match="SendInput"):
        real._send_inputs([real._key_input(vk=0x41, flags=0)])

    monkeypatch.setattr(real, "_user32", SimpleNamespace(SendInput=lambda n, arr, size: n))
    real._send_inputs([real._key_input(vk=0x41, flags=0)])


def test_resolve_vk_handles_named_letters_punctuation_and_unknown(monkeypatch):
    fake = FakeUser32(scan_map={":": 0x01BA})
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    assert rt._resolve_vk("ctrl") == (0x11, False)
    assert rt._resolve_vk("f12") == (0x7B, False)
    assert rt._resolve_vk("A") == (ord("A"), False)
    assert rt._resolve_vk("7") == (ord("7"), False)
    assert rt._resolve_vk(":") == (0xBA, True)
    with pytest.raises(ValueError):
        rt._resolve_vk("@")
    with pytest.raises(ValueError):
        rt._resolve_vk("not-a-key")


def test_press_chord_presses_and_releases_in_order(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    rt._press_chord_win("ctrl+shift+s")
    flat = [item for call in calls for item in call]
    assert flat == [
        ("key", 0x11, 0, 0),
        ("key", 0x10, 0, 0),
        ("key", 0x53, 0, 0),
        ("key", 0x53, 0, real.KEYEVENTF_KEYUP),
        ("key", 0x10, 0, real.KEYEVENTF_KEYUP),
        ("key", 0x11, 0, real.KEYEVENTF_KEYUP),
    ]


def test_press_chord_releases_remaining_keys_if_one_release_fails(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch, fail_at=4)
    rt = make_runtime()
    with pytest.raises(OSError):
        rt._press_chord_win("ctrl+shift+s")
    flat = [item for call in calls for item in call]
    key_ups = [item[1] for item in flat if item[0] == "key" and item[3] & real.KEYEVENTF_KEYUP]
    assert key_ups == [0x53, 0x10, 0x11]


def test_type_win_unicode_bmp_and_surrogate_pairs(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    rt._type_win("A中😀\n")
    flat = [item for call in calls for item in call]
    scans = [item[2] for item in flat if item[0] == "key" and item[1] == 0]
    assert scans == [65, 65, 0x4E2D, 0x4E2D, 0xD83D, 0xD83D, 0xDE00, 0xDE00]
    assert flat[-2:] == [
        ("key", 0x0D, 0, 0),
        ("key", 0x0D, 0, real.KEYEVENTF_KEYUP),
    ]


def test_windows_scroll_sign_and_zero_amount(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()

    result = rt._execute_windows(Action(type="scroll", amount=2), speed=0)
    assert result.ok
    deltas = [ctypes.c_int32(item[2]).value for call in calls for item in call if item[0] == "mouse"]
    assert deltas == [-120, -120]
    assert all(item[1] == real.MOUSEEVENTF_WHEEL for call in calls for item in call)

    calls.clear()
    result = rt._execute_windows(Action(type="scroll", amount=-1), speed=0)
    assert result.ok
    deltas = [ctypes.c_int32(item[2]).value for call in calls for item in call if item[0] == "mouse"]
    assert deltas == [120]

    calls.clear()
    result = rt._execute_windows(Action(type="scroll", amount=0), speed=0)
    assert result.ok
    assert calls == []


def test_click_releases_button_if_up_fails(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch, fail_at=2)
    rt = make_runtime()
    rt._move_to_win = lambda x, y, speed: None
    result = rt._execute_windows(Action(type="click", x=10, y=20), speed=0)
    assert not result.ok
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_drag_releases_button_when_cursor_move_fails(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    monkeypatch.setattr(real, "_user32", FakeUser32(cursor_result=0))
    rt = make_runtime()
    rt._move_to_win = lambda x, y, speed: None
    rt._cursor_pos_win = lambda: (10, 10)
    result = rt._execute_windows(Action(type="drag", x=10, y=10, to_x=80, to_y=80), speed=0)
    assert not result.ok
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_move_interpolation_and_instant_mode(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    rt._cursor_pos_win = lambda: (0, 0)

    rt._move_to_win(100, 50, 1000)
    assert len(fake.cursor_calls) > 2
    assert fake.cursor_calls[-1] == (100, 50)
    assert all(isinstance(x, int) and isinstance(y, int) for x, y in fake.cursor_calls)

    fake.cursor_calls.clear()
    rt._move_to_win(5, 6, 0)
    assert fake.cursor_calls == [(5, 6)]


def test_applescript_escape_quotes_and_newlines():
    assert real.RealRuntime._applescript_escape('a"b\\c\nd\re') == 'a\\"b\\\\c\\nd\\ne'


def test_overlay_click_through_sets_pointer_safe_ctypes_signatures(monkeypatch):
    from openskydive.backends import overlay

    calls = {}

    class Callable:
        def __init__(self, impl):
            self.impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self.impl(*args)

    def get_ancestor(hwnd, flag):
        calls["get_ancestor"] = (hwnd, flag)
        return 0x123456789

    def get_long(hwnd, index):
        calls["get_long"] = (hwnd, index)
        return 0x100

    def set_long(hwnd, index, style):
        calls["set_long"] = (hwnd, index, style)
        return 0x100

    get_ancestor_fn = Callable(get_ancestor)
    get_long_fn = Callable(get_long)
    set_long_fn = Callable(set_long)
    fake_user32 = SimpleNamespace(
        GetAncestor=get_ancestor_fn,
        GetWindowLongW=get_long_fn,
        SetWindowLongW=set_long_fn,
    )
    fake_ctypes = types.SimpleNamespace(
        windll=SimpleNamespace(user32=fake_user32),
        c_int=ctypes.c_int,
    )
    monkeypatch.setattr(overlay, "ctypes", fake_ctypes)

    class FakeRoot:
        def winfo_id(self):
            return 0x1111

    overlay.ScreenOverlay._make_click_through(FakeRoot())
    from ctypes import wintypes

    assert get_ancestor_fn.argtypes == [wintypes.HWND, wintypes.UINT]
    assert get_ancestor_fn.restype is wintypes.HWND
    assert get_long_fn.argtypes == [wintypes.HWND, ctypes.c_int]
    assert get_long_fn.restype is wintypes.LONG
    assert set_long_fn.argtypes == [wintypes.HWND, ctypes.c_int, wintypes.LONG]
    assert set_long_fn.restype is wintypes.LONG
    assert calls["get_ancestor"][1] == 2
    assert calls["set_long"][0] == 0x123456789
    expected = 0x00080000 | 0x00000020 | 0x08000000 | 0x00000080
    assert (calls["set_long"][2] & expected) == expected
