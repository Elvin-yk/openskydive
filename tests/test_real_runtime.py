import asyncio
import ctypes
import threading
import types
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.backends import real

from time_limits import HANG_S, HOLD_S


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


def test_shared_hud_keeps_clean_pixels_and_blocks_observed_and_current_targets(monkeypatch):
    rt = make_runtime()
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    rt._isolated = SimpleNamespace(grab=lambda layout, pid, handles: Image.new("RGB", layout.size, "white"))
    rt._top_window = lambda x, y: 1
    rt._window_identity = lambda hwnd: (hwnd, 123)
    rt.display_layout = lambda: SimpleNamespace(size=(3840, 2160))
    original = (3200, 1650, 3800, 2030)
    rt._shell_windows = lambda: real._ShellWindows(hud=original, handles=(2,))
    frame = rt._capture_sync()
    assert frame.size == (3840, 2160) and frame.info == {"_client_obstructions": (original,)}
    rt._shell_windows = lambda: real._ShellWindows(hud=(3400, 1750, 3800, 2050), handles=(2,))
    for x, y in [(3200, 1650), (3705, 1781), (3705, 1910), (3799, 2049)]:
        assert frame.getpixel((x, y)) == (255, 255, 255)
        assert rt.input_obscured(Action("click", x=x, y=y), frame)
    assert frame.getpixel((3100, 1850)) == (255, 255, 255)
    assert not rt.input_obscured(Action("click", x=3705, y=2112), frame)
    assert rt.input_obscured(Action("drag", x=100, y=100, to_x=3705, to_y=1800), frame)
    rt._shell_windows = lambda: real._ShellWindows()
    assert not rt.input_obscured(Action("click", x=3705, y=1800))
    rt._shell_windows = lambda: real._ShellWindows(hud=(50, 80, 150, 180))
    rt._move_to_win = lambda *args, **kwargs: pytest.fail("must stop before a real pointer move")
    for kind in ("click", "right_click", "double_click", "drag", "scroll", "move"):
        assert rt._execute_windows(Action(kind, x=100, y=100), speed=0).cancelled


def shell_runtime(monkeypatch):
    rt = make_runtime()
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    rt.display_layout = lambda: SimpleNamespace(size=(320, 200))
    rt._bind_capture = lambda layout: None
    rt._capture_windows = lambda: pytest.fail("a shell must never take a raw desktop frame")
    rt._isolated = SimpleNamespace(exclusions=[])

    def grab(layout, pid, handles):
        assert pid == 91
        rt._isolated.exclusions.append(handles)
        return Image.new("RGB", layout.size, "white")

    rt._isolated.grab = grab
    rt._detect_size = lambda: (320, 200)
    rt._window_identity = lambda hwnd: (hwnd, 123 if hwnd == 1 else 91)
    rt._top_window = lambda x, y: 1
    rt._window_title_win = {2: "OpenSkydive HUD", 3: "OpenSkydive Overlay",
                            4: "OpenSkydive 设置", 5: "Welcome to OpenSkydive", 6: ""}.__getitem__
    bounds = {2: (260, 140, 333, 210), 4: (-100, 100, 125, 180), 5: (145, 50, 225, 130),
              6: (400, 0, 550, 100)}
    affinity = {2: 0, 3: 0, 4: 0, 5: 0x11, 6: None}

    def get_bounds(hwnd, ptr):
        if bounds[hwnd] is None:
            return False
        rect = ptr._obj
        rect.left, rect.top, rect.right, rect.bottom = bounds[hwnd]
        return True

    def get_affinity(hwnd, ptr):
        if affinity[hwnd] is None:
            return False
        ptr._obj.value = affinity[hwnd]
        return True

    user32 = SimpleNamespace(
        GetWindowDisplayAffinity=get_affinity, GetWindowRect=get_bounds,
        EnumWindows=lambda cb, arg: all(cb(hwnd, arg) for hwnd in range(1, 9)),
        IsWindowVisible=lambda hwnd: hwnd != 7, IsIconic=lambda hwnd: hwnd == 8,
    )
    monkeypatch.setattr(real, "_user32", user32)
    return rt, affinity, bounds


def test_only_the_launching_shell_is_filtered_regardless_of_language_and_startup_flags(monkeypatch):
    rt, affinity, bounds = shell_runtime(monkeypatch)
    monkeypatch.setenv("OPENSKYDIVE_HUD_ALLOW_CAPTURE", "0")
    frame = rt._capture_sync()
    assert rt._isolated.exclusions == [(2, 3, 4, 5, 6)]
    assert set(frame.info["_client_obstructions"]) == {(260, 140, 320, 200), (0, 100, 125, 180)}
    assert "_client_masks" not in frame.info and "_client_overlay_visible" not in frame.info
    assert frame.getpixel((40, 110)) == (255, 255, 255)
    assert frame.getpixel((155, 80)) == (255, 255, 255)
    # The tray changes affinity without changing the daemon environment.
    affinity.update({2: 0x11, 3: 0x11, 4: None, 5: 0})
    assert rt.hud_bounds() is None
    after = rt._capture_sync()
    assert "_client_overlay_visible" not in after.info
    assert rt._isolated.exclusions[-1] == (2, 3, 4, 5, 6)
    assert set(after.info["_client_obstructions"]) == {(0, 100, 125, 180), (145, 50, 225, 130)}
    assert rt.input_obscured(Action("click", x=40, y=110))
    assert rt.input_obscured(Action("click", x=270, y=150), frame)
    assert not rt.input_obscured(Action("click", x=270, y=150), after)
    bounds[6] = (45, 30, 95, 47)
    assert rt.input_obscured(Action("click", x=60, y=33))
    affinity[2] = None
    assert rt.hud_bounds() == (260, 140, 320, 200)
    monkeypatch.delenv("OPENSKYDIVE_SHELL_PID")
    rt._capture_windows = lambda: Image.new("RGB", (320, 200), "white")
    assert not rt._capture_sync().info


@pytest.mark.parametrize("mark", [
    Action(type="annotate", shape="circle", x=275, y=165, radius=15),
    Action(type="annotate", shape="arrow", x=230, y=120, to_x=280, to_y=170),
    Action(type="annotate", shape="ellipse", x=230, y=120, to_x=318, to_y=198),
    Action(type="ink", tool="pen", points=[[270, 150], [290, 180], [310, 190]]),
])
def test_shared_controls_block_a_mark_at_observation_and_dispatch(monkeypatch, mark):
    rt, affinity, _ = shell_runtime(monkeypatch)
    frame = rt._capture_sync()
    assert rt.input_obscured(mark)
    affinity[2] = 0x11
    assert rt.input_obscured(mark, frame)
    assert not rt.input_obscured(mark)


@pytest.mark.parametrize("window", [2, 4, 5])
def test_protected_shell_controls_can_still_receive_local_pointer_input(monkeypatch, window):
    rt, affinity, bounds = shell_runtime(monkeypatch)
    affinity[2] = affinity[4] = 0x11
    rt._top_window = lambda x, y: window
    frame = rt._capture_sync()
    assert "_client_masks" not in frame.info
    assert rt.hud_bounds() is None
    assert rt.hud_bounds(for_input=True) == (260, 140, 320, 200)
    left, top, *_ = bounds[window]
    x, y = max(0, left) + 10, top + 10
    rt._cursor_pos_win = lambda: (x, y)
    assert frame.getpixel((x, y)) == (255, 255, 255)
    for kind in ("click", "right_click", "middle_click", "double_click", "move", "mouse_down", "scroll"):
        assert rt.input_obscured(Action(kind, x=x, y=y), frame)
    assert rt.input_obscured(Action("mouse_down"))
    assert rt.input_obscured(Action("scroll", amount=1))
    assert not rt.input_obscured(Action("mouse_up"))
    assert not rt.input_obscured(Action("annotate", shape="circle", x=x, y=y, radius=10))
    # A protected window behind another app cannot intercept its pointer.
    rt._top_window = lambda x, y: 1
    assert not rt.input_obscured(Action("click", x=x, y=y), frame)


def test_protected_window_guard_checks_relative_destinations_waypoints_and_click_through(monkeypatch):
    rt, affinity, _ = shell_runtime(monkeypatch)
    affinity[2] = affinity[4] = 0x11
    rt._cursor_pos_win = lambda: (120, 120)
    rt._top_window = lambda x, y: 2 if (x, y) == (280, 160) else 1
    assert rt.input_obscured(Action("move", dx=160, dy=40))
    assert rt.input_obscured(Action("drag", x=120, y=120, to_x=130, to_y=130, path=[[280, 160]]))
    assert not rt.input_obscured(Action("move", dx=-10, dy=-10))
    rt._cursor_pos_win = lambda: None
    assert rt.input_obscured(Action("scroll", amount=1))
    rt._top_window = lambda x, y: 3
    real._user32.GetWindowLongW = lambda hwnd, field: real.WS_EX_TRANSPARENT
    assert not rt.input_obscured(Action("click", x=20, y=30))
    real._user32.GetWindowLongW = lambda hwnd, field: 0
    assert rt.input_obscured(Action("click", x=20, y=30))
    rt._top_window = lambda x, y: 0
    assert rt.input_obscured(Action("click", x=20, y=30))


@pytest.mark.parametrize("after_clicks", [0, 1])
def test_orb_appearing_during_pointer_movement_or_double_click_stops_input(monkeypatch, after_clicks):
    rt, affinity, _ = shell_runtime(monkeypatch)
    affinity[2] = 0x11
    moved = []
    sent = capture_inputs(monkeypatch)
    rt._check_uipi_win = lambda action: None
    rt._move_to_win = lambda *args, **kwargs: moved.append(True)
    rt._top_window = lambda x, y: 2 if moved and len(sent) == 2 * after_clicks else 1
    real._user32.SetWindowLongW = lambda *args: pytest.fail("never change a window style to send input")
    result = rt._execute_windows(Action("double_click", x=270, y=150), speed=0)
    assert result.cancelled and not result.ok
    assert moved == [True] and len(sent) == 2 * after_clicks
    assert rt._held_state() == ([], [])


@pytest.mark.parametrize("pid", ["91", "", "0", "broken", "-1", "4294967296", pytest.param("1" * 5000, id="oversized")])
def test_a_shell_never_reads_raw_or_previously_buffered_dxgi_frames(monkeypatch, pid):
    calls = []
    rt = make_runtime()
    rt._dxcam_lock = threading.Lock()
    rt._dxcam_failed = False
    rt._dxcam = SimpleNamespace(grab=lambda **kw: calls.append(kw["new_frame_only"]))
    monkeypatch.setenv("OPENSKYDIVE_CAPTURE_BACKEND", "dxgi")
    monkeypatch.delenv("OPENSKYDIVE_SHELL_PID", raising=False)
    assert rt._capture_windows_dxgi() is None
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", pid)
    with pytest.raises(real.CaptureUnavailable):
        rt._capture_windows()
    rt.display_layout = lambda: SimpleNamespace(size=(320, 200))
    rt._shell_windows = real._ShellWindows
    rt._isolated = SimpleNamespace(grab=Mock(side_effect=real.CaptureUnavailable))
    with pytest.raises(real.CaptureUnavailable):
        rt._capture_sync()
    assert rt._isolated.grab.called == (pid == "91")
    assert calls == [False]


def test_capture_checks_both_sides_of_a_tray_or_settings_transition(monkeypatch):
    rt, affinity, bounds = shell_runtime(monkeypatch)
    affinity[3] = 0x11
    original = rt._isolated.grab
    grabs = []

    def moving(*args):
        frame = original(*args)
        if not grabs:
            # The first frame caught Settings between the two sampled bounds.
            frame.putpixel((140, 145), (255, 0, 0))
            bounds[4] = (150, 130, 222, 200)
            affinity[3] = 0
        grabs.append(frame)
        return frame

    rt._isolated.grab = moving
    frame = rt._capture_sync()
    assert len(grabs) == 2 and frame is grabs[1]
    assert "_client_overlay_visible" not in frame.info
    assert (150, 130, 222, 200) in frame.info["_client_obstructions"]
    assert frame.getpixel((70, 145)) == frame.getpixel((201, 145)) == (255, 255, 255)
    assert frame.getpixel((140, 145)) == (255, 255, 255)


def test_continuous_client_movement_never_returns_an_intermediate_frame(monkeypatch):
    rt, _, bounds = shell_runtime(monkeypatch)
    original = rt._isolated.grab
    grabs = []

    def moving(*args):
        grabs.append(True)
        bounds[4] = (len(grabs), 80, 125, 160)
        return original(*args)

    rt._isolated.grab = moving
    with pytest.raises(real.DisplayUnavailable) as stopped:
        rt._capture_sync()
    assert stopped.value.code == "client_obscured" and len(grabs) == 3


def test_stable_client_rectangles_need_one_grab_even_if_z_order_changes(monkeypatch):
    rt, _, _ = shell_runtime(monkeypatch)
    boxes = ((10, 10, 50, 50), (100, 100, 150, 150))
    observations = iter((boxes, boxes[::-1]))
    rt._shell_windows = lambda: real._ShellWindows(controls=next(observations))
    assert set(rt._capture_sync().info["_client_obstructions"]) == set(boxes)
    assert len(rt._isolated.exclusions) == 1


def test_unverifiable_client_bounds_stop_capture_and_block_input(monkeypatch):
    rt, _, bounds = shell_runtime(monkeypatch)
    bounds[4] = None
    with pytest.raises(real.DisplayUnavailable):
        rt._capture_sync()
    assert rt.input_obscured(Action("click", x=145, y=5))
    real._user32.EnumWindows = lambda cb, arg: False
    with pytest.raises(real.DisplayUnavailable):
        rt._capture_sync()


@pytest.mark.parametrize("pid,owned", [(91, True), (17, False), (0, None)])
def test_capture_uses_the_owner_and_title_of_one_window(monkeypatch, pid, owned):
    rt = make_runtime()
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    rt._foreground_identity = lambda: (37, pid)
    rt._window_title_win = lambda hwnd: f"openskydive {hwnd}"
    rt.foreground_window_title = lambda: "fallback"
    assert rt.capture_foreground() == ("openskydive 37", owned)
    monkeypatch.delenv("OPENSKYDIVE_SHELL_PID")
    assert rt.capture_foreground() == ("fallback", None)


@pytest.mark.parametrize("case", ["ok", "later_motion", "held", "additional_press", "other_app", "no_shell", "inactive"])
def test_only_one_physical_shell_click_can_belong_to_the_approval(monkeypatch, case):
    rt = make_runtime()
    hook = rt._mouse_hook = real._PhysicalMouseHook()
    hook.active = case != "inactive"
    hook.last_pos = (400, 800)
    hook.seq = 25
    hook.press_count = 7 if case == "additional_press" else 6
    hook.left_press_seq = 24 if case == "later_motion" else 25
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    if case == "no_shell":
        monkeypatch.delenv("OPENSKYDIVE_SHELL_PID")
    rt._top_window = lambda x, y: 37
    rt._window_identity = lambda hwnd: (hwnd, 99 if case == "other_app" else 91)
    rt.mouse_button_down = lambda: case == "held"
    assert rt.approval_click_seq(5) == (25 if case == "ok" else None)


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
    scan = lambda vk: int(real._user32.MapVirtualKeyW(vk, 0))
    assert flat == [
        ("key", 0x11, scan(0x11), 0),
        ("key", 0x10, scan(0x10), 0),
        ("key", 0x53, scan(0x53), 0),
        ("key", 0x53, scan(0x53), real.KEYEVENTF_KEYUP),
        ("key", 0x10, scan(0x10), real.KEYEVENTF_KEYUP),
        ("key", 0x11, scan(0x11), real.KEYEVENTF_KEYUP),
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


@pytest.mark.parametrize("implicit", [True, False])
@pytest.mark.parametrize("timed", [True, False])
def test_shifted_punctuation_releases_only_implicit_shift(monkeypatch, implicit, timed):
    monkeypatch.setattr(real, "_user32", FakeUser32(scan_map={":": 0x01BA}))
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    if not implicit:
        rt._win_key_down("shift")
    if timed:
        assert rt._execute_windows(Action("key", keys=":", hold_ms=20), 0).ok
    else:
        rt._win_key_down(":")
        rt._win_key_up(":")
    assert rt._held_state() == (([] if implicit else [0x10]), [])
    rt._win_key_up(None)
    assert [item[1] for call in calls for item in call] == [0x10, 0xBA, 0xBA, 0x10]


@pytest.mark.parametrize("failure", ["key", "mouse"])
def test_runtime_release_attempts_every_hold_then_retries_only_pending(monkeypatch, failure):
    async def scenario():
        rt = make_runtime()
        rt._held_vks = [0x11, 0x41]
        rt._held_mouse = ["left", "right"]
        calls = capture_inputs(monkeypatch)
        send = real._send_inputs
        failed = []

        def reject(batch):
            send(batch)
            if not failed and calls[-1][0][0] == failure:
                failed.append(calls[-1])
                raise OSError("Blocked")

        monkeypatch.setattr(real, "_send_inputs", reject)
        with pytest.raises(OSError):
            await rt.release_inputs()
        assert len(calls) == 4
        assert [s[0][1] for s in calls if s[0][0] == "key"] == [0x41, 0x11]
        assert [s[0][1] for s in calls if s[0][0] == "mouse"] == [
            real.MOUSEEVENTF_RIGHTUP, real.MOUSEEVENTF_LEFTUP,
        ]
        assert rt._held_state() == (([0x41], []) if failure == "key" else ([], ["right"]))
        await rt.release_inputs()
        await rt.release_inputs()
        assert rt._held_state() == ([], [])
        assert calls[4:] == failed
    asyncio.run(scenario())


@pytest.mark.parametrize("action", [Action("click", x=0, y=0), Action("key", keys="a"),
                                     Action("key", keys="a", hold_ms=1), Action("type", text="\n")])
def test_failed_up_is_remembered_after_a_transient_input(monkeypatch, action):
    rt = make_runtime()
    rt._move_to_win = lambda *args, **kwargs: None
    calls = capture_inputs(monkeypatch, fail_at=2)
    result = rt._execute_windows(action, 0)
    assert not result.ok and len(calls) == 2
    asyncio.run(rt.release_inputs())
    assert len(calls) == 3 and calls[2] == calls[1]
    assert rt._held_state() == ([], [])


def test_release_never_lifts_an_unowned_mouse_button_or_key(monkeypatch):
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    for action in [Action("key_up", keys="shift"), Action("mouse_up", button="left")]:
        rt._execute_windows(action, 0)
    asyncio.run(rt.release_inputs())
    assert calls == []


def test_task_cleanup_waits_for_a_dispatched_mouse_down(monkeypatch):
    async def scenario():
        rt = make_runtime()
        entered, resume = threading.Event(), threading.Event()
        calls = capture_inputs(monkeypatch)
        send = real._send_inputs

        def block(batch):
            send(batch)
            if len(calls) == 1:
                entered.set()
                assert resume.wait(HOLD_S)

        monkeypatch.setattr(real, "_send_inputs", block)
        pending = asyncio.create_task(rt.execute(Action("mouse_down", button="left")))
        assert await asyncio.to_thread(entered.wait, HANG_S)
        cleanup = asyncio.create_task(rt.release_inputs())
        await asyncio.sleep(0)
        resume.set()
        await asyncio.wait_for(asyncio.gather(pending, cleanup), HANG_S)
        assert [a[0][1] for a in calls] == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]
        assert rt._held_state() == ([], [])
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("matched", [True, False])
def test_windows_hold_survives_reobservation_but_not_model_completion(monkeypatch, transport, matched):
    from controller_fixture import DONE, Script, desktop

    async def scenario():
        calls = capture_inputs(monkeypatch)
        runtime = make_runtime()
        proposals = [[{"type": "key_down", "keys": "shift"}]]
        if matched:
            proposals.append([{"type": "key_up", "keys": "shift"}])
        plan = Script(*proposals, [DONE])
        seen = []
        async with desktop(transport, plan, policy="permissive") as (engine, rt):
            rt.execute = runtime.execute
            rt.release_inputs = runtime.release_inputs
            rt.held_inputs = runtime.held_inputs
            rt.supports_dispatch_guard = True

            async def listen(event):
                if event["type"] in {"observation", "done"}:
                    seen.append((event["type"], runtime._held_state()[0].copy()))

            engine.broadcaster = listen
            result = await asyncio.wait_for(engine.run_task("Hold shift on the canvas"), HANG_S)
            assert result["status"] == "done", result["events"]
            expected = [("observation", []), ("observation", [0x10])]
            if matched:
                expected.append(("observation", []))
            assert seen == [*expected, ("done", [])]
            assert [(i[1], i[-1]) for c in calls for i in c] == [(0x10, 0), (0x10, real.KEYEVENTF_KEYUP)]
    asyncio.run(scenario())


@pytest.mark.parametrize("timed", [True, False])
def test_chord_cannot_release_a_modifier_held_by_an_earlier_action(monkeypatch, timed):
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    rt._win_key_down("ctrl")
    assert rt.held_inputs() == (("ctrl",), False)
    action = Action("key", keys="ctrl+a", hold_ms=1 if timed else None)
    assert rt._execute_windows(action, 0).ok
    assert rt._held_state() == ([0x11], [])
    rt._win_key_up("ctrl")
    assert [i[1] for c in calls for i in c] == [0x11, 0x41, 0x41, 0x11]


def test_type_win_unicode_bmp_and_surrogate_pairs(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    rt._type_win("A中😀\n")
    flat = [item for call in calls for item in call]
    scans = [item[2] for item in flat if item[0] == "key" and item[1] == 0]
    assert scans == [65, 65, 0x4E2D, 0x4E2D, 0xD83D, 0xD83D, 0xDE00, 0xDE00]
    enter_scan = int(real._user32.MapVirtualKeyW(0x0D, 0))
    assert flat[-2:] == [
        ("key", 0x0D, enter_scan, 0),
        ("key", 0x0D, enter_scan, real.KEYEVENTF_KEYUP),
    ]


@pytest.mark.parametrize("role,explicit,delay", [
    ("editor", None, .016), ("other", None, .001), ("editor", 0, 0), ("editor", 23, .023),
])
def test_unicode_packet_spacing_respects_editor_and_requested_interval(monkeypatch, role, explicit, delay):
    sleeps = []
    monkeypatch.setattr(real, "time", SimpleNamespace(sleep=sleeps.append))
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    rt.editor_window_role = lambda w, app: role if app == "notepad" else "other"
    rt._type_win("A😀", interval_ms=explicit)
    assert sleeps == [delay, delay]
    assert len(calls) == 3


def test_typing_skips_per_char_document_range_polling(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    rt.editor_window_role = lambda win, app: "editor"
    before = real.NotepadRange((31, 2), 9, "Private title", 5, 0, 5)
    reads = []
    rt.notepad_selection = lambda window: (reads.append(window), None)[1]
    result = rt._execute_sync(Action(type="type", text="😀Z"), 0, 0, document_range=before,
                              target_guard=lambda: True)
    assert result.ok is True and result.cancelled is False
    assert reads == []
    assert len(calls) == 3


@pytest.mark.parametrize("text,accepted", [("test", 0), ("test", 2), ("中😀", 1)])
def test_typing_stops_on_a_stale_destination_even_for_short_text(monkeypatch, text, accepted):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    checks = iter([True] * accepted + [False])
    result = rt._execute_windows(Action(type="type", text=text), speed=0, target_guard=lambda: next(checks))
    assert not result.ok and result.cancelled
    assert len(calls) == accepted
    assert not rt._execute_windows(Action(type="key", keys="enter"), speed=0, target_guard=lambda: False).ok
    assert len(calls) == accepted


@pytest.mark.parametrize("root,pid,menu,expected", [(10, 100, 0, 11), (12, 100, 0, 0),
                                                   (10, 101, 0, 0), (10, 100, 12, 0)])
def test_editor_child_must_belong_to_the_pinned_window(monkeypatch, root, pid, menu, expected):
    def thread_info(thread, pointer):
        info = pointer._obj
        assert thread == 0 and info.cbSize == ctypes.sizeof(real._GUITHREADINFO)
        info.hwndActive, info.hwndFocus, info.hwndMenuOwner = 10, 11, menu
        return True

    def window_thread(hwnd, pointer):
        assert hwnd == 11
        pointer._obj.value = pid
        return 123

    fake = SimpleNamespace(GetGUIThreadInfo=thread_info, GetAncestor=lambda hwnd, flag: root,
                           GetWindowThreadProcessId=window_thread)
    monkeypatch.setattr(real, "_user32", fake)
    assert real.RealRuntime._keyboard_focus((10, 100)) == expected
    assert not real.RealRuntime._keyboard_focus((12, 100))


def test_windows_editor_guard_uses_process_and_releases_query_handle(monkeypatch):
    window = (50, 90)
    closed = []
    path = r"C:\Apps\Sublime_Text.exe"
    rt = make_runtime()
    monkeypatch.setattr(rt, "_foreground_identity", lambda: window)

    def query(handle, flags, buffer, size):
        if path is None:
            return False
        buffer.value = path
        return True

    kernel = SimpleNamespace(OpenProcess=lambda access, inherit, pid: 25 if pid == 90 else 0,
                             QueryFullProcessImageNameW=query, CloseHandle=closed.append)
    monkeypatch.setattr(real, "_kernel32", kernel)
    assert rt.editor_window_role((50, 12), "sublime text") == "unknown"
    assert rt.editor_window_role(window, "sublime text") == "editor"
    path = r"C:\Apps\Other_Sublime_Text.exe"
    assert rt.editor_window_role(window, "sublime text") == "other"
    path = r"C:\Windows\SearchHost.exe"
    assert rt.editor_window_role(window, "sublime text") == "search"
    path = None
    assert rt.editor_window_role(window, "sublime text") == "unknown"
    assert closed == [25] * 4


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
    result = rt._execute_windows(Action(type="scroll", amount=2, axis="horizontal"), speed=0)
    assert result.ok
    deltas = [ctypes.c_int32(item[2]).value for call in calls for item in call if item[0] == "mouse"]
    assert deltas == [120, 120]
    assert all(item[1] == real.MOUSEEVENTF_HWHEEL for call in calls for item in call)
    calls.clear()
    result = rt._execute_windows(Action(type="scroll", amount=2, fingers=3), speed=0)
    assert not result.ok and calls == []

    calls.clear()
    result = rt._execute_windows(Action(type="scroll", amount=0), speed=0)
    assert result.ok
    assert calls == []


def test_click_releases_button_if_up_fails(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch, fail_at=2)
    rt = make_runtime()
    rt._move_to_win = lambda x, y, speed, **kwargs: None
    result = rt._execute_windows(Action(type="click", x=10, y=20), speed=0)
    assert not result.ok
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_drag_releases_button_when_cursor_move_fails(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    monkeypatch.setattr(real, "_user32", FakeUser32(cursor_result=0))
    rt = make_runtime()
    rt._move_to_win = lambda x, y, speed, **kwargs: None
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


@pytest.mark.parametrize("button,vk", [("left", 1), ("right", 2), ("middle", 4)])
def test_windows_only_excludes_the_owned_button_from_takeover(monkeypatch, button, vk):
    rt = make_runtime()
    capture_inputs(monkeypatch)
    down = {vk}
    monkeypatch.setattr(real, "_user32", SimpleNamespace(GetAsyncKeyState=lambda key: 0x8000 if key in down else 0))
    assert rt.mouse_button_down()
    rt._win_button_down(button, None)
    assert not rt.mouse_button_down()
    for other in {1, 2, 4, 5, 6} - {vk}:
        down.add(other)
        assert rt.mouse_button_down()
        down.remove(other)
    rt._win_button_up(button)
    assert rt.mouse_button_down()


def test_click_aborts_on_mid_move_mouse_takeover(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    # Start at (0, 0), follow first SetCursorPos, then user yanks cursor far away to (500, 500).
    cursor_state = [(0, 0)]

    def fake_set(x, y):
        fake.cursor_calls.append((x, y))
        cursor_state[0] = (500, 500) if len(fake.cursor_calls) >= 2 else (x, y)
        return 1

    fake.SetCursorPos = fake_set
    rt._cursor_pos_win = lambda: cursor_state[0]

    result = rt._execute_windows(Action(type="click", x=200, y=200), speed=1000, takeover_guard=True)
    assert not result.ok
    assert result.cancelled
    assert "takeover" in result.detail.lower()
    # Must NEVER click after user yanked the cursor away.
    assert calls == []
    assert len(fake.cursor_calls) == 2


@pytest.mark.parametrize("takeover", ["movement", "other_button"])
def test_drag_releases_button_on_mid_drag_mouse_takeover(monkeypatch, takeover):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    rt._move_to_win = lambda x, y, speed, **kwargs: None
    cursor_state = [(10, 10)]

    def fake_set(x, y):
        fake.cursor_calls.append((x, y))
        cursor_state[0] = (800, 800) if takeover == "movement" and len(fake.cursor_calls) >= 2 else (x, y)
        return 1

    def button_state(vk):
        other_pressed = takeover == "other_button" and vk == 2 and len(fake.cursor_calls) >= 2
        return 0x8000 if vk == 1 or other_pressed else 0

    fake.GetAsyncKeyState = button_state
    fake.SetCursorPos = fake_set
    rt._cursor_pos_win = lambda: cursor_state[0]

    result = rt._execute_windows(
        Action(type="drag", x=10, y=10, to_x=200, to_y=200),
        speed=1000,
        takeover_guard=True,
    )
    assert not result.ok
    assert result.cancelled
    assert len(fake.cursor_calls) == 2
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


@pytest.mark.parametrize("guard_ok", [True, False])
def test_target_change_or_clipped_cursor_cancels_before_button_down(monkeypatch, guard_ok):
    calls = capture_inputs(monkeypatch)
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    rt._cursor_pos_win = lambda: (900, 500)
    rt.physical_mouse_seq = lambda: 0
    result = rt._execute_windows(Action(type="click", x=120, y=240), speed=0,
                                 takeover_guard=True, target_guard=lambda: guard_ok)
    assert not result.ok and result.cancelled
    assert ("did not reach" if guard_ok else "target changed") in result.detail
    assert fake.cursor_calls == [(120, 240)]
    assert not calls


@pytest.mark.parametrize("action", [
    Action("click", x=120, y=90), Action("move", x=130, y=120),
    Action("drag", x=80, y=90, to_x=280, to_y=290), Action("scroll", amount=3),
    Action("key", keys="ctrl+a"), Action("key_down", keys="shift"),
    Action("mouse_down", x=10, y=10), Action("type", text="Hello"),
    Action("open_app", text="notepad"),
])
def test_withdrawn_before_windows_worker_starts_sends_no_input(monkeypatch, action):
    rt = make_runtime()
    calls = capture_inputs(monkeypatch)
    monkeypatch.setattr(real, "_set_cursor_pos", lambda *args: pytest.fail("Unwanted move"))
    rt._open_app_win = lambda *args, **kwargs: pytest.fail("Unwanted launch")
    result = rt._execute_windows(action, 0, dispatch_guard=lambda: False)
    assert result.cancelled and not result.ok and not calls


@pytest.mark.parametrize("action", [
    Action("scroll", amount=-6), Action("scroll", amount=5, axis="horizontal"),
    Action("scroll", dx=400, dy=300), Action("scroll", dx=100, dy=500),
])
def test_stop_after_one_notch_prevents_another_in_any_axis(monkeypatch, action):
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    result = rt._execute_windows(action, 0, dispatch_guard=lambda: not calls)
    assert result.cancelled and not result.ok and len(calls) == 1


@pytest.mark.parametrize("action", [
    Action("key", keys="ctrl+shift+s"), Action("key_down", keys="ctrl+shift+s"),
    Action("key", keys="ctrl+shift+s", hold_ms=1000),
])
def test_interrupt_mid_chord_releases_only_the_pressed_modifier(monkeypatch, action):
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    result = rt._execute_windows(action, 0, dispatch_guard=lambda: not calls)
    assert result.cancelled and not result.ok and rt._held_state() == ([], [])
    assert [(item[1], item[-1]) for call in calls for item in call] == [
        (0x11, 0), (0x11, real.KEYEVENTF_KEYUP),
    ]


def test_cancelling_real_worker_during_hold_drains_key_release(monkeypatch):
    async def scenario():
        rt = make_runtime()
        pressed = threading.Event()
        calls = capture_inputs(monkeypatch)
        send = real._send_inputs

        def notify(batch):
            send(batch)
            pressed.set()

        monkeypatch.setattr(real, "_send_inputs", notify)
        task = asyncio.create_task(rt.execute(Action("key", keys="a", hold_ms=1800)))
        assert await asyncio.to_thread(pressed.wait, HANG_S)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, .7)
        assert [item[-1] for call in calls for item in call] == [0, real.KEYEVENTF_KEYUP]
        assert rt._held_state() == ([], [])

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["drag", "move", "click", "scroll", "mouse_down"])
def test_movement_cannot_continue_after_target_revocation(monkeypatch, kind):
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    path = []
    rt._cursor_pos_win = lambda: path[-1] if path else (0, 0)
    monkeypatch.setattr(real, "_set_cursor_pos", lambda x, y: path.append((x, y)))
    action = Action(kind, x=500, y=400, to_x=620, to_y=450, amount=3)
    result = rt._execute_windows(action, 1000, dispatch_guard=lambda: not path)
    assert result.cancelled and not calls and len(path) == 1


@pytest.mark.parametrize("phase", ["lookup", "started", "focus"])
def test_interrupt_launch_during_lookup_or_activation(monkeypatch, phase):
    rt = make_runtime()
    launch, focus = [], []
    withdrawn = threading.Event()

    def lookup(executable):
        if phase == "lookup":
            withdrawn.set()
        return executable

    def started(*args, **kwargs):
        launch.append(args)
        if phase == "started":
            withdrawn.set()

    def activate(variants, dispatch_guard):
        focus.append(variants)
        if phase == "focus":
            withdrawn.set()
        real._check_dispatch(dispatch_guard)

    monkeypatch.setattr(real.shutil, "which", lookup)
    monkeypatch.setattr(real.subprocess, "Popen", started)
    monkeypatch.setattr(real.os, "startfile", lambda *args: pytest.fail("Unexpected fallback"))
    rt._focus_window_win = activate
    result = rt._execute_windows(Action("open_app", text="notepad"), 0,
                                 dispatch_guard=lambda: not withdrawn.is_set())
    assert result.cancelled and not result.ok
    assert len(focus) == 1 and len(launch) == int(phase == "started")


def test_interrupted_double_click_never_restores_or_clicks_again(monkeypatch):
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    path = []
    rt._cursor_pos_win = lambda: (900, 500)
    rt.physical_mouse_seq = lambda: 0
    monkeypatch.setattr(real, "_set_cursor_pos", lambda x, y: path.append((x, y)))
    result = rt._execute_windows(Action("double_click", x=70, y=80), 0, takeover_guard=True,
                                 dispatch_guard=lambda: not calls)
    assert result.cancelled and path == [(70, 80)]
    assert [item[1] for call in calls for item in call] == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_interrupt_drag_after_button_down_only_releases_it(monkeypatch):
    calls = capture_inputs(monkeypatch)
    rt = make_runtime()
    path = []
    rt._cursor_pos_win = lambda: (10, 10)
    monkeypatch.setattr(real, "_set_cursor_pos", lambda x, y: path.append((x, y)))
    action = Action("drag", x=10, y=10, to_x=180, to_y=260)
    result = rt._execute_windows(action, 0, dispatch_guard=lambda: not calls)
    assert result.cancelled and path == [(10, 10)]
    assert [item[1] for call in calls for item in call] == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_instant_click_does_not_restore_cursor(monkeypatch):
    monkeypatch.setattr(real, "time", FakeTime())
    calls = capture_inputs(monkeypatch)
    fake = FakeUser32()
    monkeypatch.setattr(real, "_user32", fake)
    rt = make_runtime()
    rt._cursor_pos_win = lambda: (900, 500)
    rt.physical_mouse_seq = lambda: 0

    result = rt._execute_windows(Action(type="click", x=120, y=240), speed=0, takeover_guard=True)
    assert result.ok
    # Teleported to (120, 240) and clicked without restoring back to (900, 500).
    assert fake.cursor_calls == [(120, 240)]
    flags = [item[1] for call in calls for item in call if item[0] == "mouse"]
    assert flags == [real.MOUSEEVENTF_LEFTDOWN, real.MOUSEEVENTF_LEFTUP]


def test_route_a_one_shot_ownership_never_auto_reclaims_and_resumes_explicitly(tmp_path):
    import asyncio
    from openskydive.agent import AgentEngine
    from openskydive.backends.virtual import VirtualRuntime
    from openskydive.config import Settings
    from openskydive.providers.base import Provider
    from openskydive.store import Store

    class OneStepProvider(Provider):
        name = "one-step"
        streaming = True

        async def stream_raw(self, ctx):
            await asyncio.sleep(0.08)
            yield '{"action": {"type": "done", "text": "resumed ok"}}'

    class PhysTakeoverRuntime(VirtualRuntime):
        mode = "real"

        def __init__(self):
            super().__init__()
            self._seq = 1
            self._calls = 0

        def cursor_pos(self):
            return (100, 100)

        def physical_mouse_seq(self):
            self._calls += 1
            # Bump physical sequence on second check to simulate real hardware mouse event.
            return 2 if self._calls >= 2 else 1

    async def scenario():
        rt = PhysTakeoverRuntime()
        store = Store(tmp_path / "route_a.db")
        events = []
        paused_ev = asyncio.Event()

        async def on_ev(ev):
            events.append(ev)
            if ev["type"] == "state" and ev["data"].get("state") == "paused":
                paused_ev.set()

        engine = AgentEngine(
            Settings(provider="mock", step_delay_ms=0, cursor_speed=0, takeover_guard=True),
            rt,
            store,
            broadcaster=on_ev,
            provider=OneStepProvider(),
        )
        engine.start_task("finish after resume")
        await asyncio.wait_for(paused_ev.wait(), timeout=HANG_S)
        # Must remain paused (USER_OWNED) even after waiting 0.9s — NEVER auto-reclaim!
        await asyncio.sleep(0.9)
        assert engine.state == "paused"
        assert engine.status()["ownership"] == "user"
        assert await engine.resume() is True
        await asyncio.wait_for(engine._runner, timeout=HANG_S)
        assert engine.session is not None and engine.session.status == "done"
        assert any(e["type"] == "state" and e["data"].get("reason") == "user_resumed" for e in events)
        store.close()

    asyncio.run(scenario())


def test_route_a_focus_guard_blocks_typing_into_protected_window(tmp_path):
    import asyncio
    from openskydive.agent import AgentEngine
    from openskydive.backends.virtual import VirtualRuntime
    from openskydive.config import Settings
    from openskydive.providers.base import Provider
    from openskydive.store import Store

    class TypeThenDoneProvider(Provider):
        name = "type-then-done"
        streaming = True

        def __init__(self):
            super().__init__()
            self.turn = 0

        async def stream_raw(self, ctx):
            self.turn += 1
            if self.turn == 1:
                yield '{"action": {"type": "key", "keys": "meta"}}'
            elif self.turn == 2:
                yield '{"action": {"type": "type", "text": "stray text"}}'
            else:
                yield '{"action": {"type": "done", "text": "stopped cleanly"}}'

    class ProtectedFocusRuntime(VirtualRuntime):
        mode = "real"

        def foreground_window_title(self):
            return "OpenSkydive — Desktop Control"

    async def scenario():
        rt = ProtectedFocusRuntime()
        store = Store(tmp_path / "focus_guard.db")
        events = []

        async def on_ev(ev):
            events.append(ev)

        engine = AgentEngine(
            Settings(provider="mock", step_delay_ms=0, cursor_speed=0, takeover_guard=False, focus_guard=True),
            rt,
            store,
            broadcaster=on_ev,
            provider=TypeThenDoneProvider(),
        )
        res = await asyncio.wait_for(engine.run_task("open notepad and write hello"), timeout=HANG_S)
        assert res["status"] == "done"
        key_evs = [e for e in events if e["type"] == "action" and e["data"]["action"]["type"] == "key"]
        assert len(key_evs) == 1
        assert key_evs[0]["data"]["ok"] is True
        type_evs = [e for e in events if e["type"] == "action" and e["data"]["action"]["type"] == "type"]
        assert len(type_evs) == 1
        assert type_evs[0]["data"]["ok"] is False
        assert "focus guard" in type_evs[0]["data"]["detail"].lower()
        store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("sharing", [None, "0", "1"])
def test_overlay_click_through_sets_pointer_safe_ctypes_signatures(monkeypatch, sharing):
    from openskydive.backends import overlay

    if sharing is None:
        monkeypatch.delenv("OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE", raising=False)
    else:
        monkeypatch.setenv("OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE", sharing)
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
        SetWindowDisplayAffinity=Callable(lambda hwnd, flag: calls.update(affinity=(hwnd, flag))),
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
    assert calls.get("affinity") == (None if sharing == "1" else (0x123456789, 0x11))
