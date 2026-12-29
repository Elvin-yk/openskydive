"""Command planning and permission boundaries. Never send input or run external tools."""

import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.backends import mac_native, real
from openskydive.backends.mac_native import Foreground, Window

from time_limits import HANG_S

SHELL, EDITOR = 7, 42


@pytest.fixture
def rt():
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    runtime._check_input = Mock()
    runtime._require = lambda name: name
    runtime._run = Mock()
    return runtime


class Recorder:
    """Record the events in order, and follow the pointer."""

    def __init__(self):
        self.log, self.at, self.fail = [], (0, 0), set()

    def _add(self, *entry):
        if entry[0] in self.fail:
            self.fail.discard(entry[0])
            raise OSError("rejected: not-for-model")
        self.log.append(entry)

    def move(self, x, y, *, held=None, flags=0):
        self._add("drag" if held else "move", x, y)
        self.at = (x, y)

    def button(self, name, down, x, y, *, clicks=1, flags=0):
        self._add("down" if down else "up", name, x, y, clicks)

    def scroll(self, dx, dy, *, flags=0):
        self._add("scroll", dx, dy)

    def key(self, code, down, flags=0):
        self._add("key", code, down, flags)

    def text(self, chunk):
        self._add("text", chunk)

    def media(self, name):
        self._add("media", name)

    def kinds(self, *names):
        return [entry for entry in self.log if entry[0] in names]


@pytest.fixture
def mac(rt, monkeypatch):
    """A Mac without a desktop. Windows are listed front to back."""
    events = rt._mac_events = Recorder()
    state = rt.state = SimpleNamespace(events=events, windows=[], focus=EDITOR, front=Foreground(EDITOR))
    rt._size = (400, 250)
    monkeypatch.setattr(real, "IS_WIN", False)
    monkeypatch.setattr(real, "IS_MAC", True)
    monkeypatch.setattr(real, "mac_size", lambda: (400, 250))
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", str(SHELL))
    monkeypatch.setattr(mac_native, "_layout_codes", dict)
    monkeypatch.setattr(mac_native, "cursor", lambda: events.at)
    monkeypatch.setattr(mac_native, "focus_pid", lambda: state.focus)
    monkeypatch.setattr(mac_native, "foreground", lambda: state.front)
    monkeypatch.setattr(mac_native, "windows", lambda desktop=False: state.windows)
    monkeypatch.setattr(mac_native, "app_name", lambda pid: {SHELL: "OpenSkydive", EDITOR: "Editor"}.get(pid, ""))
    return rt


def clicks(*counts, button="left"):
    return [(kind, button, 10, 20, n) for n in counts for kind in ("down", "up")]


@pytest.mark.parametrize("kind,fields,expected", [
    ("click", {}, clicks(1)),
    ("click", {"click_count": 2}, clicks(1, 2)),
    ("double_click", {}, clicks(1, 2)),
    ("click", {"click_count": 3}, clicks(1, 2, 3)),
    ("right_click", {}, clicks(1, button="right")),
    ("middle_click", {}, clicks(1, button="middle")),
    ("click", {"button": "right", "click_count": 2}, clicks(1, 2, button="right")),
])
def test_mac_clicks_carry_their_count_and_button(mac, kind, fields, expected):
    assert mac._execute_mac(Action(kind, x=10, y=20, **fields), 0).ok
    assert mac.state.events.log[0] == ("move", 10, 20)
    assert mac.state.events.kinds("down", "up") == expected
    assert not mac._unix_holds()


def test_mac_drag_follows_the_path_and_always_lifts(mac):
    path = [[0, 10], [20, 10], [30, 40]]
    assert mac._execute_mac(Action("drag", x=0, y=10, to_x=30, to_y=40, path=path, button="right"), 0).ok
    assert mac.state.events.log == [("move", 0, 10), ("down", "right", 0, 10, 1), ("drag", 20, 10),
                                    ("drag", 30, 40), ("up", "right", 30, 40, 1)]


def test_mac_drag_without_a_path_moves_in_several_steps(mac):
    assert mac._execute_mac(Action("drag", x=0, y=0, to_x=40, to_y=20), 0).ok
    assert len(mac.state.events.kinds("drag")) >= 4
    assert mac.state.events.log[-2:] == [("drag", 40, 20), ("up", "left", 40, 20, 1)]


def test_mac_failed_gesture_retains_its_button_until_release_succeeds(mac):
    events = mac.state.events
    events.fail = {"drag", "up"}
    result = mac._execute_mac(Action("drag", x=0, y=0, to_x=20, to_y=20), 0)
    assert not result.ok and "not-for-model" not in result.detail
    assert mac._unix_holds() == [("mac_button", "left")]
    assert mac.held_inputs() == ((), True)
    assert mac._release_unix().ok
    assert not mac._unix_holds() and events.log[-1][:2] == ("up", "left")


@pytest.mark.parametrize("fields,expected", [
    ({"amount": 2}, (0, 200)), ({"amount": -1}, (0, -100)), ({"amount": 3, "axis": "horizontal"}, (300, 0)),
    ({"dx": -30, "dy": 250}, (-30, 250)), ({"amount": 0}, (0, 0)),
])
def test_mac_scroll_reaches_the_exact_distance_in_small_steps(mac, fields, expected):
    assert mac._execute_mac(Action("scroll", x=10, y=20, **fields), 0).ok
    steps = mac.state.events.kinds("scroll")
    assert (sum(s[1] for s in steps), sum(s[2] for s in steps)) == expected
    assert all(max(abs(s[1]), abs(s[2])) <= 100 for s in steps)


@pytest.mark.parametrize("fields,code", [({"amount": 1, "dy": 5}, "invalid_action"),
                                         ({"amount": 1, "fingers": 3}, "unsupported_action")])
def test_mac_scroll_rejects_the_same_mixes_as_windows(mac, fields, code):
    assert mac._execute_mac(Action("scroll", **fields), 0).code == code
    assert not mac.state.events.log


def test_mac_chord_presses_modifiers_first_and_lifts_in_reverse(mac):
    meta, shift = mac_native.FLAGS["meta"], mac_native.FLAGS["shift"]
    assert mac._execute_mac(Action("key", keys="z+cmd+shift"), 0).ok
    assert mac.state.events.log == [
        ("key", 55, True, meta), ("key", 56, True, meta | shift), ("key", 6, True, meta | shift),
        ("key", 6, False, meta | shift), ("key", 56, False, meta), ("key", 55, False, 0),
    ]


def test_mac_held_modifier_applies_to_the_next_click(mac, monkeypatch):
    seen = []
    monkeypatch.setattr(mac.state.events, "button", lambda *a, flags=0, **kw: seen.append(flags))
    assert mac._execute_mac(Action("key_down", keys="shift"), 0).ok
    assert mac.held_inputs() == (("shift",), False)
    assert mac._execute_mac(Action("click", x=1, y=1), 0).ok
    assert mac._execute_mac(Action("key_up", keys="shift"), 0).ok
    assert seen == [mac_native.FLAGS["shift"]] * 2 and mac.held_inputs() == ((), False)


def test_mac_unknown_key_presses_nothing(mac):
    result = mac._execute_mac(Action("key", keys="cmd+nosuchkey"), 0)
    assert result.code == "invalid_action" and not mac.state.events.log


def test_mac_types_text_without_keys_and_keeps_line_breaks(mac):
    assert mac._execute_mac(Action("type", text="你好 👨‍👩‍👧\n x"), 0).ok
    assert mac.state.events.log == [("text", "你好 👨‍👩‍👧"), ("key", 36, True, 0), ("key", 36, False, 0), ("text", " x")]


def test_mac_typing_stops_when_another_application_takes_the_keyboard(mac):
    events, text = mac.state.events, mac.state.events.text

    def switch(chunk):
        text(chunk)
        mac.state.focus = 99

    events.text = switch
    result = mac._execute_mac(Action("type", text="ab", mode="keystrokes"), 0)
    assert result.cancelled and events.log == [("text", "a")]


@pytest.mark.parametrize("action", [Action("type", text="secret"), Action("key", keys="cmd+a")])
@pytest.mark.parametrize("where", ["settings", "orb"])
def test_mac_never_types_into_the_client(mac, action, where):
    if where == "settings":
        mac.state.focus = SHELL
    else:
        mac.set_shell_focus(True)
    result = mac._execute_mac(action, 0)
    assert result.cancelled and not mac.state.events.log


def test_mac_user_movement_stops_the_glide_before_the_click(mac, monkeypatch):
    events = mac.state.events
    monkeypatch.setattr(mac, "physical_mouse_seq", lambda: int(len(events.log) >= 3))
    result = mac._execute_mac(Action("click", x=300, y=200), 1000, takeover_guard=True)
    assert result.cancelled and "takeover" in result.detail.lower()
    assert [e[0] for e in events.log] == ["move"] * 3


def test_mac_user_movement_during_a_drag_lifts_the_button(mac, monkeypatch):
    events = mac.state.events
    monkeypatch.setattr(mac, "physical_mouse_seq", lambda: int(bool(events.kinds("drag"))))
    result = mac._execute_mac(Action("drag", x=0, y=0, to_x=200, to_y=0), 0, takeover_guard=True)
    assert result.cancelled and events.log[-1][:2] == ("up", "left") and not mac._unix_holds()


ORB = Window(1, SHELL, 101, (0, 0, 92, 92), "OpenSkydive HUD")


@pytest.mark.parametrize("windows,covered", [
    ([ORB], True),
    ([Window(2, SHELL, 1000, (0, 0, 400, 250)), Window(3, EDITOR, 0, (0, 0, 300, 200))], False),
    ([Window(2, SHELL, 1000, (0, 33, 400, 250), "OpenSkydive Overlay")], False),
    ([Window(3, EDITOR, 0, (0, 0, 300, 200)), Window(4, SHELL, 0, (0, 0, 92, 92), "Settings")], False),
])
def test_mac_refuses_only_points_where_the_client_would_take_the_click(mac, windows, covered):
    mac.state.windows = windows
    action = Action("click", x=10, y=20)
    assert mac.input_obscured(action) is covered
    result = mac._execute_mac(action, 0)
    assert result.cancelled is covered and bool(mac.state.events.kinds("down")) is not covered


def test_mac_orb_can_move_away_from_a_click_but_not_from_a_mark(mac):
    """The model's image leaves the orb out, so only a click has to avoid it."""
    settings = Window(5, SHELL, 0, (100, 100, 200, 200), "Settings")
    mac.state.windows = [ORB, settings]
    assert mac.hud_bounds(for_input=True) == ORB.box and mac.hud_bounds() is None
    assert not mac.input_obscured(Action("annotate", x=10, y=20))
    assert mac.input_obscured(Action("click", x=150, y=150))
    mac.state.events.at = (20, 20)
    assert mac.input_obscured(Action("scroll", amount=1)) and mac.input_obscured(Action("move", dx=5, dy=5))
    assert not mac.input_obscured(Action("move", dx=200, dy=200))


def test_mac_fallback_capture_hides_the_client_windows(mac, monkeypatch):
    monkeypatch.setattr(real, "mac_capture", lambda: True)
    mac.state.windows = [ORB, Window(2, SHELL, 1000, (0, 0, 400, 250))]
    monkeypatch.setattr(real.subprocess, "run",
                        lambda args, **_: Image.new("RGB", (800, 500), "white").save(args[-1]))
    image = mac._capture_sync()
    assert image.info["_client_masks"] == (ORB.box,) and image.info["_client_overlay_visible"]
    assert mac.hud_bounds() == ORB.box and mac.input_obscured(Action("annotate", x=10, y=20))
    assert image.getpixel((50, 50)) == (40, 40, 40) and image.getpixel((200, 200)) == (255, 255, 255)


def test_mac_native_capture_leaves_the_client_out_and_needs_no_mask(mac, monkeypatch):
    monkeypatch.setattr(real, "mac_capture", lambda: True)
    mac.state.windows = [ORB]
    grabber = mac._grabber = Mock()
    grabber.grab.return_value = Image.new("RGB", (400, 250))
    assert not mac._capture_sync().info.keys() & {"_client_masks", "_client_overlay_visible"}
    grabber.grab.assert_called_once_with((400, 250), SHELL)


def test_mac_foreground_reports_the_application_and_the_client(mac, tmp_path, monkeypatch):
    mac.state.front = Foreground(EDITOR, 5, "notes.txt", "", (0, 0, 9, 9))
    assert mac.capture_foreground() == ("notes.txt — Editor", False)
    assert mac.foreground_window_id() == 5 and mac.foreground_bounds() == (0, 0, 9, 9)
    assert mac.metadata()["active_window"] == "notes.txt — Editor"
    mac.set_shell_focus(True)
    assert mac.capture_foreground()[1] is True
    mac.set_shell_focus(False)
    mac.state.front = Foreground(SHELL, 6, "Settings")
    assert mac.capture_foreground() == ("Settings — OpenSkydive", True)
    mac.state.front = Foreground(0)
    assert mac.capture_foreground()[1] is None


def test_mac_hand_off_continues_with_the_window_behind_the_client(mac, monkeypatch):
    activated = []
    monkeypatch.setattr(mac_native, "activate", lambda pid: activated.append(pid) or setattr(mac.state, "focus", pid) or True)
    mac.state.windows = [ORB, Window(8, 99, 25, (0, 0, 9, 9)), Window(9, EDITOR, 0, (0, 0, 9, 9))]
    mac.set_shell_focus(False, hand_off=True)
    assert not activated  # The editor already has the keyboard.
    mac.state.focus = SHELL
    mac.set_shell_focus(False)
    assert not activated  # Moving from the orb to Settings is not a hand-off.
    mac.set_shell_focus(False, hand_off=True)
    assert activated == [EDITOR]


@pytest.mark.parametrize("name,command", [
    ("记事本", ["open", "-a", "TextEdit"]), ("Chrome", ["open", "-a", "Google Chrome"]),
    ("https://example.com", ["open", "https://example.com"]), ("Figma", ["open", "-a", "Figma"]),
    ("/etc/passwd", ["open", "-a", "/etc/passwd"]),
])
def test_mac_open_app_uses_the_name_on_disk(mac, name, command):
    assert mac._execute_mac(Action("open_app", text=name), 0).ok
    assert [c.args[0] for c in mac._run.call_args_list] == [command]


def test_mac_open_app_finds_a_translated_name(mac):
    found = SimpleNamespace(stdout="/Applications/Helper.app\n".encode())
    mac._run.side_effect = [subprocess.CalledProcessError(1, "open"), found, None]
    assert mac._execute_mac(Action("open_app", text="备忘清单"), 0).ok
    assert mac._run.call_args.args[0] == ["open", "/Applications/Helper.app"]
    mac._run.reset_mock()
    mac._run.side_effect = subprocess.CalledProcessError(1, "open")
    assert not mac._execute_mac(Action("open_app", text='x" || "'), 0).ok
    mac._run.assert_called_once()  # The quote never reaches the search query.


def test_mac_double_escape_stops(mac, monkeypatch):
    import threading

    states = iter([False, True, False, True, False])
    monkeypatch.setattr(mac_native, "escape_down", lambda: next(states, False))
    stopped = threading.Event()
    close = mac.start_esc_watcher(stopped.set)
    assert stopped.wait(HANG_S)
    close()


def test_failed_x11_release_does_not_prevent_another_key_from_lifting(rt, monkeypatch):
    monkeypatch.setattr(real, "IS_WIN", False)
    assert rt._execute_linux(Action("key_down", keys="ctrl+shift+a"), 0).ok
    rt._run.reset_mock()
    rt._run.side_effect = [None, OSError("rejected"), None, None]
    with pytest.raises(OSError):
        rt._release_unix()
    assert rt._unix_holds() == [("key", "shift")]
    assert rt.held_inputs() == (("shift",), False)
    rt._release_unix()
    assert [c.args[0][1:] for c in rt._run.call_args_list] == [
        ["keyup", "a"], ["keyup", "shift"], ["keyup", "ctrl"], ["keyup", "shift"],
    ]


@pytest.mark.parametrize("error", [subprocess.CalledProcessError(1, ["tool", "not-for-model"]),
                                   subprocess.TimeoutExpired(["tool", "not-for-model"], 1)])
def test_failed_utility_arguments_do_not_enter_feedback(rt, error):
    rt._run.side_effect = error
    result = rt._execute_linux(Action("type", text="not-for-model"), 0)
    assert not result.ok and result.code == "input_failed"
    assert "not-for-model" not in result.detail and type(error).__name__ in result.detail
    rt._run.assert_called_once()


def test_mac_failed_event_does_not_put_the_text_into_feedback(mac):
    mac.state.events.fail = {"text"}
    result = mac._execute_mac(Action("type", text="not-for-model"), 0)
    assert not result.ok and result.code == "input_failed" and "not-for-model" not in result.detail
