"""Command planning and permission boundaries. Never run external input tools."""

import subprocess
from unittest.mock import Mock

import pytest

from openskydive.actions import Action
from openskydive.backends import real


@pytest.fixture
def rt():
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    runtime._check_input = Mock()
    runtime._require = lambda name: name
    runtime._run = Mock()
    return runtime


@pytest.mark.parametrize("kind,fields,commands", [
    ("click", {}, ["c:10,20"]),
    ("click", {"click_count": 2}, ["dc:10,20"]),
    ("double_click", {}, ["dc:10,20"]),
    ("click", {"click_count": 3}, ["tc:10,20"]),
    ("right_click", {}, ["rc:10,20"]),
    ("click", {"button": "right", "click_count": 2}, ["rc:10,20", "rc:10,20"]),
])
def test_click_count_is_not_applied_twice_by_cliclick(rt, kind, fields, commands):
    result = rt._execute_mac(Action(kind, x=10, y=20, **fields), 0)
    assert result.ok
    rt._run.assert_called_once_with(["cliclick", "m:10,20", *commands])


@pytest.mark.parametrize("action", [
    Action("middle_click", x=0, y=0),
    Action("click", x=0, y=0, button="middle"),
    Action("mouse_down", x=0, y=0, button="right"),
    Action("drag", x=0, y=0, to_x=2, to_y=4, button="right"),
])
def test_unsupported_buttons_do_not_move_the_pointer(rt, action):
    result = rt._execute_mac(action, 0)
    assert not result.ok and result.code == "unsupported_action"
    rt._run.assert_not_called()


def test_drag_preserves_dragged_events_between_down_and_up(rt):
    result = rt._execute_mac(Action("drag", x=0, y=10, to_x=30, to_y=40,
                                    path=[[0, 10], [20, 10], [30, 40]]), 0)
    assert result.ok
    rt._run.assert_called_once_with(["cliclick", "m:0,10", "dd:.", "dm:20,10", "dm:30,40", "du:."])


def test_mac_failed_gesture_retains_its_button_until_release_succeeds(rt, monkeypatch):
    monkeypatch.setattr(real, "IS_WIN", False)
    rt._run.side_effect = [subprocess.TimeoutExpired("cliclick", 1), OSError(), None]
    action = Action("drag", x=0, y=0, to_x=20, to_y=20)
    assert not rt._execute_mac(action, 0).ok
    assert rt._unix_holds() == [("cliclick", "left")]
    assert rt.held_inputs() == ((), True)
    assert rt._release_unix().ok
    assert not rt._unix_holds()
    assert [c.args[0] for c in rt._run.call_args_list[1:]] == [["cliclick", "du:."]] * 2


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


@pytest.mark.parametrize("platform", ["mac", "linux"])
@pytest.mark.parametrize("error", [subprocess.CalledProcessError(1, ["tool", "not-for-model"]),
                                   subprocess.TimeoutExpired(["tool", "not-for-model"], 1)])
def test_failed_utility_arguments_do_not_enter_feedback(rt, platform, error):
    rt._run.side_effect = error
    result = getattr(rt, f"_execute_{platform}")(Action("type", text="not-for-model"), 0)
    assert not result.ok and result.code == "input_failed"
    assert "not-for-model" not in result.detail and type(error).__name__ in result.detail
    rt._run.assert_called_once()
