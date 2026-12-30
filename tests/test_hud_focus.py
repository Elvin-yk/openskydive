"""Exercise the Electron Win32 helper without touching any user windows."""

import ctypes
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def clock():
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    return SimpleNamespace(monotonic=lambda: now, sleep=sleep)


@pytest.fixture
def shell(monkeypatch, clock):
    user = Mock()
    kernel = Mock()
    owners = {44: 12, 88: 41, 99: 23}
    user.GetForegroundWindow.return_value = 44
    user.IsWindowVisible.return_value = True
    user.IsIconic.return_value = False
    user.AttachThreadInput.return_value = True
    kernel.GetCurrentThreadId.return_value = 500

    def owner(handle, out):
        out._obj.value = owners.get(handle, 0)
        return out._obj.value + 100 if out._obj.value else 0

    def activate(handle):
        user.GetForegroundWindow.return_value = handle
        return True

    def class_name(handle, buf, length):
        buf.value = "Editor"
        return len(buf.value)

    user.GetWindowThreadProcessId.side_effect = owner
    user.SetForegroundWindow.side_effect = activate
    user.GetClassNameW.side_effect = class_name
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user, kernel32=kernel), raising=False)
    helper = Path(__file__).parents[1] / "desktop" / "electron" / "winfocus.py"
    namespace = runpy.run_path(str(helper))
    namespace["handoff"].__globals__["time"] = clock
    yield SimpleNamespace(user=user, owners=owners, main=namespace["main"], handoff=namespace["handoff"])
    user.ShowWindow.assert_not_called()
    user.BringWindowToTop.assert_not_called()
    user.GetWindowTextW.assert_not_called()


def test_released_waits_for_all_keys_and_ignores_prior_presses(shell, clock, capsys):
    def state(key):
        if key == ord("Y") and clock.monotonic() < 0.2:
            return -32768
        if key == 0x11 and clock.monotonic() < 0.1:
            return -32767
        return 1

    shell.user.GetAsyncKeyState.side_effect = state
    shell.main(["released"])
    assert json.loads(capsys.readouterr().out) is True
    assert 0.2 <= clock.monotonic() < 0.25
    assert {name for name, _, _ in shell.user.method_calls} == {"GetAsyncKeyState"}
    assert {args[0] for args, _ in shell.user.GetAsyncKeyState.call_args_list} == {
        0x11, 0x10, ord("Y"), ord("N"), 0x12, 0x5B, 0x5C,
    }


@pytest.mark.parametrize("held", [0x11, 0x10, ord("Y"), ord("N"), 0x12, 0x5B, 0x5C])
def test_released_times_out_when_any_approval_key_is_held(shell, clock, capsys, held):
    shell.user.GetAsyncKeyState.side_effect = lambda key: -32768 if key == held else 0
    shell.main(["released"])
    assert json.loads(capsys.readouterr().out) is False
    assert 1.0 <= clock.monotonic() < 1.05
    assert {name for name, _, _ in shell.user.method_calls} == {"GetAsyncKeyState"}


def test_released_fails_closed_on_probe_error_and_rejects_extra_arguments(shell, capsys):
    shell.user.GetAsyncKeyState.side_effect = OSError("probe failed")
    shell.main(["released"])
    assert json.loads(capsys.readouterr().out) is False
    with pytest.raises(SystemExit):
        shell.main(["released", "Y"])
    assert {name for name, _, _ in shell.user.method_calls} == {"GetAsyncKeyState"}


def test_focus_only_restores_from_the_foreground_hud_and_drops_titles(shell, capsys):
    shell.main(["handoff", "12", "44", "88", "41"])
    assert json.loads(capsys.readouterr().out) == {"hwnd": 88, "pid": 41}
    shell.main(["active", "12"])
    assert json.loads(capsys.readouterr().out) == {"hwnd": 88, "pid": 41}
    shell.user.SetForegroundWindow.assert_called_once_with(88)
    assert shell.user.AttachThreadInput.call_args_list == [call(500, 112, True), call(500, 112, False)]


@pytest.mark.parametrize("fault", [
    "minimized", "hidden", "reused", "gone", "own", "other", "wrong_hud", "menu",
    "attach_failed", "switch_after_attach", "switch_before_probe",
])
def test_focus_never_steals_another_app_or_shows_an_inactive_target(shell, fault):
    user = shell.user
    if fault == "minimized":
        user.IsIconic.return_value = True
    if fault == "hidden":
        user.IsWindowVisible.return_value = False
    if fault == "reused":
        shell.owners[88] = 75
    if fault == "gone":
        del shell.owners[88]
    if fault == "own":
        shell.owners[88] = 12
    if fault == "other":
        user.GetForegroundWindow.return_value = 99
    if fault == "wrong_hud":
        shell.owners[44] = 13
    if fault == "menu":
        def menu(_, buf, size):
            buf.value = "#32768"
            return 6
        user.GetClassNameW.side_effect = menu
    if fault == "attach_failed":
        user.AttachThreadInput.return_value = False
    if fault == "switch_after_attach":
        user.GetForegroundWindow.side_effect = [44, 44, 99]
    if fault == "switch_before_probe":
        user.GetForegroundWindow.side_effect = [88, 99, 88, 88]
    assert shell.handoff(12, 44, (88, 41)) is None
    user.SetForegroundWindow.assert_not_called()
    if fault == "switch_after_attach":
        assert user.AttachThreadInput.call_args_list[-1] == call(500, 112, False)


@pytest.mark.parametrize("observations,expected", [
    ([0, 0, 88, 88, 88], (88, 41)), ([88, 0, 88, 88, 88], (88, 41)),
    ([0] * 7, None), ([88, 99, 88, 88], None), ([44], None),
])
def test_focus_observes_transient_absence_but_stops_at_a_positive_disagreement(shell, observations, expected):
    shell.user.GetForegroundWindow.side_effect = observations
    assert shell.handoff(12, 44) == expected
    shell.user.SetForegroundWindow.assert_not_called()


def test_false_activation_reply_cannot_dispatch_or_retry(shell):
    shell.user.SetForegroundWindow.side_effect = None
    shell.user.SetForegroundWindow.return_value = False
    assert shell.handoff(12, 44, (88, 41)) is None
    shell.user.SetForegroundWindow.assert_called_once_with(88)
    assert shell.user.AttachThreadInput.call_args_list[-1] == call(500, 112, False)


def test_focus_can_wait_for_the_foreground_hud_to_yield_once(shell):
    shell.user.GetForegroundWindow.side_effect = [44, 44, 44, 44, 0, 88, 88, 88]
    assert shell.handoff(12, 44, (88, 41)) == (88, 41)
    shell.user.SetForegroundWindow.assert_called_once_with(88)
