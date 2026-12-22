"""Preflight and revocation tests. Never use the current display or start an input helper."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.backends import factory, permissions, real

ALLOWED = {"screen": True, "accessibility": True, "post_events": True}


def test_mac_checks_never_prompt_and_never_cache_a_grant(monkeypatch):
    api = SimpleNamespace(
        CGPreflightScreenCaptureAccess=Mock(side_effect=[True, False]),
        CGPreflightPostEventAccess=Mock(side_effect=[True, OSError("fixture")]),
        AXIsProcessTrustedWithOptions=Mock(side_effect=[True, False]),
    )
    monkeypatch.setattr(permissions, "_framework", lambda path: api)
    assert permissions.mac_access() == ALLOWED
    assert permissions.mac_access() == {"accessibility": False, "screen": False, "post_events": None}
    assert all(c.args == (None,) for c in api.AXIsProcessTrustedWithOptions.call_args_list)
    assert permissions.mac_size() is None


@pytest.fixture
def host(monkeypatch):
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(real, "IS_WIN", False)
    monkeypatch.setattr(real, "IS_MAC", False)
    monkeypatch.setattr(real, "mac_size", lambda: (400, 250))
    monkeypatch.setattr(real, "mac_access", lambda: ALLOWED.copy())
    monkeypatch.setattr(real.shutil, "which", lambda name: name)
    process = Mock()
    # Keep the test entirely independent from the host's desktop session.
    monkeypatch.setattr(real, "subprocess", process)
    return process


@pytest.mark.parametrize("xdg,x,wayland,kind", [
    ("x11", ":123", "", "x11"), ("", ":123", "", "x11"),
    ("x11", ":123", "wayland-8", "wayland"), ("wayland", ":123", "", "wayland"),
    ("wayland", "", "wayland-8", "wayland"), ("", "", "", "unknown"),
    ("x11", "", "", "unknown"), ("tty", ":123", "", "unknown"),
])
def test_linux_doctor_checks_display_independently_of_tool_presence(host, monkeypatch, xdg, x, wayland, kind):
    monkeypatch.setattr(factory, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setenv("DISPLAY", x)
    monkeypatch.setenv("WAYLAND_DISPLAY", wayland)
    monkeypatch.setenv("XDG_SESSION_TYPE", xdg)
    info = factory.runtime_capabilities("real")["real_desktop"]
    assert info["session"] == kind and info["available"] == (kind == "x11")
    assert bool(info["input"]) == (kind == "x11")
    assert info["capture"] == {"x11": "gnome-screenshot", "wayland": "grim", "unknown": None}[kind]
    rt = real.RealRuntime()
    assert ":123" not in repr(rt._linux_session) and "wayland-8" not in repr(rt._linux_session)
    assert not host.mock_calls
    if kind != "x11":
        for action in (Action("click", x=1, y=2), Action("key", keys="enter"),
                       Action("open_app", text="example"), Action("release")):
            result = rt._execute_linux(action, 0)
            assert not result.ok and result.cancelled and result.code == "permission_denied"
        assert not host.mock_calls


def test_linux_cannot_click_after_moving_to_a_different_server(host, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":123")
    rt = real.RealRuntime()

    def changed(*args, **kwargs):
        monkeypatch.setenv("DISPLAY", ":124")

    host.run.side_effect = changed
    result = rt._execute_linux(Action("click", x=12, y=54), 0)
    assert result.cancelled and result.code == "permission_denied"
    host.run.assert_called_once()
    assert host.run.call_args.args[0][1] == "mousemove"
    with pytest.raises(RuntimeError, match="session changed"):
        rt._capture_sync()


def test_real_startup_does_not_capture_and_first_linux_frame_sets_geometry(host, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":12")
    rt = real.RealRuntime()
    assert not host.mock_calls
    capture = Mock(return_value=Image.new("RGB", (1700, 850)))
    rt._capture_linux = capture
    assert rt._capture_sync().size == rt.size == (1700, 850)
    capture.assert_called_once()
    assert not host.mock_calls


def test_wayland_capture_failure_cannot_fall_back_to_x11(host, monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-12")
    monkeypatch.setenv("DISPLAY", ":33")
    rt = real.RealRuntime()
    host.check_output.side_effect = OSError("private error")
    host.run.side_effect = OSError("private error")
    with pytest.raises(RuntimeError) as exc:
        rt._capture_sync()
    assert "private error" not in str(exc.value)
    host.check_output.assert_called_once()
    assert host.check_output.call_args.args[0][0] == "grim"
    host.run.assert_called_once()
    assert host.run.call_args.args[0][0] == "gnome-screenshot"


@pytest.mark.parametrize("missing", ["screen", "accessibility", "post_events"])
@pytest.mark.parametrize("value", [False, None])
def test_mac_input_is_denied_if_the_grant_is_missing_or_unknown(host, monkeypatch, missing, value):
    rights = {**ALLOWED, missing: value}
    monkeypatch.setattr(factory, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(real, "IS_MAC", True)
    monkeypatch.setattr(factory, "mac_access", lambda: rights)
    monkeypatch.setattr(real, "mac_access", lambda: rights)
    monkeypatch.setattr(real, "mac_capture", lambda: rights["screen"])
    info = factory.runtime_capabilities()["real_desktop"]
    assert not info["available"] and info["input"] is None and info["permissions"] == rights
    assert bool(info["capture"]) == (missing != "screen")
    rt = real.RealRuntime()
    if missing == "screen":
        with pytest.raises(RuntimeError, match="Screen Recording"):
            rt._capture_sync()
    for action in (Action("open_app", text="example"), Action("key", keys="enter"), Action("click", x=0, y=0)):
        result = rt._execute_mac(action, 0)
        assert result.cancelled and not result.ok and result.code == "permission_denied"
    assert not host.mock_calls


def test_mac_revocation_prevents_the_second_character(host, monkeypatch):
    monkeypatch.setattr(real, "IS_MAC", True)
    rt = real.RealRuntime()
    grants = ALLOWED.copy()
    monkeypatch.setattr(real, "mac_access", lambda: grants)
    host.run.side_effect = lambda *a, **kw: grants.update(accessibility=False)
    result = rt._execute_mac(Action("type", text="XY", mode="keystrokes"), 0)
    assert result.cancelled and result.code == "permission_denied"
    host.run.assert_called_once()
    assert 'keystroke "X"' in host.run.call_args.args[0][-1]


@pytest.mark.parametrize("case", ["retina", "combined", "revoked", "resized"])
def test_mac_main_display_capture_uses_logical_points_and_discards_invalid_frames(host, monkeypatch, case):
    monkeypatch.setattr(real, "IS_MAC", True)
    rt = real.RealRuntime()
    access = Mock(side_effect=[True, case != "revoked"])
    monkeypatch.setattr(real, "mac_capture", access)
    monkeypatch.setattr(real, "mac_size", Mock(side_effect=[(400, 250), (300, 200) if case == "resized" else (400, 250)]))
    captured = []

    def render(args, **kwargs):
        assert args[:2] == ["screencapture", "-m"]
        captured.append(args[-1])
        Image.new("RGB", (1200 if case == "combined" else 800, 500)).save(args[-1])

    host.run.side_effect = render
    if case == "retina":
        assert rt._capture_sync().size == (400, 250)
    else:
        with pytest.raises(RuntimeError):
            rt._capture_sync()
    assert len(captured) == 1 and not real.os.path.exists(captured[0])
