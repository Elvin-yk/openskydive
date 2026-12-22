"""A desktop smoke check must not inherit the developer's real display."""

import pytest

from benchmarks.linux_atspi_smoke import check_isolation, find_controls, isolated_env


@pytest.mark.parametrize("case", ["valid", "wayland", "wrong_session", "no_bus", "remote",
                                  "stale_cookie", "external_auth", "empty_cookie"])
def test_only_a_private_xvfb_session_is_eligible(tmp_path, monkeypatch, case):
    monkeypatch.setenv("DISPLAY", "other:0")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "other")
    monkeypatch.setenv("AT_SPI_BUS_ADDRESS", "other")
    monkeypatch.setenv("WAYLAND_DISPLAY", "other")
    root = tmp_path / "osd-xvfb-test"
    root.mkdir()
    env = isolated_env(root)
    for key in ("DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "AT_SPI_BUS_ADDRESS", "WAYLAND_DISPLAY"):
        assert key not in env
    cookie = (tmp_path if case == "external_auth" else root) / "Xauthority"
    if case != "stale_cookie":
        cookie.write_bytes(b"" if case == "empty_cookie" else b"local")
    env.update(XAUTHORITY=str(cookie), DISPLAY=":100", DBUS_SESSION_BUS_ADDRESS="local")
    if case == "wayland":
        env["WAYLAND_DISPLAY"] = "other"
    elif case == "wrong_session":
        env["XDG_SESSION_TYPE"] = "wayland"
    elif case == "no_bus":
        del env["DBUS_SESSION_BUS_ADDRESS"]
    elif case == "remote":
        env["DISPLAY"] = "remote:13"
    if case == "valid":
        check_isolation(env)
    else:
        with pytest.raises(RuntimeError):
            check_isolation(env)


def test_atspi_ignores_the_tree_of_another_process():
    class Other:
        def get_process_id(self):
            return 39

        def get_child_count(self):
            pytest.fail("Attempted to inspect a different process")

    class Desktop:
        def get_child_count(self):
            return 1

        def get_child_at_index(self, index):
            return Other()

    class Bus:
        def get_desktop(self, index):
            return Desktop()

    assert find_controls(Bus(), 40) is None
