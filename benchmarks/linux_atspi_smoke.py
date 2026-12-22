"""Use a private X server and session bus to test X11 input and independent AT-SPI readback."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_NAME = "OpenSkydive fixture"
_OPTION = "Training reminder"
_BLOCKED = "Disabled option"


def isolated_env(root: Path) -> dict:
    # Do not inherit a display, portal address, profile, bus or X authority.
    return {
        "PATH": "/usr/bin:/bin", "HOME": str(root), "TMPDIR": str(root), "XDG_RUNTIME_DIR": str(root),
        "XDG_SESSION_TYPE": "x11", "GDK_BACKEND": "x11", "GSETTINGS_BACKEND": "memory",
        "LANG": "C.UTF-8", "NO_AT_BRIDGE": "0", "PYTHONNOUSERSITE": "1",
    }


def check_isolation(env: dict) -> None:
    root = Path(env["TMPDIR"]).resolve()
    auth = Path(env["XAUTHORITY"]).resolve()
    if (not re.fullmatch(r":[0-9]+", env.get("DISPLAY", ""))
            or env.get("WAYLAND_DISPLAY") or env.get("XDG_SESSION_TYPE") != "x11"
            or not env.get("DBUS_SESSION_BUS_ADDRESS") or not root.name.startswith("osd-xvfb-")
            or not auth.is_relative_to(root) or not auth.is_file() or not auth.stat().st_size):
        raise RuntimeError("A private Xvfb display, cookie and D-Bus session are required")


def gtk_window():
    check_isolation(os.environ)
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("GdkX11", "3.0")
    from gi.repository import GdkX11, GLib, Gtk

    GLib.set_prgname("openskydive-fixture")
    window = Gtk.Window(title=_NAME)
    window.set_default_size(380, 200)
    window.move(100, 110)
    controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
    window.add(controls)
    choice = Gtk.CheckButton(label=_OPTION)
    disabled = Gtk.CheckButton(label=_BLOCKED)
    disabled.set_sensitive(False)
    for item in (choice, disabled):
        controls.pack_start(item, True, True, 0)
    window.show_all()
    choice.grab_focus()
    choice.connect("toggled", lambda button: print("checked" if button.get_active() else "unchecked", flush=True))
    print(int(GdkX11.X11Window.get_xid(window.get_window())), flush=True)
    GLib.timeout_add_seconds(30, Gtk.main_quit)
    Gtk.main()


def eventually(observe):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = observe()
        if result:
            return result
        time.sleep(0.04)
    raise TimeoutError("The expected test control or state was not available")


def find_controls(atspi, pid):
    desktop = atspi.get_desktop(0)
    for i in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(i)
        if not app or app.get_process_id() != pid:
            continue
        controls = {}
        queue = [app]
        for _ in range(24):
            if not queue:
                break
            node = queue.pop()
            if node.get_role() == atspi.Role.CHECK_BOX:
                controls[node.get_name()] = node
            queue.extend(node.get_child_at_index(j) for j in range(min(8, node.get_child_count())))
        if set(controls) == {_OPTION, _BLOCKED}:
            return controls
    return None


async def verify_holds(runtime):
    """Check modifier and button masks from a separate connection to the private display."""
    check_isolation(os.environ)
    import gi

    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk

    from openskydive.actions import Action

    display = Gdk.Display.open(os.environ["DISPLAY"])
    root = display.get_default_screen().get_root_window()
    pointer = display.get_default_seat().get_pointer()
    tracked = Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.BUTTON1_MASK

    def mask():
        return root.get_device_position(pointer)[-1] & tracked

    try:
        assert not mask()
        assert (await runtime.execute(Action("key_down", keys="shift"))).ok
        # Use blank space outside the GTK window.
        assert (await runtime.execute(Action("mouse_down", x=800, y=600, button="left"))).ok
        eventually(lambda: mask() == tracked)
        os.environ["XDG_SESSION_TYPE"] = "wayland"
        try:
            await runtime.release_inputs()
            raise AssertionError("Cleanup accepted an unverified display")
        except RuntimeError as exc:
            assert "original X11" in str(exc)
        finally:
            os.environ["XDG_SESSION_TYPE"] = "x11"
        assert mask() == tracked
        await runtime.release_inputs()
        await runtime.release_inputs()
        eventually(lambda: not mask())
    finally:
        display.close()


def probe():
    check_isolation(os.environ)
    import gi

    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi, GLib

    from openskydive.actions import Action
    from openskydive.backends.real import RealRuntime

    def state(node, key):
        GLib.MainContext.default().iteration(False)
        node.clear_cache()
        return node.get_state_set().contains(key)

    def xdo(*args):
        return subprocess.check_output(["xdotool", *args], timeout=3, text=True).strip()

    Atspi.init()
    command = [sys.executable, "-u", "-c", "from benchmarks.linux_atspi_smoke import gtk_window; gtk_window()"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as app:
        try:
            xid = app.stdout.readline().strip()
            assert xid.isdecimal() and int(xdo("getwindowpid", xid)) == app.pid
            xdo("windowfocus", "--sync", xid)
            controls = eventually(lambda: find_controls(Atspi, app.pid))
            choice = controls[_OPTION]
            assert not state(controls[_BLOCKED], Atspi.StateType.ENABLED)
            assert state(choice, Atspi.StateType.ENABLED)
            assert not state(choice, Atspi.StateType.CHECKED)
            eventually(lambda: state(choice, Atspi.StateType.FOCUSED))
            box = choice.get_component_iface().get_extents(Atspi.CoordType.SCREEN)
            x, y = box.x + box.width // 2, box.y + box.height // 2
            rt = RealRuntime()
            try:
                image = rt._capture_sync()
                assert image.size == rt.size == (1024, 768)
                assert 100 <= x < 480 and 110 <= y < 310
                assert int(xdo("getwindowfocus")) == int(xid)
                click = Action("click", x=x, y=y)
                result = rt._execute_sync(click, 0, 0)
                assert result.ok, result.code
                eventually(lambda: state(choice, Atspi.StateType.CHECKED))
                assert app.stdout.readline().strip() == "checked"
                asyncio.run(verify_holds(rt))
                os.environ["XDG_SESSION_TYPE"] = "wayland"
                denied = rt._execute_sync(click, 0, 0)
                assert denied.cancelled and not denied.ok
                assert state(choice, Atspi.StateType.CHECKED)
                assert not state(controls[_BLOCKED], Atspi.StateType.CHECKED)
            finally:
                rt.close()
        finally:
            app.terminate()
            app.wait(timeout=4)
            Atspi.exit()
    print("Passed X11 focus, GTK notification, AT-SPI readback, GDK input release and session revocation.")


def run():
    if not sys.platform.startswith("linux") or not __debug__:
        raise SystemExit("Use Linux Python without -O.")
    with tempfile.TemporaryDirectory(prefix="osd-xvfb-") as temp:
        subprocess.run([
            "timeout", "--kill-after=5s", "50s",
            "xvfb-run", "-a", "-s", "-screen 0 1024x768x24 -nolisten tcp",
            "dbus-run-session", "--", sys.executable, "-c",
            "from benchmarks.linux_atspi_smoke import probe; probe()",
        ], env=isolated_env(Path(temp)), check=True)


if __name__ == "__main__":
    run()
