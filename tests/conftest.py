"""Keep every test away from the desktop of the person who runs it."""

import pytest

from openskydive.backends import mac_ax, mac_native


@pytest.fixture(autouse=True)
def no_real_desktop(monkeypatch):
    """Many tests pretend that access is granted. On a Mac that has it, native calls would then work."""

    def refuse(*_args):
        raise RuntimeError("A test tried to use the real desktop.")

    monkeypatch.setattr(mac_native.Events, "_post", refuse)
    monkeypatch.setattr(mac_native.PointerMonitor, "start", lambda self: False)
    monkeypatch.setattr(mac_native.ScreenGrabber, "_grab", lambda *_args: None)
    monkeypatch.setattr(mac_native, "activate", lambda pid: False)
    # Every accessibility read of another application's controls starts here.
    monkeypatch.setattr(mac_ax.Elements, "application", refuse)
