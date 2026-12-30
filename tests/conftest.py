"""Keep every test away from the desktop and profile of the person who runs it."""

import os
import shutil
import tempfile

import pytest

from openskydive.backends import mac_ax, mac_native

# Tests must never read or write the live ~/.openskydive config, database,
# recordings or log while the desktop app is running.
_TEST_HOME = tempfile.mkdtemp(prefix="openskydive-test-home-")
os.environ["OPENSKYDIVE_HOME"] = _TEST_HOME


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_HOME, ignore_errors=True)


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
