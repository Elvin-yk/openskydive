"""Windows control targeting tests. No input or capture on the user's desktop."""

import asyncio
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openskydive.actions import Action
from openskydive.backends import real, windows_uia
from openskydive.ui_elements import Control, ControlSnapshot, TargetConflict


SAVE = Control((42, 78), "Button", "Save", (180, 120, 240, 180), True, "Invoke")
SCREEN = ControlSnapshot((12, 15), (3840, 2160), (SAVE,))
CLICK = Action("click", x=100, y=130, label="Save button")


def test_only_an_unambiguous_visible_label_can_redirect_a_click():
    action, target = SCREEN.bind(CLICK)
    assert (action.x, action.y) == SAVE.center and target == SAVE
    assert SCREEN.bind(replace(CLICK, label="Save as"))[1] is None
    assert SCREEN.bind(replace(CLICK, label="Save!"))[1] is None
    assert SCREEN.bind(replace(CLICK, type="drag"))[1] is None
    assert not SAVE.contains(240, 150)
    assert not SAVE.contains(200, 180)
    assert replace(SCREEN, status="partial").bind(CLICK)[1] is None
    with pytest.raises(TargetConflict):
        replace(SCREEN, items=(SAVE, replace(SAVE, runtime_id=(42, 79)))).bind(CLICK)
    with pytest.raises(TargetConflict):
        replace(SCREEN, items=(replace(SAVE, enabled=False),)).bind(CLICK)
    with pytest.raises(TargetConflict):
        SCREEN.bind(replace(CLICK, x=3300))


def test_reacquisition_requires_the_same_control_at_the_same_position():
    client = windows_uia._Client.__new__(windows_uia._Client)
    client.u = SimpleNamespace(tagPOINT=lambda x, y: (x, y))
    client.api = Mock()
    client.cache = object()
    client.roles = {1: "Button"}
    node = client.api.ElementFromPointBuildCache.return_value
    node.CachedControlType = 1
    for change in ({"name": "Delete"}, {"box": (181, 120, 241, 180)}, {"runtime_id": (1, 2)},
                   {"enabled": False}, {"pattern": ""}, {"role": "MenuItem"}):
        client.item = Mock(return_value=replace(SAVE, **change))
        assert client.resolve(SAVE, SCREEN.size) is None
    client.item = Mock(return_value=SAVE)
    assert client.resolve(SAVE, SCREEN.size) is node


@pytest.mark.parametrize("pattern,method,readback", [
    ("Invoke", "Invoke", None), ("SelectionItem", "Select", "CurrentIsSelected"),
    ("Toggle", "Toggle", "CurrentToggleState"),
])
def test_native_activation_checks_permission_and_reads_state(pattern, method, readback):
    client = windows_uia._Client.__new__(windows_uia._Client)
    client.u = Mock()
    node = Mock()
    handle = node.GetCurrentPattern.return_value.QueryInterface.return_value
    call = getattr(handle, method)
    target = replace(SAVE, pattern=pattern, state=0)
    assert client.activate(node, target, lambda: False).cancelled
    call.assert_not_called()
    if readback:
        setattr(handle, readback, 1)
    assert client.activate(node, target, lambda: True).ok
    call.assert_called_once()
    if readback:
        setattr(handle, readback, 0)
        result = client.activate(node, target, lambda: True)
        assert not result.ok and result.cancelled


def test_worker_timeout_invalidates_a_late_native_proposal(monkeypatch):
    async def scenario():
        release = threading.Event()
        finished = threading.Event()
        sent = Mock()

        def delayed(client, valid):
            release.wait(2)
            if valid():
                sent()
            finished.set()

        monkeypatch.setitem(sys.modules, "comtypes", SimpleNamespace(
            CoInitializeEx=lambda mode: None, COINIT_MULTITHREADED=0, CoUninitialize=lambda: None,
            __spec__=object(),
        ))
        monkeypatch.setattr(windows_uia, "_Client", Mock())
        controls = windows_uia.WindowsControls(lambda: SCREEN.window, lambda x, y: 12)
        try:
            assert await controls._call(delayed, 0.03) is None
            assert controls.status == "timeout"
            assert await controls._call(lambda *_: sent(), .1) is None
            release.set()
            assert await asyncio.to_thread(finished.wait, 1)
            sent.assert_not_called()
        finally:
            release.set()
            controls.close()
    asyncio.run(scenario())


def test_secondary_monitor_order_cannot_redirect_windows_capture(monkeypatch):
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    monkeypatch.setattr(real, "IS_WIN", True)
    monkeypatch.setattr(real, "_user32", SimpleNamespace(GetSystemMetrics=lambda n: {0: 2, 1: 1, 80: 2}[n]),
                        raising=False)
    runtime._size = (1, 1)
    runtime._capture_windows_dxgi = Mock(side_effect=AssertionError("Wrong monitor"))
    shot = SimpleNamespace(size=(2, 1), rgb=bytes(6))
    grab = Mock(return_value=shot)
    runtime._thread_local = SimpleNamespace(mss=SimpleNamespace(monitors=[{}, {"left": -2000}], grab=grab))
    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace())
    assert runtime._capture_windows().size == (2, 1)
    grab.assert_called_once_with({"left": 0, "top": 0, "width": 2, "height": 1})
