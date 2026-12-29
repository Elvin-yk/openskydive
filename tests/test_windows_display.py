"""Synthetic layout changes never authorize input on a second monitor."""

import asyncio
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from openskydive.backends import real
from openskydive.backends.windows_display import DisplayUnavailable, Monitor, checked_layout

from controller_fixture import CLICK, DONE, Script, assisted, desktop
from time_limits import HANG_S


PRIMARY = Monitor(901, (0, 0, 1920, 1080), 150)
LEFT = Monitor(903, (-1920, -200, 0, 880), 100)
SIZE = 1920, 1080


def layout(*monitors):
    return checked_layout(SIZE, len(monitors), 2, list(monitors))


def test_mixed_dpi_negative_origin_and_reordered_monitors():
    assert layout(LEFT, PRIMARY) == layout(PRIMARY, LEFT)
    assert layout(PRIMARY, LEFT) != layout(replace(PRIMARY, handle=903), replace(LEFT, handle=901))
    assert layout(PRIMARY, LEFT) != layout(PRIMARY, replace(LEFT, scale=125))
    assert layout(PRIMARY, LEFT) != layout(PRIMARY, replace(LEFT, bounds=(-1920, 0, 0, 1080)))
    assert layout(PRIMARY) != layout(replace(PRIMARY, scale=100))


@pytest.mark.parametrize("size,count,level,outputs", [
    ((0, 1080), 1, 2, [PRIMARY]), (SIZE, 1, 2, [LEFT]), (SIZE, 2, 2, [PRIMARY]),
    ((1280, 720), 1, 2, [PRIMARY]), (SIZE, 2, 2, [LEFT, replace(PRIMARY, handle=LEFT.handle)]),
    (SIZE, 1, 2, [replace(PRIMARY, handle=0)]), (SIZE, 1, 2, [replace(PRIMARY, scale=0)]),
    (SIZE, 2, 2, [PRIMARY, replace(LEFT, bounds=(-1920, 0, 1, 1080))]),
    (SIZE, 1, 2, [replace(PRIMARY, bounds=(-5, 0, 1920, 1080))]),
    (SIZE, 1, 0, [PRIMARY]), (SIZE, 1, 1, [PRIMARY]), (SIZE, 1, -1, [PRIMARY]),
])
def test_untrusted_geometry_cannot_be_used_for_input(size, count, level, outputs):
    with pytest.raises(DisplayUnavailable):
        checked_layout(size, count, level, outputs)


@pytest.mark.parametrize("case", ["stable", "changed", "scaled", "unknown", "dimension", "fallback"])
def test_real_capture_requires_a_stable_layout_and_native_image(monkeypatch, case):
    monkeypatch.setattr(real, "IS_WIN", True)
    metric = {0: 1920, 1: 1080, 80: 2}
    monkeypatch.setattr(real, "_user32", SimpleNamespace(GetSystemMetrics=metric.__getitem__), raising=False)
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    runtime._dxcam_lock = threading.Lock()
    runtime._camera_layout = None
    runtime._thread_local = SimpleNamespace()
    runtime._size = SIZE
    runtime._shell_windows = real._ShellWindows
    first = layout(PRIMARY, LEFT)
    after = {"changed": layout(PRIMARY), "unknown": DisplayUnavailable(),
             "scaled": layout(replace(PRIMARY, scale=125), LEFT)}.get(case, first)
    runtime.display_layout = Mock(side_effect=[first, after])
    if case == "fallback":
        def failed(*args):
            raise OSError("MSS unavailable")
        runtime._thread_local = SimpleNamespace(mss=SimpleNamespace(grab=failed), layout=first)
        monkeypatch.setitem(sys.modules, "mss", SimpleNamespace())
        monkeypatch.setattr(real.ImageGrab, "grab", lambda: Image.new("RGB", (1280, 720)))
    else:
        runtime._capture_windows = lambda: Image.new("RGB", (1280, 720) if case == "dimension" else SIZE)
    if case == "stable":
        frame = runtime._capture_sync()
        assert frame.size == SIZE and not frame.info
    else:
        with pytest.raises(DisplayUnavailable):
            runtime._capture_sync()


def test_unknown_windows_metrics_never_assume_a_resolution(monkeypatch):
    monkeypatch.setattr(real, "IS_WIN", True)
    monkeypatch.setattr(real, "_user32", SimpleNamespace(GetSystemMetrics=lambda _: 0), raising=False)
    rt = real.RealRuntime.__new__(real.RealRuntime)
    with pytest.raises(DisplayUnavailable):
        _ = rt.size


def test_overlay_failure_cannot_keep_a_modifier_held(monkeypatch):
    monkeypatch.setattr(real, "IS_WIN", True)
    rt = real.RealRuntime.__new__(real.RealRuntime)
    rt._overlay = object()
    released = []
    rt._release_win_inputs = lambda: released.append(True)
    rt._overlay_apply = Mock(side_effect=DisplayUnavailable())
    from openskydive.actions import Action

    with pytest.raises(DisplayUnavailable):
        rt._execute_sync(Action("release"), 0, 0)
    assert released == [True]


@pytest.mark.parametrize("route", ["direct", "gateway"])
@pytest.mark.parametrize("when", ["request", "confirmation", "overlay", "worker", "unknown"])
def test_old_observation_never_authorizes_the_same_size_new_layout(route, when):
    async def scenario():
        provider = Script([CLICK], [DONE])
        sent = []
        changed = []
        async with desktop(route, provider, policy="strict" if when == "confirmation" else "balanced",
                           vision_only=True) as (engine, rt):
            assisted(engine, rt)
            rt.supports_dispatch_guard = True
            first, second = object(), object()

            def current():
                if changed and when == "unknown":
                    raise DisplayUnavailable()
                return second if changed else first

            async def listen(event):
                if event["type"] == "model_proposal" and when in {"request", "unknown"}:
                    changed.append(True)
                if event["type"] == "confirm_request":
                    changed.append(True)
                    engine.resolve_confirmation(True, event["data"]["request_id"])

            async def overlay(*args):
                if when == "overlay":
                    changed.append(True)

            async def move(action, *, dispatch_guard, **kwargs):
                from openskydive.backends.base import ActionResult
                if when == "worker":
                    changed.append(True)
                if dispatch_guard():
                    sent.append(action)
                return ActionResult(False, "Interrupted", cancelled=True)

            rt.display_layout = current
            rt.execute.side_effect = move
            engine._emit_auto_overlay = overlay
            engine.broadcaster = listen
            result = await asyncio.wait_for(engine.run_task("Click Notes"), HANG_S)
            assert changed and not sent
            assert result["status"] in {"stopped", "error"} and len(provider.requests) == 1
            assert not any("layout" in c.metadata or "display_layout" in c.metadata for c in provider.requests)
            assert "object at" not in str(result["events"])
    asyncio.run(scenario())


def test_primary_switch_retires_cached_devices_even_at_the_same_resolution(monkeypatch):
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    first, second = layout(PRIMARY), layout(replace(PRIMARY, handle=902))
    runtime._camera_layout = first
    runtime._overlay_layout = first
    runtime._dxcam_lock = threading.Lock()
    runtime._overlay_lock = threading.Lock()
    runtime._dxcam_failed = False
    runtime._thread_local = SimpleNamespace(layout=first)
    camera, source, overlay = Mock(), Mock(), Mock()
    runtime._dxcam, runtime._thread_local.mss, runtime._overlay = camera, source, overlay
    runtime.display_layout = lambda: first
    replacement = Mock()
    monkeypatch.setattr(real, "ScreenOverlay", replacement)
    runtime._bind_capture(first)
    assert runtime._get_overlay() is overlay
    assert not runtime._dxcam_failed
    assert not camera.mock_calls and not source.mock_calls and not overlay.mock_calls
    runtime.display_layout = lambda: second
    runtime._bind_capture(second)
    runtime._bind_capture(second)
    assert runtime._get_overlay() is replacement.return_value
    source.close.assert_called_once_with()
    camera.release.assert_called_once_with()
    overlay.close.assert_called_once_with()
    replacement.assert_called_once_with(*SIZE)
    assert runtime._dxcam_failed and runtime._dxcam is runtime._thread_local.mss is None


@pytest.mark.parametrize("route", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["capture", "moving_client", "unknown", "local"])
def test_unavailable_geometry_never_leaks_a_request_or_dispatches_an_old_control(route, case):
    async def scenario():
        script = Script([CLICK], [DONE])
        async with desktop(route, script, policy="permissive") as (engine, rt):
            controls = assisted(engine, rt, native=case == "native")
            sentinel = object()
            changed = []
            checks = []
            rt.supports_dispatch_guard = True

            def current():
                if case == "unknown":
                    raise DisplayUnavailable()
                return sentinel if not changed else object()

            rt.display_layout = current
            if case == "capture":
                capture = rt.capture

                async def moved():
                    frame = await capture()
                    changed.append(True)
                    return frame
                rt.capture = moved
            elif case == "moving_client":
                async def unstable():
                    raise DisplayUnavailable(client_moving=True)
                rt.capture = unstable
            elif case == "native":
                async def activate(snapshot, target, allowed):
                    from openskydive.backends.base import ActionResult
                    checks.append(allowed())
                    changed.append(True)
                    checks.append(allowed())
                    return ActionResult(False, "Display changed", cancelled=True)
                controls.activate.side_effect = activate
            elif case == "local":
                engine.settings.local_fast_commands = True

                async def overlay(*args):
                    changed.append(True)
                engine._emit_auto_overlay = overlay

            result = await asyncio.wait_for(engine.run_task("press up" if case == "local" else "Click Notes"), HANG_S)
            assert result["status"] in {"error", "stopped"}
            assert len(script.requests) == int(case == "native")
            if case == "moving_client":
                errors = [e["data"]["code"] for e in result["events"] if e["type"] == "error"]
                assert errors == ["client_obscured"]
            if case == "native":
                assert checks == [True, False]
            else:
                controls.activate.assert_not_awaited()
            rt.execute.assert_not_awaited()
    asyncio.run(scenario())
