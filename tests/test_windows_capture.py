"""Exercise Windows capture policy without reading the host's desktop."""

import ctypes
import sys
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from PIL import Image

from openskydive.backends import factory, real, windows_capture as capture
from openskydive.backends.windows_display import DisplayUnavailable, Layout, Monitor


LAYOUT = Layout((2, 1), (Monitor(3, (0, 0, 2, 1), 100),))
MOVED = Layout((2, 1), (Monitor(9, (0, 0, 2, 1), 100),))
WINDOWS = (2, 9)
NATIVE = pytest.mark.skipif(sys.platform != "win32", reason="Windows ABI")


def test_doctor_reports_the_shell_policy_without_starting_a_capture(monkeypatch):
    monkeypatch.setattr(factory.sys, "platform", "win32")
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    monkeypatch.setattr(capture, "_select", lambda *args: pytest.fail("doctor must not probe a monitor"))
    monkeypatch.setattr(capture.WindowsCapture, "grab", lambda *args: pytest.fail("doctor must not read pixels"))
    report = factory.runtime_capabilities()["real_desktop"]
    assert "shell exclusion" in report["capture"] and report["overlay"] == "desktop app window"
    monkeypatch.delenv("OPENSKYDIVE_SHELL_PID")
    assert "shell exclusion" not in factory.runtime_capabilities()["real_desktop"]["capture"]


@pytest.mark.parametrize("build,probe,expected", [
    (19045, "yes", ["magnification"]),
    (22631, "yes", ["magnification"]),
    (26100, "absent", ["wgc", "magnification"]),
    (26100, "yes", ["wgc"]),
    (28000, "yes", ["wgc"]),
    (28000, "denied", ["wgc"]),
])
def test_select_by_build_then_exclusion_support_only(monkeypatch, build, probe, expected):
    calls = []

    @contextmanager
    def wgc(layout):
        assert layout is LAYOUT
        calls.append("wgc")
        if probe == "absent":
            raise capture.ExclusionUnavailable()
        if probe == "denied":
            raise capture.CaptureUnavailable()
        yield "wgc"

    @contextmanager
    def mag(rect):
        assert rect == (0, 0, 2, 1)
        calls.append("magnification")
        yield "magnification"

    monkeypatch.setitem(sys.modules, "openskydive.backends.windows_wgc", SimpleNamespace(MonitorCapture=wgc))
    monkeypatch.setitem(sys.modules, "openskydive.backends.windows_magnification", SimpleNamespace(Magnifier=mag))
    with ExitStack() as stack:
        if probe == "denied":
            with pytest.raises(capture.CaptureUnavailable):
                capture._select(build, LAYOUT, stack)
        else:
            assert capture._select(build, LAYOUT, stack) == expected[-1]
    assert calls == expected


def test_select_falls_back_when_wgc_dependency_is_missing(monkeypatch):
    calls = []

    @contextmanager
    def mag(rect):
        assert rect == (0, 0, 2, 1)
        calls.append("magnification")
        yield "magnification"

    monkeypatch.setitem(sys.modules, "openskydive.backends.windows_wgc", None)
    monkeypatch.setitem(sys.modules, "openskydive.backends.windows_magnification", SimpleNamespace(Magnifier=mag))
    with ExitStack() as stack:
        assert capture._select(26100, LAYOUT, stack) == "magnification"
    assert calls == ["magnification"]


@pytest.mark.parametrize("case", ["changed", "replaced", "wrong_size", "layout", "pid", "error"])
def test_only_stable_filtered_pixels_leave_the_shell(monkeypatch, case):
    monkeypatch.setattr(real, "IS_WIN", True)
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    rt = real.RealRuntime.__new__(real.RealRuntime)
    rt.display_layout = Mock(side_effect=[LAYOUT, MOVED if case == "layout" else LAYOUT, LAYOUT])
    rt._capture_windows = lambda: pytest.fail("raw capture")
    box = (0, 0, 1, 1)
    first = real._ShellWindows(hud=box, handles=(2,))
    second = real._ShellWindows(hud=box, handles=WINDOWS) if case == "replaced" else first
    rt._shell_windows = Mock(side_effect=[first, second, second])
    calls = []

    def grab(layout, pid, handles):
        calls.append(handles)
        if case == "pid":
            monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "92")
        if case == "error":
            raise capture.CaptureUnavailable()
        if len(calls) == 1 and case == "changed":
            return None
        size = (1, 1) if case == "wrong_size" else layout.size
        return Image.new("RGB", size, "red" if len(calls) == 1 else "#0876ba")

    rt._isolated = SimpleNamespace(grab=grab)
    if case in ("replaced", "changed"):
        result = rt._capture_sync()
        assert calls == [first.handles, second.handles]
        assert result.getpixel((0, 0)) == (8, 118, 186)
        assert result.info == {"_client_obstructions": (box,)}
    else:
        with pytest.raises(DisplayUnavailable) as stopped:
            rt._capture_sync()
        assert stopped.value.code == ("capture_unavailable" if case == "error" else "display_unavailable")
        assert len(calls) == 1


@pytest.mark.parametrize("case", ["ok", "idle", "locked", "lock_after", "layout", "extra", "gone", "reshown",
                                  "error", "hresult"])
def test_worker_verifies_desktop_and_window_lifetime_on_both_sides(monkeypatch, case):
    guard = Mock()
    guard.check.side_effect = [
        capture.CaptureUnavailable() if case == "locked" else None,
        capture.CaptureUnavailable() if case == "lock_after" else None,
    ]
    guard.pump.side_effect = [7, 8 if case == "reshown" else 7, 7]
    guard.visible.side_effect = [case != "extra", case != "gone"]
    monkeypatch.setattr(capture, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(sys, "getwindowsversion", lambda: SimpleNamespace(build=22631), raising=False)
    monkeypatch.setattr(capture, "current_layout", Mock(side_effect=[LAYOUT, MOVED if case == "layout" else LAYOUT]))
    fake = SimpleNamespace(DesktopGuard=lambda stack, pid: guard)
    monkeypatch.setitem(sys.modules, "openskydive.backends.windows_magnification", fake)
    backend = SimpleNamespace(name=b"magnification", capture=Mock())
    if case == "error":
        backend.capture.side_effect = RuntimeError("private window data")
    elif case == "hresult":
        backend.name = b"wgc"
        backend.capture.side_effect = capture.CaptureUnavailable(hresult=-2147024891)
    monkeypatch.setattr(capture, "_select", Mock(return_value=backend))
    pipe = MagicMock()
    pipe.poll.side_effect = [case != "idle", True, True]
    pipe.recv.side_effect = [WINDOWS, EOFError]
    capture._worker(pipe, LAYOUT, 91, b"")
    if case in ("locked", "extra"):
        backend.capture.assert_not_called()
    else:
        backend.capture.assert_called_once_with(WINDOWS, 7, b"")
    if case in ("ok", "idle"):
        expected = backend.name
    elif case in ("extra", "gone", "reshown"):
        expected = b"changed"
    elif case == "layout":
        expected = b"layout"
    elif case == "error":
        expected = b"failed/magnification/RuntimeError"
    elif case == "hresult":
        expected = b"failed/wgc/80070005"
    else:
        expected = b"failed/desktop/CaptureUnavailable"
    pipe.send_bytes.assert_called_once_with(expected)


@pytest.mark.parametrize("status,code", [
    (b"failed/desktop/CaptureUnavailable", "capture_unavailable"),
    (b"failed/desktop", "capture_unavailable"),
    (b"failed/desktop/RuntimeError", "capture_failed"),
    (b"failed/setup/ModuleNotFoundError", "capture_failed"),
    (b"failed/wgc/80070005", "capture_failed"),
    (b"failed/magnification/RuntimeError", "capture_failed"),
    (b"unexpected-status", "capture_failed"),
])
def test_capture_status_separates_lock_screen_from_backend_failure(status, code):
    instance = capture.WindowsCapture()
    pipe = Mock()
    pipe.poll.return_value = True
    pipe.recv_bytes.return_value = status
    instance._pipe = pipe
    instance._process = None
    instance._key = (LAYOUT, 91)
    instance._pixels = (ctypes.c_ubyte * 8)()
    with pytest.raises(capture.CaptureUnavailable) as stopped:
        instance.grab(LAYOUT, 91, WINDOWS)
    assert stopped.value.code == code
    assert isinstance(stopped.value, capture.CaptureFailed) == (code == "capture_failed")
    assert instance._pipe is None
    assert instance._pixels is None


@pytest.mark.parametrize("fault", [None, "crash", "timeout", "failed", "unknown"])
def test_buffer_ownership_restart_timeout_and_close(monkeypatch, fault):
    ctx = Mock()
    monkeypatch.setattr(capture.multiprocessing, "get_context", lambda mode: ctx)
    ctx.RawArray.side_effect = lambda kind, size: (ctypes.c_ubyte * size)()
    instance = capture.WindowsCapture()
    first, other = Mock(), Mock()
    ctx.Pipe.side_effect = [(first, Mock()), (other, Mock())]
    old, new = Mock(), Mock()
    ctx.Process.side_effect = [old, new]
    old.is_alive.return_value = fault == "timeout"
    new.is_alive.return_value = False
    first.poll.return_value = fault != "timeout"
    first.recv_bytes.side_effect = [EOFError if fault == "crash" else (fault or "magnification").encode(), b"changed"]
    other.recv_bytes.return_value = b"wgc"

    def write(ids):
        assert ids == WINDOWS
        instance._pixels[:] = (4, 16, 240, 0, 18, 104, 222, 0)

    first.send.side_effect = other.send.side_effect = write
    if fault:
        with pytest.raises(capture.CaptureUnavailable):
            instance.grab(LAYOUT, 91, WINDOWS)
        assert instance.backend is None
        assert old.terminate.called == (fault == "timeout")
        pixels = ctx.Process.call_args.kwargs["args"][-1]
        assert not any(pixels)
    else:
        frame = instance.grab(LAYOUT, 91, WINDOWS)
        assert instance.backend == "magnification"
        assert frame.getpixel((0, 0)) == (240, 16, 4) and not any(instance._pixels)
        assert instance.grab(LAYOUT, 91, WINDOWS) is None
        assert not any(instance._pixels) and frame.getpixel((1, 0)) == (222, 104, 18)
    assert instance.grab(MOVED, 91, WINDOWS).size == MOVED.size
    assert instance.backend == "wgc"
    old.close.assert_called_once()
    instance.close()
    instance.close()
    new.close.assert_called_once()
    with pytest.raises(capture.CaptureUnavailable):
        instance.grab(LAYOUT, 91, WINDOWS)
    assert ctx.Process.call_count == 2


@NATIVE
def test_magnification_refreshes_the_filter_on_reshow_and_discards_transitional_frames(monkeypatch):
    from openskydive.backends import windows_magnification as mag

    control = mag._Control.__new__(mag._Control)
    control._window, control._rect = 10, object()
    control._pending = control._filter = None
    installed = []
    samples = []
    flush = Mock(return_value=0)
    monkeypatch.setattr(mag, "_flush", flush)

    def install(hwnd, mode, n, ids):
        assert hwnd == 10 and mode == 0
        installed.append(tuple(ids[:n]) if n else ())
        return True

    def read(hwnd, mode, length, output):
        mode._obj.value = 0
        output[:len(installed[-1])] = installed[-1]
        return len(installed[-1])

    def source(*_):
        samples.append(control._pending)
        if control._pending is not None:
            control._received = True
        return True

    control._set, control._get, control._source = install, read, source
    for i, pair in enumerate([((), 1), (WINDOWS, 2), (WINDOWS, 2), (WINDOWS, 4)]):
        control.capture(*pair, i)
    assert installed == [(), WINDOWS, WINDOWS]
    assert samples == [None, 0, None, 1, 2, None, 3] and flush.call_count == 9
    assert control._pending is None
    control._get = lambda *args: 1
    with pytest.raises(capture.CaptureUnavailable):
        control.capture(WINDOWS, 4, 5)
    assert samples[-1] == 3
    control._get = read
    control._source = lambda *args: True  # No synchronous callback.
    with pytest.raises(capture.CaptureUnavailable):
        control.capture(WINDOWS, 4, 6)
    assert control._pending is None


@NATIVE
def test_magnification_validates_format_geometry_and_padded_rows():
    from openskydive.backends import windows_magnification as mag

    data = (ctypes.c_ubyte * 24)(*range(24))
    out = (ctypes.c_ubyte * 16)()
    header = mag._Header(width=2, height=2, stride=12, offset=2, size=24)
    with pytest.raises(capture.CaptureUnavailable):
        mag._copy(ctypes.addressof(data), header, 2, 2, out)
    header.format[:] = next(iter(mag._FORMATS))
    mag._copy(ctypes.addressof(data), header, 2, 2, out)
    assert out[:] == data[2:10] + data[14:22]
    for key, value in (("width", 1), ("height", 1), ("stride", 4), ("size", 21), ("offset", 14)):
        bad = mag._Header.from_buffer_copy(header)
        setattr(bad, key, value)
        with pytest.raises(capture.CaptureUnavailable):
            mag._copy(ctypes.addressof(data), bad, 2, 2, out)


@NATIVE
def test_guard_rejects_extra_missing_and_reused_windows(monkeypatch):
    from openskydive.backends import windows_magnification as mag

    guard = mag.DesktopGuard.__new__(mag.DesktopGuard)
    guard._pid = 4
    owners = {1: 7, 2: 4, 3: 4, 4: 4, 9: 4}

    def owner(hwnd, result):
        result._obj.value = owners[hwnd]
        return 1

    monkeypatch.setattr(mag, "_enum", lambda cb, arg: all(cb(h, arg) for h in reversed(owners)))
    monkeypatch.setattr(mag, "_owner", owner)
    monkeypatch.setattr(mag, "_visible", lambda h: h != 3)
    monkeypatch.setattr(mag, "_iconic", lambda h: h == 4)
    assert guard.visible(WINDOWS)
    assert not guard.visible((2,))
    assert not guard.visible((2, 9, 10))
    owners[9] = 7
    assert not guard.visible(WINDOWS)
    monkeypatch.setattr(mag, "_enum", lambda *args: False)
    assert not guard.visible(())


@NATIVE
@pytest.mark.parametrize("ids", [(), (77,), (5, 11, 2**32 + 15)])
def test_wgc_window_ids_support_independent_winrt_iterators(ids):
    from openskydive.backends import windows_wgc as w

    collection = w._WindowIds(ids).QueryInterface(w._WindowIterable)
    with ExitStack() as stack:
        for _ in range(2):
            iterator = w._output(stack, w._method(collection, 6, w._PTR), collection)
            result = []
            while w._value(iterator, 7, ctypes.c_ubyte).value:
                result.append(w._value(iterator, 6, ctypes.c_uint64).value)
                w._value(iterator, 8, ctypes.c_ubyte)
            assert tuple(result) == ids
            with pytest.raises(capture.CaptureUnavailable):
                w._value(iterator, 6, ctypes.c_uint64)
        iterator = w._output(stack, w._method(collection, 6, w._PTR), collection)
        get_many = w._method(iterator, 9, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
                             ctypes.POINTER(ctypes.c_uint32))
        dest, count = (ctypes.c_uint64 * 2)(), ctypes.c_uint32()
        combined = []
        for _ in range(3):
            w._check(get_many(iterator, len(dest), dest, ctypes.byref(count)))
            combined.extend(dest[:count.value])
        assert tuple(combined) == ids


@NATIVE
@pytest.mark.parametrize("fault", [None, "missing", "reused", "invalid"])
def test_wgc_uses_round_trip_window_ids_instead_of_numeric_handles(fault):
    from openskydive.backends import windows_wgc as w

    def identify(hwnd, result):
        result._obj.value = 0 if fault == "invalid" else hwnd + 2**32
        return -1 if fault == "missing" else 0

    def reverse(value, result):
        result._obj.value = 12 if fault == "reused" else value.value - 2**32
        return 0

    interop = w._WindowInterop.__new__(w._WindowInterop)
    interop._id, interop._hwnd = identify, reverse
    if fault:
        with pytest.raises(capture.CaptureUnavailable):
            interop.ids(WINDOWS)
    else:
        assert interop.ids(WINDOWS) == (2**32 + 2, 2**32 + 9)


@NATIVE
@pytest.mark.parametrize("fault", [None, "denied", "different", "missing", "old"])
def test_wgc_requires_matching_list_and_iteration_before_start(monkeypatch, fault):
    from openskydive.backends import windows_wgc as w

    view, display, config, session, pool = (object() for _ in range(5))
    calls = []
    values = (9, 3) if fault == "different" else WINDOWS[::-1]
    iteration = 2**32 + 7

    def install(_, collection, returned):
        calls.append("set")
        returned._obj.value = iteration
        return -2147024891 if fault == "denied" else 0

    def read(_, index, result):
        result._obj.value = values[index]
        return 0

    def method(obj, slot, *types):
        if obj is display and slot == 6:
            return install
        if obj is display and slot == 7:
            return lambda *_: 0
        if obj is view and slot == 6:
            return read
        if obj is session and slot == 6:
            return lambda *_: calls.append("start") or 0
        assert slot == 7
        return lambda *_: 0  # Disable cursor capture.

    def value(obj, slot, typ):
        if obj is view:
            assert slot == 7
            return typ(1 if fault == "missing" else len(values))
        assert obj is config and slot == 6
        return typ(iteration - (fault == "old"))

    monkeypatch.setattr(w, "_query", lambda stack, obj, iid: config)
    monkeypatch.setattr(w, "_method", method)
    monkeypatch.setattr(w, "_output", lambda stack, method, obj: view)
    monkeypatch.setattr(w, "_value", value)
    monitor = w._Monitor.__new__(w._Monitor)
    monitor.session = lambda stack: (pool, session, display)
    monitor.windowing = SimpleNamespace(ids=lambda handles: handles)
    monitor._next = Mock()
    if fault:
        with pytest.raises(capture.CaptureUnavailable):
            monitor.capture(WINDOWS, 0, b"")
        assert calls == ["set"]
        monitor._next.assert_not_called()
    else:
        monitor.capture(WINDOWS, 0, b"")
        assert calls == ["set", "start"]
        monitor._next.assert_called_once_with(pool, iteration, b"")


@NATIVE
def test_wgc_drops_old_frames_and_checks_size_before_readback(monkeypatch):
    from openskydive.backends import windows_wgc as w

    monitor = w._Monitor.__new__(w._Monitor)
    monitor.d3d = Mock()
    monitor.size = LAYOUT.size
    frames = iter([13, 14, 15])
    closed = []

    def take(pool, ptr):
        ptr._obj.value = next(frames)
        return 0

    def value(obj, slot, typ):
        if slot == 6:
            return typ(7 if obj == 13 else 8)
        assert slot == 8
        return typ(2, 1 if obj != 15 else 2)

    monkeypatch.setattr(w, "_method", lambda *_: take)
    monkeypatch.setattr(w, "_keep", lambda stack, ref: ref.value)
    monkeypatch.setattr(w, "_closable", lambda stack, ref: stack.callback(closed.append, ref) and ref)
    monkeypatch.setattr(w, "_query", lambda stack, frame, iid: frame)
    monkeypatch.setattr(w, "_value", value)
    monitor._next(None, 8, b"pixels")
    assert closed == [13, 14]
    assert monitor.d3d.read.call_args.args[1:] == (14, b"pixels")
    with pytest.raises(capture.CaptureUnavailable):
        monitor._next(None, 8, b"pixels")
    assert closed == [13, 14, 15] and monitor.d3d.read.call_count == 1
