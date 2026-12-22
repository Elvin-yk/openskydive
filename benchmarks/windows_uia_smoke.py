"""Verify UI Automation on a private Win32 desktop that is never displayed.

Run with python -m benchmarks.windows_uia_smoke in a Windows session.
No screen capture, external model, pointer injection or keyboard input is involved.
"""

import asyncio
import ctypes
import os
import threading
import time
from concurrent.futures import Future
from ctypes import wintypes as w

from openskydive.backends.real import RealRuntime, _enable_dpi_awareness
from openskydive.backends.windows_text import caret_extent, compare_insertion, notepad_range, short_document_text
from openskydive.ui_elements import EditorFocus

from .windows_private import FixtureReader, attach, run_isolated


def _listen(parent, clicks):
    """Count BN_CLICKED notifications independently of UIA return values."""
    library = ctypes.WinDLL("comctl32")
    signature = (w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    callback = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, *signature, ctypes.c_size_t, ctypes.c_size_t)
    library.SetWindowSubclass.argtypes = [w.HWND, callback, ctypes.c_size_t, ctypes.c_size_t]
    library.DefSubclassProc.argtypes = signature
    library.DefSubclassProc.restype = ctypes.c_ssize_t

    @callback
    def receive(window, message, flags, control, subclass, data):
        if message == 0x0111 and flags >> 16 == 0 and control:
            clicks.append(control)
        return library.DefSubclassProc(window, message, flags, control)

    if not library.SetWindowSubclass(parent, receive, 1, 0):
        raise RuntimeError("Could not observe the fixture's native button notifications")
    return receive


def fixture(ready: Future, stop: threading.Event, desktop) -> None:
    ui = ctypes.windll.user32
    ui.CreateWindowExW.argtypes = [
        w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, *([ctypes.c_int] * 4),
        w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID,
    ]
    ui.CreateWindowExW.restype = w.HWND
    ui.DestroyWindow.argtypes = [w.HWND]
    ui.SetLayeredWindowAttributes.argtypes = [w.HWND, w.DWORD, w.BYTE, w.DWORD]
    ui.ShowWindow.argtypes = [w.HWND, ctypes.c_int]
    parent = None
    try:
        attach(desktop)
        # Plain EDIT does not expose TextPattern on every Windows build.
        ctypes.WinDLL("Msftedit.dll")
        # WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TOPMOST
        parent = ui.CreateWindowExW(0x08080088, "STATIC", "UIA fixture", 0x80000000,
                                    120, 120, 420, 300, None, None, None, None)
        if not parent or not ui.SetLayeredWindowAttributes(parent, 0, 1, 2):
            raise ctypes.WinError()
        handles = {}
        for index, (name, kind, style) in enumerate([
            ("Sample", "BUTTON", 0), ("Choice", "BUTTON", 3), ("Mode", "BUTTON", 9),
            ("Disabled", "BUTTON", 0x08000000), ("Password", "EDIT", 0x20),
            ("", "RICHEDIT50W", 0x04),
        ]):
            child = ui.CreateWindowExW(0, kind, name, 0x50000000 | style,
                                       20, 10 + index * 46, 240, 36, parent, index + 1, None, None)
            if not child:
                raise ctypes.WinError()
            handles[name] = child
        clicks = []
        listener = _listen(parent, clicks)  # Hold the callback until DestroyWindow.
        ui.ShowWindow(parent, 4)  # SW_SHOWNOACTIVATE
        ready.set_result((parent, handles, clicks))
        msg = w.MSG()
        while not stop.is_set():
            ui.MsgWaitForMultipleObjects(0, None, False, 50, 0x04FF)
            while ui.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                ui.TranslateMessage(ctypes.byref(msg))
                ui.DispatchMessageW(ctypes.byref(msg))
    except Exception as exc:
        if not ready.done():
            ready.set_exception(exc)
        else:
            raise
    finally:
        if parent:
            ui.DestroyWindow(parent)


async def _patterns(ui, handles, clicks, reader, snapshot):
    controls = {c.name: c for c in snapshot.items}
    choice, mode = controls["Choice"], controls["Mode"]

    def checked(name):
        return ui.SendMessageW(handles[name], 0x00F0, 0, 0)  # BM_GETCHECK

    def once():
        nonlocal checks
        checks += 1
        return checks == 1

    checks = 0
    assert checked("Choice") == 1 and checked("Mode") == 0
    for item, allowed in ((choice, lambda: False), (choice, once), (controls["Disabled"], lambda: True)):
        result = await reader.activate(snapshot, item, allowed)
        assert result.cancelled and not result.ok
    assert checks > 1 and checked("Choice") == 1 and not clicks
    for item, signal in ((choice, "toggled"), (mode, "selected"), (controls["Sample"], "unknown")):
        result = await reader.activate(snapshot, item, lambda: True)
        assert result.ok, (item.role, result.detail)
        assert await reader.read_effect(snapshot, item) == signal
        for _ in range(25):
            if handles[item.name] in clicks:
                break
            await asyncio.sleep(0.01)
        assert clicks.count(handles[item.name]) == 1, item.role
    assert checked("Choice") == 0 and checked("Mode") == 1
    assert len(clicks) == 3
    # A stale snapshot cannot repeat the toggle or undo a correct result.
    retry = await reader.activate(snapshot, choice, lambda: True)
    assert retry.cancelled and not retry.ok and checked("Choice") == 0 and len(clicks) == 3
    # Make the target disappear between observation and the next check.
    ui.ShowWindow(snapshot.window[0], 0)
    assert not await reader.verify(snapshot, controls["Sample"])
    assert not (await reader.activate(snapshot, controls["Sample"], lambda: True)).ok
    assert len(clicks) == 3
    ui.ShowWindow(snapshot.window[0], 4)


def _native_range(ui, identity, edit, password):
    """Exercise the bounded selection and readback probes on our own RichEdit."""
    caption = "Fixture - Notepad"
    assert notepad_range(ui, identity, password, caption) is None
    text = ctypes.create_unicode_buffer("AB文字😀Z")
    assert ui.SendMessageW(edit, 0x000C, 0, ctypes.addressof(text))  # WM_SETTEXT
    ui.SendMessageW(edit, 0x00B1, 4, 6)  # EM_SETSEL, one surrogate pair
    before = notepad_range(ui, identity, edit, caption)
    assert before and (before.start, before.end, before.length) == (4, 6, 7)
    assert short_document_text(ui, before) == text.value
    replacement = ctypes.create_unicode_buffer("新")
    ui.SendMessageW(edit, 0x00C2, 0, ctypes.addressof(replacement))  # EM_REPLACESEL
    after = notepad_range(ui, identity, edit, caption)
    assert after and before.accepts_insertion(after, replacement.value)
    assert short_document_text(ui, before) is None
    assert short_document_text(ui, after) == "AB文字新Z"


async def check(desktop) -> None:
    from openskydive.backends.windows_display import current_layout

    _enable_dpi_awareness()
    layout = current_layout()
    assert layout == await asyncio.to_thread(current_layout)
    ui = ctypes.windll.user32
    ui.GetWindowRect.argtypes = [w.HWND, ctypes.POINTER(w.RECT)]
    ui.SendMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    stop = threading.Event()
    ready = Future()
    thread = threading.Thread(target=fixture, args=(ready, stop, desktop), daemon=True)
    thread.start()
    try:
        parent, handles, clicks = ready.result(timeout=3)
        identity = (parent, os.getpid())
        size = (ui.GetSystemMetrics(0), ui.GetSystemMetrics(1))
        assert size == layout.size
        # Pin observation to our own HWND. Never inspect the user's foreground app.
        reader = FixtureReader(lambda: identity, RealRuntime._top_window)
        reader.desktop = desktop
        try:
            # Creating the COM apartment and generating the UIAutomationCore
            # wrappers can dominate the first operation on a clean runner.
            # Exercise the regular observation deadline on a ready worker.
            started = time.perf_counter()
            ready_client = await reader._call(lambda _client, valid: valid(), 5.0)
            loaded = time.perf_counter()
            print(f"UIA startup {(loaded - started) * 1000:.1f} ms", flush=True)
            assert ready_client, ("UIA initialization", reader.status)
            snapshot = await reader.observe(identity, size)
            print(f"First observation {(time.perf_counter() - loaded) * 1000:.1f} ms", flush=True)
            assert snapshot.status == "ready", ("UIA observation", snapshot.status)
            controls = {c.name: c for c in snapshot.items}
            assert len(snapshot.items) == 4
            assert set(controls) == {"Sample", "Choice", "Mode", "Disabled"}
            assert not controls["Disabled"].enabled
            assert controls["Sample"].pattern == "Invoke"
            assert controls["Mode"].pattern == "SelectionItem"
            for item in snapshot.items:
                rect = w.RECT()
                assert ui.GetWindowRect(handles[item.name], ctypes.byref(rect))
                assert item.center == ((rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2)
                assert reader.current(snapshot, item), f"Fixture is covered at {item.role}"
                assert await reader.verify(snapshot, item), (item.role, item.enabled, reader.status)
            choice = controls["Choice"]
            assert choice.pattern == "Toggle" and choice.state == 0
            # Change only our own synthetic checkbox via BM_SETCHECK.
            ui.SendMessageW(handles["Choice"], 0x00F1, 1, 0)
            assert not await reader.verify(snapshot, choice)
            fresh = await reader.observe(identity, size)
            updated = next(c for c in fresh.items if c.name == "Choice")
            assert updated.state == 1 and await reader.verify(fresh, updated)
            await _patterns(ui, handles, clicks, reader, fresh)
            # Use only our own unfocused RichEdit. Construct a synthetic
            # caret inside a real UIA range without acquiring keyboard focus.
            edit = handles[""]
            _native_range(ui, identity, edit, handles["Password"])

            def sample(offset, before=None, expected=""):
                def read(client, valid):
                    u = client.u
                    node = client.api.ElementFromHandle(edit)
                    pattern = node.GetCurrentPattern(u.UIA_TextPatternId).QueryInterface(u.IUIAutomationTextPattern)
                    caret = pattern.DocumentRange.Clone()
                    caret.MoveEndpointByRange(u.TextPatternRangeEndpoint_End, caret, u.TextPatternRangeEndpoint_Start)
                    if offset:
                        assert caret.Move(u.TextUnit_Character, offset) == offset
                    focus = EditorFocus(edit, tuple(node.GetRuntimeId()), caret_extent(u, caret))
                    status = compare_insertion(u, caret, before, focus, expected) if before else "unknown"
                    return focus, status
                return read

            def set_text(text):
                buf = ctypes.create_unicode_buffer(text)
                assert ui.SendMessageW(edit, 0x000C, 0, ctypes.addressof(buf))  # WM_SETTEXT

            set_text("left right")
            baseline = await reader._call(sample(5), 1.0)
            assert baseline and baseline[0].extent == (5, 5), baseline
            set_text("left abcdright")
            actual = await reader._call(sample(9, baseline[0], "abcd"), 1.0)
            assert actual and actual[1] == "matched", actual
            wrong = await reader._call(sample(9, baseline[0], "abce"), 1.0)
            assert wrong and wrong[1] == "mismatch", wrong
            set_text("left 你好right")
            unicode_check = await reader._call(sample(7, baseline[0], "你好"), 1.0)
            assert unicode_check and unicode_check[1] == "matched", unicode_check
            print("Passed: native Invoke, Toggle, SelectionItem, permission revocation, hidden window, "
                  "4 physical centers, disabled state, password exclusion, stale state rejection, "
                  "UTF-16 replacement, matching English and Chinese insertions and mismatching editor ranges.")
        finally:
            reader.close()
            if reader._thread:
                reader._thread.join(timeout=2)
                assert not reader._thread.is_alive()
    finally:
        stop.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


if __name__ == "__main__":
    run_isolated(check)
