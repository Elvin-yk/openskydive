"""Check the macOS control reader against an AppKit window that belongs to this process.

Run with python -m benchmarks.macos_ax_controls on a Mac. The window is never shown. The
reader only receives this process ID, so it reads no other application. Nothing is pressed.
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import sys
import threading
from ctypes import c_bool, c_char_p, c_long, c_ulong, c_void_p
from typing import Any, Callable

from openskydive.actions import Action
from openskydive.backends import mac_ax, mac_native as native
from openskydive.backends.permissions import mac_size

SIZE = mac_size() or (1280, 720)
BOX = (100, 100, 500, 400)
WINDOW = native.Window(77, os.getpid(), 0, BOX)
IDENTITY = (WINDOW.id, WINDOW.pid)
_Getter = ctypes.CFUNCTYPE(c_void_p, c_void_p, c_void_p)
_HitTest = ctypes.CFUNCTYPE(c_void_p, c_void_p, c_void_p, native._Point)


def _text(value: str) -> int:
    return native._send(c_void_p, [c_char_p], native._class("NSString"), "stringWithUTF8String:", value.encode())


def _set(target: int, selector: str, kind: Any, value: Any) -> None:
    native._send(None, [kind], target, selector, value)


class Fixture:
    """An NSWindow that is never ordered in."""

    def __init__(self) -> None:
        self.app = native._send(c_void_p, [], native._class("NSApplication"), "sharedApplication")
        native._send(c_bool, [c_long], self.app, "setActivationPolicy:", 2)  # No Dock icon and no focus.
        native._send(None, [], self.app, "finishLaunching")
        left, top, right, bottom = BOX
        allocated = native._send(c_void_p, [], native._class("NSWindow"), "alloc")
        self.window = native._send(
            c_void_p, [native._Rect, c_ulong, c_ulong, c_bool], allocated,
            "initWithContentRect:styleMask:backing:defer:",
            native._Rect(left, SIZE[1] - bottom, right - left, bottom - top), 0, 2, True)
        content = native._send(c_void_p, [], self.window, "contentView")
        self.save = self._button(content, "Save", (20, 250, 120, 32))
        self.delete = self._button(content, "Delete", (160, 250, 120, 32))
        _set(self.delete, "setEnabled:", c_bool, False)
        self.choice = self._button(content, "Reminder", (20, 200, 160, 24), "checkboxWithTitle:target:action:")
        self._field(content, "NSTextField", "Subject", "private words", (20, 160, 200, 24))
        self._field(content, "NSSecureTextField", "Code", "private code", (20, 130, 200, 24))
        scroll = self._view(content, "NSScrollView", (20, 20, 200, 80))
        document = self._view(scroll, "NSView", (0, 0, 200, 400))
        _set(scroll, "setDocumentView:", c_void_p, document)
        self._button(document, "Inside", (10, 10, 100, 30))
        self._button(document, "Scrolled away", (10, 300, 140, 30))
        self._name_window()

    @staticmethod
    def _view(parent: int, kind: str, frame: tuple[int, int, int, int]) -> int:
        allocated = native._send(c_void_p, [], native._class(kind), "alloc")
        view = native._send(c_void_p, [native._Rect], allocated, "initWithFrame:", native._Rect(*frame))
        _set(parent, "addSubview:", c_void_p, view)
        return view

    def _field(self, parent: int, kind: str, label: str, value: str, frame: tuple[int, int, int, int]) -> None:
        field = self._view(parent, kind, frame)
        _set(field, "setStringValue:", c_void_p, _text(value))
        _set(field, "setAccessibilityLabel:", c_void_p, _text(label))

    @staticmethod
    def _button(parent: int, title: str, frame: tuple[int, int, int, int],
                maker: str = "buttonWithTitle:target:action:") -> int:
        button = native._send(c_void_p, [c_void_p] * 3, native._class("NSButton"), maker, _text(title), None, None)
        _set(button, "setFrame:", native._Rect, native._Rect(*frame))
        _set(parent, "addSubview:", c_void_p, button)
        return button

    def _name_window(self) -> None:
        """An application answers for its visible windows. Within this process, answer with the fixture."""
        runtime = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        runtime.class_replaceMethod.restype = c_void_p
        runtime.class_replaceMethod.argtypes = [c_void_p, c_void_p, c_void_p, c_char_p]
        self._answers = (
            ("accessibilityFocusedWindow", _Getter(lambda _self, _selector: self.window), b"@@:"),
            ("accessibilityHitTest:", _HitTest(lambda _self, _selector, point: native._send(
                c_void_p, [native._Point], self.window, "accessibilityHitTest:", point)), b"@@:{CGPoint=dd}"),
        )
        for selector, function, types in self._answers:
            runtime.class_replaceMethod(native._class("NSApplication"), native._selector(selector),
                                        ctypes.cast(function, c_void_p), types)

    def visible(self) -> bool:
        return native._send(c_bool, [], self.window, "isVisible")


def on_main(work: Callable[[], Any]) -> None:
    """AppKit answers and changes on the main thread while the checks run on another."""
    done = threading.Event()
    _pending.append((work, done))
    if not done.wait(5):
        raise TimeoutError("The main thread did not respond.")


_pending: list[tuple[Callable[[], Any], threading.Event]] = []


def expect(condition: object, what: str) -> None:
    if not condition:
        raise AssertionError(what)


async def check(fixture: Fixture) -> None:
    layout = [WINDOW]
    controls = mac_ax.MacControls(lambda: IDENTITY, lambda: layout, lambda: True)
    try:
        # AppKit builds its accessibility classes during the first read, which can take longer than the budget.
        for _ in range(20):
            screen = await controls.observe(IDENTITY, SIZE)
            if screen.status == "ready":
                break
        found = {item.name: item for item in screen.items}
        expect(screen.status == "ready", f"complete tree, got {screen.status}")
        expect({(i.role, i.name, i.enabled) for i in screen.items} == {
            ("Button", "Save", True), ("Button", "Delete", False), ("CheckBox", "Reminder", True),
            ("Edit", "Subject", True), ("Button", "Inside", True)}, f"roles, names and states, got {sorted(found)}")
        expect("private" not in repr(screen), "no field values")
        save, choice = found["Save"], found["Reminder"]
        expect(all(abs(a - b) <= 8 for a, b in zip(save.box, (120, 118, 240, 150))), f"screen position, got {save.box}")
        expect(choice.state == 0, "checkbox state")

        point = save.center[0] - 3, save.center[1] + 2
        click, target = screen.bind(Action("click", x=point[0], y=point[1]))
        expect(target == save and (click.x, click.y) == save.center, "match under the point")
        expect(await controls.verify(screen, save, point=point), "recheck of the same control")
        expect(not controls.target_changed(screen, save, point), "no change")
        hints = await controls.model_hints(screen)
        expect({tuple(row[:2]) for row in hints} == {("Button", "Save"), ("CheckBox", "Reminder"), ("Button", "Inside")},
               f"filtered hints, got {hints}")

        on_main(lambda: _set(fixture.choice, "setState:", c_long, 1))
        expect(not await controls.verify(screen, choice), "a new state fails the exact recheck")
        expect(not controls.target_changed(screen, choice, choice.center), "a new state is still the same control")
        on_main(lambda: _set(fixture.save, "setEnabled:", c_bool, False))
        expect(not await controls.verify(screen, save) and controls.target_changed(screen, save, point), "disabled")
        on_main(lambda: _set(fixture.save, "setEnabled:", c_bool, True))
        expect(await controls.verify(screen, save), "enabled again")
        on_main(lambda: (_set(fixture.save, "setFrame:", native._Rect, native._Rect(20, 100, 120, 32)),
                         _set(fixture.delete, "setFrame:", native._Rect, native._Rect(20, 250, 120, 32))))
        expect(not await controls.verify(screen, save) and controls.target_changed(screen, save, point), "moved")
        layout.insert(0, native.Window(78, WINDOW.pid, 101, (90, 90, 300, 300)))
        expect(controls.target_changed(screen, choice, choice.center), "covered by a menu")
        expect([row[1] for row in await controls.model_hints(screen)] == ["Inside"], "no hints for covered controls")
        expect(not fixture.visible(), "the window stayed hidden")
    finally:
        controls.close()


def main() -> int:
    if sys.platform != "darwin":
        print("SKIPPED: needs macOS.")
        return 0
    with native._pool():
        fixture = Fixture()
        cf, failed = native._cf(), []
        cf.CFRunLoopRunInMode(cf.default_mode, 0.05, False)
        value = c_void_p()
        me = native._ax().AXUIElementCreateApplication(os.getpid())
        error = native._ax().AXUIElementCopyAttributeValue(me, native._cfstr("AXRole"), ctypes.byref(value))
        if error == -25211:
            print("SKIPPED: this Mac does not let the process read its own controls.")
            return 0

        def work() -> None:
            try:
                asyncio.run(check(fixture))
            except Exception as exc:  # noqa: BLE001
                failed.append(exc)

        thread = threading.Thread(target=work)
        thread.start()
        while thread.is_alive():
            cf.CFRunLoopRunInMode(cf.default_mode, 0.005, False)
            while _pending:
                change, done = _pending.pop(0)
                change()
                done.set()
    if failed:
        print(f"FAILED: {type(failed[0]).__name__}: {failed[0]}")
        return 1
    print("Passed matching, recheck and hints on an application-owned AppKit window.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
