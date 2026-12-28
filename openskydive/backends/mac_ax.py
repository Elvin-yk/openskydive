"""Read the controls of the foreground window through the macOS Accessibility API.

This is the counterpart of :mod:`.windows_uia` and reuses its checks. It only reads.
It never presses a control, changes a value or asks an application to build a tree
that it does not already expose. It leaves out field values and document text.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import byref, c_void_p
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Callable

from ..control_hints import foreground_hints
from ..ui_elements import Box, Control, ControlSnapshot, WindowId
from . import mac_native as native
from .mac_native import Window
from .windows_uia import WindowsControls

# The names that the safety policy, the hint filter and the models already know.
_ROLES = {
    "AXButton": "Button", "AXMenuButton": "Button", "AXDisclosureTriangle": "Button",
    "AXCheckBox": "CheckBox", "AXRadioButton": "RadioButton", "AXLink": "Hyperlink",
    "AXPopUpButton": "ComboBox", "AXComboBox": "ComboBox", "AXTextField": "Edit", "AXTextArea": "Edit",
}
_STATEFUL = frozenset({"CheckBox", "RadioButton", "TabItem"})
# Nothing below these can be a separate control of the window. Columns repeat the cells of the rows.
_LEAVES = frozenset({
    "AXStaticText", "AXTextField", "AXTextArea", "AXImage", "AXScrollBar", "AXSlider", "AXSplitter", "AXColumn",
    "AXMenu", "AXMenuBar", "AXPopUpButton", "AXComboBox", "AXProgressIndicator", "AXBusyIndicator", "AXRuler",
})
_CLIPS = frozenset({"AXWindow", "AXSheet", "AXScrollArea"})
# Long lists report every row they contain. Ask for the rows on screen.
_VISIBLE = {"AXTable": "AXVisibleRows", "AXOutline": "AXVisibleRows", "AXList": "AXVisibleChildren"}
_ATTRIBUTES = ("AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXEnabled", "AXPosition", "AXSize")

_LIMIT = 256
_MAX_NODES = 4000
_MAX_CHILDREN = 512
_ANCESTORS = 5
# The controller waits 250 ms for a snapshot and 160 ms for hints. Finish in time with what is known.
_READ_BUDGET = 0.15
_HINT_BUDGET = 0.11
_RECHECK_BUDGET = 0.2
_MESSAGE_TIMEOUT = 0.1


class Element:
    """A retained accessibility element. Two are equal if the system says they are the same."""

    __slots__ = ("ref", "_release")

    def __init__(self, ref: int) -> None:
        self.ref = ref
        self._release = native._cf().CFRelease
        # The default of six seconds would let a hung application block the reader. Setting it is a local call.
        native._ax().AXUIElementSetMessagingTimeout(ref, _MESSAGE_TIMEOUT)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Element) and bool(native._cf().CFEqual(self.ref, other.ref))

    def __hash__(self) -> int:
        return int(native._cf().CFHash(self.ref))

    def __del__(self) -> None:
        self._release(self.ref)


@dataclass(frozen=True)
class Node:
    role: str = ""
    subrole: str = ""
    title: str = ""
    description: str = ""
    enabled: bool = True
    box: Box | None = None


@lru_cache(maxsize=1)
def _attribute_names() -> int:
    names = (c_void_p * len(_ATTRIBUTES))(*(native._cfstr(name) for name in _ATTRIBUTES))
    return native._cf().CFArrayCreate(None, names, len(names), native._cf().array_callbacks)


class Elements:
    """The only native access. Every element starts at the application with the given process ID."""

    def application(self, pid: int) -> Element | None:
        ref = native._ax().AXUIElementCreateApplication(pid) if pid > 0 else None
        return Element(ref) if ref else None

    @staticmethod
    def _related(element: Element | None, name: str) -> Element | None:
        value = native._attribute(element.ref, name) if element else None
        if not value:
            return None
        if native._cf().CFGetTypeID(value) != native._ax().AXUIElementGetTypeID():
            native._cf().CFRelease(value)
            return None
        return Element(value)

    def window(self, pid: int) -> Element | None:
        return self._related(self.application(pid), "AXFocusedWindow")

    def parent(self, element: Element) -> Element | None:
        return self._related(element, "AXParent")

    def at(self, pid: int, x: int, y: int) -> Element | None:
        app, value = self.application(pid), c_void_p()
        if app is None or native._ax().AXUIElementCopyElementAtPosition(app.ref, x, y, byref(value)) != 0:
            return None
        return Element(value.value) if value.value else None

    def read(self, element: Element) -> Node | None:
        """Read one element in one message. A missing attribute arrives as an error value."""
        cf, ax, values = native._cf(), native._ax(), c_void_p()
        if ax.AXUIElementCopyMultipleAttributeValues(element.ref, _attribute_names(), 0, byref(values)) != 0:
            return None
        if not values.value:
            return None
        try:
            if cf.CFArrayGetCount(values.value) != len(_ATTRIBUTES):
                return None
            role, subrole, title, description, enabled, position, size = (
                cf.CFArrayGetValueAtIndex(values.value, i) for i in range(len(_ATTRIBUTES)))
            origin, extent, box = native._Point(), native._Point(), None
            if (all(cf.CFGetTypeID(value) == ax.AXValueGetTypeID() for value in (position, size))
                    and ax.AXValueGetValue(position, 1, byref(origin)) and ax.AXValueGetValue(size, 2, byref(extent))):
                box = (round(origin.x), round(origin.y), round(origin.x + extent.x), round(origin.y + extent.y))
            # Only an explicit false means disabled.
            disabled = cf.CFGetTypeID(enabled) == cf.CFBooleanGetTypeID() and not cf.CFBooleanGetValue(enabled)
            return Node(native._text(role), native._text(subrole), native._text(title), native._text(description),
                        not disabled, box)
        finally:
            cf.CFRelease(values.value)

    def children(self, element: Element, role: str) -> tuple[list[Element], bool]:
        """Return the children and whether the list is complete."""
        cf, ax = native._cf(), native._ax()
        for name in filter(None, (_VISIBLE.get(role), "AXChildren")):
            values = c_void_p()
            error = ax.AXUIElementCopyAttributeValues(element.ref, native._cfstr(name), 0, _MAX_CHILDREN, byref(values))
            if error == -25204:  # The application did not answer.
                return [], False
            if error or not values.value:
                continue
            try:
                count = cf.CFArrayGetCount(values.value)
                found = [cf.CFArrayGetValueAtIndex(values.value, i) for i in range(count)]
                return [Element(cf.CFRetain(ref)) for ref in found], count < _MAX_CHILDREN
            finally:
                cf.CFRelease(values.value)
        return [], True

    def state(self, element: Element) -> int | None:
        """Read the value of a checkbox, radio button or tab. Never call this for a text field."""
        cf, value = native._cf(), native._attribute(element.ref, "AXValue")
        if not value:
            return None
        try:
            kind = cf.CFGetTypeID(value)
            if kind == cf.CFBooleanGetTypeID():
                return int(cf.CFBooleanGetValue(value))
            return native._number(value) if kind == cf.CFNumberGetTypeID() else None
        finally:
            cf.CFRelease(value)


def _overlap(a: Box, b: Box) -> Box | None:
    box = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return box if box[0] < box[2] and box[1] < box[3] else None


def _top(layout: list[tuple[int, Box]], point: tuple[int, int]) -> int:
    x, y = point
    return next((number for number, (l, t, r, b) in layout if l <= x < r and t <= y < b), 0)


class _Client:
    """Owns the elements of the latest snapshot. Only their numbers leave this class."""

    def __init__(self, windows: Callable[[], list[Window]], trusted: Callable[[], bool], elements: Any) -> None:
        self.windows, self.trusted, self.elements = windows, trusted, elements
        self.pid = self.serial = 0
        self.known: dict[tuple[int, ...], Any] = {}

    def layout(self, window: WindowId) -> list[tuple[int, Box]]:
        """The pinned window and everything in front of it that can take a click."""
        front = []
        for entry in self.windows():
            front.append((entry.id, entry.box))
            if entry.id == window[0]:
                break
        return front

    def item(self, element: Any, node: Node, size: tuple[int, int]) -> Control | None:
        role = _ROLES.get(node.role)
        if not role or node.subrole == "AXSecureTextField" or node.box is None:
            return None
        l, t, r, b = node.box
        if not (0 <= l < r <= size[0] and 0 <= t < b <= size[1]):
            return None
        if role == "RadioButton" and self._is_tab(element, node):
            role = "TabItem"
        name = " ".join((node.title or node.description).split())
        if not name or len(name) > 120 or not name.isprintable():
            return None
        state = self.elements.state(element) if role in _STATEFUL else None
        return Control((), role, name, node.box, node.enabled, state=state)

    def _is_tab(self, element: Any, node: Node) -> bool:
        if node.subrole == "AXTabButton":
            return True
        parent = self.elements.parent(element)
        group = self.elements.read(parent) if parent else None
        return bool(group and group.role == "AXTabGroup")

    def read(self, window: WindowId, size: tuple[int, int]) -> ControlSnapshot:
        self.known, self.pid = {}, window[1]
        if not self.trusted():
            return ControlSnapshot(window, size, status="denied")
        deadline = time.monotonic() + _READ_BUDGET
        root = self.elements.window(self.pid)
        if root is None:
            # Some applications expose no window here. That is no sign of a focus change.
            return ControlSnapshot(window, size, status="empty")
        layout = self.layout(window)
        items: list[Control] = []
        known: dict[tuple[int, ...], Any] = {}
        partial, visited = False, 0
        stack: list[tuple[Any, Box]] = [(root, (0, 0, *size))]
        while stack:
            if len(items) == _LIMIT or visited == _MAX_NODES or time.monotonic() >= deadline:
                partial = True
                break
            element, clip = stack.pop()
            visited += 1
            node = self.elements.read(element)
            if node is None:
                partial = True
                continue
            shown = _overlap(node.box, clip) if node.box else None
            if node.box and node.box[0] < node.box[2] and node.box[1] < node.box[3] and not shown:
                continue  # Scrolled away, with everything inside it.
            if shown and node.role in _ROLES and all(abs(x - y) <= 1 for x, y in zip(shown, node.box)):
                control = self.item(element, node, size)
                # A menu or another window over the control would take the click.
                if control and _top(layout, control.center) == window[0]:
                    self.serial += 1
                    control = replace(control, runtime_id=(self.serial,))
                    known[control.runtime_id] = element
                    items.append(control)
            if node.role in _LEAVES:
                continue
            children, complete = self.elements.children(element, node.role)
            partial |= not complete
            inner = shown if shown and node.role in _CLIPS else clip
            stack.extend((child, inner) for child in reversed(children))
        self.known = known
        return ControlSnapshot(window, size, tuple(items), "partial" if partial else "ready" if items else "empty")

    def resolve(self, target: Control, size: tuple[int, int], *, window: WindowId | None = None,
                point: tuple[int, int] | None = None) -> Any:
        """Find the same unchanged control under the point again."""
        position, known = point or target.center, self.known.get(target.runtime_id)
        if known is None or not target.contains(*position):
            return None
        hit = self.elements.at(self.pid, *position)
        for _ in range(_ANCESTORS):
            node = self.elements.read(hit) if hit else None
            if node is None:
                return None
            if hit == known:
                current = self.item(hit, node, size)
                return hit if current and replace(current, runtime_id=target.runtime_id) == target else None
            # Never look through another control.
            if node.role in _ROLES:
                return None
            hit = self.elements.parent(hit)
        return None

    def changed(self, snapshot: ControlSnapshot, target: Control, point: tuple[int, int]) -> bool:
        """Require evidence of a change. A new label, a redrawn control or no answer is none."""
        deadline = time.monotonic() + _RECHECK_BUDGET
        known = self.known.get(target.runtime_id)
        if known is None:
            return False
        if _top(self.layout(snapshot.window), point) != snapshot.window[0]:
            return True
        node = self.elements.read(known)
        if node and node.box:
            l, t, r, b = node.box
            if (target.enabled and not node.enabled) or not (l <= point[0] < r and t <= point[1] < b):
                return True
        hit = self.elements.at(self.pid, *point)
        for _ in range(_ANCESTORS):
            node = self.elements.read(hit) if hit and time.monotonic() < deadline else None
            if node is None or hit == known:
                return False
            if node.role in _ROLES:
                other = self.item(hit, node, snapshot.size)
                # The observation may already have listed a control on top of the matched one.
                return other is not None and not any(
                    (c.role, c.name) == (other.role, other.name) and c.contains(*point) for c in snapshot.items)
            hit = self.elements.parent(hit)
        return False


class MacControls(WindowsControls):
    """Matching, identity checks and hints work as on Windows. There is no taskbar and no native activation."""

    # The runtime can give the keyboard back to the window in this identity.
    restores_focus = True
    native_activation = False

    def __init__(self, foreground: Callable[[], WindowId | None], windows: Callable[[], list[Window]],
                 trusted: Callable[[], bool], *, elements: Any = None) -> None:
        self._client = _Client(windows, trusted, elements or Elements())
        super().__init__(foreground, lambda x, y: next((w.id for w in windows() if w.contains(x, y)), 0))
        self.status = "idle"
        self._pool: ThreadPoolExecutor | None = None

    async def _call(self, func: Callable, timeout: float) -> Any:
        """Accessibility calls wait for the other application. Keep them off the event loop."""
        if self._closed.is_set() or not self._busy.acquire(blocking=False):
            return None
        withdrawn, deadline = threading.Event(), time.monotonic() + timeout

        def valid() -> bool:
            return not (self._closed.is_set() or withdrawn.is_set()) and time.monotonic() < deadline

        def run() -> Any:
            try:
                return func(self._client, valid) if valid() else None
            except Exception:  # noqa: BLE001 - an error could contain window text
                return None
            finally:
                self._busy.release()

        if self._pool is None:
            self._pool = ThreadPoolExecutor(1, thread_name_prefix="openskydive-ax")
        try:
            job = self._pool.submit(run)
        except RuntimeError:
            self._busy.release()
            return None
        try:
            # Never cancel the job itself. It has to release the reader.
            return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(job)), timeout)
        except asyncio.TimeoutError:
            self.status = "timeout"
            return None
        finally:
            withdrawn.set()

    async def observe(self, window: WindowId | None, size: tuple[int, int]) -> ControlSnapshot:
        # An application without a window has a negative number in its identity.
        return await super().observe(window if window and window[0] > 0 else (0, 0), size)

    async def model_hints(self, snapshot: ControlSnapshot) -> list[list[Any]]:
        """Hit-test every candidate, but list the windows only before and after."""
        def read(client: _Client, valid: Callable[[], bool]) -> list[list[Any]]:
            deadline = time.monotonic() + _HINT_BUDGET
            layout = client.layout(snapshot.window)
            if self.foreground() != snapshot.window:
                return []
            rows = foreground_hints(snapshot, lambda item: (
                valid() and time.monotonic() < deadline and _top(layout, item.center) == snapshot.window[0]
                and client.resolve(item, snapshot.size) is not None))
            same = client.layout(snapshot.window) == layout and self.foreground() == snapshot.window
            return rows if valid() and same else []

        if snapshot.status != "ready" or not snapshot.items:
            return []
        return await self._call(read, 0.55) or []

    def target_changed(self, snapshot: ControlSnapshot, target: Control, point: tuple[int, int]) -> bool:
        """Look once more from the input thread, after the pointer arrived and before the press."""
        if self._closed.is_set() or not self._busy.acquire(timeout=_MESSAGE_TIMEOUT):
            return False
        try:
            return self._client.changed(snapshot, target, point)
        except Exception:  # noqa: BLE001 - no answer is no evidence
            return False
        finally:
            self._busy.release()

    def close(self) -> None:
        super().close()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
