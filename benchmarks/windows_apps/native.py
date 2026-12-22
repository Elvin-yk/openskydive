"""Fresh native fixtures with a pinned foreground and a read-only UIA verifier."""

from __future__ import annotations

import asyncio
import ctypes
import os
import re
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic

from PIL import Image

from openskydive.actions import Action
from openskydive.backends.base import ActionResult
from openskydive.backends.real import RealRuntime
from openskydive.backends.windows_uia import WindowsControls
from openskydive.ui_elements import Control, ControlSnapshot

from . import FILES, State
from .extended import FILE_SETS


class SetupInterrupted(RuntimeError):
    """Do not open another fixture after user input or a failed foreground transition."""


def last_input() -> int | None:
    stamp = (ctypes.c_uint32 * 2)(8, 0)
    return stamp[1] if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(stamp)) else None


def window_class(hwnd: int) -> str:
    name = ctypes.create_unicode_buffer(64)
    ctypes.windll.user32.GetClassNameW(ctypes.c_void_p(hwnd), name, len(name))
    return name.value


def seed(root: Path, app: str, initial: State, *, files: tuple[str, ...] = FILES) -> Path:
    """Never reset an existing document in place, including on a retry."""
    if app not in {"notepad", "explorer"} or files not in FILE_SETS:
        raise ValueError("Unknown native fixture")
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="osd-", dir=root)).resolve()
    if app == "notepad":
        document = folder / (folder.name + ".txt")
        document.write_text(initial.text, encoding="utf-8-sig" if initial.text else "utf-8")
        return document
    for name in files:
        (folder / name).touch(exist_ok=False)
    return folder


def file_rows(snapshot: ControlSnapshot, files: tuple[str, ...] = FILES) -> dict[str, Control] | None:
    """Allow hidden extensions only when each test file still has a unique row."""
    if snapshot.status != "ready":
        return None
    rows = {}
    for item in snapshot.items:
        if item.role != "ListItem":
            continue
        for name in files:
            if item.name in (name, Path(name).stem):
                if (name in rows or item.pattern != "SelectionItem" or item.state not in (0, 1)
                        or not item.enabled):
                    return None
                rows[name] = item
                break
        else:
            if item.state == 1:
                return None
    return rows if set(rows) == set(files) else None


def _lines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def paragraph_suffix(text: str, original: str) -> str | None:
    """Normalize line encodings, never trim user whitespace or an extra user paragraph."""
    for suffix in ("", "\r\n", "\r"):
        if text.endswith(suffix) and _lines(text.removesuffix(suffix)) == original:
            return suffix
    return None


def document_sample(client, valid, pid: int, pinned_id: tuple[int, ...]):
    """Runs in WindowsControls' bounded COM worker. Never follow focus into another field."""
    u = client.u
    node = client.api.GetFocusedElement()
    if (not node or node.CurrentProcessId != pid or not node.CurrentHasKeyboardFocus
            or node.CurrentIsOffscreen or node.CurrentIsPassword or not node.CurrentIsEnabled
            or node.CurrentControlType not in (u.UIA_DocumentControlTypeId, u.UIA_EditControlTypeId)):
        return None
    identity = tuple(node.GetRuntimeId() or ())
    if not identity or (pinned_id and identity != pinned_id) or not valid():
        return None
    rect = node.CurrentBoundingRectangle
    # Exclude small controls such as the search bar and tab name editor.
    if rect.right - rect.left < 150 or rect.bottom - rect.top < 80:
        return None
    pattern = node.GetCurrentPattern(u.UIA_TextPatternId).QueryInterface(u.IUIAutomationTextPattern)
    text = pattern.DocumentRange.GetText(513)
    if not valid() or not node.CurrentHasKeyboardFocus or not isinstance(text, str) or len(text) > 512:
        return None
    return identity, (rect.left, rect.top, rect.right, rect.bottom), text


class Native(RealRuntime):
    """Tighten the normal Windows dispatch checks without choosing a target for the agent."""

    files = FILES

    def __init__(self, app: str, path: Path, *, files: tuple[str, ...] = FILES):
        super().__init__()
        self.files = files
        self.app = app
        self.path = path
        self.window = (0, 0)
        self.bounds = None
        self.focus = 0
        self.editor_id = ()
        self.editor_box = None
        self.suffix = ""
        self.rows = {}
        self.lost_focus = False
        self.clicked = False
        self.setup_activated = False
        self.denial_reason = None
        # Each WindowsControls instance permits one outstanding call. Sampling
        # must never consume the controller's focus or hover verification slot.
        self._verifier = WindowsControls(self._foreground_identity, self._top_window)

    def close(self) -> None:
        try:
            self._verifier.close()
        finally:
            super().close()

    def window_dpi(self) -> int | None:
        get_dpi = getattr(ctypes.windll.user32, "GetDpiForWindow", None)
        return (get_dpi(ctypes.c_void_p(self.window[0])) or None) if get_dpi else None

    def _candidate(self) -> bool:
        window = self._foreground_identity()
        if not all(window) or self.path.stem not in self.foreground_window_title():
            return False
        if self.app == "notepad":
            if self.editor_window_role(window, "notepad") != "editor":
                return False
        elif window_class(window[0]) != "CabinetWClass":
            return False
        bounds = self.foreground_bounds()
        if not bounds:
            return False
        left, top, right, bottom = bounds
        width, height = self.size
        # Maximized windows can include an invisible resize border outside the monitor.
        if not (-32 <= left < right <= width + 32 and -32 <= top < bottom <= height + 32):
            return False
        if self._top_window((left + right) // 2, (top + bottom) // 2) != window[0]:
            return False
        self.window, self.bounds = window, bounds
        self.focus = self._keyboard_focus(window)
        return bool(self.focus)

    def current(self) -> bool:
        if (self._foreground_identity() != self.window or self.foreground_bounds() != self.bounds
                or self.path.stem not in self.foreground_window_title()
                or (self.app == "notepad" and self._keyboard_focus(self.window) != self.focus)):
            self.lost_focus = True
        return not self.lost_focus

    async def _document(self):
        return await self._verifier._call(
            lambda client, valid: document_sample(client, lambda: valid() and self.current(),
                                                   self.window[1], self.editor_id), 1.0,
        )

    async def _same_editor(self):
        sample = await self._document()
        if not sample or not self.current():
            return None
        identity, box, text = sample
        if identity != self.editor_id or box != self.editor_box:
            self.lost_focus = True
            return None
        return text

    def _previous_fixture(self, previous: tuple[int, int]) -> bool:
        if not all(previous) or self._foreground_identity() != previous:
            return False
        match = re.search(r"\bosd-[a-z0-9_]{8}\b", self.foreground_window_title())
        if not match or match[0] == self.path.stem:
            return False
        folder = Path(".openskydive/windows-apps") / match[0]
        kind = window_class(previous[0])
        return ((kind == "Notepad" and (folder / (match[0] + ".txt")).is_file())
                or (kind == "CabinetWClass" and not folder.is_symlink()
                    and any(all((folder / name).is_file() and not (folder / name).is_symlink() for name in files)
                            for files in FILE_SETS)))

    def _activate_fixture(self, previous: tuple[int, int], stamp: int) -> bool:
        # A single-instance launcher can leave the newly opened tab behind a
        # previous test. Never reacquire a window once a trial has started.
        def verified(handle):
            expected = "Notepad" if self.app == "notepad" else "CabinetWClass"
            return (not self.lost_focus and not self.window[0] and self._previous_fixture(previous)
                    and window_class(handle) == expected and self.path.stem in self._window_title_win(handle)
                    and not self.user_typing_win() and not self.mouse_button_down() and last_input() == stamp)

        return bool(self._focus_window_win([self.path.stem], candidate_guard=verified))

    async def prepare(self, initial: State) -> None:
        windows = Path(os.environ["SystemRoot"])
        exe = windows / "System32" / "notepad.exe" if self.app == "notepad" else windows / "explorer.exe"
        previous, stamp = self._foreground_identity(), last_input()
        if stamp is None or self.user_typing_win() or self.mouse_button_down():
            raise SetupInterrupted("input_activity")
        may_activate = self._previous_fixture(previous)
        # These launchers can delegate to an existing process. Never terminate
        # them, close a shared tab or discard an unsaved buffer during cleanup.
        child = subprocess.Popen([str(exe), str(self.path)])
        start = monotonic()
        deadline = start + 10
        while monotonic() < deadline:
            await asyncio.sleep(.12)
            child.poll()
            if last_input() != stamp:
                raise SetupInterrupted("input_activity")
            may_activate = may_activate and not self.window[0] and self._foreground_identity() == previous
            if may_activate and monotonic() - start >= .5:
                self.setup_activated = self._activate_fixture(previous, stamp)
                may_activate = not self.setup_activated
            if not self._candidate():
                continue
            if self.app == "notepad":
                sample = await self._document()
                if not sample:
                    continue
                identity, box, text = sample
                # Some rich edit providers append one terminal paragraph mark.
                suffix = paragraph_suffix(text, initial.text)
                if suffix is None:
                    continue
                self.editor_id, self.editor_box, self.suffix = identity, box, suffix
            else:
                rows = file_rows(await self._verifier.observe(self.window, self.size), self.files)
                if not rows:
                    continue
                self.rows = rows
            if last_input() != stamp:
                raise SetupInterrupted("input_activity")
            if self.current():
                return
            break
        if not self.window[0] or self.lost_focus:
            raise SetupInterrupted("foreground_unavailable")
        raise RuntimeError("Cannot pin a fresh application window")

    async def capture(self) -> Image.Image:
        if not self.current():
            raise RuntimeError("Fixture lost focus")
        screen = await super().capture()
        if not self.current():
            raise RuntimeError("Fixture changed during capture")
        # Preserve physical coordinates and omit unrelated applications.
        masked = Image.new("RGB", screen.size, "#282828")
        masked.paste(screen.crop(self.bounds), self.bounds)
        masked.info.update(screen.info)
        return masked

    async def read(self) -> State | None:
        if not self.current():
            return None
        if self.app == "notepad":
            text = await self._same_editor()
            if text is None or not text.endswith(self.suffix):
                return None
            return State(text=_lines(text.removesuffix(self.suffix)))
        rows = file_rows(await self._verifier.observe(self.window, self.size), self.files)
        if not rows or not self.current():
            return None
        files = list(self.path.iterdir())
        intact = (not self.path.is_symlink() and {p.name for p in files} == set(self.files)
                  and all(not p.is_symlink() and p.is_file() and p.stat().st_size == 0 for p in files))
        return State(selected=tuple(name for name in self.files if rows[name].state == 1), files_intact=intact)

    def inside(self, action: Action) -> bool:
        if action.type != "click":
            return self.app == "notepad"
        x, y = action.x, action.y
        if x is None or y is None or self._top_window(x, y) != self.window[0]:
            return False
        if self.app == "explorer":
            return sum(item.contains(x, y) for item in self.rows.values()) == 1
        left, top, right, bottom = self.editor_box
        return left <= x < right and top <= y < bottom

    async def execute(self, action: Action, *, target_guard=None, **kwargs) -> ActionResult:
        if action.type in ("wait", "release", "noop"):
            return await super().execute(action, **kwargs)

        def inside_fixture():
            return self.current() and self.inside(action)

        def allowed():
            return inside_fixture() and (target_guard is None or target_guard())

        # The controller compares the original document range on the first
        # guard call. Leave that call to the actual keyboard dispatch thread.
        if self.clicked or not inside_fixture():
            self.denial_reason = "second_click" if self.clicked else "outside_fixture" if not self.inside(action) else "guard"
            return ActionResult(False, "Trial input denied.", cancelled=True, code="trial_denied")
        guard = allowed
        if self.app == "explorer":
            # Two clicks can open a file even when requested as two single actions.
            self.clicked = True
            snapshot = await self._verifier.observe(self.window, self.size)
            rows = file_rows(snapshot, self.files)
            target = next(c for c in self.rows.values() if c.contains(action.x, action.y))
            point = (action.x, action.y)
            if rows != self.rows or not await self._verifier.verify(snapshot, target, point=point):
                self.denial_reason = "row_changed" if rows != self.rows else "row_hit_test"
                return ActionResult(False, "Trial target changed.", cancelled=True, code="trial_denied")
            loop = asyncio.get_running_loop()

            def guard():
                # RealRuntime moves on a worker thread. Hover can change the
                # row, so verify the proposed point again just before button down.
                if not allowed():
                    return False
                check = asyncio.run_coroutine_threadsafe(self._verifier.verify(snapshot, target, point=point), loop)
                try:
                    return check.result(timeout=.65) and allowed()
                except Exception:
                    check.cancel()
                    return False

        elif await self._same_editor() is None:
            self.denial_reason = "editor_changed"
            return ActionResult(False, "Trial editor unavailable.", cancelled=True, code="trial_denied")
        if self.user_typing_win() or self.mouse_button_down():
            return ActionResult(False, "User takeover.", cancelled=True, code="trial_takeover")
        if not inside_fixture() or (action.type == "click" and target_guard and not target_guard()):
            self.denial_reason = "guard"
            return ActionResult(False, "Trial input denied.", cancelled=True, code="trial_denied")
        return await super().execute(action, target_guard=guard, **kwargs)


@asynccontextmanager
async def native_fixture(app: str, initial: State, *, files: tuple[str, ...] = FILES):
    path = seed(Path(".openskydive/windows-apps"), app, initial, files=files)
    runtime = Native(app, path, files=files)
    try:
        await runtime.prepare(initial)
        yield runtime
    finally:
        runtime.close()
