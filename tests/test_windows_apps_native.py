"""Offline checks for the Windows fixture and its additional input boundary."""

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from benchmarks.windows_apps import CASES, FILES, State, native
from benchmarks.windows_apps.extended import EXTENDED, FOLDERS, ExplorerCase
from benchmarks.windows_apps.native import Native, document_sample, file_rows, seed
from openskydive.actions import Action
from openskydive.backends.base import ActionResult
from openskydive.backends.real import RealRuntime
from openskydive.ui_elements import Control, ControlSnapshot


def listing(files=FILES):
    rows = tuple(Control((i,), "ListItem", Path(name).stem, (10, i * 40, 200, i * 40 + 30),
                         True, "SelectionItem", 0) for i, name in enumerate(files))
    return ControlSnapshot((1, 2), (800, 600), rows)


def desktop(app="notepad"):
    runtime = object.__new__(Native)
    runtime.app = app
    runtime.path = Path("osd-unique")
    runtime.window = (1, 2)
    runtime.focus = 11
    runtime.bounds = (5, 5, 400, 300)
    runtime.lost_focus = runtime.clicked = False
    runtime.editor_id = (4,)
    runtime.editor_box = (10, 10, 200, 290)
    runtime.suffix = "\r"
    runtime._size = (800, 600)
    runtime._foreground_identity = Mock(return_value=runtime.window)
    runtime._keyboard_focus = Mock(return_value=runtime.focus)
    runtime._top_window = Mock(return_value=1)
    runtime.foreground_bounds = Mock(return_value=runtime.bounds)
    runtime.foreground_window_title = Mock(return_value="osd-unique - Fixture")
    runtime.user_typing_win = runtime.mouse_button_down = Mock(return_value=False)
    return runtime


def test_seed_is_fresh_and_does_not_rewrite_prior_files(tmp_path):
    case = CASES[0]
    first = seed(tmp_path, case.app, case.initial)
    assert first.read_text(encoding="utf-8-sig") == case.initial.text
    first.write_text("Changed")
    second = seed(tmp_path, case.app, case.initial)
    assert first.parent != second.parent
    assert second.read_text(encoding="utf-8-sig") == case.initial.text
    assert first.read_text() == "Changed"
    files = seed(tmp_path, "explorer", State())
    assert {p.name for p in files.iterdir()} == set(FILES)


def test_selection_requires_complete_unambiguous_rows():
    snapshot = listing()
    assert set(file_rows(snapshot)) == set(FILES)
    assert not file_rows(replace(snapshot, status="partial"))
    items = snapshot.items
    assert not file_rows(replace(snapshot, items=items[:-1]))
    assert not file_rows(replace(snapshot, items=items + (replace(items[0], name=FILES[0]),)))
    for change in (dict(state=None), dict(enabled=False), dict(pattern=""), dict(role="Button")):
        assert not file_rows(replace(snapshot, items=(*items[1:], replace(items[0], **change))))


@pytest.mark.parametrize("files", FOLDERS)
def test_extended_explorer_checks_every_selected_row_and_file(tmp_path, monkeypatch, files):
    runtime = desktop("explorer")
    runtime.files = files
    monkeypatch.setattr(Native, "size", (800, 600))
    runtime.path = seed(tmp_path, "explorer", State(), files=files)
    runtime.foreground_window_title.return_value = runtime.path.name
    snapshot = listing(files)
    assert len({Path(name).stem.casefold() for name in files}) == len(files)
    assert set(file_rows(snapshot, files)) == set(files)
    for case in (c for c in EXTENDED if isinstance(c, ExplorerCase) and c.files == files):
        items = tuple(replace(row, state=int(name in case.expected.selected)) for row, name in zip(snapshot.items, files))
        runtime._verifier = SimpleNamespace(observe=AsyncMock(return_value=replace(snapshot, items=items)))
        assert asyncio.run(runtime.read()) == case.expected
    (runtime.path / "additional.txt").touch()
    assert not asyncio.run(runtime.read()).files_intact
    with pytest.raises(ValueError):
        seed(tmp_path, "explorer", State(), files=("../invalid",))


@pytest.mark.parametrize("actual,expected,suffix", [
    ("First\r\nSecond\r", "First\nSecond", "\r"), ("First\rSecond", "First\nSecond", ""),
    ("First\r\n\r\n", "First\n", "\r\n"), ("First\r\nSecond ", "First\nSecond", None),
    ("First\r\nSecond\r\n\r\n", "First\nSecond", None),
])
def test_multiline_fixture_keeps_user_paragraphs_and_spaces(actual, expected, suffix):
    assert native.paragraph_suffix(actual, expected) == suffix


def test_selection_checks_all_files_and_keeps_hidden_extensions_local(tmp_path, monkeypatch):
    runtime = desktop("explorer")
    monkeypatch.setattr(Native, "size", (800, 600))
    runtime.path = seed(tmp_path, "explorer", State())
    runtime.foreground_window_title.return_value = runtime.path.name
    snapshot = listing()
    snapshot = replace(snapshot, items=tuple(replace(c, state=int(i < 2)) for i, c in enumerate(snapshot.items)))
    runtime._verifier = SimpleNamespace(observe=AsyncMock(return_value=snapshot))
    assert asyncio.run(runtime.read()) == State(selected=FILES[:2])
    (runtime.path / FILES[0]).write_text("x")
    assert not asyncio.run(runtime.read()).files_intact


@pytest.mark.parametrize(("method", "other"), [
    ("_foreground_identity", (1, 3)), ("_keyboard_focus", 22),
    ("foreground_bounds", (5, 5, 300, 400)), ("foreground_window_title", "A different tab"),
])
def test_target_loss_is_latched_even_when_window_returns(monkeypatch, method, other):
    runtime = desktop()
    method = getattr(runtime, method)
    method.side_effect = [other, method.return_value]
    execute = AsyncMock(return_value=ActionResult(True))
    monkeypatch.setattr(RealRuntime, "execute", execute)
    for _ in range(2):
        assert not asyncio.run(runtime.execute(Action("type", text="safe"))).ok
    assert runtime.lost_focus
    execute.assert_not_awaited()


def test_snapshot_masks_other_apps_and_rechecks_after_capture(monkeypatch):
    runtime = desktop()
    capture = AsyncMock(return_value=Image.new("RGB", (800, 600), "red"))
    monkeypatch.setattr(RealRuntime, "capture", capture)
    screen = asyncio.run(runtime.capture())
    assert screen.size == (800, 600)
    assert screen.getpixel((10, 10)) == (255, 0, 0)
    assert screen.getpixel((401, 301)) == (40, 40, 40)
    runtime._foreground_identity.side_effect = [runtime.window, (3, 4)]
    with pytest.raises(RuntimeError):
        asyncio.run(runtime.capture())


@pytest.mark.parametrize("action", [Action("type", text="new"), Action("key", keys="ctrl+a")])
def test_keyboard_range_is_first_checked_at_dispatch_after_fixture_checks(monkeypatch, action):
    runtime = desktop()
    runtime._same_editor = AsyncMock(return_value="before")
    guard = Mock(return_value=False)

    async def dispatch(self, action, *, target_guard, **kwargs):
        runtime._same_editor.assert_awaited_once()
        guard.assert_not_called()
        assert not target_guard()
        return ActionResult(False, "changed", cancelled=True)

    monkeypatch.setattr(RealRuntime, "execute", dispatch)
    assert not asyncio.run(runtime.execute(action, target_guard=guard)).ok
    guard.assert_called_once()


def test_only_one_click_inside_an_explorer_file_row(monkeypatch):
    runtime = desktop("explorer")
    monkeypatch.setattr(Native, "size", (800, 600))
    snapshot = listing()
    runtime.rows = file_rows(snapshot)
    runtime._verifier = SimpleNamespace(observe=AsyncMock(return_value=snapshot), verify=AsyncMock(return_value=True))
    execute = AsyncMock(return_value=ActionResult(True))
    monkeypatch.setattr(RealRuntime, "execute", execute)
    assert not asyncio.run(runtime.execute(Action("click", x=100, y=150))).ok
    click = Action("click", x=100, y=20)

    async def scenario():
        assert (await runtime.execute(click)).ok
        assert not (await runtime.execute(click)).ok
        execute.assert_awaited_once()
        guard = execute.await_args.kwargs["target_guard"]
        assert await asyncio.to_thread(guard)
        runtime._verifier.verify.assert_awaited_with(snapshot, runtime.rows[FILES[0]], point=(100, 20))
        runtime._verifier.verify.return_value = False
        assert not await asyncio.to_thread(guard)
        runtime._top_window.return_value = 2
        assert not await asyncio.to_thread(guard)

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["idle", "moved", "typed", "different_title", "wrong_class", "lost"])
def test_only_activate_a_fresh_fixture_from_an_idle_test_window(monkeypatch, case):
    runtime = desktop("explorer")
    runtime.window = (0, 0)
    runtime._previous_fixture = Mock(return_value=case != "moved")
    runtime._window_title_win = lambda h: "other" if case == "different_title" else "osd-unique"
    runtime.lost_focus = case == "lost"
    monkeypatch.setattr(native, "last_input", lambda: 5 if case == "typed" else 4)
    monkeypatch.setattr(native, "window_class", lambda h: "Notepad" if case == "wrong_class" else "CabinetWClass")
    runtime._focus_window_win = lambda names, candidate_guard: candidate_guard(3)
    assert runtime._activate_fixture((1, 2), 4) == (case == "idle")
    runtime.window = (1, 2)
    assert not runtime._activate_fixture((1, 2), 4)


def test_activity_during_setup_cancels_without_focus_or_dispatch(monkeypatch):
    runtime = desktop()
    monkeypatch.setenv("SystemRoot", "Windows")
    monkeypatch.setattr(native, "last_input", Mock(side_effect=[10, 11]))
    monkeypatch.setattr(native.subprocess, "Popen", Mock())
    runtime._previous_fixture = Mock(return_value=True)
    runtime._activate_fixture = Mock()
    with pytest.raises(native.SetupInterrupted, match="input_activity"):
        asyncio.run(runtime.prepare(State()))
    runtime._activate_fixture.assert_not_called()


def test_sampling_is_independent_of_busy_controller_and_closes_both_workers(monkeypatch, tmp_path):
    controller = Mock()
    verifier = Mock()
    controller._call = AsyncMock(side_effect=AssertionError("controller busy"))
    verifier._call = AsyncMock(return_value=((1,), (0, 0, 500, 300), "verification only"))
    monkeypatch.setattr(native, "WindowsControls", lambda *args: verifier)
    monkeypatch.setattr(RealRuntime, "__init__", lambda self: setattr(self, "controls", controller))
    monkeypatch.setattr(RealRuntime, "close", lambda self: self.controls.close())
    runtime = Native("notepad", tmp_path)
    try:
        assert asyncio.run(runtime._document())[2] == "verification only"
        controller._call.assert_not_awaited()
        verifier._call.assert_awaited_once()
    finally:
        runtime.close()
    controller.close.assert_called_once()
    verifier.close.assert_called_once()


def test_notepad_reads_exact_document_and_retains_user_whitespace():
    runtime = desktop()
    sample = (runtime.editor_id, runtime.editor_box, "entry  \r")
    runtime._document = AsyncMock(return_value=sample)
    assert asyncio.run(runtime.read()) == State(text="entry  ")
    runtime._document.return_value = ((999,), sample[1], sample[2])
    assert asyncio.run(runtime.read()) is None


def test_document_reader_does_not_inspect_an_unpinned_or_sensitive_control():
    text = Mock(return_value="sample")
    node = SimpleNamespace(CurrentHasKeyboardFocus=True, CurrentProcessId=42, CurrentIsPassword=False,
                           CurrentIsEnabled=True, CurrentControlType=1, CurrentIsOffscreen=False,
                           CurrentBoundingRectangle=SimpleNamespace(left=10, top=20, right=300, bottom=200),
                           GetRuntimeId=lambda: [9], GetCurrentPattern=Mock())
    node.GetCurrentPattern.return_value.QueryInterface.return_value.DocumentRange.GetText = text
    u = SimpleNamespace(UIA_DocumentControlTypeId=1, UIA_EditControlTypeId=2,
                        UIA_TextPatternId=3, IUIAutomationTextPattern=4)
    client = SimpleNamespace(api=SimpleNamespace(GetFocusedElement=lambda: node), u=u)
    assert document_sample(client, lambda: True, 42, (9,)) == ((9,), (10, 20, 300, 200), "sample")
    text.assert_called_once_with(513)
    text.reset_mock()
    assert not document_sample(client, lambda: False, 42, (9,))
    assert not document_sample(client, lambda: True, 42, (8,))
    assert not document_sample(client, lambda: True, 12, (9,))
    node.CurrentIsPassword = True
    assert not document_sample(client, lambda: True, 42, (9,))
    text.assert_not_called()
