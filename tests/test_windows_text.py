"""No operating-system focus, desktop contents or external models are used."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from openskydive.backends import windows_text
from openskydive.backends.windows_text import NotepadRange, compare_insertion, inspect_focus, notepad_range
from openskydive.backends.windows_uia import WindowsControls
from openskydive.ui_elements import EditorFocus


WINDOW = (72, 80)
FOCUS = EditorFocus(91, (301, 302), (4, 3))
U = SimpleNamespace(
    TextPatternRangeEndpoint_Start=0, TextPatternRangeEndpoint_End=1, TextUnit_Character=0,
    UIA_DocumentControlTypeId=1, UIA_EditControlTypeId=2, UIA_CustomControlTypeId=3,
    UIA_PaneControlTypeId=4, UIA_WindowControlTypeId=5, UIA_TextPatternId=6,
    UIA_IsTextPatternAvailablePropertyId=7, UIA_IsValuePatternAvailablePropertyId=8,
    UIA_ValueIsReadOnlyPropertyId=9, UIA_IsReadOnlyAttributeId=10, IUIAutomationTextPattern=object(),
)


@pytest.fixture
def control_clock(monkeypatch):
    # A scheduler pause between fake replies must not turn a range test
    # into an accidental timeout test. Keep the loop's real clock intact.
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(windows_text, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


@pytest.mark.parametrize("serialized,lines,offset,tail,span,expected", [
    (5, 1, 0, 5, (0, 6), (5, 0, 5)),  # select all including the terminal paragraph
    (2, 1, 0, 2, (0, 3), (2, 0, 2)),  # one UTF-16 surrogate pair
    (3, 2, 2, 0, (2, 2), (2, 2, 2)),  # trailing newline
    (7, 3, 4, 1, (0, 6), (5, 0, 5)),  # two CRLFs, both native breaks have one position
    (7, 3, 4, 1, (2, 5), (5, 2, 5)),
    (7, 3, 4, 1, (0, 4), (5, 0, 4)),  # preserve a partial range
    (7, 3, 4, 1, (1, 6), None),
    (7, 3, 4, 1, (0, 7), None),
    (5, 1, 0, 5, (6, 6), None),
    (5, 1, 0, 5, (0, 7), None),
    (0, 1, 0, 0, (0, 0), (0, 0, 0)),
    (0, 1, 0, 0, (0, 1), None),
    (9, 3, 7, 2, (9, 9), (9, 9, 9)),  # wrapping does not imply a CRLF
    (9, 2, 4, 1, (5, 5), None),
    (9, 1, 0, 10, (5, 5), None),
    (9, 2, -1, 1, (5, 5), None),
    (9, 0, 4, 5, (5, 5), None),
    (4097, 2, 100, 3996, (0, 4097), None),
])
def test_richedit_positions_are_checked_against_the_last_line(control_clock, serialized, lines, offset, tail, span, expected):
    user = rich_edit_api(serialized, lines, offset, tail, span)
    actual = notepad_range(user, WINDOW, 9, "test")
    assert actual == (NotepadRange(WINDOW, 9, "test", *expected) if expected else None)


def rich_edit_api(serialized, lines, offset, tail, span, fail=0):
    user = Mock()
    user.GetWindowLongW.return_value = 0
    user.GetClassNameW.side_effect = lambda _, buf, size: setattr(buf, "value", "RICHEDIT50W")
    calls = []

    def send(hwnd, message, left, right, flags, limit, result):
        assert 0 < limit <= 100
        calls.append(message)
        if len(calls) == fail:
            return False
        if message == 0x00B0:
            left._obj.value, right._obj.value = span
            if fail == "changed" and calls.count(message) > 1:
                right._obj.value -= 1
        else:
            if message == 0x00BB:
                assert left == lines - 1
            if message == 0x00C1:
                assert left == offset
            # Never read text or move the caret.
            result._obj.value = {0x000E: serialized, 0x00BA: lines, 0x00BB: offset, 0x00C1: tail}[message]
        return True

    user.SendMessageTimeoutW.side_effect = send
    return user


@pytest.mark.parametrize("fail", [*range(1, 11), "changed"])
def test_adjusted_offsets_require_two_complete_matching_observations(control_clock, fail):
    user = rich_edit_api(7, 3, 4, 1, (0, 6), fail=fail)
    assert notepad_range(user, WINDOW, 9, "test") is None


@pytest.mark.parametrize("late_reply", range(1, 11))
def test_richedit_rejects_a_late_reply_even_if_it_is_the_final_match(control_clock, late_reply):
    user = rich_edit_api(7, 3, 4, 1, (0, 6))
    send = user.SendMessageTimeoutW.side_effect
    limits = []

    def timed(*args):
        limits.append(args[-2])
        control_clock.now += .1 if len(limits) == late_reply else .005
        return send(*args)

    user.SendMessageTimeoutW.side_effect = timed
    assert notepad_range(user, WINDOW, 9, "test") is None
    assert len(limits) == late_reply
    assert all(a > b for a, b in zip(limits, limits[1:]))


def document():
    node = Mock(CurrentProcessId=80, CurrentHasKeyboardFocus=True, CurrentIsPassword=False,
                CurrentIsEnabled=True, CurrentIsOffscreen=False, CurrentControlType=1,
                CurrentName="Document", CurrentAutomationId="editor")
    node.GetRuntimeId.return_value = FOCUS.runtime_id
    node.GetCurrentPropertyValue.side_effect = {7: True, 8: True, 9: False}.__getitem__
    pattern = node.GetCurrentPattern.return_value.QueryInterface.return_value
    selection = pattern.GetSelection.return_value
    selection.Length = 1
    caret = selection.GetElement.return_value
    caret.CompareEndpoints.return_value = 0
    caret.GetAttributeValue.return_value = False
    api = Mock()
    api.GetFocusedElement.return_value = node
    return SimpleNamespace(api=api, u=U), node, caret


@pytest.mark.parametrize("case", ["valid", "stale", "timeout", "readonly", "password", "wrong_field", "too_large", "missing"])
def test_native_notepad_range_guard_never_reads_document_text(control_clock, case):
    user = Mock()
    user.GetWindowLongW.return_value = {"readonly": 0x800, "password": 0x20}.get(case, 0)
    def name(hwnd, buffer, size):
        buffer.value = "Edit" if case == "wrong_field" else "RichEditD2DPT"

    def send(hwnd, message, left, right, flags, limit, result):
        assert message in {0x000E, 0x00B0} and limit <= 100
        if message == 0x000E:
            result._obj.value = 5000 if case == "too_large" else 5
        elif case != "missing":
            left._obj.value, right._obj.value = 0, 6 if case == "stale" else 5
        return case != "timeout"

    user.GetClassNameW.side_effect = name
    user.SendMessageTimeoutW.side_effect = send
    value = notepad_range(user, WINDOW, 9, "*private")
    if case == "valid":
        assert value == NotepadRange(WINDOW, 9, "private", 5, 0, 5)
        assert "private" not in repr(value)
        assert value.inserted("A😀") == NotepadRange(WINDOW, 9, "private", 3, 3, 3)
        assert value.prepared("ctrl+end").inserted("新") == NotepadRange(WINDOW, 9, "private", 6, 6, 6)
    else:
        assert value is None


@pytest.mark.parametrize("edges", [(0, 0), (0, -1), (1, 0)])
def test_replacement_selects_the_entire_original_document_or_refuses(edges):
    client, node, caret = document()
    caret.CompareEndpoints.side_effect = edges
    result = inspect_focus(client, WINDOW, 91, lambda: True, replace_all=True)
    assert (result is not None) == (edges == (0, 0))
    if result:
        assert result[0].extent == (0, 0) and result[1] == "unknown"
    node.GetCurrentPattern.return_value.QueryInterface.return_value.DocumentRange.GetText.assert_not_called()


@pytest.mark.parametrize("text", ["sample", "你好", "A  B!", "✈"])
def test_only_read_the_inserted_span_after_a_measured_caret_change(text):
    client, node, caret = document()
    span = caret.Clone.return_value
    span.MoveEndpointByUnit.side_effect = [-4, 3, -4 - len(text), 3, -len(text)]
    before, result = inspect_focus(client, WINDOW, 91, lambda: True)
    assert before == FOCUS and result == "unknown"
    span.GetText.assert_not_called()
    span.GetText.return_value = text
    after, result = inspect_focus(client, WINDOW, 91, lambda: True, before, text)
    assert result == "matched" and after.extent == (4 + len(text), 3)
    span.GetText.assert_called_once_with(len(text) + 1)
    node.GetCurrentPattern.return_value.QueryInterface.return_value.DocumentRange.GetText.assert_not_called()


@pytest.mark.parametrize("attr,value", [
    ("CurrentIsPassword", True), ("CurrentHasKeyboardFocus", False), ("CurrentIsEnabled", False),
    ("CurrentIsOffscreen", True), ("CurrentProcessId", 321), ("CurrentName", "Find"),
    ("CurrentName", "搜索文档"), ("CurrentAutomationId", "terminal"), ("CurrentControlType", 42),
])
def test_unsafe_fields_never_request_a_text_range(attr, value):
    client, node, _ = document()
    setattr(node, attr, value)
    assert inspect_focus(client, WINDOW, 91, lambda: True) is None
    node.GetCurrentPattern.assert_not_called()


@pytest.mark.parametrize("case", ["selection", "multiple", "readonly", "field_changed", "expired"])
def test_replacing_text_or_using_a_stale_field_is_not_supported(case):
    client, node, caret = document()
    if case == "selection":
        caret.CompareEndpoints.return_value = -1
    elif case == "multiple":
        node.GetCurrentPattern.return_value.QueryInterface.return_value.GetSelection.return_value.Length = 2
    elif case == "readonly":
        caret.GetAttributeValue.return_value = True
    elif case == "field_changed":
        node.GetRuntimeId.return_value = (10, 11)
    result = inspect_focus(client, WINDOW, 91, lambda: case != "expired", FOCUS, "sample")
    assert result is None or result[1] == "unknown"
    caret.Clone.return_value.GetText.assert_not_called()


def test_unsupported_or_large_editors_keep_focus_but_have_no_text_verdict():
    client, node, caret = document()
    caret.Clone.return_value.MoveEndpointByUnit.side_effect = [-4097, 8]
    focus, result = inspect_focus(client, WINDOW, 91, lambda: True)
    assert focus.extent is None and result == "unknown"
    node.CurrentControlType = U.UIA_CustomControlTypeId
    node.GetCurrentPattern.reset_mock()
    assert inspect_focus(client, WINDOW, 91, lambda: True) == (EditorFocus(91, FOCUS.runtime_id), "unknown")
    node.GetCurrentPattern.assert_not_called()


@pytest.mark.parametrize("extent", [(4, 3), (10, 3), (7, 2)])
def test_existing_duplicate_or_overwritten_text_cannot_pass(extent):
    caret = Mock()
    after = EditorFocus(91, FOCUS.runtime_id, extent)
    assert compare_insertion(U, caret, FOCUS, after, "abc") == "mismatch"
    caret.Clone.assert_not_called()


@pytest.mark.parametrize("case", ["slow", "timeout", "changed", "normal", "vision"])
def test_focused_editor_read_can_spend_the_skipped_tree_budget_only_once(case):
    async def scenario():
        handle = Mock(return_value=91)
        controls = WindowsControls(lambda: WINDOW, Mock(), keyboard_focus=handle)
        controls.status = "ready"
        budgets = []

        async def read(fn, timeout):
            budgets.append(timeout)
            if case == "changed":
                handle.return_value = 92
            if case == "timeout" or (case == "slow" and timeout < .8):
                return None
            return FOCUS, "unknown"

        controls._call = read
        focus = await controls.editor_focus(WINDOW, assisted=case != "vision", focus_only=case != "normal")
        if case == "vision":
            assert focus == EditorFocus(91) and not budgets
        else:
            assert focus == (None if case in {"changed", "timeout"} else FOCUS)
            assert budgets == ([.45] if case == "normal" else [1.2])
        if case == "slow":
            assert await controls.editor_focus(WINDOW, assisted=True) is None
            assert budgets == [1.2, .45]
    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["late_match", "changed", "timeout", "mismatch"])
def test_post_dispatch_only_retries_a_read_and_pins_focus(case):
    async def scenario():
        keyboard = Mock(return_value=91)
        controls = WindowsControls(lambda: WINDOW, Mock(), keyboard_focus=keyboard)
        controls.status = "ready"
        values = [(FOCUS, "mismatch"), (FOCUS, "mismatch" if case == "mismatch" else "matched")]

        async def read(fn, timeout):
            if case == "changed":
                keyboard.return_value = 92
            return None if case == "timeout" else values.pop(0)

        controls._call = AsyncMock(side_effect=read)
        assert await controls.editor_focus(WINDOW, assisted=False) == EditorFocus(91)
        controls._call.assert_not_awaited()
        verdict = await controls.verify_insertion(WINDOW, FOCUS, "abc", lambda: True)
        assert verdict == {"late_match": "matched", "mismatch": "mismatch"}.get(case, "unknown")
        assert controls._call.await_count == (2 if case in {"late_match", "mismatch"} else 1)
    asyncio.run(scenario())
