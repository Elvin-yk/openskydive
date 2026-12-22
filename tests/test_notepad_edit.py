"""Exact local edits with a separate, in-memory keyboard simulation."""

import ctypes
import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest

from openskydive.backends.windows_text import NotepadRange, short_document_text
from openskydive.client.notepad_edit import NotepadEdit, parse_notepad_edit, plan_edit


@pytest.mark.parametrize("phrase,op,value", [
    ("记事本里面的azure去掉。", "remove", "azure"),
    ("记事本里面把那个azure sky再复制一遍。", "duplicate", "azure sky"),
    ("请在记事本里删除“文稿。”。", "remove", "文稿。"),
    ("删除记事本中的Draft", "remove", "Draft"),
    ("把记事本里的apple删掉", "remove", "apple"),
    ("在记事本中重复一次“report  draft”", "duplicate", "report  draft"),
])
def test_parse_exact_local_edit(phrase, op, value):
    edit = parse_notepad_edit(phrase)
    assert edit == NotepadEdit(op, value)
    assert value in edit.description and value not in repr(edit)


@pytest.mark.parametrize("phrase", [
    "帮我删除草稿", "不要在记事本里删掉文稿", "在记事本中删除abc然后发送", "记事本里面删除全部。",
    "记事本里面输入abc", "在记事本里删除“名字”并保存", "记事本中的选择复制到剪贴板",
    "呃，删到删删掉草稿。", "在记事本中删除文稿？", '记事本里删除"xx" and type "a"',
    "在记事本中删除文稿\n", "记事本里删除所有文件", "记事本里去掉" + "a" * 65,
    "记事本里的蓝天重复两次", "在记事本中删除abc，改成xyz", "记事本里的内容发送然后去掉",
])
def test_unrelated_ambiguous_or_multi_action_phrases_do_not_match(phrase):
    assert parse_notepad_edit(phrase) is None


def selection(text, start, end=None):
    return NotepadRange((123, 12), 71, "Document", len(text), start, start if end is None else end)


@pytest.mark.parametrize("text,literal,code", [
    ("draft", "Draft", "edit_missing"), ("word", "world", "edit_missing"),
    ("noted note", "note", "edit_multiple"), ("aaa", "aa", "edit_multiple"),
    ("a\ntext", "text", "edit_unsupported"), ("🍁text", "text", "edit_unsupported"),
    ("x" * 513, "x", "edit_unsupported"), ("", "x", "edit_unsupported"),
])
def test_cannot_target_uncertain_text(text, literal, code):
    with pytest.raises(ValueError, match=code):
        plan_edit(NotepadEdit("remove", literal), selection(text, 0), text, 8)


def test_large_movement_or_wrong_selection_stops_before_input():
    text = "ABCDEFGHIJKLMNO archive xyz"
    change = NotepadEdit("remove", "archive")
    for state, code in ((selection(text, 1), "edit_distance"), (selection(text, 5, 12), "edit_selection")):
        with pytest.raises(ValueError, match=code):
            plan_edit(change, state, text, 5)
    steps = plan_edit(change, selection(text, 16, 23), text, 1)
    assert len(steps) == 1 and steps[0].action.keys == "delete"
    assert steps[0].expected == "ABCDEFGHIJKLMNO  xyz"
    assert text not in repr(steps)


@pytest.mark.parametrize("case", ["match", "timeout", "short", "grew", "wrong_units", "oversize", "empty"])
def test_approved_native_probe_is_bounded_and_fails_closed(case):
    user = Mock()
    text = "" if case == "empty" else "Blue"
    state = selection(text, 0)
    if case == "oversize":
        state = replace(state, length=513)

    def send(hwnd, message, size, buf, flags, limit, copied):
        assert hwnd.value == state.handle and message == 0x000D
        assert size == len(text) + 2 and limit <= 100 and flags == 2
        buf.value = "Blu" if case == "wrong_units" else text
        copied._obj.value = len(text) + {"short": -1, "grew": 1}.get(case, 0)
        return case != "timeout"

    user.SendMessageTimeoutW.side_effect = send
    assert short_document_text(user, state) == (text if case in {"match", "empty"} else None)
    assert user.SendMessageTimeoutW.call_count == (case != "oversize")


@pytest.mark.parametrize("caption,allowed", [
    ("Blue - Notepad", True), ("B - Notepad", True), ("Blue - 记事本", False),
    ("Other - Notepad", False), ("Bluebird - Notepad", False), (" - Notepad", False),
])
def test_only_known_dirty_auto_titles_may_track_a_first_insertion(caption, allowed):
    start = replace(selection("", 0), title="无标题 - Notepad")
    actual = replace(start.inserted("Blue"), title=caption, dirty=True)
    assert start.accepts_insertion(actual, "Blue") is allowed
    for changed in (replace(actual, handle=20), replace(actual, start=0), replace(actual, dirty=False),
                    replace(actual, window=(123, 41)), replace(actual, length=8)):
        assert not start.accepts_insertion(changed, "Blue")
    assert not replace(start, title="Budget - Notepad").accepts_insertion(actual, "Blue")


def test_duplicate_first_line_keeps_the_tail_and_verified_caret():
    line = "Blue sky。"
    start = replace(selection(line, len(line)), title=line + " - 记事本", dirty=True)
    last = plan_edit(NotepadEdit("duplicate", "Blue sky"), start, line, 4)[-1]
    after = replace(last.after, title="Blue skyBlue sky。 - 记事本", dirty=True)
    assert last.matches(after)
    assert last.matches(replace(after, title="Blue skyB。 - 记事本"))
    assert not last.matches(replace(after, title="Blue skyB - 记事本"))
    assert not last.matches(replace(after, handle=44))
    assert not last.matches(replace(after, length=len(line)))
    assert not last.matches(replace(after, start=start.start))
    assert not last.matches(replace(after, dirty=False))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native RichEdit control only")
def test_short_readback_on_disposable_unfocused_rich_edit():
    """Exercise Windows message marshalling on a hidden control, without SendInput or screen access."""
    from ctypes import wintypes as w

    library = ctypes.WinDLL("msftedit")
    user = ctypes.WinDLL("user32", use_last_error=True)
    create = user.CreateWindowExW
    create.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, *([ctypes.c_int] * 4),
                       w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID]
    create.restype = w.HWND
    user.DestroyWindow.argtypes = [w.HWND]
    text = "湖蓝 Blue sky。"
    hwnd = create(0, "RICHEDIT50W", text, 0x80000000 | 4, 0, 0, 200, 100, None, None, None, None)
    assert library and hwnd, ctypes.get_last_error()
    try:
        state = replace(selection(text, 0), handle=hwnd)
        assert short_document_text(user, state) == text
        assert short_document_text(user, replace(state, length=len(text) - 1)) is None
        assert short_document_text(user, replace(state, length=len(text) + 1)) is None
    finally:
        assert user.DestroyWindow(hwnd)
