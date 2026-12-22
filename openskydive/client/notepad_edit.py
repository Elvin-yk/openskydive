"""Plan one approved local Notepad edit. No desktop input, model or clipboard access here."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from ..actions import Action
from ..backends.windows_text import SHORT_DOCUMENT_LIMIT, NotepadRange


_LEAD = r"(?:(?:呃+|嗯+)[，, ]*)?(?:(?:请|帮我|麻烦)\s*)?"
_APP = r"(?:在)?记事本(?:的?当前文档)?(?:里面|里|中|内)?(?:的)?\s*[,，]?\s*"
_REMOVE = r"(?:去掉|删掉|删除|移除)"
_DOUBLE = r"(?:再)?(?:复制|重复)(?:一遍|一次|一份|1遍|1次|1份)"
_VALUE = r"(?P<text>.+?)"
_PATTERNS = (
    ("remove", re.compile(rf"{_LEAD}{_APP}{_REMOVE}\s*{_VALUE}")),
    ("remove", re.compile(rf"{_LEAD}{_REMOVE}\s*{_APP}{_VALUE}")),
    ("remove", re.compile(rf"{_LEAD}(?:把|将)?{_APP}(?:把|将)?(?:那个)?\s*{_VALUE}\s*{_REMOVE}")),
    ("duplicate", re.compile(rf"{_LEAD}(?:把|将)?{_APP}(?:把|将)?(?:那个)?\s*{_VALUE}\s*{_DOUBLE}")),
    ("duplicate", re.compile(rf"{_LEAD}{_APP}{_DOUBLE}\s*{_VALUE}")),
)
_AMBIGUOUS = re.compile(
    r"[,，。！？;；!?]|全[部选]|所有|这[个些]|那个|刚才|选中|然后|接着|并且|再|不对|不要|取消|停止|"
    r"发送|提交|保存|文件|粘贴|回车|替换|修改|输入|删除|删掉|去掉|移除|复制|重复|"
    r"\b(and|then|all|send|submit|save|delete|remove|paste|press|cancel|stop|twice)\b", re.I,
)


@dataclass(frozen=True, repr=False)
class NotepadEdit:
    operation: str
    literal: str

    @property
    def description(self) -> str:
        if self.operation == "remove":
            return f"仅删除当前记事本中唯一的「{self.literal}」"
        return f"紧接「{self.literal}」再写一遍相同内容，不加空格"


def parse_notepad_edit(text: str) -> NotepadEdit | None:
    """Require an explicit application, one operation and a bounded user-supplied phrase."""
    if len(text) > 200 or not text.isprintable():
        return None
    text = text.strip()
    if text.endswith(("?", "？")):
        return None
    if text.endswith((".", "。")):
        text = text[:-1].rstrip()
    for operation, pattern in _PATTERNS:
        match = pattern.fullmatch(text)
        if not match:
            continue
        value = match["text"].strip()
        if value.startswith(("“", '"', "'")):
            closing = "”" if value[0] == "“" else value[0]
            if value.find(closing, 1) != len(value) - 1:
                return None
            value = value[1:-1]
        elif _AMBIGUOUS.search(value) or not re.fullmatch(r"[\w -]+", value):
            return None
        if not 0 < len(value) <= 64 or value != value.strip() or any(c in value for c in "「」"):
            return None
        return NotepadEdit(operation, value)
    return None


@dataclass(frozen=True, repr=False)
class EditStep:
    """Transient local data. Only the action may enter the ordinary action log."""

    action: Action
    before: NotepadRange
    after: NotepadRange
    original: str
    expected: str

    @property
    def writes(self) -> bool:
        return self.original != self.expected

    def matches(self, actual: NotepadRange | None) -> bool:
        if actual == self.after:
            return True
        if not self.writes or not actual or replace(actual, title=self.after.title) != self.after:
            return False
        if self.action.type == "type":
            return self.before.accepts_insertion(actual, self.action.text)
        # A dirty first-line caption can change as a result of this one edit.
        # Check the document itself separately, even when captions agree.
        for suffix in (" - Notepad", " - 记事本"):
            if (self.before.dirty and self.before.title == self.original + suffix
                    and actual.dirty and actual.title == self.expected + suffix):
                return True
        return False


def _move(caret: int, goal: int, size: int) -> list[tuple[str, int, int]]:
    """Take the shortest verified path from the caret or either document boundary."""
    begin = min((caret, 0, size), key=lambda p: abs(p - goal) + (p != caret))
    moves = [] if begin == caret else [("ctrl+home" if not begin else "ctrl+end", begin, begin)]
    direction = 1 if goal >= begin else -1
    for pos in range(begin + direction, goal + direction, direction):
        moves.append(("right" if direction > 0 else "left", pos, pos))
    return moves


def _select(caret: int, start: int, end: int, size: int) -> list[tuple[str, int, int]]:
    forward = _move(caret, start, size)
    back = _move(caret, end, size)
    if end == size:
        forward.append(("ctrl+shift+end", start, end))
    else:
        forward.extend(("shift+right", start, p) for p in range(start + 1, end + 1))
    if start == 0:
        back.append(("ctrl+shift+home", start, end))
    else:
        back.extend(("shift+left", p, end) for p in range(end - 1, start - 1, -1))
    return min(forward, back, key=len)


def plan_edit(edit: NotepadEdit, state: NotepadRange, text: str, budget: int) -> list[EditStep]:
    """Describe each expected keyboard effect. The caller rechecks it after every action."""
    # Avoid aligning character offsets with native UTF-16 units when they
    # differ. Refuse mixed line endings or unsupported control characters.
    if (not text or len(text) != state.length or len(text) > SHORT_DOCUMENT_LIMIT
            or not text.isprintable() or any(ord(c) > 0xFFFF for c in text)):
        raise ValueError("edit_unsupported")
    start = text.find(edit.literal)
    if start < 0:
        raise ValueError("edit_missing")
    if text.rfind(edit.literal) != start:
        raise ValueError("edit_multiple")
    end = start + len(edit.literal)
    selected = state.start != state.end
    if selected and (state.start, state.end) != (start, end):
        raise ValueError("edit_selection")
    if edit.operation == "remove":
        moves = [] if selected else _select(state.start, start, end, len(text))
        final = Action("key", keys="delete")
        result, caret = text[:start] + text[end:], start
    elif edit.operation == "duplicate":
        moves = [("right", end, end)] if selected else _move(state.start, end, len(text))
        final = Action("type", text=edit.literal)
        result, caret = text[:end] + edit.literal + text[end:], end + len(edit.literal)
    else:
        raise ValueError("edit_unsupported")
    if len(result) > SHORT_DOCUMENT_LIMIT:
        raise ValueError("edit_unsupported")
    if len(moves) + 1 > budget:
        raise ValueError("edit_distance")
    steps = []
    for chord, left, right in moves:
        after = replace(state, start=left, end=right)
        steps.append(EditStep(Action("key", keys=chord), state, after, text, text))
        state = after
    if final.type == "type":
        state = state.with_verified_caption(text)
    after = replace(state, length=len(result), start=caret, end=caret)
    steps.append(EditStep(final, state, after, text, result))
    return steps
