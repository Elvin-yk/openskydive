"""Local editor checks. The native selection probe never requests document text."""

from __future__ import annotations

import ctypes
import re
import time
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from ..ui_elements import EditorFocus, WindowId


_MAX_UNITS = 4096
_MAX_INSERTION = 256
SHORT_DOCUMENT_LIMIT = 512
_EMPTY_NOTEPAD = re.compile(r"(?:untitled|无标题|未命名)(?:[- ]\d+)?( [-–—] (?:notepad|记事本))", re.I)
_AUXILIARY = re.compile(
    r"\b(search|find|replace|terminal|command|filter|go to|file name|address|password)"
    r"(?:box|input|edit|field|bar|what)?\b"
    r"|搜索|查找|替换|终端|命令|筛选|转到|文件名|地址|密码", re.I,
)


@dataclass(frozen=True)
class NotepadRange:
    """Local evidence for one bounded operation. Never serialize positions or titles."""

    window: WindowId
    handle: int
    title: str = field(repr=False)
    length: int
    start: int
    end: int
    dirty: bool = field(default=False, compare=False, repr=False)
    first_line_caption: bool = field(default=False, compare=False, repr=False)

    def with_verified_caption(self, text: str) -> NotepadRange:
        """Pin a dirty auto-title only after the approved single-line readback."""
        if (self.dirty and self.length == len(text) and self.start == self.end
                and self.title in {text + " - Notepad", text + " - 记事本"}):
            return replace(self, first_line_caption=True)
        return self

    def allows_caption(self, title: str, sent: str) -> bool:
        """Allow only known first-line changes. The caption may lag the native caret."""
        if title.removeprefix("*") == self.title:
            return True
        if self.first_line_caption and title.startswith("*"):
            left, right = "*" + self.title[:self.start], self.title[self.end:]
            if title.startswith(left) and title.endswith(right) and len(title) > len(left) + len(right):
                return sent.startswith(title[len(left):-len(right)])
            return False
        match = _EMPTY_NOTEPAD.fullmatch(self.title)
        if self.length or not match or not title.startswith("*") or not title.endswith(match[1]):
            return False
        prefix = title[1:-len(match[1])]
        return bool(prefix and sent.startswith(prefix))

    def accepts_insertion(self, observed: NotepadRange | None, sent: str) -> bool:
        if not observed:
            return False
        caption = ("*" if observed.dirty else "") + observed.title
        return (self.allows_caption(caption, sent)
                and replace(observed, title=self.title) == self.inserted(sent))

    def prepared(self, key: str) -> NotepadRange:
        if key == "ctrl+a":
            return replace(self, start=0, end=self.length)
        if key == "ctrl+end":
            return replace(self, start=self.length, end=self.length)
        raise ValueError("Unsupported preparation")

    def inserted(self, literal: str) -> NotepadRange:
        units = len(literal.encode("utf-16-le")) // 2
        return replace(self, length=self.length - (self.end - self.start) + units,
                       start=self.start + units, end=self.start + units)


def notepad_range(user32: Any, window: WindowId, handle: int, title: str) -> NotepadRange | None:
    """Query only the size and offsets of the focused native document, with bounded waits."""
    hwnd = ctypes.c_void_p(handle)
    name = ctypes.create_unicode_buffer(64)
    user32.GetClassNameW(hwnd, name, len(name))
    # Exclude auxiliary Edit boxes and unsupported editor hosts.
    if (not title or name.value not in {"RichEditD2DPT", "RICHEDIT50W"}
            or not user32.IsWindowVisible(hwnd) or not user32.IsWindowEnabled(hwnd)
            or user32.GetWindowLongW(hwnd, -16) & (0x20 | 0x800)):  # ES_PASSWORD | ES_READONLY
        return None
    classic = name.value == "RICHEDIT50W"
    deadline = time.monotonic() + .1

    def send(message, first=None, last=None):
        result = ctypes.c_size_t()
        remaining = min(100, int((deadline - time.monotonic()) * 1000))
        if remaining < 1 or not user32.SendMessageTimeoutW(
            hwnd, message, first, last, 2, remaining, ctypes.byref(result),
        ):
            return None
        return result.value

    def sample():
        serialized = send(0x000E)  # WM_GETTEXTLENGTH
        if serialized is None or serialized > _MAX_UNITS:
            return None
        start, end = ctypes.c_uint32(0xFFFFFFFF), ctypes.c_uint32(0xFFFFFFFF)
        if (send(0x00B0, ctypes.byref(start), ctypes.byref(end)) is None  # EM_GETSEL
                or not 0 <= start.value <= end.value <= serialized + int(classic)):
            return None
        if not classic:
            return serialized, start.value, end.value

        # RichEdit can serialize CRLF as two units but count the break as
        # one caret position. A wrapped line need not contain any break.
        lines = send(0x00BA)  # EM_GETLINECOUNT
        if lines is None or not 1 <= lines <= serialized + 1:
            return None
        offset = send(0x00BB, lines - 1)  # EM_LINEINDEX
        if offset is None or not lines - 1 <= offset <= serialized:
            return None
        tail = send(0x00C1, offset)  # EM_LINELENGTH
        if tail is None or not 0 <= serialized - (offset + tail) < lines:
            return None
        length = offset + tail
        # Only a complete selection can include the terminal paragraph.
        terminal = length > 0 and start.value == 0 and end.value == length + 1
        if not terminal and end.value > length:
            return None
        return length, start.value, min(end.value, length), serialized, lines, offset, end.value

    observed = sample()
    if observed is None or (classic and observed != sample()) or time.monotonic() >= deadline:
        return None
    return NotepadRange(window, handle, title.removeprefix("*"), *observed[:3],
                        dirty=title.startswith("*"))


def short_document_text(user32: Any, selection: NotepadRange) -> str | None:
    """Read an explicitly approved short document. The caller pins the native range on both sides."""
    if not 0 <= selection.length <= SHORT_DOCUMENT_LIMIT:
        return None
    buffer = ctypes.create_unicode_buffer(selection.length + 2)
    copied = ctypes.c_size_t()
    # WM_GETTEXT is marshalled by Windows. Leave space to detect a growing
    # document. A partial, timed-out or differently counted result is unusable.
    if (not user32.SendMessageTimeoutW(ctypes.c_void_p(selection.handle), 0x000D, len(buffer), buffer,
                                       2, 100, ctypes.byref(copied))
            or copied.value != selection.length):
        return None
    try:
        text = buffer.value
        if len(text.encode("utf-16-le")) // 2 != selection.length:
            return None
    except (ValueError, UnicodeError):
        return None
    return text


def caret_extent(u: Any, caret: Any) -> tuple[int, int] | None:
    """Measure both sides without fetching document text or moving the actual caret."""
    span = caret.Clone()
    left = -span.MoveEndpointByUnit(u.TextPatternRangeEndpoint_Start, u.TextUnit_Character, -(_MAX_UNITS + 1))
    right = span.MoveEndpointByUnit(u.TextPatternRangeEndpoint_End, u.TextUnit_Character, _MAX_UNITS + 1)
    if 0 <= left <= _MAX_UNITS and 0 <= right <= _MAX_UNITS:
        return left, right
    return None


def compare_insertion(u: Any, caret: Any, before: EditorFocus, after: EditorFocus,
                      expected: str) -> str:
    """Read only a newly inserted range. A pre-existing suffix cannot count as a write."""
    if (not expected or len(expected) > _MAX_INSERTION or not expected.isprintable()
            or before.extent is None or after.extent is None
            or not before.runtime_id or before.runtime_id != after.runtime_id or before.handle != after.handle):
        return "unknown"
    # UIA character units can differ from code points for surrogate pairs and
    # combining sequences. Do not infer a mismatch from such a length alone.
    left, right = before.extent
    length = len(expected)
    if after.extent != (left + length, right):
        variable_units = any(ord(c) > 0xFFFF or unicodedata.category(c).startswith("M") for c in expected)
        return "unknown" if variable_units else "mismatch"
    span = caret.Clone()
    moved = span.MoveEndpointByUnit(u.TextPatternRangeEndpoint_Start, u.TextUnit_Character, -length)
    if moved != -length:
        return "unknown"
    limit = len(expected.encode("utf-16-le")) // 2
    text = span.GetText(limit + 1)
    if text is None:
        return "unknown"
    return "matched" if text == expected else "mismatch"


def inspect_focus(client: Any, window: WindowId, handle: int, valid: Callable[[], bool],
                  before: EditorFocus | None = None, expected: str = "", *,
                  replace_all: bool = False) -> tuple[EditorFocus, str] | None:
    """Return no evidence on a contradiction. Never return a node, label or text."""
    api, u = client.api, client.u
    node = api.GetFocusedElement()
    if (not node or node.CurrentProcessId != window[1] or not node.CurrentHasKeyboardFocus
            or node.CurrentIsPassword or not node.CurrentIsEnabled or node.CurrentIsOffscreen):
        return None
    identity = tuple(node.GetRuntimeId() or ())
    if not identity or (before and (before.runtime_id != identity or before.handle != handle)):
        return None
    focus = EditorFocus(handle, identity)
    kind = node.CurrentControlType
    if _AUXILIARY.search(node.CurrentName or "") or _AUXILIARY.search(node.CurrentAutomationId or ""):
        return None
    if kind in {u.UIA_CustomControlTypeId, u.UIA_PaneControlTypeId, u.UIA_WindowControlTypeId}:
        # Custom-rendered editors may expose only the host. Keep the pin but
        # never read the host's text or assume that the write succeeded.
        return focus, "unknown"
    if kind not in {u.UIA_EditControlTypeId, u.UIA_DocumentControlTypeId}:
        return None
    prop = node.GetCurrentPropertyValue
    if not valid():
        return None
    if prop(u.UIA_IsValuePatternAvailablePropertyId) and prop(u.UIA_ValueIsReadOnlyPropertyId):
        return None
    if not prop(u.UIA_IsTextPatternAvailablePropertyId):
        return focus, "unknown"
    pattern = node.GetCurrentPattern(u.UIA_TextPatternId).QueryInterface(u.IUIAutomationTextPattern)
    selection = pattern.GetSelection()
    if not selection or selection.Length == 0:
        return focus, "unknown"
    if selection.Length != 1:
        return None
    caret = selection.GetElement(0)
    if replace_all:
        whole = pattern.DocumentRange
        if any(caret.CompareEndpoints(edge, whole, edge) != 0
               for edge in (u.TextPatternRangeEndpoint_Start, u.TextPatternRangeEndpoint_End)):
            return None
    elif caret.CompareEndpoints(u.TextPatternRangeEndpoint_Start, caret, u.TextPatternRangeEndpoint_End) != 0:
        return None  # A plain entry must not overwrite selected text.
    if caret.GetAttributeValue(u.UIA_IsReadOnlyAttributeId) is True:
        return None
    focus = EditorFocus(handle, identity, (0, 0) if replace_all else caret_extent(u, caret))
    if not valid() or not node.CurrentHasKeyboardFocus or node.CurrentIsPassword:
        return None
    verdict = compare_insertion(u, caret, before, focus, expected) if before else "unknown"
    return (focus, verdict) if valid() and node.CurrentHasKeyboardFocus else None
