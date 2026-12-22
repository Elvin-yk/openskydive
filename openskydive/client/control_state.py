"""Narrow state requests and local, identity-bound Windows readback."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from ..ui_elements import Control, ControlSnapshot

# Require a checkbox noun for "check" to exclude requests such as checking
# the weather. Do not guess what a compound command, ordinal or pronoun names.
_BREAK = r"(?:\s*[,;，；。.!！]\s*|\s+)"
_BOX = re.compile(
    r"(?:please\s+)?(?P<verb>check|uncheck)\s+(?:the\s+)?(?P<name>.+?)"
    rf"(?P<noun>\s+(?:check\s*)?box)?(?:{_BREAK}do not submit(?: the form)?)?[.!。！]?", re.I,
)
_BOX_ZH = re.compile(
    r"(?:请|帮我)?(?P<verb>取消勾选|勾选)(?P<name>.+?)(?:的?复选框)?"
    rf"(?:{_BREAK}?(?:不要|别)提交(?:表单)?)?[。！]?"
)
_SELECT = re.compile(
    r"(?:please\s+)?(?P<only>(?:only|just)\s+)?select\s+(?P<name>.+?)"
    rf"(?P<keep>{_BREAK}without opening(?: it)?)?[.!。！]?", re.I,
)
_SELECT_ZH = re.compile(
    r"(?:请|帮我)?(?P<only>只(?:需|要)?)?选中(?P<name>.+?)"
    rf"(?P<keep>{_BREAK}?(?:不要|别)打开)?[。！]?"
)
_CONSTRAINED_SPEECH = re.compile(
    r"(?:please\s+)?(?:(?:(?:only|just)\s+)?select.*\bwithout\s+opening\b|"
    r"(?:un)?check.*\b(?:do not|don't|never)\s+submit\b)|"
    r"(?:[请請]|[帮幫]我)?(?:[\u4e00-\u9fff]?[选選]中|[只指](?:要|需)?[选選][中重]|"
    r"(?:取消)?勾[选選].*(?:[别別]|不要)提交)", re.I,
)
_FOLLOWUP = re.compile(
    r"[,，。！？?！;；\n\r]|\b(?:and|or|then|also|except|instead|but|first|next|last|all|each|both|every|"
    r"before|after|submit|send|delete|without|unless|if|don't|not)\b|"
    r"然后|并且|接着|再|同时|以及|还有|或|全部|所有|每个|第[一二三四五六七八九十\d]|不要|别|提交|发送|删除", re.I,
)
_QUOTES = {'"': '"', "'": "'", "“": "”", "「": "」", "『": "』"}


def _name(value: str) -> str:
    # Do not remove punctuation, extensions, inner spaces or numeric suffixes.
    return unicodedata.normalize("NFC", value.strip()).casefold()


@dataclass(frozen=True)
class StateRequest:
    name: str = field(repr=False)
    pattern: str
    desired: int

    def matches_name(self, value: object) -> bool:
        return isinstance(value, str) and _name(value) == _name(self.name)

    def find(self, snapshot: ControlSnapshot) -> Control | None:
        """No proximity fallback, implicit taskbar target or partial inventory."""
        if snapshot.status != "ready" or snapshot.taskbar:
            return None
        matches = [c for c in snapshot.items if self.matches_name(c.name)
                   and c.pattern == self.pattern]
        if len(matches) != 1:
            return None
        item = matches[0]
        if (not item.runtime_id or not item.enabled or item.state not in (0, 1)
                or sum(c.runtime_id == item.runtime_id for c in snapshot.items) != 1):
            return None
        if self.pattern == "Toggle":
            return item if item.role == "CheckBox" else None
        return item if item.role in {"ListItem", "RadioButton", "TabItem"} else None

    def result(self, before: Control, effect: str) -> str:
        if before.pattern != self.pattern or before.state not in (0, 1) or not self.matches_name(before.name):
            return "unknown"
        if effect == "control_unchanged":
            return "matched" if before.state == self.desired else "mismatch"
        if self.pattern == "Toggle" and effect == "toggled":
            return "matched" if 1 - before.state == self.desired else "mismatch"
        if self.pattern == "SelectionItem" and effect == "selected" and self.desired == 1:
            return "matched"
        return "unknown"


def state_request(text: str) -> StateRequest | None:
    """Recognize a single explicit state. This can restrict input, never authorize it."""
    text = text.strip()
    if not text.isprintable() or len(text) > 240:
        return None
    if match := _BOX.fullmatch(text) or _BOX_ZH.fullmatch(text):
        verb = match["verb"].casefold()
        if verb == "check" and not match["noun"]:
            return None
        pattern, desired = "Toggle", int(verb in {"check", "勾选"})
    elif match := _SELECT.fullmatch(text) or _SELECT_ZH.fullmatch(text):
        name = match["name"].strip()
        if not (match["only"] or match["keep"] or name[:1] in _QUOTES or re.search(r"\.\w{1,12}$", name)):
            return None
        pattern, desired = "SelectionItem", 1
    else:
        return None
    name = match["name"].strip()
    if name[:1] in _QUOTES:
        if len(name) < 3 or name[-1] != _QUOTES[name[0]]:
            return None
        name = name[1:-1].strip()
    if (not name or len(name) > 120 or _FOLLOWUP.search(name)
            or _name(name) in {"this", "that", "it", "item", "them", "one", "this item", "这个", "它", "全部"}):
        return None
    return StateRequest(name, pattern, desired)


def unclear_spoken_control(text: str) -> bool:
    """Keep a damaged selection or no-submit clause out of unrestricted planning."""
    return bool(_CONSTRAINED_SPEECH.match(text) and state_request(text) is None)
