"""Parse a bounded final transcript before the first A observation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..actions import Action
from ..local_commands import single_argument
from .control_state import unclear_spoken_control

# Legacy document-entry regexes retained here for benchmarks and parser tests
# after TaskScope was slimmed on the live runtime path (D175).
_NOTEPAD = r"(?:the\s+)?(?:current|active)\s+notepad\s+document"
_NOTEPAD_ZH = r"记事本(?:的)?(?:当前|活动)文档"
_POLITE_ZH = r"(?:(?:呃+|嗯+)[，, ]*)?(?:(?:请|麻烦|帮我)\s*)?"
_ENTRY_VERB_ZH = r"(?:输入(?!法|框|栏|区|设备|模式|设置|源)|键入|写入)"
_NOTEPAD_INSERT = (
    rf"{_POLITE_ZH}(?:在\s*)?(?:{_NOTEPAD_ZH}(?:里面|中|内|里)?|记事本\s*(?:里面|中|内|里))"
    rf"\s*[,，]?\s*{_ENTRY_VERB_ZH}\s*[:：,，]?\s*"
)
NOTEPAD_ENTRY = re.compile(_NOTEPAD_INSERT)
BARE_ENTRY = re.compile(
    rf"(?:{_POLITE_ZH}{_ENTRY_VERB_ZH}\s*[:：,，]?\s*|(?:please\s+)?type(?:\s+exactly)?(?:\s+|\s*:\s*))"
    r"(?P<value>.*)", re.I,
)
_NAMED_ENTRY = re.compile(
    rf"{_POLITE_ZH}在(?P<editor>[^，。！？；\n]{{1,60}}?)(?:里面|中|内|里)\s*[,，]?\s*{_ENTRY_VERB_ZH}"
)
_SPOKEN_PREFIX = r"(?:(?:呃+|嗯+)[，, ]*)?(?:(?:[请請]|麻[烦煩]|[帮幫]我)\s*)?"
NAMED_DOCUMENT_EDIT = re.compile(
    rf"{_SPOKEN_PREFIX}[在把将將](?P<editor>[^，。！？；\r\n]{{0,40}}?)(?:的)?(?:活[动動]|[当當]前)文[\u4e00-\u9fff]"
    r"(?:的)?(?:[\u4e00-\u9fff]{0,2}(?:追加|添加|[写寫]入)|(?:全部|所有)(?:[内內]容|文字|文本)替[换換])"
)
UNBOUND_SPOKEN_ENTRY = re.compile(
    rf"{_SPOKEN_PREFIX}(?:(?:在(?P<editor>[^，。！？；\r\n]{{1,60}}?)|[记記]事本)(?:[里裏裡]面?|中|[内內])\s*[,，]?\s*)?"
    r"(?:輸入(?!法|框|欄|區|設備|模式|設置|源)|鍵入|寫入)"
)


def conflicting_notepad_entry(text: str) -> bool:
    """A destination named in speech cannot be inferred from the active editor."""
    if match := NAMED_DOCUMENT_EDIT.match(text):
        return match["editor"] not in {"记事本", "記事本"}
    return bool(_NAMED_ENTRY.match(text) and not NOTEPAD_ENTRY.match(text))


def spoken_editor_span(text: str) -> list[int] | None:
    """Select a rejected destination for manual editing, without inferring a replacement."""
    if not text.isprintable() or len(text) > 400 or NOTEPAD_ENTRY.match(text):
        return None
    match = NAMED_DOCUMENT_EDIT.match(text) or _NAMED_ENTRY.match(text) or UNBOUND_SPOKEN_ENTRY.match(text)
    name = (match["editor"] or "").strip() if match else ""
    if not name or name in {"记事本", "記事本"} or text.find(name) != text.rfind(name):
        return None
    start = text.index(name)
    return [start, start + len(name)]


_DOCUMENT_EDIT = (
    ("insert", re.compile(rf"(?:please\s+)?in\s+{_NOTEPAD}\s*,\s*(?:type|enter|write)\s+(.+)", re.I)),
    ("insert", re.compile(_NOTEPAD_INSERT + r"(.+)")),
    ("append", re.compile(rf"(?:please\s+)?append\s+(.+?)\s+to\s+(?:the\s+end\s+of\s+)?{_NOTEPAD}[.]?", re.I)),
    ("append", re.compile(rf"(?:请)?在{_NOTEPAD_ZH}(?:的)?(?:末尾|结尾)(?:追加|添加|写入)\s*[:：]?\s*(.+)")),
    ("replace", re.compile(rf"(?:please\s+)?replace\s+all\s+(?:the\s+)?text\s+in\s+{_NOTEPAD}\s+with\s+(.+)", re.I)),
    ("replace", re.compile(rf"(?:请)?(?:将|把){_NOTEPAD_ZH}(?:的)?(?:全部|所有)(?:内容|文字|文本)替换(?:成|为)\s*(.+)")),
)


def document_edit(text: str) -> tuple[str, str]:
    """A single explicit operation on the current document, never a launch or search."""
    if not text.isprintable() or len(text) > 400:
        return "", ""
    for operation, pattern in _DOCUMENT_EDIT:
        if match := pattern.fullmatch(text.strip()):
            raw = match[1].strip()
            if NOTEPAD_ENTRY.match(text.strip()) and not raw.strip("，,。.!！?？:：… "):
                return "", ""
            # The full stop after a quoted value or a replacement sentence
            # closes the command. A period inside quotes stays in the value.
            if (raw.startswith(('"', "'", "“")) or operation == "replace") and raw.endswith((".", "。")):
                raw = raw[:-1].rstrip()
            literal = single_argument(raw)
            if literal and len(literal) <= 256:
                return operation, literal
    return "", ""

# Recognizers may omit a comma, join "currentNotepad", or attach the first
# capitalized word to "type". Accept only those joins at known boundaries.
_DOCUMENT = r"(?:the\s+)?(?:current|active)(?:\s+|(?=(?-i:Notepad)\b))notepad\s+document"
_TYPE = r"(?:\s*[,，]\s*|\s+)(?:type(?:\s+exactly)?|write|enter)(?:\s*[:：]\s*|\s+|(?=(?-i:[A-Z])))"
_PREFIX = r"(?:please\s+)?"
_INSERT = re.compile(rf"{_PREFIX}in\s+{_DOCUMENT}{_TYPE}(?P<value>.+)", re.I)
_APPEND = re.compile(
    rf"{_PREFIX}append\s+(?P<value>.+?)\s+to\s+(?:the\s+end\s+of\s+)?{_DOCUMENT}[.!]?", re.I,
)
_REPLACE = re.compile(
    rf"{_PREFIX}replace\s+all\s+(?:the\s+)?text\s+in\s+{_DOCUMENT}\s+with\s+(?P<value>.+)", re.I,
)
_DOCUMENT_LIKE = re.compile(
    rf"{_PREFIX}(?:(?:append\s+[^\r\n]{{0,360}}?\bto\s+(?:the\s+end\s+of\s+)?|"
    r"replace\s+all\s+(?:the\s+)?text\s+in\s+)(?:the\s+)?(?:current|active)[\w -]{0,60}?\s+document\b|"
    r"append\s+[^\r\n]{0,360}?\bto\s+[^\r\n]{0,45}?note[\w-]*\s+document\b|"
    rf"an?\s+[^\r\n?!]{{1,360}}?\s+to\s+(?:the\s+end\s+of\s+)?{_DOCUMENT}[.!]?$|"
    rf"(?:in|replace\s+.{{0,36}}?\btext\s+in)\s+(?:the\s+)?(?:[\w-]{{1,12}}\s*)?note[\w-]*\s+document"
    rf"(?:\s+with\b|{_TYPE}|[,， ]+type[a-z]{{1,2}}\s+))", re.I,
)
_CHINESE_EDIT = re.compile(r"^(?:请)?(?:在|把|将)记事本")
_FRAGMENT = re.compile(
    r"(?:(?:呃+|嗯+|啊+)[，, ]*)?(?:(?:请|麻烦|帮我)\s*)?"
    r"(?:点|点击|点一下|双击|打开|选中|按下|在[^，。！？, ]{0,2}|(?:删|除|输|入|写)\s*\d+|"
    r"(?:无法|未能)(?:确认|识别|核对)(?:输入|目标)?(?:位置|窗口|控件|内容)|"
    r"(?:please\s+)?(?:click|open|select|press|type|in the))", re.I,
)
_COPY_UNSPECIFIED = re.compile(
    r"(?:(?:呃+|嗯+)[，, ]*)?(?:(?:请|帮我|麻烦)\s*)?(?:把|将)?"
    r"(?:复制)?(?:记事本(?:里面|中|里|内)?的?)?(?:这里的?|这些|这个|这段|这行|全部|所有)?"
    r"(?:文字|文本|内容|字)?(?:复制(?:一下)?)?[，, ]*(?:然后|并且|再|并)粘贴(?:一下|一次|一遍)?"
)
_CHINESE_COMMAND = {
    "insert": "在记事本当前文档中输入",
    "append": "在记事本当前文档末尾追加",
    "replace": "把记事本当前文档的全部内容替换为",
}
_NO_SUBMIT = r"(?:do not|don't|never) submit(?: the form)?"
_FORM_CONSTRAINT = re.compile(
    rf"(?:(?:please\s+)?{_NO_SUBMIT}|(?:[请請])?(?:不要|[别別])提交(?:表[单單])?)", re.I,
)
_FORM_ENTRY = re.compile(rf"(?:please\s+)?{_NO_SUBMIT}[.!;,]?\s+in\b", re.I)
_FIELD_KIND = r"(?:(?:text\s+)?field|text\s*box|(?:text\s+)?input)"
_FIELD_NAME = rf"{_PREFIX}in\s+(?:the\s+)?(?P<label>[\w][\w -]{{0,59}}?)\s+{_FIELD_KIND}"
_FIELD = re.compile(rf"(?:{_NO_SUBMIT}[.!;,]?\s+)?{_FIELD_NAME}{_TYPE}(?P<value>.+)", re.I)
_FIELD_ATTEMPT = re.compile(rf"{_PREFIX}in\s+.+?\s+{_FIELD_KIND}\b[\s,，]+(?:type|write|enter)", re.I)
_PENDING_FIELD = re.compile(
    rf"(?P<constraint>{_NO_SUBMIT})[.!;,]?\s+{_FIELD_NAME}[\s,，]+(?:type(?:\s+exactly)?|write|enter)[:：]?", re.I,
)
_PASSIVE_CHECK = re.compile(r"(?:checked|unchecked)\s+[\w][\w -]{0,59}", re.I)
_DOUBLED_END = re.compile(r"([a-z]{3,12})\1\b", re.I)
_UNSAFE_LABEL = re.compile(
    r"\b(?:and|then|or|if|both|all|password|passcode|pin|secret|token|submit|click|press|delete|send|not)\b", re.I,
)
_FOLLOWUP = re.compile(
    r"\b(?:submit|send|press|click|save|delete|launch|execute|run|instead|actually|wait|cancel|"
    r"stop|do not|don't|never|scratch that|i mean|make that)\b|[。！？!?;；]\s*\S", re.I,
)
_STYLE = re.compile(
    r"in\s+(?P<style>sentence|title|upper|lower)\s*case(?:\s*:\s*|\s+)(?P<words>[a-z]+(?: [a-z]+){0,19}[.!?]?)",
    re.I | re.ASCII,
)
_CHECK = re.compile(
    r"(?:please )?(?:check (?:the )?[\w][\w -]{0,59} (?:box|checkbox)|uncheck (?:the )?[\w][\w -]{0,59})",
    re.I,
)


def named_field_intent(text: str) -> bool:
    """Detect attempted field entries, including unsafe names and broken clauses."""
    text = text.strip()
    return bool(_FORM_ENTRY.match(text) or _FIELD_ATTEMPT.match(text))


def speech_handoff(text: str) -> str:
    """Detect an incomplete request without turning a fragment into an instruction."""
    value = text.strip().rstrip("。.!！?？…").strip()
    if (_FRAGMENT.fullmatch(value) or _PASSIVE_CHECK.fullmatch(value) or _PENDING_FIELD.fullmatch(value)
            or _FORM_CONSTRAINT.fullmatch(value.rstrip(",，;；"))):
        return "speech_fragment"
    if _FORM_ENTRY.match(text.strip()) and not _FIELD.fullmatch(text.strip()):
        return "speech_target"
    if unclear_spoken_control(text.strip()):
        return "speech_target"
    if ("复制" in value and _COPY_UNSPECIFIED.fullmatch(value)) or re.fullmatch(
        r"(?:please )?copy(?: (?:this|the|all|that))?(?: text)?[ ,]*(?:and |then )?paste(?: it)?", value, re.I,
    ):
        return "edit_needs_phrase"
    return ""


def bare_notepad_dictation(text: str) -> Dictation | None:
    """Only after verifying the current application. Require a review even for bare numbers."""
    match = BARE_ENTRY.fullmatch(text.strip())
    if not match:
        return None
    raw = match["value"].strip()
    if not raw.strip("，,。.!！?？:：… "):
        raise ValueError("A text value is missing.")
    literal = single_argument(raw[:-1] if raw.startswith(('"', "'", "“")) and raw.endswith((".", "。")) else raw)
    if (not valid_dictation(literal) or _FOLLOWUP.search(literal)
            or re.search(r"不对|改成|算了|停止|取消|按回车|提交|发送|删掉|删除", literal)):
        raise ValueError("Give one value without an additional operation.")
    return Dictation("insert", literal, True, chinese=not text.lstrip().lower().startswith(("type", "please")))


def _entry_prefix(value: str) -> re.Match[str] | None:
    """Allow a short unknown lead only to detect and reject a possible fragment."""
    prefix = NOTEPAD_ENTRY.match(value)
    if prefix or len(value) > 400:
        return prefix
    prefix = NOTEPAD_ENTRY.search(value, 1)
    if prefix and prefix.start() <= 8:
        return prefix
    return None


def incomplete_entry(text: str) -> bool:
    """Only a Notepad command prefix with no printable payload can defer an endpoint."""
    value = text.strip()
    prefix = _entry_prefix(value)
    return bool(prefix and not value[prefix.end():].strip("，,。.!！?？:：… "))


def completes_entry(text: str) -> bool:
    """A held prefix cannot become a different task or a second operation."""
    if not NOTEPAD_ENTRY.match(text.strip()) or incomplete_entry(text):
        return False
    try:
        parse_dictation(text)
    except ValueError:
        return False
    return document_edit(text)[0] == "insert"


def form_clause(text: str) -> str:
    """A partial may defer an idle endpoint, never supply the final text."""
    value = text.strip().rstrip(".,;!?").casefold()
    if re.fullmatch(_NO_SUBMIT, value):
        return value
    if _PASSIVE_CHECK.fullmatch(value):
        return value
    if (field := _PENDING_FIELD.fullmatch(value)) and not _UNSAFE_LABEL.search(field["label"]):
        return value
    if _CHECK.fullmatch(value) and not _UNSAFE_LABEL.search(value) and not _FOLLOWUP.search(value):
        return value
    return ""


def pending_field_after(prefix: str, partial: str) -> str:
    """Only the same no-submit instruction can be held again at an empty field verb."""
    value = form_clause(partial)
    field = _PENDING_FIELD.fullmatch(value)
    return value if field and field["constraint"] == prefix else ""


def pending_field(prefix: str) -> bool:
    return bool(_PENDING_FIELD.fullmatch(prefix))


def repeated_form_suffix(prefix: str, final: str) -> bool:
    """Allow a new acoustic decode, never emit the string used to check the disagreement."""
    if not _CHECK.fullmatch(prefix) or len(final) > 200:
        return False
    for match in _DOUBLED_END.finditer(final):
        if preserves_form_clause(prefix, final[:match.start()] + final[match.end(1):]):
            return True
    return False


def preserves_form_clause(prefix: str, final: str) -> bool:
    """After a longer pause, accept just one form goal with its no-submit constraint."""
    if _PASSIVE_CHECK.fullmatch(prefix):
        return False
    if field := _PENDING_FIELD.fullmatch(prefix):
        if not re.match(re.escape(field["constraint"]) + r"[.!;,]?\s+", final, re.I):
            return False
        try:
            draft = parse_dictation(final)
        except ValueError:
            return False
        return bool(draft and draft.review and draft.label.casefold() == field["label"].casefold())
    first = re.match(re.escape(prefix) + r"[.!;,]?\s+", final, re.I)
    if not first:
        return False
    rest = final[first.end():]
    if _CHECK.fullmatch(prefix):
        return bool(re.fullmatch(_NO_SUBMIT + r"[.!]?", rest, re.I))
    if _CHECK.fullmatch(rest.rstrip(".!")):
        return bool(form_clause(rest))
    try:
        draft = parse_dictation(rest)
    except ValueError:
        return False
    return bool(draft and draft.label and _FIELD.fullmatch(final))


def valid_dictation(text: object) -> bool:
    """Keep edited text inside one quoted, printable argument."""
    return (isinstance(text, str) and 0 < len(text) <= 256 and text.isprintable()
            and text.strip() == text and '"' not in text)


@dataclass(frozen=True, repr=False)
class Dictation:
    operation: str
    text: str
    review: bool
    label: str = ""
    chinese: bool = False

    @property
    def destination(self) -> str:
        if self.label:
            return f'Field "{self.label}"'
        if self.operation == "append":
            return "End of current Notepad document"
        return "Current Notepad document"

    def command(self, value: str) -> str:
        """Only the value is editable. The target and operation are fixed."""
        if not valid_dictation(value):
            raise ValueError("Expected one printable text value.")
        if self.label:
            return f'Do not submit the form. In the {self.label} field, type "{value}"'
        if self.chinese:
            return f'{_CHINESE_COMMAND[self.operation]}"{value}"'
        if self.operation == "replace":
            return f'Replace all text in the current Notepad document with "{value}"'
        if self.operation == "append":
            return f'Append "{value}" to the end of the current Notepad document'
        return f'In the current Notepad document, type "{value}"'

    def permits(self, action: Action, *, prepared: bool) -> bool:
        """Constrain proposed real inputs independently of the model's interpretation."""
        if self.label and not prepared:
            label = (action.label or "").strip()
            return (action.single_left_click
                    and bool(re.fullmatch(re.escape(self.label) + rf"(?:\s+{_FIELD_KIND})?", label, re.I)))
        if self.operation in {"replace", "append"} and not prepared:
            key = "ctrl+a" if self.operation == "replace" else "ctrl+end"
            return (action.type == "key" and (action.keys or "").casefold().replace(" ", "") == key
                    and not action.hold_ms)
        return action.type == "type" and action.text == self.text


def parse_dictation(transcript: str) -> Dictation | None:
    """Return a reviewable draft, reject a mixed request, or ignore an unrelated command."""
    text = transcript.strip()
    entry = _entry_prefix(text)
    if entry and entry.start():
        raise ValueError("Unclear start of a Notepad instruction. Repeat one complete command.")
    change = NAMED_DOCUMENT_EDIT.match(text) or UNBOUND_SPOKEN_ENTRY.match(text)
    if entry or change or _CHINESE_EDIT.match(text):
        operation, value = document_edit(text)
        if not operation:
            if entry or change:
                raise ValueError("Repeat the Notepad instruction with one complete value.")
            return None
        # The shared grammar removes command punctuation for replacement.
        # Preserve it in the draft and leave explicitly quoted text alone.
        if operation == "replace" and text.endswith((".", "。")):
            value += text[-1]
        if not text.endswith(value):
            return None
        if (not valid_dictation(value) or _FOLLOWUP.search(value)
                or re.search(r"不对|改成|算了|停止|取消|按回车|提交|发送|删掉|删除|[。！？.?!]\s*[\u4e00-\u9fff]", value)):
            raise ValueError("Dictate one value without follow-up actions or use the keyboard.")
        if not re.search(r"[\dA-Za-z]|[。！？.?!]$", value):
            return None
        return Dictation(operation, value, True, chinese=True)
    if len(text) > 1024 or not text.isprintable():
        if _DOCUMENT_LIKE.match(text) or _FIELD.match(text):
            raise ValueError("Repeat one short instruction or use the keyboard.")
        return None
    if match := _INSERT.fullmatch(text):
        operation = "insert"
    elif match := _APPEND.fullmatch(text):
        operation = "append"
    elif match := _REPLACE.fullmatch(text):
        operation = "replace"
    elif match := _FIELD.fullmatch(text):
        operation = "field"
    elif _DOCUMENT_LIKE.match(text):
        raise ValueError("Could not identify the document or edit. Repeat the instruction or use the keyboard.")
    else:
        return None
    label = (match.groupdict().get("label") or "").strip()
    if _UNSAFE_LABEL.search(label):
        raise ValueError("Choose one non-sensitive field and repeat the instruction.")
    raw = match["value"].strip()
    quoted = raw.startswith(('"', "'", "“"))
    if quoted and raw.endswith((".", "。")):
        raw = raw[:-1].rstrip()
    value = single_argument(raw)
    if not valid_dictation(value) or (not quoted and _FOLLOWUP.search(value)):
        raise ValueError("Dictate one value without follow-up actions or use the keyboard.")
    joined = not text[match.start("value") - 1].isspace() and text[match.start("value") - 1] not in ":："
    joined |= bool(re.search(r"(?:current|active)notepad\b", text[:match.start("value")], re.I))
    review = joined or not quoted
    if not quoted and operation != "replace" and (style := _STYLE.fullmatch(value)):
        words = style["words"]
        transform = {"sentence": str.capitalize, "title": str.title, "upper": str.upper, "lower": str.lower}
        value = transform[style["style"].lower()](words)
        # A correct style does not verify that the recognizer heard each word.
        review = True
    elif not quoted and operation == "replace" and not joined and not value.islower():
        # A delimited replacement already has a mandatory pre-selection review.
        # Follow the existing command grammar for the sentence-ending full stop.
        return None
    return Dictation(operation, value, review, label)


def reviewable_notepad_draft(text: str, span: list[int]) -> bool:
    """Check whether an explicit editor choice would preserve a mandatory value review."""
    start, end = span
    candidate = text[:start] + "记事本" + text[end:]
    try:
        draft = parse_dictation(candidate)
    except ValueError:
        return False
    return bool(draft and draft.chinese and draft.review and not draft.label)
