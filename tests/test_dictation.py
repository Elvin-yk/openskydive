"""Final-transcript grammar and guard tests with no recognizer or desktop."""

import pytest

from openskydive.actions import Action
from openskydive.client.dictation import (
    bare_notepad_dictation, completes_entry, conflicting_notepad_entry, document_edit,
    form_clause, incomplete_entry, parse_dictation,
    pending_field_after, preserves_form_clause, repeated_form_suffix, speech_handoff,
    spoken_editor_span, valid_dictation,
)
from openskydive.client.scope import TaskScope


@pytest.mark.parametrize("text,name", [
    ("在计时本里输入,周三。", "计时本"), ("请在便笺中输入蓝天。", "便笺"),
    ("在技師本裡面輸入任務已完成。", "技師本"), ("在📔草稿本中輸入,明天開會。", "📔草稿本"),
    ("把計時本當前文檔的所有文字替換成周五件。", "計時本"), ("呃，将草稿活动文档全部内容替换为周三。", "草稿"),
    ("在便签里输入便签。", ""), ("在记事本当前文档中输入明天。", ""), ("在記事本裡面輸入週三。", ""),
    ("在记事本里输入明天。", ""), ("在当前文档末尾添加文字。", ""), ("輸入文字", ""),
    ("在草稿里输入\n新内容。", ""), ("在草稿里输入" + "a" * 400, ""),
])
def test_spoken_editor_hint_only_selects_an_unambiguous_original_substring(text, name):
    span = spoken_editor_span(text)
    if name:
        assert text[slice(*span)] == name
    else:
        assert span is None


@pytest.mark.parametrize("phrase,expected", [
    ("请输入 0087。", "0087。"), ("嗯，写入“周六，下午。”", "周六，下午。"),
    ('type: "Hello, World!"', "Hello, World!"), ('Please type exactly "森 林".', "森 林"),
    ("输入法设置", None), ("the type field", None), ("press 4", None),
])
def test_bare_notepad_entry_preserves_punctuation_for_review(phrase, expected):
    draft = bare_notepad_dictation(phrase)
    if expected is None:
        assert draft is None
    else:
        assert draft.review and draft.text == expected
        scope = TaskScope().restrict(draft.command(expected))
        assert not scope.read_only
        assert document_edit(draft.command(expected)) == ("insert", expected)


@pytest.mark.parametrize("phrase", ["输入。", 'Type "blue" and press enter', "键入星期天，改成周三", "type confirm and send"])
def test_bare_notepad_entry_cannot_mix_actions(phrase):
    with pytest.raises(ValueError):
        bare_notepad_dictation(phrase)


@pytest.mark.parametrize("phrase", ["复制", "粘贴", "按下空格", "在记事本里输入春天", "copy the name into the box",
                                    "把记事本里的春风再复制一遍", "Select all", "点一下菜单"])
def test_fragments_do_not_hide_complete_shortcuts(phrase):
    assert speech_handoff(phrase) == ""


@pytest.mark.parametrize("command", ["do not submit", "Don't submit the form.", "Never submit!",
                                     "Please do not submit.", "不要提交。", "别提交表单。", "請不要提交表單！"])
def test_standalone_form_restriction_can_never_become_an_operation(command):
    assert speech_handoff(command) == "speech_fragment"


def test_field_after_a_constraint_needs_a_single_valid_operation():
    assert speech_handoff("Do not submit. In the city field, Taipong Kong.") == "speech_target"
    assert speech_handoff("Don't submit the form. In the input, then press Enter.") == "speech_target"
    for command in ("Do not submit. In the city field, type Hong Kong.",
                    "In the message field, type do not submit.", "Check daily news box. Do not submit."):
        assert not speech_handoff(command)


@pytest.mark.parametrize("raw,op,label,value,review", [
    ("in the current notepad document type hello world", "insert", "", "hello world", True),
    ("In the currentNotepad document, typeHello World.", "insert", "", "Hello World.", True),
    ("In the currentNotepad document, typeIoT", "insert", "", "IoT", True),
    ("In the active Notepad document, write 'Product ID'.", "insert", "", "Product ID", False),
    ('In the current Notepad document, type "in title case river stone"', "insert", "",
     "in title case river stone", False),
    ("replace all text in the current notepad document with draft two", "replace", "", "draft two", True),
    ("Replace all text in the currentNotepad document with readyy for review.", "replace", "",
     "readyy for review.", True),
    ("Do not submit the form in the display name field type sky team", "field", "display name", "sky team", True),
    ("Do not submit. In Project name field type in title case north bay", "field", "Project name", "North Bay", True),
    ("In the team text box, type in lower case Mixed CASE", "field", "team", "mixed case", True),
    ("In the team text field type Green Valley", "field", "team", "Green Valley", True),
    ("In the code field, type in uppercase runes", "field", "code", "RUNES", True),
    ("In the current Notepad document type in sentence case green Valley.", "insert", "", "Green valley.", True),
    ("In the title field type Summer  rain", "field", "title", "Summer  rain", True),
    ("In the account field type iPhone API", "field", "account", "iPhone API", True),
    ("In the current Notepad document type last week!", "insert", "", "last week!", True),
    ("在记事本中输入明天开会。", "insert", "", "明天开会。", True),
    ("在记事本中输入Open Source", "insert", "", "Open Source", True),
    ("记事本里面输入North Wind。", "insert", "", "North Wind。", True),
    ("呃，记事本里面输入，NorthWind。", "insert", "", "NorthWind。", True),
    ("嗯，请在记事本里，写入第2版。", "insert", "", "第2版。", True),
    ("在记事本里面键入  Beta  test", "insert", "", "Beta  test", True),
    ("在记事本当前文档末尾追加周三下午3点评审。", "append", "", "周三下午3点评审。", True),
    ("在记事本当前文档末尾追加下午2点", "append", "", "下午2点", True),
    ("Please append 0830 to the end of the current Notepad document.", "append", "", "0830", True),
    ('Append "08:30." to the active Notepad document.', "append", "", "08:30.", False),
    ("Append River Valley to the activeNotepad document", "append", "", "River Valley", True),
    ("把记事本当前文档的全部内容替换为第3版。", "replace", "", "第3版。", True),
])
def test_dictation_has_one_fixed_destination_and_never_guesses_case(raw, op, label, value, review):
    draft = parse_dictation(raw)
    assert (draft.operation, draft.label, draft.text, draft.review) == (op, label, value, review)
    assert value not in repr(draft)
    for literal in (value, "Revised, name and spaces.", "Try again 🦊"):
        command = draft.command(literal)
        scope = TaskScope().restrict(command)
        assert not scope.read_only
        if label:
            assert command.startswith(f"Do not submit the form. In the {label} field, ")
        else:
            assert document_edit(command) == (op, literal)


@pytest.mark.parametrize("text", [
    "Do not type in the name field", "Show me where to type a value", "Don't type in Notepad",
    "Select the file type field", "Replace the selected text with OK",
    "Type into the editor", "Check the updates box", "In the current Notepad document typewriter",
    "In the current Notepad document typesetting is fun", "Open Notepad and type this", "在记事本中输入明天开会",
    "在记事本当前文档末尾追加周三下午三点评审", "在记事本当前文档末尾追加“现场校验。”。",
    "把记事本当前文档的全部内容替换为“第3版。”", '在记事本中输入"Line 2."',
    "帮我找一下当前文档的全部内容", "将选中文字替换为示例。",
    "Show me how to replace all text in the current document.",
    "Switch to the active Notepad document.", "Go to the end of the current Notepad document.",
    "An alternative to the current Notepad document?", "查看當前文章的所有內容。",
    "请把光标移到当前文档末尾。", "请说明如何把当前文稿的全部内容替换为示例。",
    'Type "Replace all text in the active document with draft".',
])
def test_unrelated_transcripts_are_not_rewritten(text):
    assert parse_dictation(text) is None


@pytest.mark.parametrize("text", [
    "In the password field, type test", "In the current Notepad document type sky then press enter",
    "In the search field type blue and click send", "In the name field type blue actually red",
    "In the team field type test! Submit the form", "In the team field type test, press enter",
    "In the field or password field type value", "In the first field type " + "x" * 257,
    'In the current Notepad document type "red" then send', "In the first field type clear; save",
    "In the active Noteepad document, type Monday morning.",
    "In the currentNotepad document, typee Monday morning.",
    "Append new content to the end of the active Notepeed document.",
    "Append Tuesday and press Enter to the current Notepad document.",
    "Append new text to the active Notepad document and send it.",
    "In the currentNoteppa document, typeHello World.",
    "A pen second line to the active notepad document",
    "Please an extra note to the end of the current Notepad document.",
    "將即是本活動文盪的全部內容替換為批准。",
    "在記事本當前文當的末尾添加藍天。", "请把便笺活动文段的所有文本替换成样本。",
    "Replace al text in the current notepad document with meeting notes",
    "Replace all text in the currentNoteppa document with readyy for review.",
    "In the active Notepad document, type a\nsecond line",
    "In the active Notepad document, type " + "y" * 1100,
    "In the city field type " + "z" * 1100,
    "在记事本中输入第二版。不对改成第三版。",
    "记事本里面输入草稿然后按下回车。", "呃，记事本里面输入红色，删除文档。",
    "在记事本里面输入消息并发送。", "记事本里面输入，请停止。", "记事本里面输入。", "在记事本中输入",
    "将记时簿活动文档的全部内容替换为同意。", "把当前文档的所有文字替换成三月。",
    "將記事本活動文檔的全部內容替換為樣本。", "請在記事本當前文檔末尾追加明天。",
    "麻煩在即時本裡面輸入地址。", "鍵入123。", "幫我寫入一行字。",
    "请在空 白板当前文档的末尾写入春天。", "在记事本当前文档末尾追加",
    "在记事本当前文档末尾添加“甲”然后发送", "把记事本当前文档的所有文本替换成。",
    "Replace all text in the active Paper document with March.",
    "Append May to the end of the current document.",
    "Append Notes to the active Green Book document.",
    "Replace all text in the current document with",
])
def test_mixed_or_sensitive_input_is_not_downgraded_to_general_planning(text):
    with pytest.raises(ValueError):
        parse_dictation(text)


def test_unbound_speech_detection_never_translates_a_literal_or_an_input_method():
    assert parse_dictation("輸入法設定在哪裡？") is None
    assert parse_dictation("在記事本中輸入框是什麼？") is None
    assert parse_dictation("查看在記事本中輸入的內容。") is None
    draft = parse_dictation("在记事本中输入選中當前文檔。")
    assert draft and draft.text == "選中當前文檔。"


@pytest.mark.parametrize("preamble", ["鄂", "二", "2", "不明，", "abc "])
def test_unknown_speech_before_notepad_can_only_block_or_hold(preamble):
    prefix = preamble + "记事本里面输入"
    assert incomplete_entry(prefix + "。")
    assert not incomplete_entry(prefix + "Blue。")
    assert not completes_entry(prefix + "Blue。")
    with pytest.raises(ValueError, match="Unclear start"):
        parse_dictation(prefix + "Blue。")


@pytest.mark.parametrize("prefix", ["呃，记事本里面输入。", "帮我在记事本中输入：", "记事本里，键入", "在记事本里面写入，"])
def test_notepad_prefix_cannot_be_an_argument_or_control_a_different_task(prefix):
    assert incomplete_entry(prefix)
    assert not completes_entry(prefix)
    assert not document_edit(prefix)[0]
    assert not conflicting_notepad_entry(prefix)
    assert completes_entry("记事本里面输入蓝天")
    assert completes_entry("请在记事本里输入“文稿第2版。”。")
    assert not completes_entry("帮我在记事本里面输入蓝天然后点击保存")
    assert not completes_entry("在浏览器里面输入蓝天")
    assert not completes_entry("记事本里面输入法在哪里")


@pytest.mark.parametrize("text,conflict", [
    ("在另一个视频里面输入Blue。", True), ("嗯，帮我在计算器中键入100", True),
    ("在记事本里面输入Hello。", False), ("在记事本里面输入框在哪", False),
    ("键入数字", False), ("请不要在浏览器里输入", False),
])
def test_active_application_is_not_a_substitute_for_the_spoken_destination(text, conflict):
    assert conflicting_notepad_entry(text) is conflict


@pytest.mark.parametrize("text", [None, 4, True, {}, [], "", " hi", "hi ", "\t", "a\nb", "a\rb", "a\u202eb",
                                  'foo" and type "bar', "\x00", "✰" * 257])
def test_review_edit_is_one_printable_argument(text):
    assert not valid_dictation(text)
    with pytest.raises(ValueError):
        parse_dictation("In the account field type current").command(text)


def test_form_input_envelope_is_exact_and_does_not_authorize_submit():
    draft = parse_dictation("in the order number field type three")
    good = Action("click", x=12, y=10, label="Order Number field")
    assert draft.permits(good, prepared=False)
    for label in ("Order Number", "Order number text field", "Order number text box", "ORDER NUMBER INPUT"):
        assert draft.permits(Action("click", label=label), prepared=False)
    assert not draft.permits(good, prepared=True)
    for bad in (Action("click", label="Submit"), Action("click", label="Order number", click_count=2),
                Action("click", label="Order number 2 text field"), Action("click", label="Order number button"),
                Action("click", label="Order number", button="right"), Action("key", keys="enter"),
                Action("open_app", text="app"), Action("type", text="Three")):
        assert not draft.permits(bad, prepared=False)
        assert not draft.permits(bad, prepared=True)
    assert not draft.permits(Action("type", text="three"), prepared=False)
    assert draft.permits(Action("type", text="three"), prepared=True)


@pytest.mark.parametrize("text", [
    "请在记事本的当前文档末尾追加下午2点。", "Append noon to the end of the current Notepad document",
])
def test_append_cannot_select_or_replace_the_document(text):
    draft = parse_dictation(text)
    assert draft.review and draft.operation == "append"
    assert draft.permits(Action("key", keys="ctrl+end"), prepared=False)
    assert not draft.permits(Action("key", keys="ctrl+a"), prepared=False)
    assert not draft.permits(Action("key", keys="ctrl+end"), prepared=True)
    assert not draft.permits(Action("type", text=draft.text), prepared=False)
    assert draft.permits(Action("type", text=draft.text), prepared=True)


@pytest.mark.parametrize("prefix,final,ok", [
    ("Check the news box.", "Check the news box; do not submit the form.", True),
    ("uncheck news", "Uncheck news. Never submit.", True),
    ("uncheck news", "Uncheck newsfeed. Never submit.", False),
    ("uncheck news", "uncheck news and delete the file", False),
    ("do not submit the form", "Do not submit the form. In the group field, type test", True),
    ("do not submit", "Do not submit. Check the public box", True),
    ("do not submit", "Do not submit. Send mail.", False),
    ("do not submit", "Do not submit. In the password field type private", False),
    ("do not submit", "Do not submit. In the name field type A and press enter", False),
    ("do not submit", "In the name field type A", False),
    ("do not submit", "Do not submit. Do not submit. In the name field type A", False),
])
def test_a_pause_can_keep_one_single_form_constraint(prefix, final, ok):
    clause = form_clause(prefix)
    assert clause and preserves_form_clause(clause, final) is ok


def test_field_pause_binds_the_no_submit_constraint_and_the_field():
    partial = "Do not submit the form. In the contact field, type."
    field = pending_field_after("do not submit the form", partial)
    assert field and speech_handoff(partial) == "speech_fragment"
    assert not pending_field_after("never submit", partial)
    assert not pending_field_after("do not submit the form", partial.replace("contact", "password"))
    assert preserves_form_clause(field, "Do not submit the form in the Contact field type North Sea.")
    for text in ("In the contact field, type rain", "Do not submit the form in the Contacts field type rain",
                 "Do not submit the form. In the contact field, type rain and send", "Do not submit the form"):
        assert not preserves_form_clause(field, text)
    assert not preserves_form_clause("unchecked contact info", "Uncheck contact info. Never submit.")
    assert speech_handoff("Checked contact info.") == "speech_fragment"


def test_repeated_word_ending_must_be_the_only_disagreement():
    intent = "uncheck daily notices"
    assert repeated_form_suffix(intent, "Uncheck daily noticesices. Do not submit.")
    for text in ("Uncheck daily notices", "Uncheck daily noticesices",
                 "Uncheck daily news. Do not submit.", "Check daily noticesices. Never submit.",
                 "Uncheck daily noticesices. Do not submit. Open another tab."):
        assert not repeated_form_suffix(intent, text)
