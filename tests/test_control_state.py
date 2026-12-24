"""Pure state-request parsing and virtual secondary-button tests.

Runtime UIA target-binding, control-readback, and native-activation guards
were retired from the live runtime in D175.
"""

import asyncio
from dataclasses import replace
from unittest.mock import Mock

import pytest

from openskydive.actions import Action
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client.control_state import StateRequest, state_request
from openskydive.ui_elements import Control


@pytest.mark.parametrize("text,name,desired", [
    ("Uncheck Updates.", "Updates", 0),
    ("Check the Print layout checkbox", "Print layout", 1),
    ("Please check the Notes check box.", "Notes", 1),
    ("请勾选“上线提醒”", "上线提醒", 1),
    ("Select Paint.csv.", "Paint.csv", 1),
    ("Just select Blue Sky.", "Blue Sky", 1),
    ('Select "Green  Light"', "Green  Light", 1),
    ("只选中计划书点TXT。", "计划书点TXT", 1),
    ("Select Report.03.md, without opening it.", "Report.03.md", 1),
    ("Just select Blue Sky; without opening.", "Blue Sky", 1),
    ("Check the Paper trail box，do not submit.", "Paper trail", 1),
    ("Uncheck Daily news；Do NOT submit the form!", "Daily news", 0),
    ("取消勾选每日消息；不要提交。", "每日消息", 0),
    ("勾选每日消息复选框！不要提交表单。", "每日消息", 1),
    ("只选中材料.txt；不要打开。", "材料.txt", 1),
])
def test_parse_single_state_only(text, name, desired):
    goal = state_request(text)
    assert goal and (goal.name, goal.desired) == (name, desired)
    assert name not in repr(goal)


@pytest.mark.parametrize("text", [
    "Where is the Digest checkbox?", "Check the weather", "Select all", "Select the next item",
    "Only select A and B", "Select A.txt and open it", "Check One and Two boxes",
    "Uncheck A then click Send", 'Type "Check the Notes box"', "Did you check the Notes box?",
    "Don't uncheck Digest", "Select the second file", "Unchecked Weekly notes.",
    "勾选订阅，然后点保存", "不要勾选通知", "只选中所有文件", "只选中它", "勾选A、B并且提交",
    "Uncheck Updates; submit the form", "Check the Updates box; Do not submit, then click Continue",
    "Select A.txt, without opening it and delete the rest", "Check A, B box; do not submit.",
])
def test_compound_and_readonly_phrases_never_certify_one_state(text):
    assert state_request(text) is None


def test_toggle_direction_must_agree_even_when_the_control_changed():
    goal = StateRequest("Enabled", "Toggle", 0)
    item = Control((1,), "CheckBox", "Enabled", (0, 0, 10, 10), True, "Toggle", 0)
    assert goal.result(item, "toggled") == "mismatch"
    assert goal.result(replace(item, state=1), "toggled") == "matched"
    assert goal.result(replace(item, state=2), "toggled") == "unknown"
    assert goal.result(replace(item, name="Other"), "toggled") == "unknown"


@pytest.mark.parametrize("button", ["middle", "right"])
def test_virtual_secondary_button_never_falls_through_to_left_click(button):
    async def scenario():
        rt = VirtualRuntime()
        rt.desktop.click = Mock(side_effect=AssertionError("Unexpected left click"))
        try:
            action = Action("click", x=60, y=130, button=button, click_count=2)
            assert action.describe() == f"{button} click ×2 (60, 130)"
            assert (await rt.execute(action)).ok
            rt.desktop.click.assert_not_called()
        finally:
            rt.close()

    asyncio.run(scenario())
