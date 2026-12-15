import pytest

from openskydive.actions import ActionError
from openskydive.compact import encode_action_compact, encode_plan_compact, parse_compact_commands


def test_compact_roundtrip_all_common_actions():
    actions = [
        {"type": "click", "x": 76, "y": 124, "label": "Notes app icon"},
        {"type": "double_click", "x": 120, "y": 240, "label": "ui element"},
        {"type": "right_click", "x": 300, "y": 200, "label": "context menu"},
        {"type": "move", "x": 10, "y": 20},
        {"type": "drag", "x": 20, "y": 30, "to_x": 400, "to_y": 500},
        {"type": "scroll", "amount": -240, "x": 100, "y": 200},
        {"type": "type", "text": "你好 OpenSkydive"},
        {"type": "key", "keys": "ctrl+shift+s"},
        {"type": "wait", "duration_ms": 500},
        {"type": "ask", "text": "Which file?"},
        {"type": "done", "text": "Saved the note."},
    ]
    lines = [encode_action_compact(a) for a in actions]
    assert lines[0] == "click 76 124 Notes app icon"
    assert lines[1] == "double_click 120 240"  # generic label omitted
    assert lines[5] == "scroll -240 100 200"
    assert lines[6] == "type 你好 OpenSkydive"
    parsed = parse_compact_commands("\n".join(lines), 1280, 800)
    assert len(parsed) == len(actions)
    assert parsed[0].type == "click" and (parsed[0].x, parsed[0].y) == (76, 124) and parsed[0].label == "Notes app icon"
    assert parsed[1].type == "double_click" and parsed[1].label == "ui element"
    assert parsed[2].type == "right_click"
    assert (parsed[3].x, parsed[3].y) == (10, 20)
    assert (parsed[4].x, parsed[4].y, parsed[4].to_x, parsed[4].to_y) == (20, 30, 400, 500)
    assert parsed[5].amount == -240 and (parsed[5].x, parsed[5].y) == (100, 200)
    assert parsed[6].text == "你好 OpenSkydive"
    assert parsed[7].keys == "ctrl+shift+s"
    assert parsed[8].duration_ms == 500
    assert parsed[9].text == "Which file?"
    assert parsed[10].type == "done" and parsed[10].text == "Saved the note."


def test_compact_plan_chunks_newlines_and_tolerance():
    target = {
        "thought": "open notes then type",
        "actions": [
            {"type": "click", "x": 40, "y": 50, "label": "Notes"},
            {"type": "type", "text": "line1\nline2"},
            {"type": "key", "keys": "enter"},
        ],
    }
    encoded = encode_plan_compact(target)
    assert encoded.splitlines()[0] == "click 40 50 Notes"
    # newline inside text is escaped so it stays on one command line
    assert "\n" not in encoded.splitlines()[1]
    with_thought = encode_plan_compact(target, include_thought=True)
    assert with_thought.startswith("think: open notes then type\n")
    acts = parse_compact_commands("```text\nTHINK: ignore me\n" + with_thought + "\n```", 1280, 800)
    assert len(acts) == 3
    assert acts[0].type == "click" and acts[1].text == "line1\nline2" and acts[2].keys == "enter"

    # semicolon-separated simple commands and JSON mixed in
    acts2 = parse_compact_commands("click 10 20 | ok; key ctrl+s\n{\"action\":{\"type\":\"done\",\"text\":\"ok\"}}", 1280, 800)
    assert [a.type for a in acts2] == ["click", "key", "done"]
    assert acts2[0].label == "| ok"


def test_compact_parser_clamps_and_reports_errors():
    acts = parse_compact_commands("click 9999 -5 Outside", 1280, 800)
    assert 0 <= acts[0].x < 1280 and 0 <= acts[0].y < 800
    with pytest.raises(ActionError):
        parse_compact_commands("definitely_not_a_command 1 2", 1280, 800)
    with pytest.raises(ActionError):
        parse_compact_commands("", 1280, 800)
