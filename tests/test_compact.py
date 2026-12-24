import pytest

from openskydive.actions import ActionError
from openskydive.compact import encode_action_compact, encode_plan_compact, parse_compact_commands
from openskydive.compact_v2 import (
    encode_action_compact_v2,
    encode_plan_compact_v2,
    parse_compact_commands_v2,
    parse_compact_plans_v2,
)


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


def test_compact_open_app_and_confidence_suffix():
    from openskydive.compact import parse_compact_plans

    line = encode_action_compact({"type": "open_app", "text": "Google Chrome"}, confidence=87.25)
    assert line == "open_app Google Chrome conf=87.2"
    encoded = encode_plan_compact({
        "actions": [
            {"type": "click", "x": 76, "y": 124, "label": "Notes"},
            {"type": "open_app", "text": "Google Chrome"},
            {"type": "key", "keys": "enter"},
        ],
        "confidence": 91.5,
    })
    assert encoded.splitlines()[0] == "click 76 124 Notes"
    assert encoded.splitlines()[-1] == "key enter conf=91.5"
    plans = parse_compact_plans(encoded, 1280, 800)
    assert [p.action.type for p in plans] == ["click", "open_app", "key"]
    # One response-level scalar per inference, stored on the first plan only.
    assert plans[0].confidence == 91.5
    assert [p.confidence for p in plans[1:]] == [None, None]
    assert plans[0].action.label == "Notes"
    assert plans[1].action.text == "Google Chrome"
    with pytest.raises(ActionError):
        parse_compact_plans("click 1 2 bad conf=101", 1280, 800)
    with pytest.raises(ActionError):
        parse_compact_plans("click 1 2 A conf=80\nkey enter conf=70", 1280, 800)
    with pytest.raises(ActionError):
        encode_plan_compact({"actions": [{"type": "done"}], "confidences": [80]})


def test_compact_scroll_axis_and_fingers():
    line = encode_action_compact({"type": "scroll", "amount": 4, "axis": "horizontal", "fingers": 3})
    assert line == "scroll 4 axis=horizontal fingers=3"
    (parsed,) = parse_compact_commands("scroll 4 axis=horizontal fingers=3 100 200", 1280, 800)
    assert (parsed.amount, parsed.axis, parsed.fingers, parsed.x, parsed.y) == (4, "horizontal", 3, 100, 200)
    (vertical,) = parse_compact_commands("scroll -3", 1280, 800)
    assert vertical.amount == -3 and vertical.axis is None and vertical.fingers is None
    with pytest.raises(ActionError):
        parse_compact_commands("scroll 4 axis=diagonal", 1280, 800)
    with pytest.raises(ActionError):
        parse_compact_commands("scroll 4 fingers=9", 1280, 800)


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


@pytest.mark.parametrize("text", ["label", "first second", "你好\n第二行", r"C:\new\notes", r"\\network\name"])
def test_compact_preserves_text_and_literal_backslashes(text):
    for item in (
        {"type": "type", "text": text},
        {"type": "annotate", "shape": "text", "x": 12, "y": 23, "text": text},
    ):
        (parsed,) = parse_compact_commands(encode_action_compact(item))
        assert parsed.text == text


def test_compact_annotation_can_omit_text():
    circle = {"type": "annotate", "shape": "circle", "x": 12, "y": 23}
    assert parse_compact_commands(encode_action_compact(circle))[0].to_dict() == circle


@pytest.mark.parametrize("spelling", ["rectangle", "RECTANGLE", "rect", "box"])
def test_compact_marker_preserves_opposite_corners(spelling):
    marker, = parse_compact_commands(f"annotate {spelling} 696 238 874 348 target", 960, 600)
    assert marker.to_dict() == {
        "type": "annotate", "shape": "rect", "x": 696, "y": 238, "to_x": 874, "to_y": 348, "text": "target",
    }
    canonical = encode_action_compact(marker.to_dict())
    assert canonical == "annotate rect 696 238 874 348 target"
    circle, = parse_compact_commands("annotate circle 696 238 874 348 target", 960, 600)
    assert circle.shape == "circle"


def test_compact_parser_clamps_and_reports_errors():
    acts = parse_compact_commands("click 9999 -5 Outside", 1280, 800)
    assert 0 <= acts[0].x < 1280 and 0 <= acts[0].y < 800
    with pytest.raises(ActionError):
        parse_compact_commands("definitely_not_a_command 1 2", 1280, 800)
    with pytest.raises(ActionError):
        parse_compact_commands("", 1280, 800)


@pytest.mark.parametrize(
    "text",
    [
        "S3_FILE_URL=",
        "log2=",
        "E=m",
        "y=",
        "bear ",
        " 11 ",
        " The New York Times",
        "80yuan  - yushoupiao",
        "c = 0.5",
        "=SUMIF(",
        "foo=bar baz",
        "text=hello",
        "mode=keystrokes hello",
        "hello conf=80",
        "line1\nline2",
        r"C:\new\notes",
    ],
)
def test_compact_v2_type_roundtrips_literal_text_exactly(text):
    line = encode_action_compact_v2({"type": "type", "text": text})
    (parsed,) = parse_compact_commands_v2(line, 1280, 800)
    assert parsed.text == text


@pytest.mark.parametrize(
    "line,expected",
    [
        ("type S3_FILE_URL=", "S3_FILE_URL="),
        ("type log2=", "log2="),
        ("type E=m", "E=m"),
        ("type y=", "y="),
        ("type bear ", "bear "),
        ("type  11 ", " 11 "),
        ("type  The New York Times", " The New York Times"),
        ("type 80yuan  - yushoupiao", "80yuan  - yushoupiao"),
        ("type c = 0.5", "c = 0.5"),
        ("type =SUMIF(", "=SUMIF("),
    ],
)
def test_compact_v2_type_raw_line_keeps_key_value_and_whitespace(line, expected):
    (parsed,) = parse_compact_commands_v2(line, 1280, 800)
    assert parsed.text == expected


def test_compact_v2_type_options_still_work():
    line = encode_action_compact_v2(
        {"type": "type", "text": "hello there", "mode": "keystrokes", "interval_ms": 20}
    )
    assert line == "type mode=keystrokes interval_ms=20 hello there"
    (parsed,) = parse_compact_commands_v2(line, 1280, 800)
    assert (parsed.text, parsed.mode, parsed.interval_ms) == ("hello there", "keystrokes", 20)

    (legacy,) = parse_compact_commands_v2("type text=hello", 1280, 800)
    assert legacy.text == "hello"
    (spaced,) = parse_compact_commands_v2("type mode=keystrokes  hello", 1280, 800)
    assert (spaced.text, spaced.mode) == (" hello", "keystrokes")


def test_compact_v2_type_whitespace_and_confidence_roundtrip():
    line = encode_plan_compact_v2({"action": {"type": "type", "text": "bear "}, "confidence": 80})
    assert line == "type bear  conf=80"
    (plan,) = parse_compact_plans_v2(line, 1280, 800)
    assert plan.action.text == "bear "
    assert plan.confidence == 80.0

    # Literal conf= text remains text even when a response confidence is appended.
    line = encode_plan_compact_v2({"action": {"type": "type", "text": "hello conf=80"}, "confidence": 75})
    (plan,) = parse_compact_plans_v2(line, 1280, 800)
    assert plan.action.text == "hello conf=80"
    assert plan.confidence == 75.0


def test_compact_v2_type_in_fenced_multiaction_response_preserves_text():
    text = "```compact\ntype S3_FILE_URL=\ntype bear \nclick 10 20 Save\n```"
    plans = parse_compact_plans_v2(text, 1280, 800)
    assert [p.action.type for p in plans] == ["type", "type", "click"]
    assert plans[0].action.text == "S3_FILE_URL="
    assert plans[1].action.text == "bear "
    assert plans[2].action.label == "Save"


def test_hybrid_swa_config_and_analytical_savings():
    import sys
    from pathlib import Path as _Path
    from types import SimpleNamespace

    training_dir = _Path(__file__).resolve().parent.parent / "training"
    if str(training_dir) not in sys.path:
        sys.path.insert(0, str(training_dir))
    from omni_common import apply_hybrid_swa_config
    from swa_bench import analyze, full_pairs, hybrid_pairs, sliding_pairs

    cfg = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=36, layer_types=["full_attention"] * 36))
    info = apply_hybrid_swa_config(cfg, 128, 6)
    assert info["layers"] == 36 and info["global_layers"] == 6 and info["sliding_layers"] == 30
    assert cfg.text_config.use_sliding_window is True and cfg.text_config.sliding_window == 128
    assert cfg.text_config.layer_types[0] == "full_attention"
    assert cfg.text_config.layer_types[1] == "sliding_attention"
    assert cfg.text_config.layer_types[7] == "full_attention"

    assert sliding_pairs(10, 4) == 4 * 5 // 2 + 6 * 4
    assert full_pairs(10) == 55
    hp, counts = hybrid_pairs(1024, 128, 6)
    assert counts == {"sliding_layers": 6, "global_layers": 1}
    assert hp < full_pairs(1024)
    rows = analyze([1024, 8192], window=128, global_every=6, layers=36)
    assert rows[0]["attention_pair_ratio_vs_full"] > rows[1]["attention_pair_ratio_vs_full"]
    assert rows[1]["theoretical_reduction_x"] > 3


def test_serving_prompts_describe_commands_without_worked_desktop_answers():
    import re

    from openskydive.compact import SYSTEM_PROMPT_COMPACT
    from openskydive.gateway.deepseek_realtime import DEEPSEEK_NORM1000_SYSTEM_PROMPT
    from openskydive.gateway.sglang_realtime import _COMPACT_NORM_PROMPT

    for prompt in (SYSTEM_PROMPT_COMPACT, _COMPACT_NORM_PROMPT, DEEPSEEK_NORM1000_SYSTEM_PROMPT):
        assert "label" in prompt
        assert not re.search(r"\b(?:Notes|expenses\.csv|roadmap\.md)\b", prompt, re.I)
        assert not re.search(r"\b(?:click|double_click|right_click|move|drag)\s+\d+\s+\d+\b", prompt)
        assert not re.search(r'"[xy]"\s*:\s*\d+\s*[,}]', prompt)
    assert "screen pixels" in SYSTEM_PROMPT_COMPACT
    assert "normalized integers" in _COMPACT_NORM_PROMPT
    assert "norm1000 integers in [0, 1000]" in DEEPSEEK_NORM1000_SYSTEM_PROMPT


def test_compact_v2_thought_and_comment_lines_are_free_text():
    plans = parse_compact_plans_v2("think: maybe conf=80\nclick 10 20 Save")
    assert [p.action.type for p in plans] == ["click"]
    assert plans[0].confidence is None

    plans = parse_compact_plans_v2("click 10 20 Save conf=82.5\nthought: finished")
    assert plans[0].confidence == 82.5

    plans = parse_compact_plans_v2(
        "thought: plan\nkey enter conf=75\n# trailing comment conf=12\n// note conf=1"
    )
    assert plans[0].confidence == 75.0

    with pytest.raises(ActionError):
        parse_compact_plans_v2("click 10 20 A conf=80\nkey enter conf=70")
    with pytest.raises(ActionError):
        parse_compact_plans_v2("click 10 20 A conf=80\nclick 30 40 B")


def test_compact_v2_key_chords_canonicalize_model_aliases():
    assert parse_compact_commands_v2("key win+r", 1280, 800)[0].keys == "meta+r"
    assert parse_compact_commands_v2("key Ctrl + Shift + S", 1280, 800)[0].keys == "ctrl+shift+s"
    assert parse_compact_commands_v2("key_down win", 1280, 800)[0].keys == "meta"
    assert parse_compact_commands_v2("key_up return", 1280, 800)[0].keys == "enter"
    assert parse_compact_commands_v2("key_up", 1280, 800)[0].keys is None
    with pytest.raises(ActionError):
        parse_compact_commands_v2("key ctrl+a+b", 1280, 800)
