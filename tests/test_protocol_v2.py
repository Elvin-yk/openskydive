"""Tests for openskydive.model_output.v2.1 / actions.v3 reference implementation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openskydive.action_codec_v2 import (
    ACTION_TOKENS_V2,
    FIELD_ORDER,
    STRUCTURAL_TOKENS_V2,
    decode_action_v2,
    decode_chunk_v2,
    encode_action_v2,
    encode_chunk_v2,
    special_tokens_v2,
)
from openskydive.actions import Action, ActionError, normalize_action
from openskydive.compact_v2 import (
    encode_action_compact_v2,
    encode_plan_compact_v2,
    parse_compact_commands_v2,
    parse_compact_plans_v2,
)
from openskydive.protocol.actions_v3 import (
    CANONICAL_ACTION_TYPES,
    validate_v3_action,
    action_pixel_to_v3,
    action_v3_to_pixel,
    pixel_delta_to_norm1000,
    norm1000_delta_to_pixel,
)
from openskydive.protocol.errors import INVALID_ACTION, UNSUPPORTED_ACTION, ProtocolError

ROOT = Path(__file__).resolve().parents[1]


def v3_samples() -> list[dict]:
    return [
        {"type": "open_app", "text": "Notes"},
        {"type": "click", "x": 100, "y": 200, "label": "Save", "button": "middle", "click_count": 2},
        {"type": "double_click", "x": 100, "y": 200, "label": "Open"},
        {"type": "right_click", "x": 100, "y": 200, "label": "Menu"},
        {"type": "middle_click", "x": 100, "y": 200, "label": "Tab"},
        {"type": "move", "x": 100, "y": 200, "speed": 1200},
        {"type": "move", "dx": 50, "dy": -25, "speed": 800.5},
        {"type": "drag", "x": 10, "y": 20, "to_x": 300, "to_y": 400, "path": [[10, 20], [150, 200], [300, 400]], "label": "drag", "button": "left", "speed": 250},
        {"type": "mouse_down", "x": 10, "y": 20, "button": "right"},
        {"type": "mouse_up", "button": "right"},
        {"type": "release"},
        {"type": "scroll", "amount": -4, "axis": "horizontal", "fingers": 3, "x": 500, "y": 600},
        {"type": "scroll", "dx": -40, "dy": 120, "x": 10, "y": 20},
        {"type": "type", "text": "hello\nworld", "mode": "keystrokes", "interval_ms": 25},
        {"type": "key", "keys": "ctrl+shift+s", "hold_ms": 50},
        {"type": "key_down", "keys": "shift"},
        {"type": "key_up", "keys": "shift"},
        {"type": "key_up"},
        {"type": "wait", "duration_ms": 750},
        {"type": "wait", "until_monotonic": 12.5},
        {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "to_x": 150, "to_y": 250, "text": "hi", "ttl_ms": 5000},
        {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "radius": 50},
        {"type": "annotate", "shape": "arc", "x": 100, "y": 200, "radius": 50, "start_degrees": 0, "end_degrees": 180, "color": "#ff0000"},
        {"type": "annotate", "shape": "polyline", "points": [[10, 20], [100, 200], [300, 400]], "stroke": "blue", "fill": "#00ff0080", "id": "p1", "canvas_id": "c1"},
        {"type": "annotate", "shape": "label", "x": 10, "y": 20, "text": "Title", "style": "headline", "font": "Arial", "size": 24, "emphasized": True, "id": "l1"},
        {"type": "annotate", "shape": "platter", "x": 10, "y": 20, "to_x": 200, "to_y": 100, "tint": "#22222280", "radius": 12},
        {"type": "annotate", "shape": "line", "x": 10, "y": 20, "to_x": 100, "to_y": 200, "stroke": "blue", "width": 3},
        {"type": "annotate", "shape": "rect", "x": 10, "y": 20, "to_x": 100, "to_y": 200, "fill": "#ff0000"},
        {"type": "annotate", "shape": "arrow", "x": 10, "y": 20, "to_x": 100, "to_y": 200},
        {"type": "annotate", "shape": "text", "x": 10, "y": 20, "text": "Hello", "color": "red"},
        {"type": "annotate", "shape": "text", "text": "Hello"},
        {"type": "annotate", "shape": "highlight", "x": 10, "y": 20, "to_x": 100, "to_y": 100},
        {"type": "ink", "tool": "pen3", "points": [[10, 20], [100, 200], [300, 400]], "color": "red", "width": 3, "speed": 500, "id": "p1", "canvas_id": "c1"},
        {"type": "ink", "tool": "eraser", "points": [[10, 20]], "width": 20, "speed": 100},
        {"type": "ink", "tool": "selection", "op": "select", "points": [[10, 20], [100, 20], [100, 100]]},
        {"type": "ink", "tool": "selection", "op": "paste", "x": 10, "y": 20},
        {"type": "ink", "tool": "selection", "op": "copy"},
        {"type": "ink", "tool": "bg", "op": "on", "color": "yellow"},
        {"type": "ink", "tool": "bg", "op": "off"},
        {"type": "ink", "tool": "bg", "op": "move", "x": 10, "y": 20, "speed": 300},
        {"type": "ink", "tool": "bg", "op": "down", "color": "red", "width": 5},
        {"type": "ink", "tool": "bg", "op": "up"},
        {"type": "ink", "tool": "bg", "op": "lift"},
        {"type": "ink", "tool": "text1", "x": 10, "y": 20, "text": "Hi there", "color": "#ffffff", "size": 20},
        {"type": "ink_move", "x": 100, "y": 200, "speed": 500},
        {"type": "ink_down", "x": 100, "y": 200, "tool": "pen3", "color": "red", "width": 4, "speed": 500, "id": "s1", "canvas_id": "c1"},
        {"type": "ink_up", "x": 300, "y": 400, "speed": 600},
        {"type": "stroke", "tool": "pen5", "color": "blue", "width": 6, "speed": 800},
        {"type": "hold", "x": 100, "y": 200, "duration_ms": 300, "speed": 400},
        {"type": "append", "points": [[100, 200], [200, 300]], "speed": 700},
        {"type": "fill", "color": "yellow", "id": "f1", "canvas_id": "c1"},
        {"type": "canvas", "op": "create", "id": "c1", "title": "Board"},
        {"type": "canvas", "op": "select", "id": "c1"},
        {"type": "canvas_list"},
        {"type": "clear"},
        {"type": "inspect"},
        {"type": "review", "x": 10, "y": 20, "duration_ms": 1000},
        {"type": "review"},
        {"type": "confirm", "x": 10, "y": 20, "duration_ms": 1000, "label": "Send"},
        {"type": "confirm_cancel"},
        {"type": "stop"},
        {"type": "hangup"},
        {"type": "task_activate", "task_id": 3},
        {"type": "task_dismiss", "task_id": 3},
        {"type": "task_finish", "task_id": 3, "text": "ok"},
        {"type": "ask", "text": "Which?"},
        {"type": "done", "text": "All set."},
        {"type": "noop", "text": "idle"},
    ]


def test_v2_token_inventory_and_schemas():
    toks = special_tokens_v2()
    assert len(toks) == len(set(toks))
    assert len(toks) == 2052  # 2,002 coordinates + 40 action tokens + 10 structural
    assert len(ACTION_TOKENS_V2) == 40
    assert len(STRUCTURAL_TOKENS_V2) == 10
    assert set(ACTION_TOKENS_V2) == set(CANONICAL_ACTION_TYPES)
    assert set(FIELD_ORDER) == set(CANONICAL_ACTION_TYPES)
    assert "<|act_middle_click|>" in toks and "<|act_task_finish|>" in toks
    assert "<|item_sep|>" in toks and "<|conf|>" in toks
    assert "<|x_000|>" in toks and "<|x_1000|>" in toks and "<|x_1001|>" not in toks
    # v1 schema files remain valid JSON and v2 schemas carry the 40-action enum.
    for name in (
        "model-output-profile-v1.schema.json",
        "client-capabilities-v1.schema.json",
        "model-output-profile-v2.schema.json",
        "client-capabilities-v2.schema.json",
    ):
        data = json.loads((ROOT / "docs" / "protocols" / "schemas" / name).read_text(encoding="utf-8"))
        assert data["$schema"].startswith("https://json-schema.org/")
    v2_profile = json.loads((ROOT / "docs/protocols/schemas/model-output-profile-v2.schema.json").read_text(encoding="utf-8"))
    assert v2_profile["properties"]["protocol"]["const"] == "openskydive.model_output.v2.1"
    assert len(v2_profile["properties"]["supported_action_types"]["items"]["enum"]) == 40


def test_v3_validates_every_canonical_action():
    samples = v3_samples()
    assert {s["type"] for s in samples} == set(CANONICAL_ACTION_TYPES)
    for raw in samples:
        valid = validate_v3_action(raw)
        assert valid["type"] == raw["type"]
        # clean copy must not contain None values
        assert all(v is not None for v in valid.values())


@pytest.mark.parametrize(
    "raw, code",
    [
        ({"type": "teleport"}, UNSUPPORTED_ACTION),
        ({"type": "click", "x": 1, "y": 2, "unknown": 1}, INVALID_ACTION),
        ({"type": "click", "x": 1001, "y": 2}, INVALID_ACTION),
        ({"type": "click", "x": 1, "y": 2, "button": "side"}, INVALID_ACTION),
        ({"type": "click", "x": 1, "y": 2, "click_count": 4}, INVALID_ACTION),
        ({"type": "move", "x": 1, "y": 2, "dx": 3, "dy": 4}, INVALID_ACTION),
        ({"type": "move", "dx": 0, "dy": 0}, INVALID_ACTION),
        ({"type": "move", "dx": 1001, "dy": 1}, INVALID_ACTION),
        ({"type": "move", "x": 1, "y": 2, "speed": 0}, INVALID_ACTION),
        ({"type": "scroll", "amount": 4, "dy": 120}, INVALID_ACTION),
        ({"type": "scroll", "dy": 0, "dx": 0}, INVALID_ACTION),
        ({"type": "scroll", "dy": 120, "axis": "vertical"}, INVALID_ACTION),
        ({"type": "type", "text": "x", "interval_ms": 10}, INVALID_ACTION),
        ({"type": "type", "text": "x", "mode": "keystrokes", "interval_ms": 1001}, INVALID_ACTION),
        ({"type": "key", "keys": "cmd+shift+s"}, INVALID_ACTION),
        ({"type": "wait"}, INVALID_ACTION),
        ({"type": "wait", "duration_ms": 10, "until_monotonic": 2.0}, INVALID_ACTION),
        ({"type": "wait", "until_monotonic": -1}, INVALID_ACTION),
        ({"type": "annotate", "shape": "arc", "x": 1, "y": 2, "radius": 0, "start_degrees": 0, "end_degrees": 90}, INVALID_ACTION),
        ({"type": "annotate", "shape": "polyline", "points": [[1, 2]]}, INVALID_ACTION),
        ({"type": "annotate", "shape": "label", "x": 1, "y": 2}, INVALID_ACTION),
        ({"type": "annotate", "shape": "text", "text": ""}, INVALID_ACTION),
        ({"type": "annotate", "shape": "circle", "x": 1, "y": 2, "style": "huge"}, INVALID_ACTION),
        ({"type": "ink", "tool": "eraser", "points": [[1, 2]], "color": "red"}, INVALID_ACTION),
        ({"type": "ink", "tool": "selection", "op": "copy", "x": 1, "y": 2}, INVALID_ACTION),
        ({"type": "ink", "tool": "selection", "op": "select", "points": [[1, 2], [3, 4]]}, INVALID_ACTION),
        ({"type": "ink", "tool": "bg", "op": "move", "x": 1, "y": 2, "color": "red"}, INVALID_ACTION),
        ({"type": "ink", "tool": "text1", "x": 1, "y": 2}, INVALID_ACTION),
        ({"type": "ink", "tool": "pen", "points": []}, INVALID_ACTION),
        ({"type": "canvas", "op": "select"}, INVALID_ACTION),
        ({"type": "canvas", "op": "select", "id": "c1", "title": "nope"}, INVALID_ACTION),
        ({"type": "confirm", "x": 1, "y": 2, "duration_ms": 0}, INVALID_ACTION),
        ({"type": "task_activate", "task_id": 0}, INVALID_ACTION),
        ({"type": "release", "x": 1}, INVALID_ACTION),
        ({"type": "ink_move", "x": 1}, INVALID_ACTION),
        ({"type": "ink_move", "x": 1, "y": 2, "speed": 500.0}, INVALID_ACTION),
        ({"type": "ink_down", "x": 1, "y": 2, "tool": "text1"}, INVALID_ACTION),
        ({"type": "ink_down", "x": 1, "y": 2, "tool": "selection", "color": "red"}, INVALID_ACTION),
        ({"type": "ink_down", "x": 1, "y": 2, "tool": "bg", "speed": 10}, INVALID_ACTION),
        ({"type": "ink_up", "speed": 10}, INVALID_ACTION),
        ({"type": "stroke"}, INVALID_ACTION),
        ({"type": "hold", "duration_ms": 0}, INVALID_ACTION),
        ({"type": "hold", "duration_ms": 10, "speed": 100}, INVALID_ACTION),
        ({"type": "append", "points": []}, INVALID_ACTION),
        ({"type": "fill", "x": 1}, INVALID_ACTION),
    ],
)
def test_v3_rejects_invalid_actions(raw, code):
    with pytest.raises(ProtocolError) as exc:
        validate_v3_action(raw)
    assert exc.value.code == code


def test_v3_pixel_conversion_roundtrip_and_deltas():
    assert pixel_delta_to_norm1000(64, 1280) == 50
    assert pixel_delta_to_norm1000(-36, 720) == -50
    assert norm1000_delta_to_pixel(50, 1280) == 64
    assert norm1000_delta_to_pixel(-50, 720) == -36

    relative = action_pixel_to_v3(Action(type="move", dx=64, dy=-36, speed=1200), 1280, 720)
    assert relative == {"type": "move", "dx": 50, "dy": -50, "speed": 1200.0}
    pixel = action_v3_to_pixel({"type": "move", "dx": 50, "dy": -50, "speed": 1200}, 1920, 1080)
    assert pixel.type == "move" and pixel.dx == 96 and pixel.dy == -54

    # Scroll pixel deltas are logical screen pixels and are never rescaled.
    scroll = action_pixel_to_v3(Action(type="scroll", dx=-40, dy=120), 1280, 720)
    assert scroll == {"type": "scroll", "dx": -40, "dy": 120}
    assert action_v3_to_pixel({"type": "scroll", "dx": -40, "dy": 120}, 3840, 2160).dx == -40

    # Points, radius, anchors round-trip within one norm1000 bin.
    action = Action(type="annotate", shape="polyline", points=[[10, 20], [640, 400]], radius=32, color="red")
    norm = action_pixel_to_v3(Action(type="annotate", shape="polyline", points=[[10, 20], [640, 400]], stroke="red"), 1280, 800)
    back = action_v3_to_pixel(norm, 1280, 800)
    assert back.type == "annotate" and back.shape == "polyline"
    for got, want in zip(back.points or [], [[10, 20], [640, 400]]):
        assert abs(got[0] - want[0]) <= 2 and abs(got[1] - want[1]) <= 2
    norm_radius = action_pixel_to_v3(Action(type="annotate", shape="circle", x=100, y=200, radius=64), 1280, 800)
    assert norm_radius["radius"] == 50
    assert action_v3_to_pixel(norm_radius, 1280, 800).radius == 64

    # Unknown fields and bad plain values are rejected by the legacy parser too.
    with pytest.raises(ActionError):
        normalize_action({"type": "click", "x": 1, "y": 2, "button": "side"})
    with pytest.raises(ActionError):
        normalize_action({"type": "ink", "tool": "pen"})
    assert normalize_action({"type": "click", "x": 1, "y": 2, "button": "middle", "click_count": 2}).button == "middle"
    assert normalize_action({"type": "move", "dx": 10, "dy": -5}).dx == 10
    assert normalize_action({"type": "wait", "until_monotonic": 12.5}).until_monotonic == 12.5
    assert normalize_action({"type": "ink", "tool": "pen1", "points": [[1, 2]]}).tool == "pen"
    assert normalize_action({"type": "scroll", "dx": -40, "dy": 120}).dy == 120


def _compare_roundtrip(original: Action, decoded: Action) -> None:
    a, b = original.to_dict(), decoded.to_dict()
    assert set(a) == set(b), (a, b)
    for key, want in a.items():
        got = b[key]
        if key in {"x", "to_x"}:
            assert abs(got - want) <= 2, (key, want, got)
        elif key in {"y", "to_y"}:
            assert abs(got - want) <= 2, (key, want, got)
        elif key in {"path", "points"}:
            assert len(got) == len(want)
            for p, q in zip(got, want):
                assert abs(p[0] - q[0]) <= 2 and abs(p[1] - q[1]) <= 2
        elif key == "radius":
            assert abs(got - want) <= 2
        elif isinstance(want, float):
            assert abs(float(got) - want) < 1e-6
        else:
            assert got == want, (key, want, got)


def test_v2_action_codec_roundtrips_every_action():
    for raw in v3_samples():
        action = normalize_action(raw, 1280, 800)
        tokens = encode_action_v2(action, 1280, 800)
        assert tokens[0] == ACTION_TOKENS_V2[action.type]
        decoded = decode_action_v2(tokens, 1280, 800)
        _compare_roundtrip(action, decoded)


def test_v2_action_codec_chunks_and_validation():
    actions = [
        normalize_action({"type": "ink_down", "x": 10, "y": 20, "tool": "pen"}),
        normalize_action({"type": "append", "points": [[30, 40], [50, 60]]}),
        normalize_action({"type": "ink_up"}),
    ]
    tokens = encode_chunk_v2(actions, 1280, 800)
    assert tokens[0] == "<|chunk_bos|>" and tokens[-1] == "<|chunk_eos|>"
    decoded = decode_chunk_v2(tokens, 1280, 800)
    assert [a.type for a in decoded] == ["ink_down", "append", "ink_up"]
    assert decoded[0].tool == "pen" and len(decoded[1].points or []) == 2
    with pytest.raises(ActionError):
        decode_action_v2([])
    with pytest.raises(ActionError):
        decode_action_v2(["<|act_click|>"])
    with pytest.raises(ActionError):
        decode_action_v2(["<|act_click|>", "<|y_001|>", "<|y_001|>", "<|empty|>", "<|none|>", "<|none|>"])
    with pytest.raises(ActionError):
        decode_chunk_v2(["<|act_done|>"])
    with pytest.raises(ActionError):
        decode_chunk_v2(["<|chunk_bos|>", "<|act_sep|>", "<|chunk_eos|>"], 1280, 800)
    done_tokens = encode_action_v2(normalize_action({"type": "done"}, 1280, 800), 1280, 800)
    with pytest.raises(ActionError):
        decode_chunk_v2(
            ["<|chunk_bos|>", *done_tokens, "<|act_sep|>", "<|chunk_eos|>"], 1280, 800
        )
    assert decode_chunk_v2(["<|chunk_bos|>", "<|chunk_eos|>"], 1280, 800) == []


def test_compact_v2_parses_full_grammar_and_confidence():
    text = "\n".join(
        [
            "think: do the thing",
            "open_app Notes",
            "click 10 20 button=middle count=2 Save",
            "double_click 10 20 Open",
            "right_click 10 20 Menu",
            "middle_click 10 20 Tab",
            "move +12 -8 speed=500",
            "move 10 20 speed=1200",
            "drag 10 20 100 200 button=left speed=300",
            "mouse_down 10 20 button=right",
            "mouse_up button=right",
            "release",
            "scroll -4 axis=horizontal fingers=3 10 20",
            "scroll px 120 -40 x=10 y=20",
            "type mode=keystrokes interval_ms=20 hello there",
            "type literal text",
            "key ctrl+s hold_ms=150",
            "key_down shift",
            "key_up shift",
            "sleep 250",
            "wait_until 12.5",
            "annotate circle 100 200 150 250 hello",
            "box 10 20 100 200 fill=#ff0000",
            "line 10 20 100 200 stroke=blue width=3",
            "circle 100 200 50 color=red",
            "arc 100 200 50 0 180 color=#ff0000",
            "polyline 10,20 100,200 stroke=blue id=p1 canvas_id=c1",
            "label 10 20 style=headline font=Arial size=24 emphasized=true id=l1 Title",
            "platter 10 20 200 100 tint=#222222 radius=12",
            "pen3 color=red width=3 speed=500 id=p1 canvas_id=c1 10,20 100,200",
            "eraser width=20 speed=100 10,20",
            "selection select 10,20 100,20 100,100",
            "selection paste 10 20",
            "ink_move 100 200 speed=500",
            "ink_down 100 200 tool=pen3 color=red width=4 speed=500 id=s1 canvas_id=c1",
            "append 100,200 200,300 speed=700",
            "ink_up 300 400 speed=600",
            "stroke tool=pen5 color=blue width=6 speed=800",
            "hold 300 100 200 speed=400",
            "fill color=yellow id=f1 canvas_id=c1",
            "bg on yellow",
            "bg off",
            "bg move speed=300 10 20",
            "bg down color=red width=5",
            "bg up",
            "bg lift",
            "text1 color=#ffffff size=20 10,20:Hi there",
            "canvas create c1 title=Board",
            "canvas select c1",
            "canvas_list",
            "clear",
            "inspect",
            "review 10 20 duration_ms=1000",
            "confirm 10 20 1000 Send",
            "confirm_cancel",
            "stop",
            "hangup",
            "task.activate 3",
            "task.dismiss 3",
            "task.finish 3 ok",
            "ask Which?",
            "done All set.",
            "noop idle",
        ]
    )
    plans = parse_compact_plans_v2(text, 1280, 800)
    types = [p.action.type for p in plans]
    assert len(plans) == 62
    assert types[:6] == ["open_app", "click", "double_click", "right_click", "middle_click", "move"]
    assert plans[1].action.button == "middle" and plans[1].action.click_count == 2
    assert plans[5].action.dx == 12 and plans[5].action.dy == -8 and plans[5].action.speed == 500.0
    assert types.count("ink") == 11
    assert types[-9:-3] == ["confirm_cancel", "stop", "hangup", "task_activate", "task_dismiss", "task_finish"]
    with pytest.raises(ActionError):
        parse_compact_plans_v2("click 10 20 OK\nnot_a_command 1 2", 1280, 800)
    with pytest.raises(ActionError):
        parse_compact_plans_v2("click 10 20 A conf=80\nkey enter conf=70", 1280, 800)
    with pytest.raises(ActionError):
        parse_compact_plans_v2("click 10 20 A conf=101", 1280, 800)
    single = parse_compact_plans_v2("click 10 20 A conf=80")
    assert single[0].confidence == 80 and single[0].action.type == "click"


def test_compact_v2_roundtrips_sampled_actions():
    raw_cases = [
        {"type": "click", "x": 10, "y": 20, "label": "Save", "button": "middle", "click_count": 2},
        {"type": "move", "dx": 12, "dy": -8, "speed": 500},
        {"type": "scroll", "dx": -40, "dy": 120, "x": 10, "y": 20},
        {"type": "type", "text": "hello world", "mode": "keystrokes", "interval_ms": 20},
        {"type": "key", "keys": "ctrl+s", "hold_ms": 150},
        {"type": "wait", "until_monotonic": 12.5},
        {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "radius": 50, "color": "red"},
        {"type": "annotate", "shape": "polyline", "points": [[10, 20], [100, 200]], "stroke": "blue", "id": "p1", "canvas_id": "c1"},
        {"type": "annotate", "shape": "label", "x": 10, "y": 20, "text": "Title", "style": "headline", "font": "Arial", "size": 24, "emphasized": True, "id": "l1"},
        {"type": "annotate", "shape": "platter", "x": 10, "y": 20, "to_x": 200, "to_y": 100, "tint": "#222222", "radius": 12},
        {"type": "ink", "tool": "pen3", "points": [[10, 20], [100, 200]], "color": "red", "width": 3, "speed": 500},
        {"type": "ink", "tool": "selection", "op": "select", "points": [[10, 20], [100, 20], [100, 100]]},
        {"type": "ink", "tool": "bg", "op": "lift"},
        {"type": "ink", "tool": "text1", "x": 10, "y": 20, "text": "Hi there", "color": "#ffffff", "size": 20},
        {"type": "canvas", "op": "create", "id": "c1", "title": "Board"},
        {"type": "review", "x": 10, "y": 20, "duration_ms": 1000},
        {"type": "confirm", "x": 10, "y": 20, "duration_ms": 1000, "label": "Send"},
        {"type": "task_finish", "task_id": 3, "text": "ok"},
        {"type": "ink_move", "x": 100, "y": 200, "speed": 500},
        {"type": "ink_down", "x": 100, "y": 200, "tool": "pen3", "color": "red", "width": 4, "speed": 500},
        {"type": "ink_up", "x": 300, "y": 400, "speed": 600},
        {"type": "stroke", "tool": "pen5", "color": "blue", "width": 6, "speed": 800},
        {"type": "hold", "x": 100, "y": 200, "duration_ms": 300, "speed": 400},
        {"type": "append", "points": [[100, 200], [200, 300]], "speed": 700},
        {"type": "fill", "color": "yellow", "id": "f1", "canvas_id": "c1"},
    ]
    for raw in raw_cases:
        action = normalize_action(raw, 1280, 800)
        line = encode_action_compact_v2(action.to_dict())
        parsed, = parse_compact_plans_v2(line, 1280, 800)
        _compare_roundtrip(action, parsed.action)
    plan = encode_plan_compact_v2(
        {"thought": "t", "actions": [{"type": "click", "x": 1, "y": 2}, {"type": "done", "text": "ok"}], "confidence": 82.5},
        include_thought=True,
    )
    assert plan.endswith("conf=82.5")
    assert [p.action.type for p in parse_compact_plans_v2(plan)] == ["click", "done"]
    assert parse_compact_plans_v2(plan)[0].confidence == 82.5
