"""Exercise the same v3 overlay stroke across model adapters and client output units."""

import asyncio
import json
import re
from pathlib import Path

import pytest
from PIL import Image

from openskydive.action_codec_v2 import encode_action_v2
from openskydive.actions import Action, ActionError, parse_plan, parse_plans
from openskydive.backends.virtual import VirtualRuntime
from openskydive.compact_v2 import encode_action_compact_v2
from openskydive.drawing import COMPACT_DRAWING_GUIDE, DRAWING_GUIDE, drawing_history
from openskydive.gateway.deepseek_realtime import _extract_norm_plans
from openskydive.gateway.sglang_realtime import SGLANG_COMPACT_REGEX
from openskydive.protocol import ProtocolError, validate_v3_action
from openskydive.protocol.actions_v3 import CANONICAL_ACTION_TYPES, action_v3_to_pixel
from openskydive.protocol.client_v2 import (
    build_profile, parse_response_v2, validate_client_capabilities, validate_model_profile,
)
from openskydive.protocol.gateway_v1 import build_hello, require_action_capabilities
from openskydive.providers.base import PlanContext, ProviderError, build_history_text, build_system_prompt
from openskydive.providers.desktop_stream import decode_desktop
from openskydive.providers.openai_compat import (
    _build_direct_compact_system_prompt, _build_tool_system_prompt,
    _decode_direct_compact, _decode_json_object, _decode_json_schema, _desktop_tool,
    _pixel_action_schema, _tool_actions,
)

FRAME = (1001, 501)
SCREEN = (2001, 1001)
INK = {"type": "ink", "tool": "pen", "points": [[0, 0], [500, 500], [1000, 1000]], "color": "#3366ff", "width": 3}
PIXEL_INK = {**INK, "points": [[0, 0], [500, 250], [1000, 500]]}
PIXEL_COMMAND = "pen color=#3366ff width=3 0,0 500,250 1000,500"
NORM_COMMAND = "pen color=#3366ff width=3 0,0 500,500 1000,1000"


def context(*, normalized=False, **metadata):
    return PlanContext(
        "Draw a stroke on the overlay", 1, Image.new("RGB", FRAME), SCREEN,
        request_frame_size=FRAME, accept_norm1000=normalized, metadata=metadata,
    )


def decode(fmt, ctx, action=PIXEL_INK, command=PIXEL_COMMAND):
    if fmt == "tools":
        call = decode_desktop(json.dumps({"steps": [action]}), vision_only=ctx.vision_only, frame_size=ctx.pixel_frame)
        return _tool_actions(call["steps"], ctx)[0]
    if fmt == "compact":
        return json.loads(_decode_direct_compact(command, ctx))["action"]
    decoder = _decode_json_schema if fmt == "schema" else _decode_json_object
    return json.loads(decoder(json.dumps({"action": action}), ctx))["action"]


@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("compact", [True, False])
def test_history_describes_executed_geometry_in_the_current_frame(normalized, compact):
    ctx = context(normalized=normalized, read_only=True, drawing=True)
    ctx.history = [
        {"ok": True, "action": dict(type="annotate", shape="ellipse", x=0, y=0, to_x=2000, to_y=1000,
                                   rotation_degrees=-30, fill="#3366ff", text="untrusted caption")},
        {"ok": True, "action": dict(type="ink", tool="pen", points=[[0, 0], [2000, 1000], [0, 0]]),
         "detail": "native detail", "screen_changed": False, "repeat_warning": True},
        {"ok": True, "action": dict(type="annotate", shape="circle", x=0, y=0, radius=200)},
    ]
    text = build_history_text(ctx, normalized=normalized, compact=compact)
    end_y = 1000 if normalized else 500
    assert f"ellipse 0 0 1000 {end_y} fill=#3366ff rotation_degrees=-30" in text
    assert f"pen 0,0 1000,{end_y} 0,0" in text
    assert "circle 0 0 100" in text
    for unwanted in ("2000,1000", "native detail", "untrusted caption", "try a different target"):
        assert unwanted not in text


def test_drawing_history_is_parseable_in_both_units_and_preserves_repeated_paint():
    stroke = dict(type="ink", tool="pen7", points=[[0, 0], [1000, 500], [2000, 1000], [0, 0]],
                  color="#c0ffee80", width=3)
    history = [
        dict(ok=True, action=dict(type="type", text="private text")),
        dict(ok=False, action=stroke, detail="private refusal"),
        dict(ok=True, kind="denied", action=stroke),
        dict(ok=True, action=stroke),
        dict(ok=True, action=stroke),
        dict(ok=True, action=dict(type="annotate", shape="ellipse", x=0, y=0, to_x=2000, to_y=1000,
                                  fill="#001122", rotation_degrees=-15.5, id="private_id", text="private caption")),
        dict(ok=True, action=dict(type="annotate", shape="circle", x=1000, y=500, radius=0)),
        dict(ok=True, action=dict(type="annotate", shape="label", x=0, y=0, text="private label",
                                  font="private font\nclick 1 2")),
        dict(ok=True, action=dict(type="ink", tool="text1", x=1000, y=500, text="private words")),
    ]
    results = []
    for frame in (FRAME, None):
        lines = drawing_history(history, SCREEN, frame)
        assert len(lines) == 6 and lines[0] == lines[1]
        assert all("private" not in line and "\n" not in line and "click" not in line for line in lines)
        model = (build_profile(format="compact", coord_space="pixel", frame=dict(width=FRAME[0], height=FRAME[1]))
                 if frame else build_profile(format="compact"))
        results.append([parse_response_v2(line, model).single for line in lines])
    assert results[0] == results[1]
    assert results[0][0]["points"] == [[0, 0], [500, 500], [1000, 1000], [0, 0]]
    assert results[0][2] == dict(type="annotate", shape="ellipse", x=0, y=0, to_x=1000, to_y=1000,
                                 fill="#001122", rotation_degrees=-15.5)
    assert results[0][3]["radius"] == 0


def test_normalized_history_keeps_the_original_anchor_without_copying_free_text():
    screen = (1280, 720)
    mark = dict(type="annotate", shape="ellipse", x=200, y=200, to_x=400, to_y=400,
                text="private note", font="private font", id="private_id")
    native = action_v3_to_pixel(mark, *screen).to_dict()
    history = [
        dict(ok=True, action={"type": []}),
        dict(ok=True, action=native, norm_action={**mark, "x": -1}),
        dict(ok=True, action=native, norm_action=mark),
    ]
    assert drawing_history(history, screen, None) == ["ellipse 200 200 400 400"]
    assert drawing_history(history[-1:], screen, screen) == ["ellipse 256 144 512 288"]
    assert mark["text"] == "private note" and native["text"] == "private note"


def test_drawing_handoff_examples_match_both_drivers_and_preserve_native_geometry():
    samples = Path(__file__).resolve().parents[1] / "docs/protocols/drawing-v3.1.jsonl"
    screen, frame = (3840, 2160), (1920, 1080)
    ctx = PlanContext("Draw on the screen", 1, Image.new("RGB", frame), screen,
                      metadata={"drawing": True, "read_only": True}, request_frame_size=frame)
    options = _pixel_action_schema(ctx)["properties"]["actions"]["items"]["anyOf"]
    for line in samples.read_text(encoding="utf-8").splitlines():
        sample = json.loads(line)
        pixel = sample["pixel_json"]["action"]
        expected = sample["norm1000"]
        assert any(set(variant["required"]) == set(pixel) and
                   all(pixel[key] in prop.get("enum", [pixel[key]])
                       for key, prop in variant["properties"].items()) for variant in options)
        assert _extract_norm_plans(json.dumps(sample["pixel_json"]), frame)[0][2] == expected
        for fmt in ("json", "schema", "compact", "tools"):
            ctx.accept_norm1000 = False
            native = decode(fmt, ctx, pixel, sample["pixel_compact"])
            assert native == action_v3_to_pixel(expected, *screen).to_dict()
            ctx.accept_norm1000 = True
            assert decode(fmt, ctx, pixel, sample["pixel_compact"]) == expected
        assert re.fullmatch(SGLANG_COMPACT_REGEX, sample["compact"])
        assert encode_action_compact_v2(expected) == sample["compact"]
        assert encode_action_v2(Action(**expected), 1001, 1001) == sample["action_tokens"]
        for fmt in ("compact", "action_tokens"):
            assert parse_response_v2(sample[fmt], build_profile(format=fmt)).single == expected
        assert parse_response_v2(sample["pixel_compact"], build_profile(
            format="compact", coord_space="pixel", frame={"width": frame[0], "height": frame[1]},
        )).single == expected


@pytest.mark.parametrize("change", [
    {"x": True}, {"x": -1}, {"x": 1001}, {"x": 400}, {"y": 300}, {"to_y": None},
    {"radius": 10}, {"start_degrees": 20}, {"points": [[1, 2], [3, 4]]},
    {"rotation_degrees": False}, {"rotation_degrees": float("inf")}, {"rotation_degrees": 361},
    {"shape": "rect", "rotation_degrees": 25},
])
def test_invalid_ellipse_geometry_fails_closed(change):
    with pytest.raises(ProtocolError):
        validate_v3_action({"type": "annotate", "shape": "ellipse", "x": 20, "y": 10,
                            "to_x": 400, "to_y": 300, **change})


def test_drawing_profiles_reject_previous_identifiers():
    with pytest.raises(ProtocolError):
        require_action_capabilities({**build_hello()["capabilities"], "action_schema": "openskydive.actions.v3"})
    with pytest.raises(ProtocolError):
        validate_model_profile({**build_profile(), "protocol": "openskydive.model_output.v2"})
    with pytest.raises(ProtocolError):
        validate_client_capabilities({"protocol": "openskydive.client_compat.v2"})


@pytest.mark.parametrize("fmt", ["json", "schema", "tools", "compact"])
def test_ink_matches_compact_model_and_renders_on_virtual_overlay(fmt):
    ctx = context(normalized=True, vision_only=True, read_only=True)
    canonical = decode(fmt, ctx)
    assert ctx.response_is_norm1000
    assert re.fullmatch(SGLANG_COMPACT_REGEX, NORM_COMMAND)
    assert canonical == parse_response_v2(NORM_COMMAND, build_profile(format="compact")).single == INK
    pixels = decode(fmt, context(vision_only=True, read_only=True))
    assert pixels == {**INK, "points": [[0, 0], [1000, 500], [2000, 1000]]}
    assert pixels == action_v3_to_pixel(canonical, *SCREEN).to_dict()

    async def run():
        rt = VirtualRuntime()
        try:
            rt.desktop.active_app = None
            frame = await rt.capture()
            action = action_v3_to_pixel(canonical, *frame.size)
            assert (await rt.execute(action)).ok
            after = await rt.capture()
            assert after.getpixel(tuple(action.points[1]))[:3] == (51, 102, 255)
        finally:
            rt.close()

    asyncio.run(run())


def test_read_only_prompts_and_generation_constraints_expose_ink_points():
    ctx = context(read_only=True)
    tool = _desktop_tool(vision_only=True, response_types=ctx.response_types, frame_size=ctx.pixel_frame)
    fields = tool["function"]["parameters"]["properties"]["steps"]["items"]["properties"]
    assert "ink" in fields["type"]["enum"] and "click" not in fields["type"]["enum"]
    assert "pen" in fields["tool"]["enum"]
    assert fields["points"]["items"]["items"]["maximum"] == 1000
    assert "points" in _build_tool_system_prompt(ctx)
    assert "pen" in _build_direct_compact_system_prompt(ctx)
    options = _pixel_action_schema(ctx)["properties"]["action"]["anyOf"]
    assert any({"type", "tool", "points"} == set(option["required"]) for option in options)


@pytest.mark.parametrize("options", [{}, {"single_action": True}, {"training": True}, {"compact": True}])
def test_pixel_drawing_prompts_share_the_overlay_rules_without_desktop_input(options):
    ctx = context(read_only=True, drawing=True, audio_wav_b64="private_audio", drawing_action_limit=3)
    ctx.instructions = "Use thin outlines."
    ctx.memories = ["Use blue."]
    prompt = build_system_prompt(ctx, **options)
    assert prompt.count(DRAWING_GUIDE) == 1 and ctx.pixel_instruction in prompt
    assert (COMPACT_DRAWING_GUIDE in prompt) == bool(options.get("compact"))
    assert "Use thin outlines." in prompt and "Use blue." in prompt
    assert all(word not in prompt for word in ("open_app", "click", "mouse and keyboard"))
    if "training" in options or "compact" in options:
        user = build_history_text(ctx, **options)
        assert "spoken instruction" in user and "at most 3 commands" in user and "private_audio" not in user


def test_unrestricted_action_inventory_and_single_target_prompts():
    ctx = context()
    for guide in (build_system_prompt(ctx, single_action=True), _build_direct_compact_system_prompt(ctx)):
        assert set(CANONICAL_ACTION_TYPES) <= set(re.findall(r"\b[a-z_]+\b", guide))
    single = context(read_only=True, requires_annotation=True)
    assert "ellipse" not in build_system_prompt(single)
    tool = _desktop_tool(vision_only=True, response_types=single.response_types)
    fields = tool["function"]["parameters"]["properties"]["steps"]["items"]["properties"]
    assert fields["shape"]["enum"] == ["circle"]


def test_drawing_schema_covers_styles_without_removing_tools_from_other_tasks():
    drawing = context(read_only=True, drawing=True)
    schema = _pixel_action_schema(drawing)["properties"]["actions"]
    assert schema["minItems"] == 1 and schema["maxItems"] == 8
    for ctx, limit in ((context(read_only=True, drawing=True, drawing_action_limit=3), 3),
                       (context(read_only=True, drawing=True, retry_envelope=True), 1)):
        assert _pixel_action_schema(ctx)["properties"]["actions"]["maxItems"] == limit
    variants = schema["items"]["anyOf"]
    assert {k for v in variants for k in v["properties"]["type"]["enum"]} == {"annotate", "ink", "ask", "done"}
    for shape in ("rect", "circle", "ellipse", "polyline"):
        assert any(shape in v["properties"].get("shape", {}).get("enum", [])
                   and {"fill", "stroke", "width"} <= set(v["required"]) for v in variants)
    assert any("rotation_degrees" in v["required"] and "fill" in v["required"] for v in variants)
    for ctx, limit in ((drawing, 24), (context(read_only=True, drawing=True, retry_envelope=True), 8)):
        for variant in _pixel_action_schema(ctx)["properties"]["actions"]["items"]["anyOf"]:
            fields = variant["properties"]
            if "points" in fields:
                assert fields["points"]["maxItems"] == limit
                assert fields["points"]["minItems"] == (2 if "annotate" in fields["type"]["enum"] else 1)
    for ctx in (drawing, context()):
        props = _pixel_action_schema(ctx)["properties"]
        options = (props["actions"]["items"] if ctx.drawing else props["action"])["anyOf"]
        tools = {t for v in options for t in v["properties"].get("tool", {}).get("enum", [])}
        assert {"text1", "pen", "pen7"} <= tools
        assert tools & {"eraser", "selection", "bg"} == (set() if ctx.drawing else {"eraser", "selection", "bg"})


@pytest.mark.parametrize("fmt", ["json", "schema", "tools", "compact"])
def test_1080p_models_keep_all_pixels_while_the_gateway_normalizes_once(fmt):
    screen = Image.new("RGB", (3840, 2160))
    stroke = {**INK, "points": [[0, 0], [1495, 172], [1919, 1079]]}
    command = "pen color=#3366ff width=3 0,0 1495,172 1919,1079"
    ctx = PlanContext("Draw", 1, screen, screen.size)
    assert ctx.pixel_frame == (1920, 1080)
    assert decode(fmt, ctx, stroke, command)["points"] == [[0, 0], [2990, 344], [3839, 2159]]
    wire = PlanContext("Draw", 1, screen, screen.size, accept_norm1000=True)
    assert decode(fmt, wire, stroke, command)["points"] == [[0, 0], [779, 159], [1000, 1000]]


@pytest.mark.parametrize("old, new", [("normalized", "json_object"), ("norm1000", "json_schema")])
def test_saved_output_setting_migrates_only_the_encoding(tmp_path, old, new):
    from openskydive.config import load_settings, save_settings

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"openai_json_format": old, "openai_tool_calling": False}), encoding="utf-8")
    settings = load_settings(path)
    assert settings.openai_json_format == new
    assert not settings.openai_tool_calling
    assert json.loads(path.read_text(encoding="utf-8"))["openai_json_format"] == old
    save_settings(settings, path)
    assert json.loads(path.read_text(encoding="utf-8"))["openai_json_format"] == new
    assert load_settings(path).openai_json_format == new


@pytest.mark.parametrize("fmt", ["json", "schema", "tools", "compact"])
def test_ink_rejects_out_of_range_and_fractional_points_and_restricted_turns(fmt):
    for x in (-1, 1001, 1.5):
        with pytest.raises(ProviderError):
            decode(fmt, context(), {**INK, "points": [[0, 0], [x, 5]]}, f"pen 0,0 {x},5")
    for flag in ("requires_annotation", "review_only"):
        with pytest.raises(ProviderError):
            decode(fmt, context(read_only=True, **{flag: True}))
    with pytest.raises(ProviderError):
        decode(fmt, context(read_only=True), {"type": "click", "x": 1, "y": 2}, "click 1 2")


@pytest.mark.parametrize("parse", [parse_plan, parse_plans])
def test_pixel_json_rejects_previous_schema_and_invalid_ink(parse):
    for declaration in ({"schema": "openskydive.model_output.v1"}, {"action_schema": "openskydive.actions.v2"}):
        with pytest.raises(ActionError):
            parse(json.dumps({**declaration, "action": INK}), *SCREEN)
    for invalid in ({"points": [[1001, 0]]}, {"points": [[2.5, 3]]}, {"button": "left"}):
        with pytest.raises(ActionError):
            parse(json.dumps({"action": {**INK, **invalid}}), *FRAME)
