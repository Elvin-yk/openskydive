"""Exercise the same v3 overlay stroke across model adapters and client output units."""

import asyncio
import json
import re

import pytest
from PIL import Image

from openskydive.actions import ActionError, parse_plan, parse_plans
from openskydive.backends.virtual import VirtualRuntime
from openskydive.gateway.sglang_realtime import SGLANG_COMPACT_REGEX
from openskydive.protocol.actions_v3 import action_v3_to_pixel
from openskydive.protocol.client_v2 import build_profile, parse_response_v2
from openskydive.providers.base import PlanContext, ProviderError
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
