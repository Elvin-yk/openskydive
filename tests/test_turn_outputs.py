"""Pixel JSON, JSON Schema, and tools must converge at the same desktop point."""

import asyncio
import base64
import json
import re
from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image, JpegImagePlugin

from benchmarks.turn_smoke import on_icon, verdict
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.overlay_engine import OverlayEngine
from openskydive.backends.virtual import VirtualDesktop, VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.stt import GatewaySTT
from openskydive.gateway.sglang_realtime import _ANNOTATION_REGEX
from openskydive.providers.base import PlanContext, ProviderError, build_system_prompt
from openskydive.providers.codex import _output_schema
from openskydive.providers.openai_compat import OpenAICompatProvider, _decode_json_schema, _desktop_tool, _pixel_action_schema
from openskydive.store import Store

from time_limits import HANG_S


class ScaledRuntime(VirtualRuntime):
    def __init__(self):
        super().__init__()
        self.desktop.overlay = OverlayEngine(self.size)

    @property
    def size(self):
        return (3840, 2160)

    async def capture(self):
        return Image.new("RGB", self.size, "#121314")


@pytest.mark.parametrize("gateway", [False, True])
@pytest.mark.parametrize("format", ["pixel", "json_schema", "tools", "json_object", "tool_content", "compact"])
@pytest.mark.parametrize("kind", ["click", "ink", "group", "finish"])
def test_scaled_observation_converts_a_model_point_once(gateway, format, kind):
    grouped = kind in {"group", "finish"}
    finish = kind == "finish"

    async def scenario():
        calls = []
        frames = []

        async def handle(request):
            payload = await request.json()
            calls.append(payload)
            if len(calls) == 1:
                # Read the actual observation rather than assuming a desktop size.
                images = [
                    part["image_url"]["url"]
                    for msg in payload["messages"] if isinstance(msg["content"], list)
                    for part in msg["content"] if part["type"] == "image_url"
                ]
                with Image.open(BytesIO(base64.b64decode(images[-1].split(",", 1)[1]))) as frame:
                    x, y = frame.width // 2, frame.height // 2
                    frames.append((x, y))
                    assert min(frame.getpixel((10, 10))) < 245
                    if not gateway:
                        assert frame.size == (1920, 1080)
                    if format == "compact":
                        assert JpegImagePlugin.get_sampling(frame) == (2 if kind == "click" else 0)
            else:
                x, y = 0, 0
            action = {"type": "click", "x": x, "y": y, "label": "Center"}
            if kind != "click":
                action = {"type": "ink", "tool": "pen", "points": [[0, 0], [x, y]], "color": "blue"}
            if len(calls) != 1:
                action = {"type": "done", "text": "end"}
            group = grouped and len(calls) == 1
            actions = [action]
            if group:
                actions.append({"type": "annotate", "shape": "ellipse", "x": x, "y": y,
                                "to_x": x + x // 2, "to_y": y + y // 2, "fill": "#ff0000"})
                actions.extend({"type": "annotate", "shape": "circle", "x": 60 + i * 60, "y": 110,
                                "radius": 20} for i in range(5 if finish else 6))
                if finish:
                    actions.append({"type": "done", "text": "end"})
            if format == "tools":
                name = "desktop" if kind == "click" else "draw"
                assert payload["tools"][0]["function"]["name"] == name
                if group:
                    # Draw takes center and radii in image pixels. Other encodings
                    # describe the very same ellipse by its opposite corners.
                    actions[1] = {"type": "annotate", "shape": "ellipse", "x": x + x // 4, "y": y + y // 4,
                                  "rx": x // 4, "ry": y // 4, "fill": "#ff0000"}
                arguments = {"steps": actions} if kind == "click" else {"actions": actions}
                message = {"tool_calls": [{"type": "function", "id": f"call_{len(calls)}", "index": 0,
                                           "function": {"name": name, "arguments": json.dumps(arguments)}}]}
            elif format == "compact":
                command = f"pen color=blue 0,0 {x},{y}" if kind != "click" else f"click {x} {y} Center"
                if group:
                    command += f"\nellipse {x} {y} {x + x // 2} {y + y // 2} fill=#ff0000"
                    command += "".join(f"\ncircle {60 + i * 60} 110 20" for i in range(5 if finish else 6))
                    if finish:
                        command += "\ndone end"
                message = {"content": command if len(calls) == 1 else "done end"}
            else:
                data = {"actions": actions} if group or (format == "json_schema" and kind != "click") else {"action": action}
                message = {"content": json.dumps(data)}
            return web.json_response({"choices": [{"index": 0, "message": message}]})

        model = web.Application()
        model.router.add_post("/v1/chat/completions", handle)
        async with TestServer(model) as http:
            settings = Settings(
                provider="openai", base_url=str(http.make_url("/v1")), model="synthetic", api_key="local",
                monitor="off", vision_only=True, gateway_profile="step", step_delay_ms=0,
                openai_tool_calling=format in {"tools", "tool_content"},
                openai_json_format=format if format in {"json_schema", "json_object", "compact"} else "pixel",
            )
            registry = AdapterRegistry()
            registry.register(StepProviderAdapter(
                route="local", provider_factory=lambda: OpenAICompatProvider(
                    model="synthetic", base_url=settings.base_url, api_key="local",
                    tool_calling=settings.openai_tool_calling, json_format=settings.openai_json_format,
                ),
            ))
            async with TestServer(create_gateway_app(registry=registry, stt=GatewaySTT(backend="off"))) as gw:
                if gateway:
                    settings.update({"gateway_url": str(gw.make_url("/"))})
                runtime, store = ScaledRuntime(), Store(":memory:")
                runtime.execute = AsyncMock(wraps=runtime.execute) if kind != "click" else AsyncMock(return_value=ActionResult())
                engine = AgentEngine(settings, runtime, store)
                try:
                    task = "Draw a freehand stroke on the overlay" if kind == "ink" else "Click the center"
                    if grouped:
                        task = "把这七个错误标出来" if finish else "把这八个错误标出来"
                    result = await asyncio.wait_for(engine.run_task(task), HANG_S)
                    if format == "tool_content" and kind != "click":
                        # Even valid JSON content is not a draw call. A fresh
                        # attempt must keep the selected tool and paint nothing.
                        assert result["status"] == "error"
                        assert len(calls) == 2
                        assert all(call["tools"][0]["function"]["name"] == "draw" for call in calls)
                        runtime.execute.assert_not_awaited()
                        return
                    assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
                    assert runtime.execute.await_count == (7 if finish else 8 if grouped else 1)
                    action = runtime.execute.await_args_list[0].args[0]
                    assert action.type == ("ink" if grouped else kind)
                    if grouped:
                        oval = runtime.execute.await_args_list[1].args[0]
                        assert oval.shape == "ellipse" and abs(oval.to_x - 2880) <= 6
                        assert abs(oval.to_y - 1620) <= 6
                        assert len({e["data"]["obs_seq"] for e in result["events"]
                                    if e["type"] == "action" and e["data"]["action"]["type"] != "done"}) == 1
                    if kind != "click":
                        assert action.tool == "pen" and action.color == "blue"
                        assert action.points[0] == [0, 0]
                        x, y = action.points[1]
                        assert runtime.overlay_snapshot()["screen"] == [3840, 2160]
                    else:
                        x, y = action.x, action.y
                    assert abs(x - 1920) <= 5 and abs(y - 1080) <= 5
                    assert len(calls) == (1 if finish else 2)
                    observations = [e["data"] for e in result["events"] if e["type"] == "observation"]
                    checks = [e["data"] for e in result["events"] if e["type"] == "drawing_checked"]
                    assert len(checks) == int(finish)
                    waits = [e["data"] for e in result["events"] if e["type"] == "action"
                             and "proposal_ms" in e["data"]]
                    if kind == "click":
                        assert not waits and all("drawing_stats" not in obs for obs in observations)
                    else:
                        assert [a["step"] for a in waits] == [obs["step"] for obs in observations]
                        assert waits[0]["response_action_count"] == (8 if grouped else 1)
                        assert all(a["proposal_ms"] >= 0 for a in waits)
                        assert [e["drawing_stats"]["held_marks"] for e in observations + checks] == [
                            0, 7 if finish else 8 if grouped else 1,
                        ]
                        assert all("drawing_stats" not in json.dumps(c) and "proposal_ms" not in json.dumps(c)
                                   for c in calls)
                    if kind == "group":
                        cx, cy = frames[0]
                        text = " ".join(p["text"] for p in calls[1]["messages"][-1]["content"] if p["type"] == "text")
                        assert f"ellipse {cx} {cy} {cx + cx // 2} {cy + cy // 2} fill=#ff0000" in text
                        assert f"pen color=blue 0,0 {cx},{cy}" in text
                        assert "2880,1620" not in text
                    assert ("tools" in calls[0]) == (format in {"tools", "tool_content"})
                    assert ("response_format" in calls[0]) == (format in {"json_schema", "json_object"})
                    if format == "json_object":
                        assert calls[0]["response_format"] == {"type": "json_object"}
                        assert "integer pixels" in calls[0]["messages"][0]["content"]
                    if format == "tool_content":
                        messages = calls[1]["messages"]
                        assert any(msg["role"] == "assistant" and "Center" in msg["content"] for msg in messages)
                    if format == "tools" and kind in {"ink", "group"}:
                        messages = calls[1]["messages"]
                        assert [msg["role"] for msg in messages] == ["system", "user"]
                        text = "\n".join(part["text"] for part in messages[-1]["content"] if part["type"] == "text")
                        assert "Delivered overlay marks (Compact):\npen color=blue 0,0" in text
                        assert sum(part["type"] == "image_url" for part in messages[-1]["content"]) == 1
                    if format == "json_schema":
                        assert calls[0]["response_format"]["type"] == "json_schema"
                        assert "open_app" not in json.dumps(calls[0]["response_format"])
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("format", ["json_schema", "json_object", "tools", "compact"])
@pytest.mark.parametrize("profile_width", [None, 400, 401])
def test_step_gateway_converts_small_frame_pixels_to_inclusive_wire_coordinates(format, profile_width):
    from openskydive.gateway.adapters import SessionConfig, TurnRequest
    from openskydive.protocol import encode_frame_message, validate_frame_message
    from openskydive.protocol.client_v2 import build_profile
    from openskydive.providers.base import Provider
    from openskydive.providers.openai_compat import _decode_direct_compact, _decode_json_object, _tool_actions

    action = {"type": "click", "x": 398, "y": 299, "label": "Target"}

    class PixelProvider(Provider):
        async def stream_raw(self, ctx):
            if format == "tools":
                yield json.dumps({"action": _tool_actions([action], ctx)[0]})
            elif format == "compact":
                yield _decode_direct_compact("click 398 299 Target", ctx)
            else:
                decode = _decode_json_schema if format == "json_schema" else _decode_json_object
                yield decode(json.dumps({"action": action}), ctx)

    async def scenario():
        adapter = StepProviderAdapter(route="local", provider_factory=PixelProvider)
        metadata = {}
        if profile_width:
            metadata["model_profile"] = build_profile(
                format="compact" if format == "compact" else "json",
                coord_space="pixel", frame={"width": profile_width, "height": 300},
            )
        session = await adapter.open(SessionConfig(session_id="small", mode="step", task="Pick target", metadata=metadata))
        try:
            frame, _ = encode_frame_message(Image.new("RGB", (400, 300)), session_id="small", frame_seq=1,
                                            screen_size=(400, 300))
            req = TurnRequest(session_id="small", turn_id="t1", obs_seq=1, step=1,
                              frame=validate_frame_message(frame, expected_session_id="small"))
            events = [e async for e in session.infer(req)]
            sent = [e.data["action"] for e in events if e.kind == "action"]
            if profile_width == 401:
                assert not sent and any(e.kind == "error" for e in events)
            else:
                assert sent == [{**action, "x": 997, "y": 1000}]
        finally:
            await session.close()

    asyncio.run(scenario())


def test_inclusive_coordinates_are_mapped_to_native_edges_without_intermediate_rounding():
    from openskydive.providers.openai_compat import _decode_json_object

    ctx = PlanContext("Drag", 1, Image.new("RGB", (1280, 720)), (3840, 2160), action_frame_size=(1280, 720))
    proposal = {"type": "drag", "x": 0, "y": 719, "to_x": 1279, "to_y": 172}
    result = _decode_json_object(json.dumps({"action": proposal}), ctx)
    assert json.loads(result)["action"] == {"type": "drag", "x": 0, "y": 2159, "to_x": 3839, "to_y": 516}
    assert ctx.response_frame_size == (3840, 2160)
    for wrong in (-1, 1280, 0.2, "500", True):
        with pytest.raises(ProviderError):
            _decode_json_object(json.dumps({"action": {**proposal, "x": wrong}}), ctx)
    for other in (result + result, '{"actions":[]}', '{"action":{"type":"drag","end_x":25}}',
                  '{"action":{"type":"done"},"action":{"type":"key","keys":"left"}}',
                  '{"action":{"type":"key","keys":"left","keys":"right"}}',
                  '{"action":{"type":"click","x":2,"y":3,"mouse_button":"right"}}'):
        with pytest.raises(ProviderError):
            _decode_json_object(other, ctx)


def test_normalized_history_does_not_mix_native_and_model_coordinates():
    ctx = PlanContext("Choose", 2, Image.new("RGB", (1280, 720)), (3840, 2160), history=[{
        "action": {"type": "click", "label": "Center", "x": 1920, "y": 1080},
        "describe": "click (1920, 1080) — Center", "detail": "click at (1920, 1080).", "ok": True,
    }])
    client = OpenAICompatProvider(model="fake", base_url="http://localhost/v1", json_format="json_object")
    history = client._payload(ctx)["messages"][-1]["content"][0]["text"]
    assert "Center" in history and "1920" not in history and "1080" not in history


def test_thinking_flag_is_specific_to_official_flash_actions():
    ctx = PlanContext("Locate", 1, Image.new("RGB", (80, 50)), (80, 50))
    for host, model, expected in [
        ("api.deepseek.com", "deepseek-flash", {"type": "disabled"}),
        ("api.deepseek.com", "another", None),
        ("api.deepseek.com.example.org", "deepseek-flash", None),
    ]:
        client = OpenAICompatProvider(model=model, base_url=f"https://{host}/v1", json_format="json_object")
        assert client._tool_payload([]).get("thinking") == client._payload(ctx).get("thinking") == expected


@pytest.mark.parametrize("bad", [
    '{"action":{"type":"click","x":1280,"y":0,"label":"A"}}',
    '{"action":{"type":"click","x":-1,"y":250,"label":"A"}}',
    '{"action":{"type":"click","x":true,"y":50,"label":"A"}}',
    '{"action":{"type":"open_app","text":"test"}}',
    '{"action":{"type":"annotate","shape":"circle","text":"missing coordinates"}}',
    '{"action":{"type":"done","text":"ok"}}{"action":{"type":"click"}}',
    '{"actions":[{"type":"click","x":5,"y":5}]}',
    '{"action":',
])
def test_structured_json_requires_one_complete_permitted_action(bad):
    ctx = PlanContext("Select the icon", 1, Image.new("RGB", (1280, 800)), (1280, 800), metadata={"vision_only": True})
    with pytest.raises(ProviderError):
        _decode_json_schema(bad, ctx)


@pytest.mark.parametrize("kind", ["click", "double_click", "right_click"])
def test_structured_pointer_actions_can_omit_an_unknown_label(kind):
    ctx = PlanContext("Open the result", 1, Image.new("RGB", (800, 600)), (800, 600))
    action = {"type": kind, "x": 480, "y": 220}
    for value in (action, {**action, "label": "Visible title"}):
        decoded = json.loads(_decode_json_schema(json.dumps({"action": value}), ctx))["action"]
        assert decoded["type"] == kind and decoded.get("label") == value.get("label")
        options = _output_schema(ctx)["properties"]["steps"]["items"]["anyOf"]
        assert any(kind in v["properties"]["type"]["enum"] and set(v["required"]) == set(value) for v in options)
    ctx.metadata["entry_stage"] = "taskbar"
    with pytest.raises(ProviderError):
        _decode_json_schema(json.dumps({"action": action}), ctx)
    options = _output_schema(ctx)["properties"]["steps"]["items"]["anyOf"]
    assert all("label" in v["required"] for v in options if "click" in v["properties"]["type"]["enum"])


def test_structured_json_read_only_schema_and_edges():
    ctx = PlanContext("Locate", 1, Image.new("RGB", (1280, 800)), (1280, 800), metadata={"read_only": True})
    options = _pixel_action_schema(ctx)["properties"]["action"]["anyOf"]
    assert {t for v in options for t in v["properties"]["type"]["enum"]} == {"annotate", "ink", "ask", "done"}
    for option in options:
        for field, spec in option["properties"].items():
            if field in {"x", "y", "to_x", "to_y"}:
                assert (spec["minimum"], spec["maximum"]) == (0, 1279 if field.endswith("x") else 799)
    annotation = {"type": "annotate", "shape": "circle", "text": "edge", "x": 0, "y": 799}
    decoded = json.loads(_decode_json_schema(json.dumps({"action": annotation}), ctx))
    assert ctx.coordinate_source == "schema_pixel"
    assert decoded["action"]["x"] == 0 and decoded["action"]["y"] == 799


@pytest.mark.parametrize("stage,kind", [("taskbar", "click"), ("literal", "type")])
def test_editor_stage_constrains_the_model_without_granting_permission(stage, kind):
    ctx = PlanContext("Click the editor and type hello", 1, Image.new("RGB", (640, 480)), (640, 480),
                      metadata={"entry_stage": stage})
    prompt = build_system_prompt(ctx, single_action=True)
    assert ctx.entry_instruction in prompt and f'"type":"{kind}"' in prompt and '"type":"ask"' in prompt
    assert '"type":"key"' not in prompt and '"type":"done"' not in prompt
    variants = _pixel_action_schema(ctx)["properties"]["action"]["anyOf"]
    assert {k for v in variants for k in v["properties"]["type"]["enum"]} == {kind, "ask"}
    tool = _desktop_tool(vision_only=False, response_types=ctx.response_types)["function"]
    assert "read-only" not in tool["description"]
    assert set(tool["parameters"]["properties"]["steps"]["items"]["properties"]["type"]["enum"]) == {kind, "ask"}
    with pytest.raises(ProviderError):
        _decode_json_schema('{"action":{"type":"key","keys":"ctrl+n"}}', ctx)
    ctx.metadata["read_only"] = True
    assert kind not in ctx.response_types


def test_editor_tools_refresh_the_step_and_reject_a_stale_click():
    async def scenario():
        payloads = []

        async def handle(request):
            payloads.append(await request.json())
            click = {"type": "click", "x": 134, "y": 462, "label": "Sublime Text"}
            call = {"type": "function", "id": "call", "index": 0,
                    "function": {"name": "desktop", "arguments": json.dumps({"steps": [click]})}}
            return web.json_response({"choices": [{"index": 0, "message": {"tool_calls": [call]}}]})

        model = web.Application()
        model.router.add_post("/v1/chat/completions", handle)
        async with TestServer(model) as http:
            client = OpenAICompatProvider(model="fake", base_url=str(http.make_url("/v1")), tool_calling=True)
            ctx = PlanContext("Click the editor and type hello", 1, Image.new("RGB", (640, 480)), (640, 480),
                              metadata={"entry_stage": "taskbar"})
            try:
                assert [chunk async for chunk in client.stream_raw(ctx)]
                launch = ctx.entry_instruction
                ctx.step = 2
                ctx.history = [{"step": 1, "ok": True, "detail": "Activated the editor."}]
                ctx.metadata["entry_stage"] = "literal"
                with pytest.raises(ProviderError, match="single allowed action"):
                    _ = [chunk async for chunk in client.stream_raw(ctx)]
                assert launch in payloads[0]["messages"][0]["content"]
                assert launch not in payloads[1]["messages"][0]["content"]
                assert ctx.entry_instruction in payloads[1]["messages"][0]["content"]
                structured = OpenAICompatProvider(model="fake", base_url=str(http.make_url("/v1")), json_format="json_schema")
                assert "stop with done" not in str(structured._payload(ctx)["messages"])
            finally:
                await client.aclose()

    asyncio.run(scenario())


def test_normalized_review_prompt_and_schema_exclude_more_input():
    ctx = PlanContext("Check the result", 2, Image.new("RGB", (640, 480)), (640, 480),
                      metadata={"read_only": True, "review_only": True, "text_submitted": True})
    prompt = build_system_prompt(ctx, single_action=True)
    assert '"type":"done"' in prompt and '"type":"ask"' in prompt and "ask for verification" in prompt
    assert "click" not in prompt and "annotate" not in prompt
    options = _pixel_action_schema(ctx)["properties"]["action"]["anyOf"]
    assert {k for v in options for k in v["properties"]["type"]["enum"]} == {"ask", "done"}
    ctx.metadata["text_submitted"] = False
    assert "entered text" not in build_system_prompt(ctx, single_action=True)


def test_single_location_output_constraints_require_a_marker_or_question():
    ctx = PlanContext("Point out the icon", 1, Image.new("RGB", (640, 480)), (640, 480),
                      metadata={"read_only": True, "requires_annotation": True})
    options = _pixel_action_schema(ctx)["properties"]["action"]["anyOf"]
    assert {k for v in options for k in v["properties"]["type"]["enum"]} == {"annotate", "ask"}
    with pytest.raises(ProviderError):
        _decode_json_schema('{"action":{"type":"done","text":"done"}}', ctx)
    tool = _desktop_tool(vision_only=False, response_types=ctx.response_types)
    steps = tool["function"]["parameters"]["properties"]["steps"]
    assert set(steps["items"]["properties"]["type"]["enum"]) == {"annotate", "ask"}
    for text in ("ask Which icon?", "annotate circle 1 2 3 4 Test", "annotate rect 32 45 64 90"):
        assert re.fullmatch(_ANNOTATION_REGEX, text)
    for text in ("done", "annotate rect 1 2", "annotate circle 1 2 3 4\nclick 1 2", "click 1 2",
                 "annotate   circle 1 2 3 4", "ask    "):
        assert not re.fullmatch(_ANNOTATION_REGEX, text)


def test_structured_output_refusal_never_falls_back_to_pixel_json():
    async def scenario():
        calls = []

        async def refuse(request):
            calls.append(await request.json())
            return web.json_response({"error": "response_format is unsupported"}, status=400)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", refuse)
        async with TestServer(app) as http:
            p = OpenAICompatProvider(model="fake", base_url=str(http.make_url("/v1")), json_format="json_schema")
            ctx = PlanContext("Locate", 1, Image.new("RGB", (640, 480)), (640, 480))
            with pytest.raises(ProviderError):
                _ = [chunk async for chunk in p.stream_raw(ctx)]
        assert len(calls) == 1 and "response_format" in calls[0]

    asyncio.run(scenario())


def test_offline_verifier_checks_effect_geometry_and_extra_input():
    desktop = VirtualDesktop()
    box = desktop.icon_rect(0)
    rect = {"type": "annotate", "shape": "rect", "x": 45, "y": 88, "to_x": 109, "to_y": 160}
    assert on_icon(rect, box)
    assert not on_icon({**rect, "to_x": 900}, box)
    assert not on_icon({"shape": "circle", "x": 45, "y": 88}, box)
    assert verdict(desktop, "notes", "locate", "done", [rect])
    assert not verdict(desktop, "notes", "locate", "done", [rect, rect])
    sequence = [{"type": "click"}, {"type": "done"}]
    assert not verdict(desktop, "notes", "open", "done", sequence)
    desktop.active_app = "notes"
    assert verdict(desktop, "notes", "open", "done", sequence)
    assert not verdict(desktop, "notes", "open", "done", [*sequence[:1], *sequence])
    typed = [sequence[0], {"type": "type"}, sequence[-1]]
    desktop.notes_text = "双语"
    assert verdict(desktop, "双语", "type", "done", typed)
    assert not verdict(desktop, "双语", "type", "done", [typed[0], typed[1], *typed[1:]])
    desktop.notes_text += "双语"
    assert not verdict(desktop, "双语", "type", "done", typed)
    selected = [sequence[0], *sequence]
    desktop.active_app, desktop.selected_file = "files", desktop.files[0]
    assert verdict(desktop, desktop.selected_file, "select", "done", selected)
    desktop.files.pop()
    assert not verdict(desktop, desktop.selected_file, "select", "done", selected)
