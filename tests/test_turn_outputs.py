"""Pixel JSON, normalized schema, and tools must converge at the same desktop point."""

import asyncio
import json
import re
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from benchmarks.turn_smoke import on_icon, verdict
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualDesktop, VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.stt import GatewaySTT
from openskydive.gateway.sglang_realtime import _ANNOTATION_REGEX
from openskydive.providers.base import PlanContext, ProviderError
from openskydive.providers.openai_compat import OpenAICompatProvider, _decode_normalized, _desktop_tool, _normalized_schema
from openskydive.store import Store


class ScaledRuntime(VirtualRuntime):
    @property
    def size(self):
        return (3840, 2160)

    async def capture(self):
        return Image.new("RGB", self.size, "#121314")


@pytest.mark.parametrize("gateway", [False, True])
@pytest.mark.parametrize("format", ["pixel", "norm1000", "tools"])
def test_scaled_observation_converts_a_model_point_once(gateway, format):
    async def scenario():
        calls = []

        async def handle(request):
            payload = await request.json()
            calls.append(payload)
            x, y = (640, 360) if format == "pixel" else (500, 500)
            action = {"type": "click", "x": x, "y": y, "label": "Center"}
            if len(calls) != 1:
                action = {"type": "done", "text": "end"}
            if format == "tools":
                message = {"tool_calls": [{"type": "function", "id": f"call_{len(calls)}", "index": 0,
                                           "function": {"name": "desktop", "arguments": json.dumps({"steps": [action]})}}]}
            else:
                message = {"content": json.dumps({"action": action})}
            return web.json_response({"choices": [{"index": 0, "message": message}]})

        model = web.Application()
        model.router.add_post("/v1/chat/completions", handle)
        async with TestServer(model) as http:
            settings = Settings(
                provider="openai", base_url=str(http.make_url("/v1")), model="synthetic", api_key="local",
                monitor="off", vision_only=True, gateway_profile="step", step_delay_ms=0,
                openai_tool_calling=format == "tools", openai_json_format="norm1000" if format == "norm1000" else "pixel",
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
                runtime.execute = AsyncMock(return_value=ActionResult())
                engine = AgentEngine(settings, runtime, store)
                try:
                    result = await asyncio.wait_for(engine.run_task("Click the center"), 8)
                    assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
                    runtime.execute.assert_awaited_once()
                    action = runtime.execute.await_args.args[0]
                    assert abs(action.x - 1920) <= 5 and abs(action.y - 1080) <= 5
                    assert len(calls) == 2
                    assert ("tools" in calls[0]) == (format == "tools")
                    assert ("response_format" in calls[0]) == (format == "norm1000")
                    if format == "norm1000":
                        assert calls[0]["response_format"]["type"] == "json_schema"
                        assert "open_app" not in json.dumps(calls[0]["response_format"])
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("bad", [
    '{"action":{"type":"click","x":1000,"y":0,"label":"A"}}',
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
        _decode_normalized(bad, ctx)


def test_structured_json_read_only_schema_and_edges():
    ctx = PlanContext("Locate", 1, Image.new("RGB", (1280, 800)), (1280, 800), metadata={"read_only": True})
    options = _normalized_schema(ctx)["properties"]["action"]["anyOf"]
    assert {t for v in options for t in v["properties"]["type"]["enum"]} == {"annotate", "ask", "done"}
    annotation = {"type": "annotate", "shape": "circle", "text": "edge", "x": 0, "y": 999}
    decoded = json.loads(_decode_normalized(json.dumps({"action": annotation}), ctx))
    assert decoded["action"]["x"] == 0 and decoded["action"]["y"] == 799


def test_single_location_output_constraints_require_a_marker_or_question():
    ctx = PlanContext("Point out the icon", 1, Image.new("RGB", (640, 480)), (640, 480),
                      metadata={"read_only": True, "requires_annotation": True})
    options = _normalized_schema(ctx)["properties"]["action"]["anyOf"]
    assert {k for v in options for k in v["properties"]["type"]["enum"]} == {"annotate", "ask"}
    with pytest.raises(ProviderError):
        _decode_normalized('{"action":{"type":"done","text":"done"}}', ctx)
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
            p = OpenAICompatProvider(model="fake", base_url=str(http.make_url("/v1")), json_format="norm1000")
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
