"""Exercise provider, parser and dispatcher together using only a local stub and synthetic pixels."""

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult, Runtime
from openskydive.config import Settings
from openskydive.store import Store


class RecordingRuntime(Runtime):
    def __init__(self, size, *, fail=False):
        self._size = size
        self.fail = fail
        self.inputs = []

    @property
    def size(self):
        return self._size

    async def capture(self):
        return Image.new("RGB", self.size, "white" if self.inputs else "black")

    async def execute(self, action, **kwargs):
        self.inputs.append(action)
        return ActionResult(False, "Target unavailable") if self.fail else ActionResult(True, "Delivered")


async def _run(runtime, steps, *, stream=True):
    requests = []

    async def chat(request):
        body = await request.json()
        requests.append(body["messages"])
        batch = steps if len(requests) == 1 else [{"type": "done", "text": "Checked new frame"}]
        call = {
            "index": 0, "id": f"call_{len(requests)}", "type": "function",
            "function": {"name": "desktop", "arguments": json.dumps({"steps": batch})},
        }
        event = {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}
        return web.Response(content_type="text/event-stream", text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    async with TestServer(app) as server:
        settings = Settings(
            provider="openai", base_url=str(server.make_url("/v1")), model="stub", api_key="stub",
            local_fast_commands=False, monitor="off", step_delay_ms=0, stream_actions=stream,
        )
        store = Store(":memory:")
        engine = AgentEngine(settings, runtime, store)
        try:
            result = await asyncio.wait_for(engine.run_task("Interact with the canvas"), timeout=8)
            assert result["status"] == "done", result["events"]
            return requests
        finally:
            await engine.close()
            store.close()


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
@pytest.mark.parametrize("kind", ["click", "drag"])
def test_tool_coordinates_reach_runtime_once_in_native_pixels(size, kind):
    runtime = RecordingRuntime(size)
    step = {"type": kind, "label": "Canvas", "x": 500, "y": 500}
    if kind == "drag":
        step.update(to_x=750, to_y=250)
    asyncio.run(_run(runtime, [step]))
    (action,) = runtime.inputs
    w, h = size
    assert action.type == kind
    assert (action.x, action.y) == pytest.approx((w // 2, h // 2), abs=2)
    if kind == "drag":
        target = (round((w - 1) * 0.75), round((h - 1) * 0.25))
        assert (action.to_x, action.to_y) == pytest.approx(target, abs=2)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("fail", [True, False])
def test_dispatch_checks_new_screen_before_done_and_drops_failed_batch_tail(stream, fail):
    runtime = RecordingRuntime((960, 540), fail=fail)
    steps = [{"type": "click", "x": 500, "y": 500, "label": "Canvas"}]
    if fail:
        steps.extend([{"type": "type", "text": "stale text"}, {"type": "key", "keys": "enter"}])
    steps.append({"type": "done", "text": "Premature completion"})
    requests = asyncio.run(_run(runtime, steps, stream=stream))
    assert [a.type for a in runtime.inputs] == ["click"]
    assert len(requests) == 2, "The model must see the updated screen before declaring success"
    first, second = requests
    images = [
        [part["image_url"]["url"] for part in messages[-1]["content"] if part["type"] == "image_url"]
        for messages in (first, second)
    ]
    assert images[0] and images[1] and images[0][-1] != images[1][-1]
    if fail:
        assert any("Target unavailable" in str(msg["content"]) for msg in second)


def test_shortcut_and_type_share_a_turn_but_launch_needs_a_new_frame():
    text = {"type": "type", "text": "2048"}
    focus = {"type": "key", "keys": "ctrl+l"}
    runtime = RecordingRuntime((960, 540))
    requests = asyncio.run(_run(runtime, [focus, text]))
    assert len(requests) == 2
    assert [a.type for a in runtime.inputs] == ["key", "type"]

    runtime = RecordingRuntime((960, 540))
    asyncio.run(_run(runtime, [{"type": "open_app", "text": "browser"}, focus, text]))
    assert [a.type for a in runtime.inputs] == ["open_app"]


def test_focus_change_discards_pending_typing():
    class ChangingWindow(RecordingRuntime):
        def foreground_window_id(self):
            return 2 if self.inputs else 1

    runtime = ChangingWindow((960, 540))
    requests = asyncio.run(_run(runtime, [
        {"type": "key", "keys": "ctrl+l"}, {"type": "type", "text": "2048"},
    ]))
    assert [a.type for a in runtime.inputs] == ["key"]
    assert "Foreground window changed" in str(requests[1])
