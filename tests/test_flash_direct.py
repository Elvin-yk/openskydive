"""Direct Flash requests through a loopback server and a virtual desktop."""

import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers.base import ActionEnvelopeError, PlanContext, ProviderError
from openskydive.providers.factory import create_provider
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.providers.split_actions import SplitHistory
from openskydive.providers.visual_feedback import VisualFeedback
from openskydive.server import create_app
from openskydive.store import Store

from time_limits import HANG_S


def settings(codec="split_tools", **options):
    return Settings(provider="deepseek", model="deepseek-flash", base_url="https://api.deepseek.com/v1",
                    api_key="test", openai_tool_calling=codec != "compact", monitor="off",
                    openai_json_format="pixel" if codec == "tools" else codec, local_fast_commands=False,
                    step_delay_ms=0, **options)


def frame(step=1, color="black", history=None, **metadata):
    image = Image.new("RGB", (320, 180), color)
    return PlanContext("Check the selected item", step, image, image.size, history=history or [],
                       metadata=metadata, observed_at=step * 1.25)


def call(name, values, number="1"):
    return {"type": "function", "id": str(number),
            "function": {"name": name, "arguments": json.dumps(values)}}


def reply(name, values, *, number="1", reason="tool_calls", reasoning=None):
    message = {"tool_calls": [call(name, values, number)]}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {"choices": [{"message": message, "finish_reason": reason}]}


def pictures(payload):
    return [part["image_url"]["url"] for message in payload["messages"]
            if isinstance(message["content"], list) for part in message["content"] if part["type"] == "image_url"]


@asynccontextmanager
async def service(monkeypatch, responses):
    requests = []

    async def handler(request):
        requests.append(await request.json())
        response = responses[len(requests) - 1]
        if isinstance(response, web.Response):
            return response
        return web.json_response(response)

    app = web.Application(client_max_size=8 * 1024**2)
    app.router.add_post("/mock", handler)
    async with TestServer(app) as http:
        monkeypatch.setattr("openskydive.providers.openai_compat._chat_url", lambda _: str(http.make_url("/mock")))
        yield requests


@pytest.mark.parametrize("codec", ["compact", "tools", "split_tools"])
def test_action_request_uses_only_current_image_and_ephemeral_feedback(monkeypatch, codec):
    async def run():
        action = {"type": "click", "x": 40, "y": 50}
        response = {
            "compact": {"choices": [{"message": {"content": "click 40 50"}, "finish_reason": "stop"}]},
            "tools": reply("desktop", {"steps": [action]}),
            "split_tools": reply("left_click", {"x": 40, "y": 50}, reasoning="Check selection"),
        }[codec]
        async with service(monkeypatch, [response] * 5) as seen:
            provider = create_provider(settings(codec))
            history = []
            try:
                for step, shade in enumerate(["black", "white", "black", "blue", "yellow"], 1):
                    ctx = frame(step, shade, history.copy())
                    if step == 1:
                        ctx.metadata["control_hints"] = [["Button", "temporary-label", 125, 278]]
                    if step == 4:
                        ctx.prev_screen = Image.new("RGB", ctx.screen.size, "green")
                        ctx.metadata["inspect_crop_image"] = Image.new("RGB", (27, 17), "red")
                        ctx.metadata["inspect_crop_box_norm"] = [0, 0, 84, 94]
                    if step == 5:
                        ctx.corrections = ["Select another row"]
                    assert [part async for part in provider.stream_raw(ctx)]
                    assert len(pictures(seen[-1])) == (3 if step == 4 else 1)
                    assert ("temporary-label" in str(seen[-1])) == (step == 1)
                    history.append({"step": step, "ok": True, "action": action, "detail": f"received-{step}"})
                assert pictures(seen[0]) != pictures(seen[1])
                assert "click (40, 50)" in str(seen[1]) and "OK" in str(seen[2])
                assert "1.25 s" in str(seen[2]) and "nearby clicks" in str(seen[2])
                assert "nearby clicks" not in str(seen[3])
                assert "Median interval" not in str(seen[4]) and "Select another row" in str(seen[4])
                if codec == "split_tools":
                    assert "Check selection" in str(seen[1])
                    assert "Earlier controller receipts" in str(seen[4]) and "Check selection" not in str(seen[4])
                    assert [m["role"] for m in seen[4]["messages"]] == ["system", "user"]
                provider.on_task_complete()
                assert provider._feedback.previous is None
            finally:
                await provider.aclose()
    asyncio.run(run())


def test_split_history_preserves_pairing_and_reasoning_boundaries(monkeypatch):
    async def run():
        replies = [
            reply("left_click", {"x": 81, "y": 22}, reasoning="Check visible label"),
            reply("press_key", {"keys": "tab"}, number=2, reasoning="Focus changed"),
            reply("wait", {"duration_ms": 200}, number=3, reasoning="Wait once"),
            reply("press_key", {"keys": "enter"}, number=4),
            reply("done", {"text": "Finished"}, number=5, reasoning="Checked result"),
        ]
        async with service(monkeypatch, replies) as seen:
            provider = create_provider(settings(vision_only=True))
            history = []
            try:
                for n in range(1, 6):
                    ctx = frame(n, history=history.copy(), vision_only=True, active_window="window-secret",
                                control_hints=[["Button", "hidden-label", 500, 500]],
                                virtual_state={"hidden": "answer-secret"})
                    plan = await provider.plan(ctx)
                    history.append({"step": n, "action": plan.action.to_dict(), "ok": True})
                assert [p["thinking"]["type"] for p in seen] == ["enabled"] * 3 + ["disabled", "enabled"]
                for payload in seen:
                    assert all(t["function"]["name"] not in ("open_app", "desktop", "draw") for t in payload["tools"])
                    assert payload["max_tokens"] == 2048 and len(pictures(payload)) == 1
                    assert "-secret" not in str(payload) and "hidden-label" not in str(payload)
                    assert str(payload["messages"]).count(ctx.task) == 1
                assert seen[1]["messages"][-1]["role"] == "tool"
                assert seen[1]["messages"][-1]["tool_call_id"] == "1"
                assert seen[1]["messages"][-2]["reasoning_content"] == "Check visible label"
                assert [m["role"] for m in seen[-1]["messages"][-3:]] == ["assistant", "tool", "user"]
                assert [m["tool_call_id"] for m in seen[-1]["messages"] if m["role"] == "tool"] == list("1234")
            finally:
                await provider.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("mismatch", ["missing", "wrong_step", "another_action", "adjustment", "two", "revision", "resize"])
def test_split_does_not_bind_a_different_receipt(mismatch):
    history = SplitHistory()
    first = frame()
    history.messages(first, [], "", "")
    action = {"type": "click", "x": 0, "y": 1}
    history.proposed(first, {"role": "assistant", "tool_calls": [call("left_click", {"x": 0, "y": 1}, "stale")]}, action, 1)
    item = {"step": 1, "action": action.copy(), "ok": True, "detail": "unrelated"}
    ctx = frame(2, history=[item])
    if mismatch == "missing":
        ctx.history.clear()
    if mismatch == "wrong_step":
        item["step"] = 0
    if mismatch == "another_action":
        item["action"]["type"] = "type"
    if mismatch == "adjustment":
        item["action"]["x"] = 90
    if mismatch == "two":
        ctx.history.append(item)
    if mismatch == "revision":
        ctx.corrections.append("Choose the second one")
    if mismatch == "resize":
        ctx.screen_size = 640, 360
    messages = history.messages(ctx, [], "", "")
    assert "stale" not in str(messages) and "unrelated" not in str(messages)
    assert [m["role"] for m in messages] == ["system", "user"]


@pytest.mark.parametrize("failure", ["extra", "truncated", "early_eof", "prose", "scroll", "batch", "bounds", "wait"])
@pytest.mark.parametrize("recover", [True, False])
def test_split_controller_discards_rejected_proposal_before_retry(monkeypatch, failure, recover):
    async def run():
        prefix = call("type_text", {"text": "never type"})
        broken = {
            "extra": reply("type_text", {"text": "never type", "x": 1}),
            "truncated": reply("type_text", {"text": "never type"}, reason="length"),
            "early_eof": web.Response(content_type="text/event-stream",
                                      text='data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [prefix]}}]}) + '\n\n'),
            "prose": {"choices": [{"message": {"content": "never type"}, "finish_reason": "stop"}]},
            "scroll": reply("scroll", {"x": 1, "y": 1, "amount": 400}),
            "batch": {"choices": [{"message": {"tool_calls": [prefix, prefix]}, "finish_reason": "tool_calls"}]},
            "bounds": reply("left_click", {"x": -1, "y": 0}),
            "wait": reply("wait", {"duration_ms": 20000}),
        }[failure]
        repeated = web.Response(body=broken.body, content_type=broken.content_type) if isinstance(broken, web.Response) else broken
        good = reply("press_key", {"keys": "tab"}, number="new")
        async with service(monkeypatch, [broken, good if recover else repeated, reply("done", {"text": "Finished"})]) as seen:
            runtime, store = VirtualRuntime(), Store(":memory:")
            runtime.execute = AsyncMock(return_value=ActionResult())
            engine = AgentEngine(settings(vision_only=True, max_steps=5), runtime, store)
            try:
                result = await asyncio.wait_for(engine.run_task("Move focus to the next field"), HANG_S)
                if failure in {"early_eof", "bounds"}:
                    assert result["status"] == "error" and len(seen) == 1
                    runtime.execute.assert_not_awaited()
                    return
                assert result["status"] == ("done" if recover else "error")
                assert len(seen) == (3 if recover else 2)
                assert seen[1]["thinking"]["type"] == "disabled"
                assert "never type" not in str(seen)
                assert "rejected before execution" in str(seen[1])
                assert all(len(pictures(p)) == 1 for p in seen)
                if recover:
                    runtime.execute.assert_awaited_once()
                    assert runtime.execute.await_args.args[0].keys == "tab"
                    assert "rejected before execution" not in str(seen[2])
                    assert any(m.get("tool_call_id") == "new" for m in seen[2]["messages"])
                else:
                    runtime.execute.assert_not_awaited()
            finally:
                await engine.close()
                runtime.close()
                store.close()
    asyncio.run(run())


def test_split_tools_do_not_fall_back_or_run_on_other_endpoints(monkeypatch):
    for options in ({"base_url": "https://example.org/v1"}, {"model": "other"}, {"tool_calling": False}):
        args = {"model": "deepseek-flash", "base_url": "https://api.deepseek.com/v1", "tool_calling": True}
        with pytest.raises(ProviderError, match="official"):
            OpenAICompatProvider(**{**args, **options}, json_format="split_tools")

    async def run():
        async with service(monkeypatch, [web.Response(status=400, text="unsupported tools")]) as seen:
            provider = create_provider(settings())
            try:
                with pytest.raises(ProviderError, match="rejected"):
                    await provider.plan(frame())
                assert len(seen) == 1 and provider._tools_supported
                with pytest.raises(ProviderError, match="Direct"):
                    await provider.plan(PlanContext("X", 1, frame().screen, (320, 180), accept_norm1000=True))
                assert len(seen) == 1
            finally:
                await provider.aclose()
    asyncio.run(run())


def test_split_keeps_restricted_turns_and_drawing_tools(monkeypatch):
    async def run():
        responses = [
            reply("left_click", {"x": 20, "y": 20}),
            reply("desktop", {"steps": [{"type": "ask", "text": "Which item?"}]}),
            reply("draw", {"actions": [{"type": "annotate", "shape": "circle", "x": 90, "y": 80, "radius": 20}]}),
            reply("done", {"text": "Finished"}),
        ]
        async with service(monkeypatch, responses) as seen:
            provider = create_provider(settings())
            try:
                for n, meta in enumerate([{}, {"read_only": True}, {"drawing": True}, {}], 1):
                    assert [part async for part in provider.stream_raw(frame(n, **meta))]
                assert "open_app" in [t["function"]["name"] for t in seen[0]["tools"]]
                assert [t["function"]["name"] for t in seen[1]["tools"]] == ["desktop"]
                assert [t["function"]["name"] for t in seen[2]["tools"]] == ["draw"]
                assert all(len(p["messages"]) == 2 for p in seen)
                assert provider.edits_drawings
            finally:
                await provider.aclose()
    asyncio.run(run())


def test_feedback_resets_on_denial_and_missing_receipts():
    feedback = VisualFeedback()
    feedback.observe(frame())
    one = {"step": 1, "action": {"type": "click", "x": 10, "y": 5}, "ok": False, "kind": "denied"}
    feedback.observe(frame(2, history=[one]))
    assert not feedback.hint and feedback.click is None
    feedback.observe(frame(2, history=[one], retry_envelope=True))
    assert len(feedback.times) == 1 and not feedback.hint


@pytest.mark.parametrize("codec", ["compact", "tools", "split_tools"])
def test_unfinished_stream_is_terminal_for_every_flash_action_codec(monkeypatch, codec):
    async def run():
        delta = {
            "tools": {"tool_calls": [call("desktop", {"steps": [{"type": "key", "keys": "enter"}]})]},
            "compact": {"content": "key enter"},
            "split_tools": {"tool_calls": [call("press_key", {"keys": "enter"})]},
        }[codec]
        response = web.Response(content_type="text/event-stream",
                                text="data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n")
        async with service(monkeypatch, [response]) as seen:
            provider = create_provider(settings(codec))
            try:
                with pytest.raises(ProviderError, match="Incomplete desktop response stream") as error:
                    await provider.plan(frame())
                assert not isinstance(error.value, ActionEnvelopeError) and not error.value.retryable
                assert len(seen) == 1 and not provider._last_tool_call_id
            finally:
                await provider.aclose()
    asyncio.run(run())


def test_split_history_bounds_complete_turns_and_recovers_from_slow_inference():
    history = SplitHistory()
    action = {"type": "key", "keys": "tab"}
    receipts = []
    for n in range(1, 68):
        ctx = frame(n, history=receipts.copy())
        messages = history.messages(ctx, [], "", "")
        assert history.think == (n != 2)
        ids = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        assert ids == [str(i) for i in range(max(1, n - 60), n)]
        assert all(messages[i-1]["tool_calls"][0]["id"] == m["tool_call_id"]
                   for i, m in enumerate(messages) if m["role"] == "tool")
        assistant = {"role": "assistant", "content": None, "tool_calls": [call("press_key", {"keys": "tab"}, n)]}
        if history.think:
            assistant["reasoning_content"] = "Prior decision"
        history.proposed(ctx, assistant, action, 5.1 if n == 1 else 1.0)
        receipts.append({"step": n, "action": action.copy(), "ok": True})
    assert str(messages).count(ctx.task) == 1


def test_server_roundtrips_split_tools_without_touching_credentials():
    async def run():
        store = Store(":memory:")
        runtime = VirtualRuntime()
        app = create_app(settings("compact"), runtime=runtime, store=store, persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            patch = {"openai_json_format": "split_tools", "openai_tool_calling": True}
            assert (await client.put("/api/settings", json=patch)).status == 200
            saved = await (await client.get("/api/settings")).json()
            assert all(saved[k] == v for k, v in patch.items())
            assert "test" != saved.get("api_key")
            for bad in ({"openai_tool_calling": False}, {"model": "other"}, {"base_url": "https://other.invalid"}):
                assert (await client.put("/api/settings", json=bad)).status == 400
            rollback = {"openai_tool_calling": False, "openai_json_format": "compact"}
            assert (await client.put("/api/settings", json=rollback)).status == 200
        runtime.close()
        store.close()
    asyncio.run(run())
