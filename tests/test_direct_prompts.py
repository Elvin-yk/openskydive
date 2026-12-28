"""Exercise the prompt examples through both real Direct decoders without a model."""

import asyncio
import json
from unittest.mock import AsyncMock

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
import pytest

from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers.base import PlanContext
from openskydive.providers.desktop_stream import decode_desktop
from openskydive.providers.openai_compat import (
    OpenAICompatProvider, _build_direct_compact_system_prompt, _build_tool_system_prompt,
    _decode_direct_compact, _tool_actions,
)
from openskydive.store import Store


def context(**meta):
    return PlanContext("Inspect the current view", 1, Image.new("RGB", (320, 180)), (320, 180), metadata=meta)


def examples(prompt):
    return dict(line.split(" -> ", 1) for line in prompt.splitlines() if " -> " in line)


@pytest.mark.parametrize("meta,expected", [
    ({}, {"click", "type", "key", "wait", "drag", "scroll"}),
    ({"vision_only": True}, {"click", "type", "key", "wait", "drag", "scroll"}),
    ({"entry_stage": "taskbar"}, {"click", "ask"}),
    ({"entry_stage": "literal"}, {"type", "ask"}),
    ({"next_arrow": "left"}, {"key", "ask"}),
    ({"next_arrow": "right", "arrow_setup": True}, {"click", "wait", "ask"}),
    ({"next_arrow": "down", "arrow_setup": True, "setup_sent": True}, {"click", "wait", "key", "ask"}),
    ({"read_only": True}, {"annotate", "ask"}),
    ({"requires_annotation": True}, {"annotate", "ask"}),
    ({"review_only": True}, {"ask"}),
])
def test_direct_examples_decode_to_the_same_allowed_actions(meta, expected):
    ctx = context(**meta)
    tool = _build_tool_system_prompt(ctx)
    compact = _build_direct_compact_system_prompt(ctx)
    calls, commands = examples(tool), examples(compact)
    kinds = set()
    for situation, arguments in calls.items():
        assert set(json.loads(arguments)) == {"steps"}
        parsed = decode_desktop(arguments, vision_only=ctx.vision_only, frame_size=ctx.pixel_frame)
        action, = _tool_actions(parsed["steps"], ctx)
        assert json.loads(_decode_direct_compact(commands.pop(situation), ctx))["action"] == action
        kinds.add(action["type"])
        if action["type"] == "key" and ctx.next_arrow:
            assert action["keys"] == ctx.next_arrow
        if ctx.entry_instruction and action["type"] == "click":
            assert action["label"] in situation
    assert kinds == expected
    # Final answers use plain chat text in tool mode and a done command in Compact.
    finals = [json.loads(_decode_direct_compact(cmd, ctx))["action"]["type"] for cmd in commands.values()]
    assert finals == (["done"] if not ctx.response_types or "done" in ctx.response_types else [])
    assert "{" not in compact and "task_completed" not in compact
    if ctx.vision_only or ctx.response_types:
        assert "open_app" not in tool + compact
    if ctx.response_types and "key" not in ctx.response_types:
        assert "ctrl+a" not in (tool + compact).lower()
        assert "next key must be" not in tool + compact


def test_examples_do_not_enter_drawing_or_cli():
    ctx = context(read_only=True, drawing=True)
    assert not examples(_build_direct_compact_system_prompt(ctx))
    assert not examples(_build_tool_system_prompt(ctx))
    assert not examples(_build_tool_system_prompt(context(), cli=True))


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("reason,fragment", [
    ("invalid_step", "integer pixel bounds"),
    ("extra_fields", "Drop optional flags"),
    ("batch", "second proposal"),
    ("read_only", "read-only"),
    ("premature_done", "client count"),
    ("private-model-output", "exact format"),
])
def test_action_retry_uses_fixed_transient_feedback(compact, reason, fragment):
    provider = OpenAICompatProvider(
        model="deepseek-flash", base_url="https://api.deepseek.com/v1",
        tool_calling=not compact, json_format="compact" if compact else "pixel",
    )
    ctx = context(retry_envelope=True, action_rejection=reason, vision_only=True)
    if compact:
        payload, _, saved, _, _ = provider._direct_compact_payload(ctx)
        messages = payload["messages"]
    else:
        messages = provider._build_tool_messages(ctx)
        if reason == "extra_fields":
            fragment = "Omit unused keys"
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "private-model-output" not in repr(messages)
    assert fragment in repr(messages[-1])
    assert "rejected before execution" not in messages[0]["content"]
    if compact:
        assert "rejected before execution" not in repr(saved)
    else:
        provider._conv_messages = messages
        provider._strip_ephemeral_tool_text()
        assert "rejected before execution" not in repr(provider._conv_messages)


def test_compact_retry_replaces_invalid_reply_and_dispatches_only_the_fresh_action(monkeypatch):
    async def run():
        seen = []

        async def chat(request):
            seen.append(await request.json())
            reply = ["click 99999 99999 private-bad-label", "key tab", "done Finished"][len(seen) - 1]
            return web.json_response({"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]})

        app = web.Application()
        app.router.add_post("/fixture", chat)
        async with TestServer(app) as server:
            monkeypatch.setattr("openskydive.providers.openai_compat._chat_url",
                                lambda _: str(server.make_url("/fixture")))
            cfg = Settings(provider="deepseek", model="deepseek-flash", base_url="https://api.deepseek.com/v1",
                           api_key="test", openai_tool_calling=False, openai_json_format="compact",
                           vision_only=True, local_fast_commands=False, max_steps=5, step_delay_ms=0, monitor="off")
            runtime, store = VirtualRuntime(), Store(":memory:")
            runtime.execute = AsyncMock(return_value=ActionResult())
            engine = AgentEngine(cfg, runtime, store)
            try:
                result = await asyncio.wait_for(engine.run_task("Move focus to the next field"), 8)
                assert result["status"] == "done"
                assert len(seen) == 3 and all("tools" not in body for body in seen)
                assert "Independent examples" in seen[0]["messages"][0]["content"]
                assert "integer pixel bounds" in repr(seen[1]["messages"][-1])
                assert "rejected before execution" not in repr(seen[2])
                assert "private-bad-label" not in repr(seen)
                runtime.execute.assert_awaited_once()
                assert runtime.execute.await_args.args[0].keys == "tab"
            finally:
                await engine.close()
                runtime.close()
                store.close()

    asyncio.run(run())
