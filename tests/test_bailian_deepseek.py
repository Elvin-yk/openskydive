"""Tests for Alibaba Cloud Bailian DeepSeek Flash (deepseek-v4.1-flash-1214) adaptation.

Covers:
- Settings / env / CLI forwarding for reasoning_effort, thinking, action_format, and DASHSCOPE_API_KEY
- OpenAICompatProvider payload shaping (reasoning_effort=low vs thinking={"type":"disabled"}) & bounded frame count
- Streaming SSE where reasoning_content chunks arrive before content chunks (and reasoning-only error handling)
- JSON vs compact DSL factory routing with streaming reasoning_content
- Gateway DeepSeekRealtimeSimAdapter forwarding reasoning_effort / thinking
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.cli import build_parser
from openskydive.config import Settings
from openskydive.gateway import GatewayServer, build_default_registry, create_gateway_app
from openskydive.client import GatewayClient
from openskydive.providers.base import PlanContext, ProviderError
from openskydive.providers.compact_adapter import CompactAdapterProvider
from openskydive.providers.factory import create_provider
from openskydive.providers.openai_compat import OpenAICompatProvider


def _make_ctx(*, with_prev: bool = False) -> PlanContext:
    img = Image.new("RGB", (128, 80), (15, 25, 35))
    prev = Image.new("RGB", (128, 80), (5, 10, 15)) if with_prev else None
    return PlanContext(task="Open Notes", step=1, screen=img, screen_size=(128, 80), prev_screen=prev)


@asynccontextmanager
async def _local_app(routes):
    app = web.Application()
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield port
    finally:
        await runner.cleanup()


def test_settings_and_env_bailian_options(monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_REASONING_EFFORT", "low")
    monkeypatch.setenv("OPENSKYDIVE_THINKING", "disabled")
    monkeypatch.setenv("OPENSKYDIVE_ACTION_FORMAT", "compact")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-bailian-env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    s = Settings(
        provider="openai",
        model="deepseek-v4.1-flash-1214",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    assert s.effective_reasoning_effort == "low"
    assert s.effective_thinking == "disabled"
    assert s.effective_action_format == "compact"
    assert s.effective_api_key == "sk-bailian-env"

    # Explicit settings override environment variables.
    s2 = Settings(
        provider="openai",
        model="deepseek-v4.1-flash-1214",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        reasoning_effort="medium",
        thinking="enabled",
        action_format="json",
    )
    assert s2.effective_reasoning_effort == "medium"
    assert s2.effective_thinking == "enabled"
    assert s2.effective_action_format == "json"


def test_openai_compat_payload_thinking_modes_and_bounded_frames():
    ctx_single = _make_ctx(with_prev=False)
    ctx_dual = _make_ctx(with_prev=True)

    # Default omits both fields for full backwards compatibility.
    p_default = OpenAICompatProvider(model="deepseek-v4.1-flash-1214", api_key="k")
    payload_default = p_default._payload(ctx_single)
    assert "reasoning_effort" not in payload_default
    assert "thinking" not in payload_default
    images_single = [b for b in payload_default["messages"][1]["content"] if b.get("type") == "image_url"]
    assert len(images_single) == 1

    # reasoning_effort="low"
    p_low = OpenAICompatProvider(model="deepseek-v4.1-flash-1214", api_key="k", reasoning_effort="low")
    payload_low = p_low._payload(ctx_dual)
    assert payload_low["reasoning_effort"] == "low"
    assert "thinking" not in payload_low
    images_dual = [b for b in payload_low["messages"][1]["content"] if b.get("type") == "image_url"]
    assert len(images_dual) == 2  # strictly bounded well below Bailian's 250-image hard cap

    # thinking="disabled" suppresses reasoning_effort to avoid conflicting upstream params.
    p_disabled = OpenAICompatProvider(
        model="deepseek-v4.1-flash-1214",
        api_key="k",
        reasoning_effort="low",
        thinking="disabled",
    )
    payload_disabled = p_disabled._payload(ctx_single)
    assert payload_disabled["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in payload_disabled

    # thinking="enabled" + reasoning_effort="low" sends both.
    p_enabled = OpenAICompatProvider(
        model="deepseek-v4.1-flash-1214",
        api_key="k",
        reasoning_effort="low",
        thinking="enabled",
    )
    payload_enabled = p_enabled._payload(ctx_single)
    assert payload_enabled["thinking"] == {"type": "enabled"}
    assert payload_enabled["reasoning_effort"] == "low"


def test_openai_compat_sse_reasoning_content_before_content_and_complete_text():
    seen_bodies: list[dict[str, Any]] = []

    async def stream_handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        seen_bodies.append(body)
        if not body.get("stream", False):
            return web.json_response(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "checking safety risk...",
                                "content": '{"decision":"allow","category":"benign","reason":"safe click"}',
                            },
                        }
                    ]
                }
            )
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"choices": [{"delta": {"role": "assistant", "content": None, "reasoning_content": "先定位 Notes 图标"}}]},
            {"choices": [{"delta": {"content": None, "reasoning_content": "，坐标在 (40, 30)。"}}]},
            {"choices": [{"delta": {"reasoning_content": None, "content": '{"thought":"open notes","action":'}}]},
            {"choices": [{"delta": {"content": '{"type":"click","x":40,"y":30,"label":"Notes icon"}}'}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 512, "completion_tokens": 64, "total_tokens": 576}},
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def reasoning_only_handler(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"choices": [{"delta": {"content": None, "reasoning_content": "thinking forever..."}}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def scenario():
        async with _local_app(
            [
                ("POST", "/compatible-mode/v1/chat/completions", stream_handler),
                ("POST", "/reasoning-only/v1/chat/completions", reasoning_only_handler),
            ]
        ) as port:
            provider = OpenAICompatProvider(
                model="deepseek-v4.1-flash-1214",
                base_url=f"http://127.0.0.1:{port}/compatible-mode/v1",
                api_key="sk-test",
                reasoning_effort="low",
            )
            plan = await provider.plan(_make_ctx())
            assert plan.action.type == "click"
            assert (plan.action.x, plan.action.y) == (40, 30)
            assert provider.last_reasoning == "先定位 Notes 图标，坐标在 (40, 30)。"
            assert provider.last_usage.total_tokens == 576
            assert seen_bodies[0]["reasoning_effort"] == "low"

            # complete_text (tier-2 safety monitor) also forwards reasoning_effort and captures reasoning_content.
            review = await provider.complete_text("sys", "user", max_tokens=160)
            assert json.loads(review)["decision"] == "allow"
            assert seen_bodies[1]["reasoning_effort"] == "low"
            assert provider.last_reasoning == "checking safety risk..."

            # Content-block list with thinking block filters out thinking text.
            chunks = []
            async for ch in provider._consume_json_response(
                {
                    "choices": [
                        {
                            "delta": {
                                "content": [
                                    {"type": "thinking", "text": "private scratchpad"},
                                    {"type": "text", "text": '{"action":{"type":"done"}}'},
                                ]
                            }
                        }
                    ]
                },
                stream=True,
            ):
                chunks.append(ch)
            assert "".join(chunks) == '{"action":{"type":"done"}}'
            assert "private scratchpad" in provider.last_reasoning

            # Reasoning-only stream raises an actionable ProviderError instead of empty output.
            p_empty = OpenAICompatProvider(
                model="deepseek-v4.1-flash-1214",
                base_url=f"http://127.0.0.1:{port}/reasoning-only/v1",
                api_key="sk-test",
                reasoning_effort="high",
            )
            with pytest.raises(ProviderError, match="reasoning_content"):
                async for _ in p_empty.stream_raw(_make_ctx()):
                    pass

    asyncio.run(scenario())


def test_factory_compact_dsl_and_cli_flags():
    seen_bodies: list[dict[str, Any]] = []

    async def compact_handler(request: web.Request) -> web.StreamResponse:
        seen_bodies.append(await request.json())
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"choices": [{"delta": {"reasoning_content": "click notes icon quickly"}}]},
            {"choices": [{"delta": {"content": "click 40 30 Notes icon\n"}}]},
            {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}},
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def scenario():
        async with _local_app([("POST", "/v1/chat/completions", compact_handler)]) as port:
            settings = Settings(
                provider="openai",
                model="deepseek-v4.1-flash-1214",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="sk-test",
                thinking="disabled",
                action_format="compact",
            )
            provider = create_provider(settings)
            assert isinstance(provider.l3, CompactAdapterProvider)
            chunks = [c async for c in provider.stream_raw(_make_ctx())]
            parsed = json.loads("".join(chunks).strip())
            assert parsed["action"]["type"] == "click"
            assert (parsed["action"]["x"], parsed["action"]["y"]) == (40, 30)
            assert seen_bodies[0]["thinking"] == {"type": "disabled"}
            assert "reasoning_effort" not in seen_bodies[0]

    asyncio.run(scenario())

    # CLI flags on bench and run subcommands.
    parser = build_parser()
    bench_args = parser.parse_args(
        [
            "bench",
            "--provider",
            "deepseek",
            "--model",
            "deepseek-v4.1-flash-1214",
            "--base-url",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "--reasoning-effort",
            "low",
            "--thinking",
            "disabled",
            "--action-format",
            "compact",
        ]
    )
    assert bench_args.provider == "deepseek"
    assert bench_args.reasoning_effort == "low"
    assert bench_args.thinking == "disabled"
    assert bench_args.action_format == "compact"


def test_gateway_deepseek_adapter_forwards_thinking_options():
    seen_bodies: list[dict[str, Any]] = []

    async def fake_bailian(request: web.Request) -> web.StreamResponse:
        seen_bodies.append(await request.json())
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"choices": [{"delta": {"reasoning_content": "plan step"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "content": json.dumps(
                                {"thought": "done", "message": "ok", "action": {"type": "done", "text": "finished"}}
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            },
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def scenario():
        ds_app = web.Application()
        ds_app.router.add_post("/v1/chat/completions", fake_bailian)
        async with TestServer(ds_app) as ds_server:
            ds_url = str(ds_server.make_url("/v1"))
            for mode_kwargs, check in (
                ({"reasoning_effort": "low", "thinking": ""}, lambda b: b.get("reasoning_effort") == "low" and "thinking" not in b),
                ({"reasoning_effort": "low", "thinking": "disabled"}, lambda b: b.get("thinking") == {"type": "disabled"} and "reasoning_effort" not in b),
            ):
                seen_bodies.clear()
                gw_settings = Settings(
                    provider="deepseek",
                    model="deepseek-v4.1-flash-1214",
                    base_url=ds_url,
                    api_key="sk-bailian-test",
                    **mode_kwargs,
                )
                gw_app = create_gateway_app(registry=build_default_registry(gw_settings))
                async with TestServer(gw_app) as gw_server:
                    gw_url = str(gw_server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                    client = GatewayClient(gw_url)
                    await client.connect()
                    await client.create_session(task="test bailian gateway", mode="realtime")
                    img = Image.new("RGB", (128, 80), (10, 20, 30))
                    obs_seq, _, _ = await client.send_frame(img, screen_size=(128, 80))
                    await client.request_turn(obs_seq=obs_seq, step=1)
                    while True:
                        ev = await client.next_event(timeout=5.0)
                        assert ev is not None
                        if ev["type"] in {"turn.completed", "turn.failed"}:
                            assert ev["type"] == "turn.completed"
                            break
                    await client.close()
                assert seen_bodies and check(seen_bodies[0])

    asyncio.run(scenario())


def test_openai_compat_sse_without_blank_lines_and_bench_metadata():
    from openskydive.bench import BenchTask, format_summary, run_benchmark

    async def no_blank_sse_handler(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        # Emit SSE lines separated by single '\n' (no blank line) with reasoning_content before content.
        events = [
            {"choices": [{"delta": {"reasoning_content": "step 1 thought"}}]},
            {"choices": [{"delta": {"content": '{"thought":"finish","action":{"type":"done","text":"ok"}}'}}]},
            {"choices": [], "usage": {"prompt_tokens": 200, "completion_tokens": 25, "total_tokens": 225}},
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n")
        await resp.write_eof()
        return resp

    async def scenario():
        async with _local_app([("POST", "/v1/chat/completions", no_blank_sse_handler)]) as port:
            settings = Settings(
                provider="openai",
                model="deepseek-v4.1-flash-1214",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="sk-test",
                reasoning_effort="low",
                monitor="off",
                step_delay_ms=0,
                cursor_speed=0,
            )
            task = BenchTask("smoke-done", "Finish immediately", lambda _d: True)
            summary = await run_benchmark([task], repeat=1, settings=settings)
            assert summary["successes"] == 1
            assert summary["total_input_tokens"] == 200
            assert summary["total_output_tokens"] == 25
            assert summary["config"]["model"] == "deepseek-v4.1-flash-1214"
            assert summary["config"]["reasoning_effort"] == "low"
            assert summary["config"]["action_format"] == "json"
            text = format_summary(summary)
            assert "deepseek-v4.1-flash-1214" in text
            assert "reasoning_effort=low" in text

    asyncio.run(scenario())


def test_openai_compat_and_deepseek_gateway_enable_trust_env(monkeypatch):
    import aiohttp
    from openskydive.providers import openai_compat
    from openskydive.gateway import deepseek_realtime
    from openskydive.gateway.adapters import SessionConfig

    seen_trust_env: list[bool] = []
    real_cls = aiohttp.ClientSession

    def spy_client_session(*args, **kwargs):
        seen_trust_env.append(bool(kwargs.get("trust_env", False)))
        return real_cls(*args, **kwargs)

    monkeypatch.setattr(openai_compat.aiohttp, "ClientSession", spy_client_session)
    monkeypatch.setattr(deepseek_realtime.aiohttp, "ClientSession", spy_client_session)

    async def ok_handler(request: web.Request) -> web.Response:
        return web.json_response({"choices": [{"message": {"content": '{"action":{"type":"done","text":"ok"}}'}}]})

    async def scenario():
        async with _local_app([("POST", "/v1/chat/completions", ok_handler)]) as port:
            p = OpenAICompatProvider(model="deepseek-v4.1-flash-1214", base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
            await p.plan(_make_ctx())
            await p.complete_text("sys", "user")
            sess = deepseek_realtime._DeepSeekRealtimeSession(
                SessionConfig(session_id="s1", task="t"),
                model="deepseek-v4.1-flash-1214",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="k",
            )
            try:
                await sess._ensure_http()
            finally:
                await sess.close()

    asyncio.run(scenario())
    assert seen_trust_env == [True, True, True]
