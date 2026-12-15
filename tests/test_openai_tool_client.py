"""Tests for Opensky-grade OpenAI-compatible tool calling, open_app launcher, and /api/provider/test."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.actions import Action, parse_plans
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.protocol import validate_norm1000_action
from openskydive.providers.base import PlanContext
from openskydive.providers.openai_compat import OpenAICompatProvider, probe_openai_compat
from openskydive.server import create_app
from openskydive.store import Store


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def test_openai_tool_calling_multiturn_norm1000_and_image_pruning(tmp_path):
    """Verify native desktop tool calling, [0,1000]->4K scaling, multi-turn history, and old-image pruning."""

    async def scenario():
        recorded: list[dict[str, Any]] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            recorded.append(body)
            turn = len(recorded)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            if turn == 1:
                args = json.dumps(
                    {
                        "thought": "Open Notes and click center of 4K screen.",
                        "message": "Opening Notes",
                        "steps": [
                            {"type": "open_app", "text": "notes"},
                            {"type": "click", "x": 500, "y": 500, "label": "Center"},
                        ],
                    }
                )
                # Stream tool_calls in two chunks just like OpenAI/OpenRouter SSE.
                await resp.write(
                    _sse(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_step1",
                                                "type": "function",
                                                "function": {"name": "desktop", "arguments": args[:30]},
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    )
                )
                await resp.write(
                    _sse(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"arguments": args[30:]},
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    )
                )
                await resp.write(_sse({"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 35, "total_tokens": 535}}))
            else:
                # Turn 2: plain text completion (no tool_calls) -> wrapped as done action.
                await resp.write(_sse({"choices": [{"index": 0, "delta": {"content": "All set! Notes is open."}}]}))
                await resp.write(_sse({"choices": [], "usage": {"prompt_tokens": 420, "completion_tokens": 12, "total_tokens": 432}}))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as srv:
            provider = OpenAICompatProvider(
                model="gpt-4.1",
                base_url=str(srv.make_url("/v1")),
                api_key="test-key",
                reuse_connections=True,
                tool_calling=True,
            )
            img = Image.new("RGB", (3840, 2160), (20, 24, 30))

            # Turn 1
            ctx1 = PlanContext(
                task="Open notes and click center",
                step=1,
                screen=img,
                screen_size=(3840, 2160),
                metadata={"mode": "real", "active_window": "Desktop"},
            )
            raw1 = "".join([c async for c in provider.stream_raw(ctx1)])
            plans1 = parse_plans(raw1, 3840, 2160)
            assert len(plans1) == 2
            assert plans1[0].action.type == "open_app"
            assert plans1[0].action.text == "notes"
            assert plans1[1].action.type == "click"
            # norm (500, 500) -> 4K center (~1920, ~1080)
            assert abs((plans1[1].action.x or 0) - 1920) <= 2
            assert abs((plans1[1].action.y or 0) - 1080) <= 2
            assert recorded[0]["tools"][0]["function"]["name"] == "desktop"

            # Turn 2: verify tool result is sent and Turn 1's base64 image was pruned!
            ctx2 = PlanContext(
                task="Open notes and click center",
                step=2,
                screen=img,
                screen_size=(3840, 2160),
                history=[
                    {"describe": 'open "notes"', "ok": True, "detail": "Launched Notes"},
                    {"describe": "click (1920, 1080)", "ok": True, "detail": "Clicked"},
                ],
                metadata={"mode": "real", "active_window": "Notes"},
            )
            raw2 = "".join([c async for c in provider.stream_raw(ctx2)])
            plans2 = parse_plans(raw2, 3840, 2160)
            assert len(plans2) == 1
            assert plans2[0].action.type == "done"
            assert "All set!" in (plans2[0].action.text or "")

            msgs2 = recorded[1]["messages"]
            # [system, user1(pruned), assistant1(tool_call), tool1(result), user2(with image)]
            assert [m["role"] for m in msgs2] == ["system", "user", "assistant", "tool", "user"]
            assert not any(p.get("type") == "image_url" for p in msgs2[1]["content"])
            assert any(p.get("type") == "image_url" for p in msgs2[4]["content"])
            assert "Active window: Notes" in msgs2[4]["content"][0]["text"]
            await provider.aclose()

    asyncio.run(scenario())


def test_openai_tool_calling_400_falls_back_to_json_prompt():
    """If a custom OpenAI-compatible proxy rejects tools with HTTP 400, auto-fallback to JSON text."""

    async def scenario():
        calls = 0

        async def handle_chat(request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            body = await request.json()
            if "tools" in body:
                return web.json_response({"error": {"message": "tools parameter is not supported"}}, status=400)
            return web.json_response(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"thought": "fallback", "action": {"type": "done", "text": "fallback ok"}})
                            }
                        }
                    ]
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as srv:
            provider = OpenAICompatProvider(
                model="custom-vlm",
                base_url=str(srv.make_url("/v1")),
                api_key="k",
                tool_calling=True,
            )
            ctx = PlanContext(task="test", step=1, screen=Image.new("RGB", (640, 400)), screen_size=(640, 400))
            raw = "".join([c async for c in provider.stream_raw(ctx)])
            plans = parse_plans(raw, 640, 400)
            assert calls == 2
            assert plans[0].action.type == "done"
            assert plans[0].action.text == "fallback ok"
            await provider.aclose()

    asyncio.run(scenario())


def test_open_app_canonical_validation_and_virtual_execution(tmp_path):
    norm = validate_norm1000_action({"type": "open_app", "text": "sublime text"})
    assert norm == {"type": "open_app", "text": "sublime text"}

    async def scenario():
        rt = VirtualRuntime()
        from openskydive.backends.virtual import APP_TITLES

        for app, title in [*APP_TITLES.items(), ("notes", "Notepad")]:
            res = await rt.execute(Action(type="open_app", text=title))
            assert res.ok
            assert rt.desktop.active_app == app
        rt.close()

    asyncio.run(scenario())


def test_probe_openai_compat_and_server_endpoint(tmp_path):
    async def scenario():
        async def handle_models(request: web.Request) -> web.Response:
            if request.headers.get("Authorization") != "Bearer good-key":
                return web.json_response({"error": "bad key"}, status=401)
            return web.json_response({"data": [{"id": "gpt-4.1"}, {"id": "claude-sonnet-4"}]})

        mock_api = web.Application()
        mock_api.router.add_get("/v1/models", handle_models)

        async with TestServer(mock_api) as api_srv:
            base = str(api_srv.make_url("/v1"))
            bad = await probe_openai_compat(base_url=base, api_key="wrong")
            assert bad["ok"] is False and bad["status"] == 401

            good = await probe_openai_compat(base_url=base, api_key="good-key")
            assert good["ok"] is True
            assert good["models"] == ["claude-sonnet-4", "gpt-4.1"]

            # Test daemon /api/provider/test endpoint end-to-end.
            rt = VirtualRuntime()
            store = Store(tmp_path / "srv.db")
            daemon_app = create_app(Settings(provider="openai"), runtime=rt, store=store, persist_settings=False)
            async with TestServer(daemon_app) as d_srv:
                import aiohttp

                async with aiohttp.ClientSession() as http:
                    async with http.post(
                        str(d_srv.make_url("/api/provider/test")),
                        json={"base_url": base, "api_key": "good-key"},
                    ) as resp:
                        assert resp.status == 200
                        data = await resp.json()
                        assert data["ok"] is True
                        assert "gpt-4.1" in data["models"]
            rt.close()
            store.close()

    asyncio.run(scenario())
