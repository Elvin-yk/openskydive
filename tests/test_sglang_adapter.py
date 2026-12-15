"""Unit and end-to-end tests for SGLangRealtimeAdapter (RadixAttention, XGrammar, streaming, cancel)."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
import pytest

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import (
    AdapterRegistry,
    SGLangRealtimeAdapter,
    build_default_registry,
    create_gateway_app,
)
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.protocol import encode_frame_message, validate_frame_message
from openskydive.store import Store


def _make_frame(session_id: str, seq: int, color: tuple[int, int, int] = (20, 30, 40)):
    img = Image.new("RGB", (1280, 800), color=color)
    msg, _ = encode_frame_message(img, session_id=session_id, frame_seq=seq, screen_size=(1280, 800))
    return validate_frame_message(msg, expected_session_id=session_id)


def _sse_line(content: str | None = None, usage: dict[str, int] | None = None) -> bytes:
    payload: dict[str, Any] = {"id": "chatcmpl-sglang", "object": "chat.completion.chunk"}
    if content is not None:
        payload["choices"] = [{"index": 0, "delta": {"content": content}, "finish_reason": None}]
    else:
        payload["choices"] = []
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def test_sglang_radix_multiturn_prefix_and_rebase():
    """Verify byte-identical RadixAttention prefix growth across turns and clean sliding-window rebase."""

    async def scenario():
        recorded: list[dict[str, Any]] = []
        responses = [
            "click 76 124 Notes app icon\n",
            "type SGLang Radix OK\n",
            "done Saved note.\n",
        ]

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            recorded.append(body)
            idx = len(recorded) - 1
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            text = responses[min(idx, len(responses) - 1)]
            await resp.write(_sse_line(text))
            await resp.write(_sse_line(usage={"prompt_tokens": 350 + idx * 350, "completion_tokens": 8, "total_tokens": 358 + idx * 350}))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def handle_health(_request: web.Request) -> web.Response:
            return web.Response(status=200, text="ok")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        app.router.add_get("/health", handle_health)

        async with TestServer(app) as server:
            base_url = str(server.make_url("/v1"))
            adapter = SGLangRealtimeAdapter(
                model="local-omni",
                base_url=base_url,
                format="compact",
                kv_mode="auto",
                max_radix_turns=2,
            )
            assert await adapter.check_health() is True

            sess = await adapter.open(SessionConfig(session_id="s_radix", mode="realtime", task="Write note"))
            assert sess.kv_mode == "stateful"

            # Turn 1: [system, user1]
            f1 = _make_frame("s_radix", 1, (10, 20, 30))
            evs1 = [e async for e in sess.infer(TurnRequest(session_id="s_radix", turn_id="t1", obs_seq=1, step=1, frame=f1))]
            assert any(e.kind == "action" and e.data["action"]["type"] == "click" for e in evs1)
            assert len(recorded[0]["messages"]) == 2

            # Turn 2: [system, user1, asst1, user2] with BYTE-IDENTICAL prefix messages[0:2]!
            f2 = _make_frame("s_radix", 2, (30, 40, 50))
            evs2 = [
                e
                async for e in sess.infer(
                    TurnRequest(
                        session_id="s_radix",
                        turn_id="t2",
                        obs_seq=2,
                        step=2,
                        frame=f2,
                        prev_frame=f1,
                        history=[{"describe": "click Notes", "ok": True, "detail": "opened"}],
                    )
                )
            ]
            assert any(e.kind == "action" and e.data["action"]["type"] == "type" for e in evs2)
            assert len(recorded[1]["messages"]) == 4
            assert recorded[1]["messages"][:2] == recorded[0]["messages"]
            assert recorded[1]["messages"][2] == {"role": "assistant", "content": "click 76 124 Notes app icon"}
            # Incremental turn sends ONLY 1 new image (prev image is already in Radix KV)!
            user2_imgs = [c for c in recorded[1]["messages"][3]["content"] if c.get("type") == "image_url"]
            assert len(user2_imgs) == 1

            # Turn 3 (max_radix_turns=2 reached): cleanly rebases back to [system, user3]
            f3 = _make_frame("s_radix", 3, (60, 70, 80))
            evs3 = [
                e
                async for e in sess.infer(
                    TurnRequest(
                        session_id="s_radix",
                        turn_id="t3",
                        obs_seq=3,
                        step=3,
                        frame=f3,
                        prev_frame=f2,
                        include_prev=True,
                        history=[{"describe": "type", "ok": True, "detail": "typed"}],
                    )
                )
            ]
            completed3 = [e for e in evs3 if e.kind == "turn_completed"]
            assert completed3 and completed3[0].data.get("rebased") is True
            assert sess.rebase_count == 1
            assert len(recorded[2]["messages"]) == 2
            await sess.close()

    asyncio.run(scenario())


def test_sglang_constrained_and_audio_fallbacks_and_silence_gate():
    """Verify XGrammar constrained decoding + audio RMS silence gate + automatic HTTP 400 fallback."""

    async def scenario():
        requests_seen: list[dict[str, Any]] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            requests_seen.append(body)
            if "regex" in body:
                return web.Response(status=400, text='{"error":"unsupported parameter: regex grammar"}')
            if any(
                isinstance(c, dict) and c.get("type") == "input_audio"
                for m in body.get("messages", [])
                if isinstance(m.get("content"), list)
                for c in m["content"]
            ):
                return web.Response(status=400, text='{"error":"input_audio is not supported for this model"}')

            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_sse_line("done Fallback OK\n"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                base_url=str(server.make_url("/v1")),
                format="compact",
                constrained=True,
            )
            sess = await adapter.open(SessionConfig(session_id="s_fb", mode="realtime", task="Test fallback"))

            # Pure silence must NOT trigger audio encoding.
            await sess.push_audio(b"\x00\x00" * 1600)
            assert sess._audio_pending is False

            # Loud PCM16 signal triggers audio grounding.
            loud = struct.pack("<" + "h" * 1600, *([8000, -8000] * 800))
            await sess.push_audio(loud)
            assert sess._audio_pending is True

            f1 = _make_frame("s_fb", 1)
            evs = [e async for e in sess.infer(TurnRequest(session_id="s_fb", turn_id="t1", obs_seq=1, step=1, frame=f1))]
            assert any(e.kind == "action" and e.data["action"]["type"] == "done" for e in evs)
            # Request 1 had regex -> 400; Request 2 had input_audio -> 400; Request 3 succeeded!
            assert len(requests_seen) == 3
            assert "regex" in requests_seen[0]
            assert "regex" not in requests_seen[1]
            assert "regex" not in requests_seen[2]
            assert sess._allow_constrained is False
            assert sess._allow_audio is False
            await sess.close()

    asyncio.run(scenario())


def test_sglang_mid_turn_cancel_aborts_stream_and_preserves_radix_prefix():
    """Verify cancelling an active turn aborts HTTP SSE and does not commit dirty history."""

    async def scenario():
        started = asyncio.Event()
        recorded_counts: list[int] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            recorded_counts.append(len(body["messages"]))
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            if len(recorded_counts) == 1:
                await resp.write(_sse_line("click 100 "))
                started.set()
                await asyncio.sleep(3.0)
            else:
                await resp.write(_sse_line("done Clean after cancel\n"))
                await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(base_url=str(server.make_url("/v1")), format="compact")
            sess = await adapter.open(SessionConfig(session_id="s_can", mode="realtime", task="Cancel test"))
            f1 = _make_frame("s_can", 1)

            async def run_turn(tid: str, step: int):
                return [e async for e in sess.infer(TurnRequest(session_id="s_can", turn_id=tid, obs_seq=step, step=step, frame=f1))]

            t = asyncio.create_task(run_turn("t_abort", 1))
            await asyncio.wait_for(started.wait(), timeout=2.0)
            await sess.cancel("t_abort")
            with pytest.raises(asyncio.CancelledError):
                await t

            # Cancelled turn must NOT have mutated Radix messages (still just [system])!
            assert len(sess._messages) == 1
            assert sess._turns_in_radix == 0

            # Follow-up turn starts cleanly with [system, user].
            evs = await run_turn("t_next", 2)
            assert any(e.kind == "action" and e.data["action"]["type"] == "done" for e in evs)
            assert recorded_counts == [2, 2]
            await sess.close()

    asyncio.run(scenario())


def test_sglang_gateway_end_to_end_with_agent_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify full AgentEngine -> GatewayClient -> GatewayServer -> SGLangRealtimeAdapter flow."""

    async def scenario():
        step_idx = 0
        replies = [
            '{"thought":"Open Notes","message":"","action":{"type":"click","x":76,"y":124,"label":"Notes app icon"}}',
            '{"thought":"Type note","message":"","action":{"type":"type","text":"SGLang E2E OK"}}',
            '{"thought":"Finish","message":"Done","action":{"type":"done","text":"Saved note"}}',
        ]

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            nonlocal step_idx
            body = await request.json()
            # JSON format under kv_mode=auto must stay single-turn ([system, user]).
            assert len(body["messages"]) == 2
            text = replies[min(step_idx, len(replies) - 1)]
            step_idx += 1
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_sse_line(text))
            await resp.write(_sse_line(usage={"prompt_tokens": 400, "completion_tokens": 25, "total_tokens": 425}))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        sglang_app = web.Application()
        sglang_app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(sglang_app) as sglang_srv:
            monkeypatch.setenv("OPENSKYDIVE_SGLANG_FORMAT", "json")
            monkeypatch.setenv("OPENSKYDIVE_SGLANG_KV_MODE", "auto")
            gw_settings = Settings(
                provider="sglang",
                model="local-omni",
                base_url=str(sglang_srv.make_url("/v1")),
            )
            registry = build_default_registry(gw_settings)
            assert any(a.route == "sglang-realtime" for a in registry.adapters)
            gw_app = create_gateway_app(gw_settings, registry=registry)

            async with TestServer(gw_app) as gw_srv:
                gw_ws = str(gw_srv.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                runtime = VirtualRuntime()
                store = Store(tmp_path / "sglang_e2e.db")
                engine = AgentEngine(
                    Settings(gateway_url=gw_ws, cursor_speed=0, step_delay_ms=0),
                    runtime,
                    store,
                )
                try:
                    res = await engine.run_task("Write a note: SGLang E2E OK")
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()

                assert res["status"] == "done"
                assert "SGLang E2E OK" in runtime.desktop.notes_text

    asyncio.run(scenario())


def test_sglang_4k_image_pixel_coordinate_normalization():
    """Verify VLMs ground in transmitted image pixels (1280x720) and normalize cleanly for 4K screens."""

    async def scenario():
        captured_prompts: list[str] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            user_content = body["messages"][-1]["content"]
            text_parts = [c["text"] for c in user_content if c.get("type") == "text"]
            captured_prompts.append("\n".join(text_parts))
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            # Center of the 1280x720 transmitted image -> must map to (500, 500) in norm1000!
            payload = json.dumps(
                {
                    "thought": "Click screen center",
                    "message": "",
                    "action": {"type": "click", "x": 640, "y": 360, "label": "Center button"},
                }
            )
            await resp.write(_sse_line(payload))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                model="local-omni",
                base_url=str(server.make_url("/v1")),
                format="json",
                kv_mode="auto",
            )
            sess = await adapter.open(SessionConfig(session_id="s_4k", mode="realtime", task="Click center"))
            img = Image.new("RGB", (3840, 2160), color=(40, 50, 60))
            msg, _ = encode_frame_message(img, session_id="s_4k", frame_seq=1, screen_size=(3840, 2160))
            frame = validate_frame_message(msg, expected_session_id="s_4k")
            assert (frame.width, frame.height) == (1280, 720)
            assert (frame.screen_width, frame.screen_height) == (3840, 2160)

            evs = [
                e
                async for e in sess.infer(
                    TurnRequest(session_id="s_4k", turn_id="t1", obs_seq=1, step=1, frame=frame)
                )
            ]
            actions = [e.data["action"] for e in evs if e.kind == "action"]
            assert len(actions) == 1
            assert actions[0]["x"] == 500
            assert actions[0]["y"] == 500
            assert "1280x720" in captured_prompts[0]
            await sess.close()

    asyncio.run(scenario())


def test_sglang_active_window_and_repeat_loop_guard():
    """Verify active_window, real-desktop launch hint, and repeated-action anti-loop warning."""

    async def scenario():
        captured: list[dict[str, Any]] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured.append(body)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            payload = json.dumps(
                {
                    "thought": "Press win key to open Sublime Text",
                    "message": "",
                    "action": {"type": "key", "keys": "win"},
                }
            )
            await resp.write(_sse_line(payload))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                model="local-omni",
                base_url=str(server.make_url("/v1")),
                format="json",
            )
            assert adapter.capabilities().max_frame_width == 1600
            sess = await adapter.open(
                SessionConfig(session_id="s_loop", mode="realtime", task="Open Sublime Text", metadata={"mode": "real"})
            )
            f1 = _make_frame("s_loop", 1)
            repeated_history = [
                {"action": {"type": "type", "text": "hello"}, "describe": 'type "hello"', "ok": True, "detail": "Typed"},
                {"action": {"type": "type", "text": "hello"}, "describe": 'type "hello"', "ok": True, "detail": "Typed"},
            ]
            evs = [
                e
                async for e in sess.infer(
                    TurnRequest(
                        session_id="s_loop",
                        turn_id="t1",
                        obs_seq=1,
                        step=3,
                        frame=f1,
                        history=repeated_history,
                        metadata={"mode": "real", "active_window": "Desktop"},
                    )
                )
            ]
            assert any(e.kind == "action" and e.data["action"]["type"] == "key" for e in evs)
            user_text = "\n".join(c["text"] for c in captured[0]["messages"][-1]["content"] if c.get("type") == "text")
            assert "Active window: Desktop" in user_text
            assert "WARNING: You repeated" in user_text
            assert captured[0]["temperature"] == 0.25
            await sess.close()

    asyncio.run(scenario())
