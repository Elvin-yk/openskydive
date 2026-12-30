"""Unit and end-to-end tests for SGLangRealtimeAdapter (RadixAttention, XGrammar, streaming, cancel)."""

from __future__ import annotations

import asyncio
import json
import re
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
from openskydive.drawing import DRAWING_GUIDE
from openskydive.gateway import (
    AdapterRegistry,
    SGLangRealtimeAdapter,
    build_default_registry,
    create_gateway_app,
)
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.protocol import encode_frame_message, validate_frame_message
from openskydive.store import Store

from time_limits import HANG_S


def _make_frame(session_id: str, seq: int, color: tuple[int, int, int] = (20, 30, 40)):
    img = Image.new("RGB", (1280, 800), color=color)
    msg, _ = encode_frame_message(img, session_id=session_id, frame_seq=seq, screen_size=(1280, 800))
    return validate_frame_message(msg, expected_session_id=session_id)


@pytest.mark.parametrize("next_task", ["new_adapter", "after_close", "required_clip", "missing_profile"])
def test_port_reuse_cannot_inherit_the_previous_models_audio_or_coordinates(next_task):
    async def scenario():
        hits, messages = [], []

        async def info(request):
            hits.append(request.path)
            if len(hits) == 1:
                return web.json_response({"model_path": "qwen3-vl", "has_audio_understanding": False})
            if next_task == "missing_profile":
                raise web.HTTPNotFound()
            return web.json_response({"model_path": "speech", "has_audio_understanding": True})

        async def chat(request):
            messages.append((await request.json())["messages"][-1]["content"])
            return web.Response(body=_sse_line("done Checked\n") + b"data: [DONE]\n\n", content_type="text/event-stream")

        app = web.Application()
        app.router.add_get("/get_model_info", info)
        app.router.add_post("/v1/chat/completions", chat)
        async with TestServer(app) as server:
            url = str(server.make_url("/v1"))
            adapter = SGLangRealtimeAdapter(model="same-alias", base_url=url, format="compact")
            old = await adapter.open(SessionConfig(session_id="first"))
            try:
                assert await old._resolve_server_profile() == "norm1000"
                assert not old._allow_audio
                if next_task == "after_close":
                    await old.close()
                if next_task in {"new_adapter", "missing_profile"}:
                    adapter = SGLangRealtimeAdapter(model="same-alias", base_url=url, format="compact")
                needs_clip = next_task in {"required_clip", "missing_profile"}
                cfg = SessionConfig(session_id="second", task="Inspect", requirements={"audio": needs_clip})
                new = await adapter.open(cfg)
                try:
                    if needs_clip:
                        await new.push_audio(b"\x00\x10\x00\xf0" * 1600)
                    for index in (1, 2):
                        turn = TurnRequest(session_id="second", turn_id=f"t{index}", step=index,
                                           obs_seq=index, frame=_make_frame("second", index))
                        events = [event async for event in new.infer(turn)]
                        assert events[-1].kind == "turn_completed", events
                    assert new._allow_audio and new._resolved_coord_space == "pixels"
                    assert len(messages) == len(hits) == 2
                    assert all(any(x["type"] == "input_audio" for x in msg) == needs_clip for msg in messages)
                finally:
                    await new.close()
            finally:
                await old.close()

    asyncio.run(scenario())


def test_overlapping_probe_shares_success_but_does_not_cache_an_outage():
    async def scenario():
        hits = []

        async def info(request):
            hits.append(request.path)
            if len(hits) == 1:
                raise web.HTTPServiceUnavailable()
            await asyncio.sleep(.01)
            return web.json_response({"model_path": "qwen3-vl"})

        app = web.Application()
        app.router.add_get("/get_model_info", info)
        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(model="generic", base_url=str(server.make_url("/v1")))
            sessions = [await adapter.open(SessionConfig(session_id=f"s{i}")) for i in range(5)]
            try:
                assert await sessions[0]._resolve_server_profile() == "pixels"
                profiles = await asyncio.gather(*(s._resolve_server_profile() for s in sessions[1:]))
                assert profiles == ["norm1000"] * 4 and len(hits) == 2
            finally:
                await asyncio.gather(*(s.close() for s in sessions))
            assert not adapter._profiles

    asyncio.run(scenario())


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
            await asyncio.wait_for(started.wait(), timeout=HANG_S)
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
            # JSON format under kv_mode=auto uses single-image + text-only multi-turn memory.
            assert len(body["messages"]) == 2 + 2 * step_idx
            for prev_msg in body["messages"][:-1]:
                assert not isinstance(prev_msg.get("content"), list)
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
            # Pixel (640, 360) on the transmitted 1280x720 frame maps to (500, 501).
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
            # Negotiate the adapter's 720p limit even when the protocol defaults to 1080p.
            msg, _ = encode_frame_message(
                img, session_id="s_4k", frame_seq=1, screen_size=(3840, 2160),
                max_width=adapter.capabilities().max_frame_width,
            )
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
            assert actions[0]["y"] == 501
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
            assert adapter.capabilities().max_frame_width == 1280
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


def test_sglang_qwen3_norm1000_prompt_alignment_and_open_app():
    """Verify Qwen3-VL norm1000 updates system prompt (no pixel contradiction), caps max_tokens, and allows open_app."""

    async def scenario():
        captured: list[dict[str, Any]] = []

        async def handle_model_info(_request: web.Request) -> web.Response:
            return web.json_response(
                {
                    "model_path": "/models/Qwen3-VL-4B-Instruct-FP8",
                    "model_type": "qwen3_vl",
                    "architectures": ["Qwen3VLForConditionalGeneration"],
                    "has_audio_understanding": False,
                }
            )

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured.append(body)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            payload = json.dumps(
                {
                    "thought": "Launch Sublime Text directly.",
                    "message": "Opening Sublime Text",
                    "action": {"type": "open_app", "text": "Sublime Text"},
                }
            )
            await resp.write(_sse_line(payload))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/get_model_info", handle_model_info)
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                model="qwen3-vl",
                base_url=str(server.make_url("/v1")),
                format="json",
            )
            sess = await adapter.open(
                SessionConfig(session_id="s_q3", mode="realtime", task="Open Sublime Text", metadata={"mode": "real"})
            )
            f1 = _make_frame("s_q3", 1)
            evs = [
                e
                async for e in sess.infer(
                    TurnRequest(session_id="s_q3", turn_id="t1", obs_seq=1, step=1, frame=f1, metadata={"mode": "real"})
                )
            ]
            actions = [e.data["action"] for e in evs if e.kind == "action"]
            assert len(actions) == 1
            assert actions[0] == {"type": "open_app", "text": "Sublime Text"}
            sys_prompt = captured[0]["messages"][0]["content"]
            assert "[0, 1000]" in sys_prompt
            assert "pixel coordinates" not in sys_prompt.lower()
            assert 64 <= captured[0]["max_tokens"] <= 160
            assert "\n\n" not in captured[0]["stop"]
            await sess.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("model", "model_info", "override", "fmt", "normalized"),
    [
        ("qwen", {"model_type": "qwen3_vl"}, "auto", "compact", True),
        ("Hcompany/Holo-3.1-4B", None, "auto", "compact", True),
        ("Qwen3-VL-2B", {}, "pixels", "compact", False),
        ("omni", {"model_type": "qwen2_5_omni"}, "auto", "compact", False),
        ("local", {}, "norm1000", "ui-tars", True),
        ("local", {}, "pixels", "json", False),
        ("local", {}, "norm1000", "json", True),
    ],
)
def test_sglang_coordinate_contract_across_formats(model, model_info, override, fmt, normalized):
    async def scenario():
        captured = []

        async def info(_request):
            return web.json_response(model_info, status=404 if model_info is None else 200)

        async def chat(request):
            captured.append(await request.json())
            if fmt == "compact":
                cmd = "click 750 1000 Target" if normalized else "click 1279 799 Target"
            elif fmt == "ui-tars":
                cmd = "Thought: pick\nAction: click(start_box='(750,1000)')"
            else:
                x, y = (750, 1000) if normalized else (1279, 799)
                cmd = json.dumps({"action": {"type": "click", "x": x, "y": y, "label": "Target"}})
            return web.Response(body=_sse_line(cmd) + b"data: [DONE]\n\n", content_type="text/event-stream")

        app = web.Application()
        app.router.add_get("/get_model_info", info)
        app.router.add_post("/v1/chat/completions", chat)
        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                model=model, format=fmt, coord_space=override, base_url=str(server.make_url("/v1"))
            )
            sess = await adapter.open(SessionConfig(session_id="grid", mode="realtime", task="Select target"))
            try:
                for i in range(1, 5):
                    hints = {"control_hints": [["Button", "Fresh label", 1000, 1000]],
                             "control_feedback": "distance"} if i == 3 else {}
                    req = TurnRequest(session_id="grid", turn_id=f"t{i}", obs_seq=i, step=i, frame=_make_frame("grid", i),
                                      metadata=hints)
                    acts = [e.data["action"] async for e in sess.infer(req) if e.kind == "action"]
                    assert [(a["x"], a["y"]) for a in acts] == ([(750, 1000)] if normalized else [(1000, 1000)])
                    turns = captured[-1]["messages"]
                    user = next(t["text"] for t in turns[-1]["content"] if t["type"] == "text")
                    if hints:
                        xy = "1000,1000" if normalized else "1279,799"
                        assert f'"Fresh label",{xy}]' in user and "No input was sent" in user
                        assert "Fresh label" not in str(turns[:-1])
                    else:
                        assert "Fresh label" not in str(turns) and "rejected proposal" not in str(turns)
                    if normalized:
                        assert "[0, 1000]" in user and "exact pixels" not in user
                        if fmt == "compact":
                            assert "[0, 1000]" in turns[0]["content"]
                            assert "screen pixels" not in turns[0]["content"]
                    else:
                        assert "1280x800 pixels" in user
                        if fmt == "json":
                            assert "[0, 1279] x [0, 799]" in user
            finally:
                await sess.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("fmt, response", [
    ("compact", "click 1001 0 Target"),
    ("compact", "click 1000.1 0 Target"),
    ("ui-tars", "Action: click(start_box='(-1,1000)')"),
    ("json", '{"action":{"type":"click","x":1001,"y":0,"label":"Target"}}'),
    ("json", '{"action":{"type":"click","x":"1000","y":0,"label":"Target"}}'),
    ("json", '{"action":{"type":"drag","x":0,"y":0,"to_x":1,"to_y":1,"path":[[0,0],[1,1000.1]]}}'),
])
def test_sglang_invalid_normalized_points_never_become_edge_clicks(fmt, response):
    async def scenario():
        async def chat(request):
            return web.Response(body=_sse_line(response) + b"data: [DONE]\n\n", content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat)
        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                model="local", format=fmt, coord_space="norm1000", base_url=str(server.make_url("/v1")),
            )
            sess = await adapter.open(SessionConfig(session_id="bounds", mode="realtime", task="Pick target"))
            try:
                req = TurnRequest(session_id="bounds", turn_id="t1", obs_seq=1, step=1, frame=_make_frame("bounds", 1))
                events = [event async for event in sess.infer(req)]
                assert any(event.kind == "error" for event in events)
                assert not any(event.kind == "action" for event in events)
            finally:
                await sess.close()

    asyncio.run(scenario())


def test_sglang_ui_tars_autodetect_and_parser():
    """Verify UI-TARS-1.5 auto-detection and Thought/Action parsing across click/type/hotkey/scroll/finished."""
    from openskydive.gateway.sglang_realtime import parse_ui_tars_response

    p_click = parse_ui_tars_response("Thought: Click the search bar.\nAction: click(point='<point>640 400</point>')", 1280, 800)
    assert len(p_click) == 1 and p_click[0].action.type == "click" and p_click[0].action.x == 640 and p_click[0].action.y == 400

    p_type = parse_ui_tars_response("Thought: Search openskydive.\nAction: type(content='openskydive\\n')", 1280, 800)
    assert [p.action.type for p in p_type] == ["type", "key"]
    assert p_type[0].action.text == "openskydive"
    assert p_type[1].action.keys == "enter"

    p_hot = parse_ui_tars_response("Thought: Focus address bar.\nAction: hotkey(key='ctrl l')", 1280, 800)
    assert p_hot[0].action.type == "key" and p_hot[0].action.keys == "ctrl+l"

    p_scroll = parse_ui_tars_response("Thought: Scroll down.\nAction: scroll(point='<point>640 400</point>', direction='down')", 1280, 800)
    assert p_scroll[0].action.type == "scroll" and (p_scroll[0].action.amount or 0) > 0

    p_done = parse_ui_tars_response("Thought: Done.\nAction: finished(content='Opened the link')", 1280, 800)
    assert p_done[0].action.type == "done" and p_done[0].action.text == "Opened the link"

    async def scenario():
        async def handle_model_info(_request: web.Request) -> web.Response:
            return web.json_response(
                {
                    "model_path": "/models/UI-TARS-1.5-7B-AWQ",
                    "model_type": "qwen2_5_vl",
                    "has_audio_understanding": False,
                }
            )

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_sse_line("Thought: Click center.\nAction: click(point='<point>640 400</point>')"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/get_model_info", handle_model_info)
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(model="ui-tars", base_url=str(server.make_url("/v1")), format="json")
            sess = await adapter.open(SessionConfig(session_id="s_ut", mode="realtime", task="Click center"))
            f1 = _make_frame("s_ut", 1)
            evs = [e async for e in sess.infer(TurnRequest(session_id="s_ut", turn_id="t1", obs_seq=1, step=1, frame=f1))]
            actions = [e.data["action"] for e in evs if e.kind == "action"]
            assert len(actions) == 1
            assert actions[0]["type"] == "click"
            assert actions[0]["x"] == 500 and actions[0]["y"] == 501
            await sess.close()

    asyncio.run(scenario())


def test_gateway_stt_wav_float32_decoder():
    """Verify PCM16 WAV bytes decode cleanly to 16kHz float32 without PyAV."""
    import io
    import wave
    from openskydive.gateway.stt import _wav_bytes_to_float32_16k

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * 1600, *([4000, -4000] * 800)))
    arr = _wav_bytes_to_float32_16k(buf.getvalue())
    assert arr is not None
    assert len(arr) == 1600
    assert abs(float(arr[0]) - (4000 / 32768.0)) < 1e-3


def test_sglang_persistent_user_messages_and_json_retry():
    """Verify mid-task user_messages persist across turns (no amnesia) and malformed JSON auto-retries once."""
    from openskydive.actions import parse_plans

    # Single-quoted JSON slip is recovered directly by ast.literal_eval fallback.
    plans = parse_plans("{'thought': 'ok', 'message': '', 'action': {'type': 'done', 'text': 'hi'}}", 1000, 1000)
    assert len(plans) == 1 and plans[0].action.type == "done"

    async def scenario():
        captured: list[dict[str, Any]] = []
        call_idx = 0

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            nonlocal call_idx
            body = await request.json()
            captured.append(body)
            call_idx += 1
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            if call_idx == 1:
                await resp.write(_sse_line('{"thought":"Click Firefox","message":"","action":{"type":"click","x":100,"y":200}}'))
            elif call_idx == 2:
                # Broken JSON on first attempt of turn 2 -> triggers automatic retry!
                await resp.write(_sse_line('{"thought": broken unquoted'))
            else:
                await resp.write(_sse_line('{"thought":"Retry succeeded","message":"","action":{"type":"done","text":"Opened Firefox"}}'))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(model="qwen3", base_url=str(server.make_url("/v1")), format="json")
            assert adapter.constrained is True
            sess = await adapter.open(SessionConfig(session_id="s_mem", mode="realtime", task="打开"))
            f1 = _make_frame("s_mem", 1)
            f2 = _make_frame("s_mem", 2)

            # Turn 1 receives a Chinese clarification to open Firefox.
            evs1 = [
                e
                async for e in sess.infer(
                    TurnRequest(session_id="s_mem", turn_id="t1", obs_seq=1, step=1, frame=f1, user_messages=["打开 Firefox"])
                )
            ]
            assert any(e.kind == "action" and e.data["action"]["type"] == "click" for e in evs1)

            # Turn 2 has no new user messages. Keep the Firefox request across the automatic retry.
            evs2 = [
                e
                async for e in sess.infer(
                    TurnRequest(session_id="s_mem", turn_id="t2", obs_seq=2, step=2, frame=f2, user_messages=[])
                )
            ]
            assert any(e.kind == "action" and e.data["action"]["type"] == "done" for e in evs2)
            turn2_user_text = "\n".join(c["text"] for c in captured[1]["messages"][-1]["content"] if c.get("type") == "text")
            assert "打开 Firefox" in turn2_user_text
            # Turn 2 must also receive text-only multi-turn history (prior assistant Thought/Action, no old images)!
            assert len(captured[1]["messages"]) == 4  # [system, user_summary_1, asst_1, user_2]
            assert captured[1]["messages"][2]["role"] == "assistant"
            assert "Click Firefox" in captured[1]["messages"][2]["content"]
            assert isinstance(captured[1]["messages"][1]["content"], str)
            await sess.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("fmt", ["compact", "json"])
@pytest.mark.parametrize("coord_space", ["norm1000", "pixels"])
def test_sglang_drawing_constraints_follow_the_negotiated_limit(fmt, coord_space):
    async def scenario():
        calls = []
        limits = [8, 3, 1]
        command = "circle 450 300 25"

        async def reply(request):
            body = await request.json()
            count = limits[len(calls)]
            calls.append(body)
            mark = dict(type="annotate", shape="circle", x=450, y=300, radius=25)
            content = ("\n".join([command] * count) if fmt == "compact"
                       else json.dumps({"actions": [mark] * count}))
            return web.json_response({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", reply)
        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(base_url=str(server.make_url("/v1")), format=fmt,
                                             constrained=True, coord_space=coord_space)
            session = await adapter.open(SessionConfig(session_id="s", mode="step", task="Draw over a line"))
            try:
                for step, limit in enumerate(limits, 1):
                    request = TurnRequest("s", f"t{step}", step, step, _make_frame("s", step), metadata={
                        "drawing": True, "read_only": True, "drawing_action_limit": limit,
                    })
                    events = [event async for event in session.infer(request)]
                    assert len([event for event in events if event.kind == "action"]) == limit, events
                    body = calls[-1]
                    system, user = body["messages"]
                    assert system["content"].count(DRAWING_GUIDE) == 1 and "open_app" not in system["content"]
                    text = "\n".join(part["text"] for part in user["content"] if part["type"] == "text")
                    assert f"at most {limit} command" in text
                    if fmt == "compact":
                        assert re.fullmatch(body["regex"], "\n".join([command] * limit))
                        assert not re.fullmatch(body["regex"], "\n".join([command] * (limit + 1)))
                        assert re.fullmatch(body["regex"], "pen7 500,300 300,500")
                        assert re.fullmatch(body["regex"], "done")
                        assert not re.fullmatch(body["regex"], "click 450 300")
                    else:
                        actions = body["response_format"]["json_schema"]["schema"]["properties"]["actions"]
                        assert actions["maxItems"] == limit
                        fields = actions["items"]["properties"]
                        assert set(fields["type"]["enum"]) == {"ink", "annotate", "ask", "done"}
                        assert fields["y"]["maximum"] == (1000 if coord_space == "norm1000" else 799)
            finally:
                await session.close()

    asyncio.run(scenario())


def test_sglang_flushes_history_on_repeat_and_detects_unchanged_screen():
    """Verify repeated identical actions flush assistant copy-paste history and flag unchanged screen."""

    async def scenario():
        captured: list[dict] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured.append(body)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            if len(captured) == 1:
                await resp.write(_sse_line('{"thought":"Click button","message":"","actions":[{"type":"click","x":500,"y":566,"label":"Start"}]}'))
            else:
                await resp.write(_sse_line('{"thought":"Press arrow up","message":"","actions":[{"type":"key","keys":"up"}]}'))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(model="qwen3", base_url=str(server.make_url("/v1")), format="json",
                                             coord_space="norm1000")
            sess = await adapter.open(SessionConfig(session_id="s_rep", mode="realtime", task="Play 2048"))
            f1 = _make_frame("s_rep", 1)
            f2 = _make_frame("s_rep", 2)  # identical image pixels to f1

            _ = [e async for e in sess.infer(TurnRequest(session_id="s_rep", turn_id="t1", obs_seq=1, step=1, frame=f1))]
            repeated_hist = [
                {"action": {"type": "click", "x": 1920, "y": 1220}, "describe": "click (1920, 1220)", "ok": True, "detail": "ok"},
                {"action": {"type": "click", "x": 1921, "y": 1223}, "describe": "click (1921, 1223)", "ok": True, "detail": "ok"},
            ]
            _ = [e async for e in sess.infer(TurnRequest(session_id="s_rep", turn_id="t2", obs_seq=2, step=2, frame=f2, history=repeated_hist))]

            # Turn 2 must flush repetitive assistant history back to [system, user] and warn about unchanged screen + repeat.
            assert len(captured[1]["messages"]) == 2
            t2_text = "\n".join(c["text"] for c in captured[1]["messages"][-1]["content"] if c.get("type") == "text")
            assert "UNCHANGED" in t2_text
            assert "WARNING: You repeated" in t2_text

            # Small marks can disappear from thumbnails. Drawing feedback
            # uses receipts and the composite instead of generic input advice.
            mark = {"type": "annotate", "shape": "ellipse", "x": 0, "y": 0, "to_x": 1279, "to_y": 799,
                    "rotation_degrees": 35}
            req = TurnRequest(session_id="s_rep", turn_id="t3", obs_seq=3, step=3,
                              frame=_make_frame("s_rep", 3), metadata={"drawing": True, "read_only": True},
                              history=[{"action": mark, "ok": True}] * 2)
            _ = [e async for e in sess.infer(req)]
            t3_text = "\n".join(c["text"] for c in captured[2]["messages"][-1]["content"] if c.get("type") == "text")
            assert t3_text.count("ellipse 0 0 1000 1000 rotation_degrees=35") == 2
            assert "UNCHANGED" not in t3_text and "WARNING: You repeated" not in t3_text
            await sess.close()

    asyncio.run(scenario())


def test_agent_voice_confirmation_approves_directly(tmp_path: Path):
    """A short Chinese approval resolves the pending confirmation without cancellation."""

    async def scenario():
        runtime = VirtualRuntime()
        store = Store(tmp_path / "voice_confirm.db")
        engine = AgentEngine(Settings(policy="balanced", cursor_speed=0, step_delay_ms=0), runtime, store)
        try:
            loop = asyncio.get_running_loop()
            engine.session = type("S", (), {"id": "s_conf", "corrections": []})()
            engine.state = "waiting_confirmation"
            engine._cancel = asyncio.Event()
            engine._confirm_future = loop.create_future()
            engine._confirm_id = "req1"
            engine._runner = loop.create_future()  # makes engine.active True

            ok = await engine.send_message("发送。")
            assert ok is True
            assert engine._confirm_future.done()
            assert engine._confirm_future.result() is True
            assert engine.session.corrections == []
        finally:
            engine._runner = None
            runtime.close()
            store.close()

    asyncio.run(scenario())


def test_sglang_detects_alternating_two_step_cycle():
    """Verify A -> B -> A -> B repeating cycles (e.g., up/down/up/down) trigger repeat_warning."""
    from openskydive.gateway.sglang_realtime import SGLangRealtimeSession

    hist = [
        {"action": {"type": "key", "keys": "up"}, "describe": "press up", "ok": True},
        {"action": {"type": "key", "keys": "down"}, "describe": "press down", "ok": True},
        {"action": {"type": "key", "keys": "up"}, "describe": "press up", "ok": True},
        {"action": {"type": "key", "keys": "down"}, "describe": "press down", "ok": True},
    ]
    warn = SGLangRealtimeSession._detect_repeat_warning(hist)
    assert "repeating cycle" in warn
    assert "press up" in warn and "press down" in warn


def test_sglang_click_unchanged_never_nudges_reclick_and_retains_stop_condition():
    """Verify click-unchanged forbids re-clicking, key-unchanged allows focus hint, and stop conditions survive follow-ups."""

    async def scenario():
        captured: list[dict] = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured.append(body)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_sse_line('{"thought":"Move right","message":"","actions":[{"type":"key","keys":"right"}]}'))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)

        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(model="qwen3", base_url=str(server.make_url("/v1")), format="json")
            sess = await adapter.open(SessionConfig(session_id="s_cond", mode="realtime", task="玩2048游戏"))
            f1 = _make_frame("s_cond", 1)
            f2 = _make_frame("s_cond", 2)  # identical pixels to f1
            f3 = _make_frame("s_cond", 3)  # identical pixels to f2

            # Turn 1: user sets score stopping condition
            _ = [
                e
                async for e in sess.infer(
                    TurnRequest(
                        session_id="s_cond",
                        turn_id="t1",
                        obs_seq=1,
                        step=1,
                        frame=f1,
                        user_messages=["呃，你继续玩，直到超过100分。"],
                    )
                )
            ]
            # Turn 2: repeated click with unchanged screen + follow-up lifting manual guidance
            click_hist = [
                {"action": {"type": "click", "x": 1921, "y": 1081}, "describe": "click (1921, 1081) — Game Canvas", "ok": True, "detail": "ok"},
                {"action": {"type": "click", "x": 1921, "y": 1081}, "describe": "click (1921, 1081) — Game Canvas", "ok": True, "detail": "ok"},
            ]
            _ = [
                e
                async for e in sess.infer(
                    TurnRequest(
                        session_id="s_cond",
                        turn_id="t2",
                        obs_seq=2,
                        step=2,
                        frame=f2,
                        history=click_hist,
                        user_messages=["不用听我的指挥，你自由玩吧。"],
                    )
                )
            ]
            t2_text = "\n".join(c["text"] for c in captured[1]["messages"][-1]["content"] if c.get("type") == "text")
            assert "Do NOT click the same spot again" in t2_text
            assert "NEVER click the same coordinates again" in t2_text
            assert "click inside the target canvas" not in t2_text
            assert "Active stopping condition" in t2_text
            assert "直到超过100分" in t2_text
            assert "不用听我的指挥，你自由玩吧。" in t2_text

            # Turn 3: keyboard unchanged gets focus hint + updated stopping condition overrides older one
            key_hist = [
                {"action": {"type": "key", "keys": "up"}, "describe": "press up", "ok": True, "detail": "ok"},
            ]
            _ = [
                e
                async for e in sess.infer(
                    TurnRequest(
                        session_id="s_cond",
                        turn_id="t3",
                        obs_seq=3,
                        step=3,
                        frame=f3,
                        history=key_hist,
                        user_messages=["超过400分再停下来。"],
                    )
                )
            ]
            t3_text = "\n".join(c["text"] for c in captured[2]["messages"][-1]["content"] if c.get("type") == "text")
            assert "click once inside the target canvas/input if it lacks focus" in t3_text
            assert "Active stopping condition (CHECK SCREEN EVERY TURN — return 'done' immediately once satisfied): 超过400分再停下来。" in t3_text
            await sess.close()

    asyncio.run(scenario())


def test_agent_mid_session_guidance_routes_to_l0(tmp_path: Path):
    """L0 handles spoken mid-session guidance containing a sequence of arrow keys."""
    from openskydive.actions import Action
    from openskydive.backends.base import ActionResult, Runtime
    from openskydive.providers.base import PlanContext, Provider
    from PIL import Image

    class _SpyRuntime(Runtime):
        mode = "real"

        def __init__(self) -> None:
            self._size = (1280, 720)
            self.executed: list[Action] = []

        @property
        def size(self) -> tuple[int, int]:
            return self._size

        async def capture(self) -> Image.Image:
            return Image.new("RGB", self._size, (20, 20, 20))

        async def execute(self, action: Action, **kwargs: Any) -> ActionResult:
            self.executed.append(action)
            return ActionResult(True, f"ok {action.type}")

        def metadata(self) -> dict[str, Any]:
            return {"mode": "real", "active_window": "2048 - Chrome"}

    class _AskThenFailProvider(Provider):
        name = "ask-then-fail"

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def stream_raw(self, ctx: PlanContext):
            self.calls += 1
            if self.calls == 1:
                yield json.dumps({"thought": "Wait for user", "action": {"type": "ask", "text": "Next move?"}})
            else:
                raise AssertionError("VLM should not be called again after L0 mid-session command")

    async def scenario():
        rt = _SpyRuntime()
        store = Store(tmp_path / "mid_l0.db")
        prov = _AskThenFailProvider()
        engine = AgentEngine(
            Settings(local_fast_commands=True, monitor="off", cursor_speed=0, step_delay_ms=0, takeover_guard=False),
            rt,
            store,
            provider=prov,
        )
        try:
            async def reply_on_ask(ev: dict[str, Any]) -> None:
                if ev.get("type") == "ask":
                    await engine.send_message("啊，我指挥你玩吧，左右左右。")

            engine.broadcaster = reply_on_ask
            res = await engine.run_task("页面是2048游戏，按照我的指挥按方向键。")
            assert res["status"] == "done"
            assert prov.calls == 1
            assert [a.keys for a in rt.executed] == ["left", "right", "left", "right"]
        finally:
            await engine.close()
            store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [300, 302, 307, 308, 400, 422, 503])
def test_sglang_requires_success_at_the_selected_endpoint(status, caplog):
    async def run():
        paths = []
        reply = {"choices": [{"message": {"content": json.dumps({
            "action": {"type": "click", "x": 340, "y": 560, "label": "private response"},
        })}}]}

        async def endpoint(request):
            paths.append(request.path)
            if request.path == "/different":
                return web.json_response(reply)
            headers = {"Location": "/different"} if status in {302, 307, 308} else {}
            return web.json_response(reply, status=status, headers=headers)

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        async with TestServer(app) as server:
            adapter = SGLangRealtimeAdapter(
                model="synthetic", base_url=str(server.make_url("/v1")), format="json", api_key="test-credential",
            )
            assert not await adapter.check_health()
            assert not await adapter.async_preload()
            session = await adapter.open(SessionConfig(session_id="s", mode="realtime", task="Update the view"))
            try:
                request = TurnRequest(session_id="s", turn_id="t", obs_seq=1, step=1, frame=_make_frame("s", 1))
                events = [event async for event in session.infer(request)]
            finally:
                await session.close()
            assert paths == ["/health", "/v1/chat/completions", "/get_model_info", "/v1/chat/completions"]
            assert not any(event.kind == "action" for event in events)
            errors = [event.data for event in events if event.kind == "error"]
            assert len(errors) == 1 and str(status) in errors[0]["message"]
            for hidden in ("test-credential", "private response"):
                assert hidden not in str(events) and hidden not in caplog.text

    asyncio.run(run())
