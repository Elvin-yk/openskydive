"""Offline regression and integration tests for DuplexOmniAdapter (Mode A single & Mode B dual)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from typing import Any

import aiohttp
import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.cli import build_parser
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, DuplexOmniAdapter, build_default_registry, create_gateway_app
from openskydive.gateway.duplex_omni import (
    PCM16_1S_BYTES,
    derive_duplex_ws_url,
    infer_duplex_backend,
    parse_duplex_action_response,
)
from openskydive.protocol import (
    GATEWAY_PROTOCOL_VERSION,
    GATEWAY_SUBPROTOCOL,
    INVALID_ACTION,
    MODEL_UNAVAILABLE,
    ProtocolError,
    encode_frame_message,
)
from openskydive.protocol.gateway_v1 import CONTINUOUS_EXTENSION


def _make_fake_upstream(
    *,
    chat_reply: str = '{"thought":"found button","message":"点击确认","action":{"type":"click","x":500,"y":500}}',
    ws_deltas: list[str] | None = None,
    executor_reply: str = '{"thought":"precise click","message":"执行精准点击","action":{"type":"click","x":842,"y":98,"label":"CANCEL"}}',
    emit_unsolicited_init: bool = False,
) -> tuple[web.Application, dict[str, Any]]:
    """Build an in-memory mock upstream mimicking vLLM-Omni (/v1/realtime?duplex=1 + /v1/chat/completions) and executor."""
    state: dict[str, Any] = {
        "chat_requests": [],
        "executor_requests": [],
        "ws_appends": [],
        "ws_commits": 0,
        "ws_updates": [],
    }
    deltas = ws_deltas if ws_deltas is not None else ['{"message":"点击按钮","action":{"type":"click","x":500.0,"y":500.0}}']

    async def health(_req: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def models(_req: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": "DeepSeek-V4.1-Flash-1214"}]})

    async def chat_completions(req: web.Request) -> web.Response:
        body = await req.json()
        if req.path.startswith("/exec/"):
            state["executor_requests"].append(body)
            if body.get("stream"):
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(req)
                chunk = {
                    "choices": [{"delta": {"content": executor_reply}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
                }
                await resp.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                await resp.write_eof()
                return resp
            return web.json_response(
                {
                    "choices": [{"message": {"role": "assistant", "content": executor_reply}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
                }
            )
        state["chat_requests"].append(body)
        return web.json_response(
            {
                "choices": [{"message": {"role": "assistant", "content": chat_reply}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            }
        )

    async def realtime_ws(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        model_name = req.query.get("model", "")
        is_aura = "aura" in model_name.lower()
        updates_on_conn = 0
        if emit_unsolicited_init:
            await ws.send_json({"type": "session.created", "session": {"id": "mock-duplex", "modalities": ["text", "audio"]}})
            await ws.send_json({"type": "session.updated", "session": {"id": "mock-duplex", "modalities": ["text", "audio"]}})
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            ev = json.loads(msg.data)
            tp = ev.get("type", "")
            if tp == "session.update":
                updates_on_conn += 1
                state["ws_updates"].append(ev)
                sess = ev.get("session") or {}
                # Enforce real vLLM-Omni constraints:
                # 1) MiniCPM-o duplex rejects ``instructions`` in session.update.
                # 2) AURA_2 rejects changing instructions on an already-initialized WS.
                if (not is_aura and sess.get("instructions")) or (is_aura and updates_on_conn > 1):
                    await ws.send_json(
                        {
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "code": "instructions_update_unsupported",
                                "message": "instructions cannot be changed after the session is created",
                            },
                        }
                    )
                    continue
                await ws.send_json(
                    {
                        "type": "session.updated",
                        "session": {"id": "mock-duplex", "modalities": list(sess.get("modalities") or ["text", "audio"])},
                    }
                )
            elif tp == "input_audio_buffer.append":
                state["ws_appends"].append(ev)
                # For MiniCPM TDM units, emit reply once trailing silence unit arrives after speech.
                if not is_aura and len(state["ws_appends"]) >= 2:
                    raw_pcm = base64.b64decode(ev.get("audio", ""))
                    if raw_pcm and not any(raw_pcm):
                        for d in deltas:
                            await ws.send_json({"type": "response.output_text.delta", "delta": d})
                        await ws.send_json({"type": "response.done"})
            elif tp == "input_audio_buffer.commit":
                state["ws_commits"] += 1
                if ev.get("is_speech") or (state["ws_appends"] and state["ws_appends"][-1].get("is_speech")):
                    await ws.send_json(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "transcript": "打开哔哩哔哩",
                        }
                    )
                for d in deltas:
                    await ws.send_json({"type": "response.output_audio_transcript.delta", "delta": d})
                await ws.send_json({"type": "response.done"})
        return ws

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/exec/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/exec/v1/chat/completions", chat_completions)
    app.router.add_get("/v1/realtime", realtime_ws)
    return app, state


def test_parse_duplex_action_response_and_strict_bounds():
    # Float coordinates from AURA_2 (e.g. 500.0, 185.0) round cleanly to norm1000 ints.
    plans = parse_duplex_action_response(
        '<|respond|>{"message":"点击取消","action":{"type":"click","x":841.0,"y":185.0}}'
    )
    assert len(plans) == 1
    assert plans[0][1] == "点击取消"
    assert plans[0][2] == {"type": "click", "x": 841, "y": 185}

    # Fractional values outside [0, 999] must be rejected BEFORE rounding.
    for bad in (-0.4, 999.4, -1, 1000):
        with pytest.raises(ProtocolError) as exc_info:
            parse_duplex_action_response(f'{{"action":{{"type":"click","x":{bad},"y":500}}}}')
        assert exc_info.value.code == INVALID_ACTION

    # Truncated JSON must NEVER become a false "done" action (neither in silent nor normal mode).
    for allow_fallback in (False, True):
        with pytest.raises(ProtocolError) as exc_info:
            parse_duplex_action_response(
                '{"action":{"type":"click","x":17',
                allow_text_fallback=allow_fallback,
            )
        assert exc_info.value.code == INVALID_ACTION

    # Silent CUA mode rejects plain prose fallback and caps multi-action objects cleanly.
    with pytest.raises(ProtocolError):
        parse_duplex_action_response("Looking at the screen now.", allow_text_fallback=False)
    capped = parse_duplex_action_response(
        '{"actions":[{"type":"click","x":10,"y":20},{"type":"click","x":30,"y":40}]}',
        allow_text_fallback=False,
        max_actions=1,
    )
    assert len(capped) == 1 and capped[0][2] == {"type": "click", "x": 10, "y": 20}

    # AURA_2 native <|box_start|> grounding box converts to center click.
    box_plans = parse_duplex_action_response("检测到红色告警 <|box_start|>200,100,400,300<|box_end|>")
    assert len(box_plans) == 1
    assert box_plans[0][2]["type"] == "click"
    assert box_plans[0][2]["x"] == 300 and box_plans[0][2]["y"] == 200

    # Conversational prose reply safely maps to done rather than crashing.
    prose_plans = parse_duplex_action_response("屏幕上显示系统运行正常。")
    assert len(prose_plans) == 1
    assert prose_plans[0][2] == {"type": "done", "text": "屏幕上显示系统运行正常。"}

    # Out-of-range coordinates must be strictly rejected (never silently clamped).
    for bad in (
        '{"action":{"type":"click","x":1000,"y":500}}',
        '{"action":{"type":"click","x":-1,"y":500}}',
        '{"action":{"type":"click","x":true,"y":500}}',
        # Incomplete / malformed wrappers must NEVER extract an inner child object.
        '[{"type":"click","x":10,"y":15}',
        '```json\n[{"type":"click","x":42,"y":49}',
        '```json\n{"action":{"type":"click","x":42,"y":49}}',
        '{"action":{"type":"click","x":10,"y":15}',
        '{"actions":[{"type":"click","x":10,"y":15},"bad"]}',
        '{"actions":[]}',
        # Scroll / wait / drag must NEVER synthesize magnitudes, flip sign, clamp, or strip invalid paths.
        '{"action":{"type":"scroll"}}',
        '{"action":{"type":"scroll","amount":0}}',
        '{"action":{"type":"scroll","amount":0.25}}',
        '{"action":{"type":"scroll","amount":5000}}',
        '{"action":{"type":"wait"}}',
        '{"action":{"type":"wait","duration_ms":-9}}',
        '{"action":{"type":"wait","duration_ms":50000}}',
        '{"action":{"type":"wait","duration_ms":12.5}}',
        '{"action":{"type":"drag","x":10,"y":20,"to_x":100,"to_y":200,"path":[[2345,20],[100,200]]}}',
        '{"action":{"type":"drag","x":10,"y":20,"to_x":100,"to_y":200,"path":[[10,20]]}}',
        '{"action":{"type":"click","x":10,"y":20,"label":123}}',
        # Interior markup/control tags inside JSON must NEVER be stripped to synthesize valid syntax.
        '{"type":"click","x":1<bbox>2,"y":30}',
        '{"action":{"type":"click","x":318,"y":602}}{"action":{"type":"wait","duration_ms":500}}',
        # Malformed or unclosed native grounding boxes must be strictly rejected.
        '<|box_start|>200,100,1400,300<|box_end|>',
        '<|box_start|>10,20,xyz30,40<|box_end|>',
        '<|box_start|>1e3,20,30<|box_end|>',
        '<|box_start|>10,20,30,40<|box_end|> <|box_start|>89,99',
        '<|box_start|>10,20,30,40<|box_end|> <|box_end|>',
    ):
        with pytest.raises(ProtocolError) as exc:
            parse_duplex_action_response(bad, allow_text_fallback=False)
        assert exc.value.code == INVALID_ACTION, bad

    # Interior control token inside action type name must remain intact and fail as unsupported_action.
    with pytest.raises(ProtocolError) as exc_bad_type:
        parse_duplex_action_response('{"type":"cl<|respond|>ick","x":12,"y":30}', allow_text_fallback=False)
    assert exc_bad_type.value.code != ""

    # Literal markup inside JSON string payloads must be preserved byte-for-byte.
    literal_type = parse_duplex_action_response(
        '<|respond|>{"type":"type","text":"Keep <bbox>here</bbox>."}',
        allow_text_fallback=False,
    )
    assert literal_type == [("", "", {"type": "type", "text": "Keep <bbox>here</bbox>."})]

    # Valid closed markdown fence, supported aliases, and valid drag path are preserved cleanly.
    fenced = parse_duplex_action_response(
        '```json\n{"action":{"type":"scroll","dy":4.0,"x":500,"y":500}}\n```',
        allow_text_fallback=False,
    )
    assert fenced == [("", "", {"type": "scroll", "amount": 4, "x": 500, "y": 500})]
    drag_ok = parse_duplex_action_response(
        '{"action":{"type":"drag","x":10,"y":20,"end_x":300,"end_y":400,"path":[[10,20],[150.0,200.0],[300,400]]}}',
        allow_text_fallback=False,
    )
    assert drag_ok == [
        ("", "", {"type": "drag", "x": 10, "y": 20, "to_x": 300, "to_y": 400, "path": [[10, 20], [150, 200], [300, 400]]})
    ]
    wait_ok = parse_duplex_action_response(
        '{"action":{"type":"wait","duration_ms":30000}}',
        allow_text_fallback=False,
    )
    assert wait_ok == [("", "", {"type": "wait", "duration_ms": 30000})]


def test_cli_and_registry_for_mode_a_and_mode_b(monkeypatch):
    parser = build_parser()
    args = parser.parse_args(
        [
            "gateway",
            "--provider",
            "duplex-omni",
            "--duplex-mode",
            "dual",
            "--duplex-backend",
            "aura",
            "--model",
            "AURA_2",
            "--base-url",
            "http://127.0.0.1:8820/v1",
            "--executor-base-url",
            "http://127.0.0.1:18000/v1",
            "--executor-model",
            "DeepSeek-V4.1-Flash-1214",
        ]
    )
    assert args.provider == "duplex-omni"
    assert args.duplex_mode == "dual"
    assert args.duplex_backend == "aura"
    assert infer_duplex_backend("auto", "AURA_2", "http://127.0.0.1:8820/v1") == "aura"
    assert infer_duplex_backend("auto", "MiniCPM-o-4_5", "http://127.0.0.1:8810/v1") == "minicpm"
    assert derive_duplex_ws_url("http://127.0.0.1:8820/v1", "AURA_2") == "ws://127.0.0.1:8820/v1/realtime?duplex=1&model=AURA_2"

    # Mode B without executor config must fail loudly (no silent fallback).
    monkeypatch.setenv("OPENSKYDIVE_DUPLEX_MODE", "dual")
    monkeypatch.delenv("OPENSKYDIVE_DUPLEX_EXECUTOR_BASE_URL", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_DUPLEX_EXECUTOR_MODEL", raising=False)
    s = Settings(provider="duplex-omni", model="MiniCPM-o-4_5", base_url="http://127.0.0.1:8810/v1")
    with pytest.raises(ValueError, match="executor"):
        build_default_registry(s)

    # Mode A registers cleanly with live_vision + incremental_audio.
    monkeypatch.setenv("OPENSKYDIVE_DUPLEX_MODE", "single")
    reg = build_default_registry(s)
    assert len(reg.adapters) == 1
    assert reg.adapters[0].route == "duplex-omni-single-minicpm"
    caps = reg.adapters[0].capabilities()
    assert caps.live_vision and caps.incremental_audio and caps.audio


def test_mode_a_single_minicpm_and_aura_via_gateway_ws():
    async def _run() -> None:
        upstream_app, state = _make_fake_upstream(
            chat_reply='{"thought":"center button","message":"点击确认按钮","action":{"type":"click","x":500,"y":500,"label":"CONFIRM"}}',
            ws_deltas=['{"message":"点击取消按钮","action":{"type":"click","x":841.0,"y":185.0}}'],
        )
        async with TestServer(upstream_app) as up:
            up_base = f"http://127.0.0.1:{up.port}/v1"

            # 1) Mode A MiniCPM-o 4.5 step + continuous incremental audio test
            reg_mini = AdapterRegistry()
            reg_mini.register(
                DuplexOmniAdapter(
                    model="MiniCPM-o-4_5",
                    base_url=up_base,
                    backend="minicpm",
                    duplex_mode="single",
                )
            )
            gw_app = create_gateway_app(registry=reg_mini)
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    welcome = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert welcome["type"] == "welcome"

                    # Step turn -> hits MiniCPM text-only /v1/chat/completions
                    await ws.send_json(
                        {
                            "type": "session.create",
                            "request_id": "r1",
                            "mode": "step",
                            "profile": "auto",
                            "task": "Click CONFIRM",
                        }
                    )
                    created = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert created["type"] == "session.created"
                    assert created["route"] == "duplex-omni-single-minicpm"
                    sid = created["session_id"]

                    img = Image.new("RGB", (640, 360), color=(20, 30, 40))
                    fmsg, _ = encode_frame_message(img, session_id=sid, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "t1", "obs_seq": 1, "step": 1})

                    events = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        events.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert events[-1]["type"] == "turn.completed", events
                    actions = [e["action"] for e in events if e["type"] == "action"]
                    assert actions == [{"type": "click", "x": 500, "y": 500, "label": "CONFIRM"}]
                    assert len(state["chat_requests"]) == 1
                    assert state["chat_requests"][0]["modalities"] == ["text"]

                    # Continuous session with incremental 1s native PCM audio streaming BEFORE media.end
                    await ws.send_json(
                        {
                            "type": "session.create",
                            "request_id": "r2",
                            "mode": "realtime",
                            "profile": "continuous",
                            "task": "",
                            "requirements": {"continuous": CONTINUOUS_EXTENSION, "vision": True, "audio": True},
                        }
                    )
                    c2 = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert c2["type"] == "session.created"
                    sid2 = c2["session_id"]
                    fmsg2, _ = encode_frame_message(img, session_id=sid2, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg2)
                    await ws.send_json({"type": "media.begin", "session_id": sid2, "request_id": "m1", "utterance": 1, "capture_ms": 100})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"

                    # Send 1.0s non-zero PCM16 audio chunk -> triggers incremental duplex WS push + media.progress
                    tone_1s = (b"\x00\x10" * 16000)
                    await ws.send_json(
                        {
                            "type": "media.append",
                            "session_id": sid2,
                            "utterance": 1,
                            "offset": 0,
                            "pcm": base64.b64encode(tone_1s).decode("ascii"),
                        }
                    )
                    prog = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert prog["type"] == "media.progress"
                    assert prog["prefilled_samples"] == 16000
                    assert len(state["ws_appends"]) >= 1

                    await ws.send_json({"type": "media.end", "session_id": sid2, "request_id": "m2", "utterance": 1, "offset": 16000})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    await ws.send_json({"type": "goal.set", "session_id": sid2, "request_id": "g1", "revision": 1, "utterance": 1})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    fmsg3, _ = encode_frame_message(img, session_id=sid2, frame_seq=2, screen_size=(1280, 720))
                    await ws.send_json(fmsg3)
                    await ws.send_json({"type": "turn.request", "session_id": sid2, "turn_id": "t2", "obs_seq": 2, "step": 1, "revision": 1})

                    events2 = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        events2.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert events2[-1]["type"] == "turn.completed", events2
                    actions2 = [e["action"] for e in events2 if e["type"] == "action"]
                    assert actions2 == [{"type": "click", "x": 841, "y": 185}]

            # 2) Mode A AURA_2 test (verifies force_respond + float coordinate rounding + fresh WS per turn)
            reg_aura = AdapterRegistry()
            reg_aura.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=up_base,
                    backend="aura",
                    duplex_mode="single",
                )
            )
            gw_aura_app = create_gateway_app(registry=reg_aura)
            async with TestServer(gw_aura_app) as gw_a, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw_a.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json(
                        {"type": "session.create", "request_id": "ra", "mode": "step", "profile": "auto", "task": "Click CANCEL"}
                    )
                    ca = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert ca["route"] == "duplex-omni-single-aura"
                    sida = ca["session_id"]
                    img = Image.new("RGB", (640, 360), color=(20, 30, 40))
                    fmsg, _ = encode_frame_message(img, session_id=sida, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg)
                    await ws.send_json({"type": "turn.request", "session_id": sida, "turn_id": "ta1", "obs_seq": 1, "step": 1})
                    evs = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        evs.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert evs[-1]["type"] == "turn.completed", evs
                    assert [e["action"] for e in evs if e["type"] == "action"] == [{"type": "click", "x": 841, "y": 185}]
                    assert state["ws_commits"] == 1
                    assert state["ws_updates"][-1]["session"]["extra_body"]["aura_force_respond"] is True

                    # Step 2 on the same AURA_2 gateway session must reconnect cleanly instead of
                    # issuing a rejected second session.update on the initialized duplex WS.
                    fmsg2, _ = encode_frame_message(img, session_id=sida, frame_seq=2, screen_size=(1280, 720))
                    await ws.send_json(fmsg2)
                    await ws.send_json({"type": "turn.request", "session_id": sida, "turn_id": "ta2", "obs_seq": 2, "step": 2})
                    evs2 = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        evs2.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert evs2[-1]["type"] == "turn.completed", evs2
                    assert [e["action"] for e in evs2 if e["type"] == "action"] == [{"type": "click", "x": 841, "y": 185}]
                    assert state["ws_commits"] == 2

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))


def test_mode_b_dual_brain_combines_foreground_commentary_and_precision_executor():
    async def _run() -> None:
        upstream_app, state = _make_fake_upstream(
            chat_reply="看到右上角有红色取消按钮，马上点击。",
            executor_reply='{"thought":"hit CANCEL","message":"点击取消","action":{"type":"click","x":842,"y":98,"label":"CANCEL"}}',
        )
        async with TestServer(upstream_app) as up:
            up_base = f"http://127.0.0.1:{up.port}/v1"
            exec_base = f"http://127.0.0.1:{up.port}/exec/v1"
            reg = AdapterRegistry()
            reg.register(
                DuplexOmniAdapter(
                    model="MiniCPM-o-4_5",
                    base_url=up_base,
                    backend="minicpm",
                    duplex_mode="dual",
                    executor_base_url=exec_base,
                    executor_model="DeepSeek-V4.1-Flash-1214",
                    executor_api_key="local",
                )
            )
            gw_app = create_gateway_app(registry=reg)
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json(
                        {"type": "session.create", "request_id": "rb", "mode": "realtime", "profile": "auto", "task": "Click CANCEL"}
                    )
                    cb = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert cb["route"] == "duplex-omni-dual-minicpm"
                    sid = cb["session_id"]
                    img = Image.new("RGB", (640, 360), color=(20, 30, 40))
                    fmsg, _ = encode_frame_message(img, session_id=sid, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "tb1", "obs_seq": 1, "step": 1})
                    evs = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        evs.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert evs[-1]["type"] == "turn.completed", evs
                    messages = [e["text"] for e in evs if e["type"] == "message"]
                    actions = [e["action"] for e in evs if e["type"] == "action"]
                    assert any("看到右上角有红色取消按钮" in m for m in messages)
                    assert actions == [{"type": "click", "x": 842, "y": 98, "label": "CANCEL"}]
                    assert len(state["chat_requests"]) == 1
                    assert len(state["executor_requests"]) == 1

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))


def test_aura_retries_transport_capacity_and_reports_invalid_model_output_honestly():
    async def _run() -> None:
        # Mock AURA_2 upstream that:
        # - fails first 2 session.update calls with transient transport resource_exhausted (limit=8),
        # - on commit #1 returns out-of-range x=1200 -> adapter must NOT prompt-retry or swallow
        #   as noop; it must report turn.failed(INVALID_ACTION) honestly on the single commit,
        # - on commit #2 (next turn) returns valid click(500, 500) cleanly!
        state = {"updates": 0, "commits": 0, "cancels": 0}

        async def health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok"})

        async def realtime_ws(req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                ev = json.loads(msg.data)
                tp = ev.get("type", "")
                if tp == "session.update":
                    state["updates"] += 1
                    if state["updates"] <= 2:
                        await ws.send_json(
                            {
                                "type": "error",
                                "error": {
                                    "type": "rate_limit_error",
                                    "code": "resource_exhausted",
                                    "message": "duplex_session_capacity_exhausted: limit=8",
                                    "retryable": True,
                                },
                            }
                        )
                        continue
                    await ws.send_json(
                        {
                            "type": "session.updated",
                            "session": {"id": "mock-aura", "modalities": list((ev.get("session") or {}).get("modalities") or ["text"])},
                        }
                    )
                elif tp == "response.cancel":
                    state["cancels"] += 1
                elif tp == "input_audio_buffer.commit":
                    state["commits"] += 1
                    if state["commits"] == 1:
                        reply = '{"action":{"type":"click","x":1200,"y":500}}'
                        await ws.send_json({"type": "response.output_audio_transcript.delta", "delta": reply})
                    elif state["commits"] == 2:
                        await ws.send_json({"type": "response.listen"})
                    else:
                        reply = '{"message":"clicking confirm","action":{"type":"click","x":500.0,"y":500.0}}'
                        await ws.send_json({"type": "response.output_audio_transcript.delta", "delta": reply})
                    await ws.send_json({"type": "response.done"})
            return ws

        up_app = web.Application()
        up_app.router.add_get("/health", health)
        up_app.router.add_get("/v1/realtime", realtime_ws)

        async with TestServer(up_app) as up:
            reg = AdapterRegistry()
            reg.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    backend="aura",
                    duplex_mode="single",
                    mute_messages=True,
                )
            )
            gw_app = create_gateway_app(registry=reg)
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json(
                        {"type": "session.create", "request_id": "rr1", "mode": "realtime", "profile": "realtime", "task": "Click CONFIRM"}
                    )
                    created = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    sid = created["session_id"]
                    img = Image.new("RGB", (640, 360), color=(20, 30, 40))

                    # Turn 1: transport retries limit=8 twice, then out-of-range x=1200 surfaces honestly as INVALID_ACTION (no self-repair retry, no fake noop)
                    fmsg1, _ = encode_frame_message(img, session_id=sid, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg1)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "tr1", "obs_seq": 1, "step": 1})
                    evs1 = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        evs1.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert evs1[-1]["type"] == "turn.failed", evs1
                    assert evs1[-1]["error"]["code"] == INVALID_ACTION
                    assert [e for e in evs1 if e["type"] == "action"] == []
                    assert state["updates"] == 3  # 2 capacity_exhausted retries + 1 succeeded
                    assert state["commits"] == 1  # NO hidden prompt self-repair retry

                    # Turn 2: silent/empty upstream reply also surfaces honestly (no prompt reminder retry)
                    fmsg_s, _ = encode_frame_message(img, session_id=sid, frame_seq=2, screen_size=(1280, 720))
                    await ws.send_json(fmsg_s)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "tr_silent", "obs_seq": 2, "step": 2})
                    evs_s = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        evs_s.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert evs_s[-1]["type"] == "turn.failed", evs_s
                    assert evs_s[-1]["error"]["code"] == MODEL_UNAVAILABLE
                    assert state["commits"] == 2  # NO hidden silent prompt retry

                    # Turn 3: subsequent turn on the same session succeeds cleanly and silently
                    await ws.send_json({"type": "user.message", "session_id": sid, "text": "Click confirm"})
                    fmsg2, _ = encode_frame_message(img, session_id=sid, frame_seq=3, screen_size=(1280, 720))
                    await ws.send_json(fmsg2)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "tr2", "obs_seq": 3, "step": 3})
                    evs2 = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        evs2.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert evs2[-1]["type"] == "turn.completed"
                    assert [e["action"] for e in evs2 if e["type"] == "action"] == [{"type": "click", "x": 500, "y": 500}]
                    assert [e for e in evs2 if e["type"] == "message"] == []
                    assert state["commits"] == 3

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))


def test_aura_v6_force_respond_single_frame_and_continuous_utterance_caching():
    async def _run() -> None:
        upstream_app, state = _make_fake_upstream(
            ws_deltas=['{"action":{"type":"click","x":500,"y":221}}'],
            emit_unsolicited_init=True,
        )
        async with TestServer(upstream_app) as up:
            reg = AdapterRegistry()
            reg.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    backend="aura",
                    duplex_mode="single",
                    mute_messages=True,
                )
            )
            gw_app = create_gateway_app(registry=reg)
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)

                    # Open continuous.v1 native-audio session
                    await ws.send_json(
                        {
                            "type": "session.create",
                            "request_id": "rc1",
                            "mode": "realtime",
                            "profile": "continuous",
                            "task": "",
                            "requirements": {"continuous": CONTINUOUS_EXTENSION, "vision": True, "audio": True},
                        }
                    )
                    created = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert created["type"] == "session.created"
                    assert created["capabilities"]["temporal_frames"] == 1
                    sid = created["session_id"]

                    async def _collect_turn() -> list[dict[str, Any]]:
                        out: list[dict[str, Any]] = []
                        while True:
                            ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                            assert ev["type"] != "error", ev
                            out.append(ev)
                            if ev["type"] in ("turn.completed", "turn.failed"):
                                return out

                    img1 = Image.new("RGB", (640, 360), color=(20, 30, 40))
                    img2 = Image.new("RGB", (640, 360), color=(40, 50, 60))
                    f1, _ = encode_frame_message(img1, session_id=sid, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(f1)

                    # Utterance 1: send real non-zero PCM16 audio + goal.set
                    await ws.send_json({"type": "media.begin", "session_id": sid, "request_id": "mb1", "utterance": 1, "capture_ms": 100})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    pcm_half_s = b"\x00\x10" * 8000
                    await ws.send_json(
                        {
                            "type": "media.append",
                            "session_id": sid,
                            "utterance": 1,
                            "offset": 0,
                            "pcm": base64.b64encode(pcm_half_s).decode("ascii"),
                        }
                    )
                    await ws.send_json({"type": "media.end", "session_id": sid, "request_id": "me1", "utterance": 1, "offset": 8000})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    await ws.send_json({"type": "goal.set", "session_id": sid, "request_id": "gs1", "revision": 1, "utterance": 1})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"

                    # Step 1 -> sends is_speech=True, 1 frame, aura_force_respond=True, disable_tts=True, temp=0.0
                    f2, _ = encode_frame_message(img2, session_id=sid, frame_seq=2, screen_size=(1280, 720))
                    await ws.send_json(f2)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "tc1", "obs_seq": 2, "step": 1, "revision": 1})
                    evs1 = await _collect_turn()
                    assert [e["action"] for e in evs1 if e["type"] == "action"] == [{"type": "click", "x": 500, "y": 221}]
                    assert [e for e in evs1 if e["type"] == "message"] == []

                    upd1 = state["ws_updates"][-1]["session"]
                    eb1 = upd1["extra_body"]
                    assert eb1["aura_force_respond"] is True
                    assert eb1["disable_tts"] is True
                    assert eb1["aura_temperature"] == 0.0
                    assert "Step: 1" in eb1["aura_user_text"]
                    assert "1280x720" not in eb1["aura_user_text"]  # never leak screen pixel dims
                    assert state["ws_appends"][-1]["is_speech"] is True
                    assert len(state["ws_appends"][-1]["video_frames"]) == 1

                    # Step 2 (same revision=1, utterance=1) with one-time correction -> reuses Stage-0 ASR
                    # and persists the live correction across subsequent unsteered Step 3!
                    f3, _ = encode_frame_message(img1, session_id=sid, frame_seq=3, screen_size=(1280, 720))
                    await ws.send_json(f3)
                    await ws.send_json(
                        {
                            "type": "turn.request",
                            "session_id": sid,
                            "turn_id": "tc2",
                            "obs_seq": 3,
                            "step": 2,
                            "revision": 1,
                            "include_prev": True,
                            "user_messages": ["Switch to Xiaohongshu instead"],
                        }
                    )
                    evs2 = await _collect_turn()
                    assert [e for e in evs2 if e["type"] == "message"] == []

                    upd2 = state["ws_updates"][-1]["session"]
                    eb2 = upd2["extra_body"]
                    assert upd2["instructions"] == upd1["instructions"]  # static system prompt for prefix caching
                    assert "打开哔哩哔哩" in eb2["aura_user_text"]
                    assert "Switch to Xiaohongshu instead" in eb2["aura_user_text"]
                    assert "Step: 2" in eb2["aura_user_text"]
                    assert state["ws_appends"][-1]["is_speech"] is False
                    assert len(state["ws_appends"][-1]["video_frames"]) == 1

                    # Step 3 (unsteered!) MUST still carry the active correction instead of reverting to Bilibili
                    f3b, _ = encode_frame_message(img2, session_id=sid, frame_seq=4, screen_size=(1280, 720))
                    await ws.send_json(f3b)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "tc2b", "obs_seq": 4, "step": 3, "revision": 1})
                    await _collect_turn()
                    eb3 = state["ws_updates"][-1]["session"]["extra_body"]
                    assert "Switch to Xiaohongshu instead" in eb3["aura_user_text"]
                    assert state["ws_appends"][-1]["is_speech"] is False

                    # goal.clear -> new utterance 2 MUST clear cached ASR + sticky guidance and send is_speech=True
                    await ws.send_json({"type": "goal.clear", "session_id": sid, "request_id": "gc1", "revision": 1})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    await ws.send_json({"type": "media.begin", "session_id": sid, "request_id": "mb2", "utterance": 2, "capture_ms": 200})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    await ws.send_json(
                        {
                            "type": "media.append",
                            "session_id": sid,
                            "utterance": 2,
                            "offset": 0,
                            "pcm": base64.b64encode(pcm_half_s).decode("ascii"),
                        }
                    )
                    await ws.send_json({"type": "media.end", "session_id": sid, "request_id": "me2", "utterance": 2, "offset": 8000})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    await ws.send_json({"type": "goal.set", "session_id": sid, "request_id": "gs2", "revision": 2, "utterance": 2})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    f4, _ = encode_frame_message(img1, session_id=sid, frame_seq=5, screen_size=(1280, 720))
                    await ws.send_json(f4)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "tc3", "obs_seq": 5, "step": 1, "revision": 2})
                    await _collect_turn()
                    eb4 = state["ws_updates"][-1]["session"]["extra_body"]
                    assert "Switch to Xiaohongshu instead" not in eb4["aura_user_text"]
                    assert state["ws_appends"][-1]["is_speech"] is True

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))


def test_stale_turn_cancel_ignored_and_quiet_audio_guarded():
    async def _run() -> None:
        upstream_app, state = _make_fake_upstream(
            ws_deltas=['{"action":{"type":"click","x":500,"y":221}}'],
            emit_unsolicited_init=True,
        )
        async with TestServer(upstream_app) as up:
            reg = AdapterRegistry()
            reg.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    backend="aura",
                    duplex_mode="single",
                    mute_messages=True,
                )
            )
            gw_app = create_gateway_app(registry=reg)
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)

                    # 1. local-realtime: stale turn.cancel for old turn_id must NOT cancel newer active turn
                    await ws.send_json(
                        {
                            "type": "session.create",
                            "request_id": "rl1",
                            "mode": "realtime",
                            "profile": "local-realtime",
                            "task": "Click search box",
                            "requirements": {"vision": True},
                        }
                    )
                    created = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    sid = created["session_id"]
                    img = Image.new("RGB", (640, 360), color=(30, 40, 50))
                    f1, _ = encode_frame_message(img, session_id=sid, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(f1)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "t_new", "obs_seq": 1, "step": 1})
                    # Immediately send stale cancel for an older turn ID
                    await ws.send_json({"type": "turn.cancel", "session_id": sid, "turn_id": "t_old", "reason": "stale"})
                    evs = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        evs.append(ev)
                        if ev["type"] in ("turn.completed", "turn.cancelled", "error"):
                            break
                    assert evs[-1]["type"] == "turn.completed", evs
                    assert [e["action"] for e in evs if e["type"] == "action"] == [{"type": "click", "x": 500, "y": 221}]

                    # 2. Continuous session with quiet nonzero PCM below RMS gate must emit safe noop without calling upstream
                    commits_before = state["ws_commits"]
                    await ws.send_json(
                        {
                            "type": "session.create",
                            "request_id": "qc1",
                            "mode": "realtime",
                            "profile": "continuous",
                            "task": "",
                            "requirements": {"continuous": CONTINUOUS_EXTENSION, "vision": True, "audio": True},
                        }
                    )
                    c2 = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    sid2 = c2["session_id"]
                    f2, _ = encode_frame_message(img, session_id=sid2, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(f2)
                    await ws.send_json({"type": "media.begin", "session_id": sid2, "request_id": "qmb", "utterance": 1, "capture_ms": 100})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    quiet_pcm = b"\x01\x00" * 8000  # nonzero but RMS ~3e-5 << 0.002
                    await ws.send_json(
                        {
                            "type": "media.append",
                            "session_id": sid2,
                            "utterance": 1,
                            "offset": 0,
                            "pcm": base64.b64encode(quiet_pcm).decode("ascii"),
                        }
                    )
                    await ws.send_json({"type": "media.end", "session_id": sid2, "request_id": "qme", "utterance": 1, "offset": 8000})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    await ws.send_json({"type": "goal.set", "session_id": sid2, "request_id": "qgs", "revision": 1, "utterance": 1})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    f3, _ = encode_frame_message(img, session_id=sid2, frame_seq=2, screen_size=(1280, 720))
                    await ws.send_json(f3)
                    await ws.send_json({"type": "turn.request", "session_id": sid2, "turn_id": "qt1", "obs_seq": 2, "step": 1, "revision": 1})
                    qevs = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        qevs.append(ev)
                        if ev["type"] in ("turn.completed", "error"):
                            break
                    assert qevs[-1]["type"] == "turn.completed"
                    assert [e["action"] for e in qevs if e["type"] == "action"] == [{"type": "noop"}]
                    assert state["ws_commits"] == commits_before

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))


def test_aura_strict_envelope_correction_persistence_repeat_order_and_ack_deadline():
    async def _run() -> None:
        # Scripted upstream replies for GatewayServer E4/E5 regression coverage:
        # 1) Invalid x=1635 with Step-1 correction -> fails INVALID_ACTION, must NOT lose correction on Step 2
        # 2) Valid click on Step 2 -> must retain correction AND replay full PCM (is_speech=True)
        # 3) Truncated array '[{"type":"click","x":10,"y":15}' -> must fail INVALID_ACTION (no click emitted)
        # 4) Scroll 0.25 -> must fail INVALID_ACTION (never become -3)
        # 5) Drag with out-of-range path[0].x=2345 -> must fail INVALID_ACTION (never strip path)
        # 6..8) A -> B -> A user messages across valid turns -> must preserve chronological order A | B | A
        # 9) Identical two-object output split across TWO deltas -> MUST fail INVALID_ACTION (no mid-stream early-stop!)
        # 10) Literal markup inside type.text -> preserved byte-for-byte
        scripted = [
            {"transcript": "打开哔哩哔哩", "deltas": ['{"action":{"type":"click","x":1635,"y":50}}']},
            {"transcript": "打开哔哩哔哩", "deltas": ['{"action":{"type":"click","x":500,"y":500}}']},
            {"deltas": ['[{"type":"click","x":10,"y":15}']},
            {"deltas": ['{"action":{"type":"scroll","amount":0.25}}']},
            {"deltas": ['{"action":{"type":"drag","x":10,"y":20,"to_x":100,"to_y":200,"path":[[2345,20],[100,200]]}}']},
            {"deltas": ['{"action":{"type":"open_app","text":"Mail"}}']},
            {"deltas": ['{"action":{"type":"open_app","text":"Notes"}}']},
            {"deltas": ['{"action":{"type":"open_app","text":"Mail"}}']},
            {"deltas": ['{"action":{"type":"click","x":318,"y":602}}', '{"action":{"type":"wait","duration_ms":500}}']},
            {"deltas": ['<|respond|>{"type":"type","text":"Keep <bbox>here</bbox>."}']},
        ]
        state: dict[str, Any] = {"updates": [], "appends": [], "commits": 0, "bad_ack_appends": 0, "bad_ack_commits": 0, "slow_commits": 0}

        async def health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok"})

        async def realtime_ws(req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            mode = req.query.get("mode", "scripted")
            if mode == "bad_ack":
                # Emit an unsolicited session.updated MISSING modalities, then reject after 0.15s.
                await ws.send_json({"type": "session.updated", "session": {"id": "no-mods"}})
                async for msg in ws:
                    if msg.type != WSMsgType.TEXT:
                        continue
                    ev = json.loads(msg.data)
                    tp = ev.get("type", "")
                    if tp == "session.update":
                        await asyncio.sleep(0.15)
                        await ws.send_json(
                            {"type": "error", "error": {"type": "invalid_request_error", "code": "rejected", "message": "denied"}}
                        )
                    elif tp == "input_audio_buffer.append":
                        state["bad_ack_appends"] += 1
                    elif tp == "input_audio_buffer.commit":
                        state["bad_ack_commits"] += 1
                return ws

            if mode == "slow_ack":
                # Delay positive session.updated past the 5.0s adapter turn deadline -> must NEVER commit.
                async for msg in ws:
                    if msg.type != WSMsgType.TEXT:
                        continue
                    ev = json.loads(msg.data)
                    tp = ev.get("type", "")
                    if tp == "session.update":
                        await asyncio.sleep(5.4)
                        if not ws.closed:
                            await ws.send_json({"type": "session.updated", "session": {"id": "slow", "modalities": ["text"]}})
                    elif tp == "input_audio_buffer.commit":
                        state["slow_commits"] += 1
                return ws

            if mode == "slow_close":
                # Send complete response at 4.7s on a 5.0s budget, then stall reading for 1.35s so
                # close handshake would overshoot 5.0s unless _close_ws respects turn_deadline.
                async for msg in ws:
                    if msg.type != WSMsgType.TEXT:
                        continue
                    ev = json.loads(msg.data)
                    tp = ev.get("type", "")
                    if tp == "session.update":
                        await ws.send_json({"type": "session.updated", "session": {"id": "slow-close", "modalities": ["text"]}})
                    elif tp == "input_audio_buffer.commit":
                        await asyncio.sleep(4.65)
                        await ws.send_json(
                            {"type": "response.output_audio_transcript.delta", "delta": '{"action":{"type":"click","x":318,"y":602}}'}
                        )
                        await ws.send_json({"type": "response.done"})
                        await asyncio.sleep(1.35)
                        break
                return ws

            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                ev = json.loads(msg.data)
                tp = ev.get("type", "")
                if tp == "session.update":
                    state["updates"].append(ev)
                    await ws.send_json({"type": "session.updated", "session": {"id": "mock", "modalities": ["text"]}})
                elif tp == "input_audio_buffer.append":
                    state["appends"].append(ev)
                elif tp == "input_audio_buffer.commit":
                    idx = state["commits"]
                    state["commits"] += 1
                    item = scripted[min(idx, len(scripted) - 1)]
                    if item.get("transcript"):
                        await ws.send_json(
                            {"type": "conversation.item.input_audio_transcription.completed", "transcript": item["transcript"]}
                        )
                    for d in item["deltas"]:
                        await ws.send_json({"type": "response.output_audio_transcript.delta", "delta": d})
                    await ws.send_json({"type": "response.done"})
            return ws

        up_app = web.Application()
        up_app.router.add_get("/health", health)
        up_app.router.add_get("/v1/realtime", realtime_ws)

        async with TestServer(up_app) as up:
            # 1) Scripted GatewayServer checks (E4 + P0 #2)
            reg = AdapterRegistry()
            reg.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    backend="aura",
                    duplex_mode="single",
                    mute_messages=True,
                )
            )
            gw_app = create_gateway_app(registry=reg)
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json(
                        {
                            "type": "session.create",
                            "request_id": "sc1",
                            "mode": "realtime",
                            "profile": "continuous",
                            "task": "",
                            "requirements": {"continuous": CONTINUOUS_EXTENSION, "vision": True, "audio": True},
                        }
                    )
                    created = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    sid = created["session_id"]
                    img = Image.new("RGB", (640, 360), color=(20, 30, 40))

                    async def _run_turn(seq: int, step: int, tid: str, *, user_messages: list[str] | None = None) -> list[dict[str, Any]]:
                        fmsg, _ = encode_frame_message(img, session_id=sid, frame_seq=seq, screen_size=(1280, 720))
                        await ws.send_json(fmsg)
                        req_msg: dict[str, Any] = {
                            "type": "turn.request",
                            "session_id": sid,
                            "turn_id": tid,
                            "obs_seq": seq,
                            "step": step,
                            "revision": 1,
                        }
                        if user_messages:
                            req_msg["user_messages"] = user_messages
                        await ws.send_json(req_msg)
                        out: list[dict[str, Any]] = []
                        while True:
                            ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                            out.append(ev)
                            if ev["type"] in ("turn.completed", "turn.failed"):
                                return out

                    f0, _ = encode_frame_message(img, session_id=sid, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(f0)
                    await ws.send_json({"type": "media.begin", "session_id": sid, "request_id": "m1", "utterance": 1, "capture_ms": 100})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    pcm_half_s = b"\x00\x10" * 8000
                    await ws.send_json(
                        {"type": "media.append", "session_id": sid, "utterance": 1, "offset": 0, "pcm": base64.b64encode(pcm_half_s).decode("ascii")}
                    )
                    await ws.send_json({"type": "media.end", "session_id": sid, "request_id": "m2", "utterance": 1, "offset": 8000})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    await ws.send_json({"type": "goal.set", "session_id": sid, "request_id": "g1", "revision": 1, "utterance": 1})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"

                    # Step 1: correction sent, upstream returns x=1635 -> INVALID_ACTION, ASR cache NOT populated
                    evs1 = await _run_turn(2, 1, "t1", user_messages=["Open the second app instead."])
                    assert evs1[-1]["type"] == "turn.failed" and evs1[-1]["error"]["code"] == INVALID_ACTION
                    assert [e for e in evs1 if e["type"] == "action"] == []

                    # Step 2 (same goal): MUST retain correction AND replay full PCM (is_speech=True)
                    evs2 = await _run_turn(3, 2, "t2")
                    assert evs2[-1]["type"] == "turn.completed"
                    assert "Open the second app instead." in state["updates"][-1]["session"]["extra_body"]["aura_user_text"]
                    assert state["appends"][-1]["is_speech"] is True

                    # Steps 3..5: truncated array, scroll 0.25, invalid drag path -> ALL fail INVALID_ACTION with 0 actions
                    for seq, step, tid in ((4, 3, "t3"), (5, 4, "t4"), (6, 5, "t5")):
                        evs_bad = await _run_turn(seq, step, tid)
                        assert evs_bad[-1]["type"] == "turn.failed", evs_bad
                        assert evs_bad[-1]["error"]["code"] == INVALID_ACTION, evs_bad
                        assert [e for e in evs_bad if e["type"] == "action"] == [], evs_bad

                    # Steps 6..8: A -> B -> A preserves repeat order cleanly (capped at 4)
                    for seq, step, tid, msg_txt in (
                        (7, 6, "t6", "Open Mail."),
                        (8, 7, "t7", "Open Notes."),
                        (9, 8, "t8", "Open Mail."),
                    ):
                        evs_ok = await _run_turn(seq, step, tid, user_messages=[msg_txt])
                        assert evs_ok[-1]["type"] == "turn.completed", evs_ok
                    last_prompt = state["updates"][-1]["session"]["extra_body"]["aura_user_text"]
                    assert "User messages: Open the second app instead. | Open Mail. | Open Notes. | Open Mail." in last_prompt

                    # Step 9: two-object output split across two deltas MUST fail INVALID_ACTION (no early-stop on delta 1)
                    evs_split = await _run_turn(10, 9, "t9")
                    assert evs_split[-1]["type"] == "turn.failed", evs_split
                    assert evs_split[-1]["error"]["code"] == INVALID_ACTION
                    assert [e for e in evs_split if e["type"] == "action"] == []

                    # Step 10: literal <bbox> markup inside JSON string payload MUST be preserved verbatim
                    evs_lit = await _run_turn(11, 10, "t10")
                    assert evs_lit[-1]["type"] == "turn.completed", evs_lit
                    assert [e["action"] for e in evs_lit if e["type"] == "action"] == [
                        {"type": "type", "text": "Keep <bbox>here</bbox>."}
                    ]

            # 2) E5 bad-ack check: unsolicited session.updated missing modalities must NEVER admit append/commit
            reg_bad = AdapterRegistry()
            reg_bad.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    ws_url=f"ws://127.0.0.1:{up.port}/v1/realtime?duplex=1&model=AURA_2&mode=bad_ack",
                    backend="aura",
                    duplex_mode="single",
                    mute_messages=True,
                )
            )
            gw_bad_app = create_gateway_app(registry=reg_bad)
            async with TestServer(gw_bad_app) as gw_b, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw_b.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json({"type": "session.create", "request_id": "b1", "mode": "step", "profile": "auto", "task": "Test"})
                    sid_b = (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["session_id"]
                    fmsg, _ = encode_frame_message(Image.new("RGB", (320, 180)), session_id=sid_b, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg)
                    await ws.send_json({"type": "turn.request", "session_id": sid_b, "turn_id": "tb", "obs_seq": 1, "step": 1})
                    bevs = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        bevs.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert bevs[-1]["type"] == "turn.failed" and bevs[-1]["error"]["code"] == MODEL_UNAVAILABLE
                    assert state["bad_ack_appends"] == 0 and state["bad_ack_commits"] == 0

            # 3) E5 deadline check: delayed positive ack beyond 5.0s turn budget must NEVER send commit
            reg_slow = AdapterRegistry()
            reg_slow.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    ws_url=f"ws://127.0.0.1:{up.port}/v1/realtime?duplex=1&model=AURA_2&mode=slow_ack",
                    backend="aura",
                    duplex_mode="single",
                    turn_timeout_s=5.0,
                    mute_messages=True,
                )
            )
            gw_slow_app = create_gateway_app(registry=reg_slow)
            async with TestServer(gw_slow_app) as gw_s, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw_s.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json({"type": "session.create", "request_id": "s1", "mode": "step", "profile": "auto", "task": "Test"})
                    sid_s = (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["session_id"]
                    fmsg, _ = encode_frame_message(Image.new("RGB", (320, 180)), session_id=sid_s, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg)
                    await ws.send_json({"type": "turn.request", "session_id": sid_s, "turn_id": "ts", "obs_seq": 1, "step": 1})
                    sevs = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=8.0)
                        sevs.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert sevs[-1]["type"] == "turn.failed" and sevs[-1]["error"]["code"] == MODEL_UNAVAILABLE
                    assert state["slow_commits"] == 0

            # 4) E5 slow-close check: peer stalling reads for 1.35s after response.done at 4.65s
            #    must STILL finish strictly within the 5.0s turn budget without late proposals!
            reg_sc = AdapterRegistry()
            reg_sc.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    ws_url=f"ws://127.0.0.1:{up.port}/v1/realtime?duplex=1&model=AURA_2&mode=slow_close",
                    backend="aura",
                    duplex_mode="single",
                    turn_timeout_s=5.0,
                    mute_messages=True,
                )
            )
            gw_sc_app = create_gateway_app(registry=reg_sc)
            async with TestServer(gw_sc_app) as gw_c, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw_c.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json({"type": "session.create", "request_id": "sc1", "mode": "step", "profile": "auto", "task": "Test"})
                    sid_c = (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["session_id"]
                    fmsg, _ = encode_frame_message(Image.new("RGB", (320, 180)), session_id=sid_c, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg)
                    t_sc = asyncio.get_running_loop().time()
                    await ws.send_json({"type": "turn.request", "session_id": sid_c, "turn_id": "tsc", "obs_seq": 1, "step": 1})
                    cevs = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=6.0)
                        cevs.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    dt_sc = asyncio.get_running_loop().time() - t_sc
                    assert dt_sc < 5.05, f"Slow peer close pushed turn past 5s budget: {dt_sc:.3f}s"
                    assert cevs[-1]["type"] == "turn.completed"
                    assert [e["action"] for e in cevs if e["type"] == "action"] == [{"type": "click", "x": 318, "y": 602}]

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))


def test_aura_requires_completed_terminal_response_boundary():
    async def _run() -> None:
        click_delta = '{"action":{"type":"click","x":318,"y":602}}'
        wait_delta = '{"action":{"type":"wait","duration_ms":13}}'
        cases = [
            "incomplete_nested",
            "failed_nested",
            "cancelled_nested",
            "cancelled_top",
            "event_failed",
            "peer_close",
            "listen_after_delta",
            "unexpected_audio",
            "gap_850_two_objects",
            "slow_error_850",
            "slow_done_850",
            "statusless_done",
            "direct_completed",
            "no_terminal_after_text_done",
            "verify_not_cached_after_timeout",
        ]
        state: dict[str, Any] = {"updates": [], "appends": [], "commits": 0, "cancels": []}

        async def health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok"})

        async def realtime_ws(req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            case_name = ""
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                ev = json.loads(msg.data)
                tp = ev.get("type", "")
                if tp == "session.update":
                    state["updates"].append(ev)
                    await ws.send_json({"type": "session.updated", "session": {"id": "boundary", "modalities": ["text"]}})
                elif tp == "input_audio_buffer.append":
                    state["appends"].append(ev)
                elif tp == "response.cancel":
                    state["cancels"].append(case_name)
                elif tp == "input_audio_buffer.commit":
                    idx = state["commits"]
                    state["commits"] += 1
                    case_name = cases[idx]
                    if case_name in ("incomplete_nested", "no_terminal_after_text_done"):
                        await ws.send_json(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "Original speech.",
                            }
                        )
                    await ws.send_json(
                        {"type": "response.created", "response": {"id": f"resp-{case_name}", "status": "in_progress"}}
                    )
                    await ws.send_json({"type": "response.output_text.delta", "delta": click_delta})
                    if case_name == "incomplete_nested":
                        await ws.send_json({"type": "response.output_text.done", "text": click_delta})
                        await ws.send_json(
                            {
                                "type": "response.done",
                                "response": {
                                    "id": f"resp-{case_name}",
                                    "status": "incomplete",
                                    "status_details": {"type": "incomplete", "reason": "max_output_tokens"},
                                },
                            }
                        )
                    elif case_name == "failed_nested":
                        await ws.send_json({"type": "response.done", "response": {"status": "failed"}})
                    elif case_name == "cancelled_nested":
                        await ws.send_json({"type": "response.done", "response": {"status": "cancelled"}})
                    elif case_name == "cancelled_top":
                        await ws.send_json({"type": "response.done", "status": "cancelled"})
                    elif case_name == "event_failed":
                        await ws.send_json({"type": "response.failed"})
                    elif case_name == "peer_close":
                        await ws.close()
                        break
                    elif case_name == "listen_after_delta":
                        await ws.send_json({"type": "response.listen", "model_listen": True})
                    elif case_name == "unexpected_audio":
                        await ws.send_json({"type": "response.output_audio.delta", "delta": "AAA="})
                    elif case_name == "gap_850_two_objects":
                        await asyncio.sleep(0.85)
                        await ws.send_json({"type": "response.output_text.delta", "delta": wait_delta})
                        await ws.send_json({"type": "response.done", "response": {"status": "completed"}})
                    elif case_name == "slow_error_850":
                        await asyncio.sleep(0.85)
                        await ws.send_json({"type": "error", "error": {"code": "model_failed"}})
                    elif case_name == "slow_done_850":
                        await asyncio.sleep(0.85)
                        await ws.send_json({"type": "response.done", "response": {"status": "completed"}})
                    elif case_name == "statusless_done":
                        await ws.send_json({"type": "response.done"})
                    elif case_name == "direct_completed":
                        await ws.send_json({"type": "response.completed", "status": "completed"})
                    elif case_name == "no_terminal_after_text_done":
                        await ws.send_json({"type": "response.output_text.done", "text": click_delta})
                    elif case_name == "verify_not_cached_after_timeout":
                        await ws.send_json({"type": "response.done", "response": {"status": "completed"}})
            return ws

        up_app = web.Application()
        up_app.router.add_get("/health", health)
        up_app.router.add_get("/v1/realtime", realtime_ws)

        async with TestServer(up_app) as up:
            reg = AdapterRegistry()
            reg.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    backend="aura",
                    duplex_mode="single",
                    turn_timeout_s=5.0,
                    mute_messages=True,
                )
            )
            gw_app = create_gateway_app(registry=reg)
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json(
                        {
                            "type": "session.create",
                            "request_id": "rb1",
                            "mode": "realtime",
                            "profile": "continuous",
                            "task": "",
                            "requirements": {"continuous": CONTINUOUS_EXTENSION, "vision": True, "audio": True},
                        }
                    )
                    sid = (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["session_id"]
                    img = Image.new("RGB", (320, 180), color=(20, 30, 40))

                    f0, _ = encode_frame_message(img, session_id=sid, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(f0)
                    await ws.send_json({"type": "media.begin", "session_id": sid, "request_id": "m1", "utterance": 1, "capture_ms": 100})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    pcm_half_s = b"\x00\x10" * 8000
                    await ws.send_json(
                        {
                            "type": "media.append",
                            "session_id": sid,
                            "utterance": 1,
                            "offset": 0,
                            "pcm": base64.b64encode(pcm_half_s).decode("ascii"),
                        }
                    )
                    await ws.send_json({"type": "media.end", "session_id": sid, "request_id": "m2", "utterance": 1, "offset": 8000})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                    await ws.send_json({"type": "goal.set", "session_id": sid, "request_id": "g1", "revision": 1, "utterance": 1})
                    assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"

                    async def _run_case(seq: int, step: int, tid: str, *, wait_timeout: float = 8.0) -> list[dict[str, Any]]:
                        fmsg, _ = encode_frame_message(img, session_id=sid, frame_seq=seq, screen_size=(1280, 720))
                        await ws.send_json(fmsg)
                        await ws.send_json(
                            {"type": "turn.request", "session_id": sid, "turn_id": tid, "obs_seq": seq, "step": step, "revision": 1}
                        )
                        out: list[dict[str, Any]] = []
                        while True:
                            ev = await asyncio.wait_for(ws.receive_json(), timeout=wait_timeout)
                            out.append(ev)
                            if ev["type"] in ("turn.completed", "turn.failed"):
                                return out

                    # 1) incomplete_nested: MUST fail MODEL_UNAVAILABLE with 0 actions and MUST NOT cache ASR!
                    evs_inc = await _run_case(2, 1, "b1")
                    assert evs_inc[-1]["type"] == "turn.failed" and evs_inc[-1]["error"]["code"] == MODEL_UNAVAILABLE
                    assert [e for e in evs_inc if e["type"] == "action"] == []

                    # 2) failed_nested (also proves step 1 did NOT cache "Original speech."!)
                    evs_fail = await _run_case(3, 2, "b2")
                    assert evs_fail[-1]["type"] == "turn.failed" and evs_fail[-1]["error"]["code"] == MODEL_UNAVAILABLE
                    assert [e for e in evs_fail if e["type"] == "action"] == []
                    assert "Original speech." not in state["updates"][-1]["session"]["extra_body"]["aura_user_text"]
                    assert state["appends"][-1]["is_speech"] is True

                    # 3..8) cancelled_nested, cancelled_top, event_failed, peer_close, listen_after_delta, unexpected_audio
                    for idx, (seq, step, tid) in enumerate(
                        ((4, 3, "b3"), (5, 4, "b4"), (6, 5, "b5"), (7, 6, "b6"), (8, 7, "b7"), (9, 8, "b8")),
                        start=2,
                    ):
                        evs = await _run_case(seq, step, tid)
                        assert evs[-1]["type"] == "turn.failed", (cases[idx], evs)
                        assert evs[-1]["error"]["code"] == MODEL_UNAVAILABLE, (cases[idx], evs)
                        assert [e for e in evs if e["type"] == "action"] == [], (cases[idx], evs)

                    # 9) gap_850_two_objects: MUST wait past 500 ms and reject combined payload as INVALID_ACTION!
                    evs_gap = await _run_case(10, 9, "b9")
                    assert evs_gap[-1]["type"] == "turn.failed" and evs_gap[-1]["error"]["code"] == INVALID_ACTION
                    assert [e for e in evs_gap if e["type"] == "action"] == []

                    # 10) slow_error_850: MUST wait past 500 ms and surface delayed error with 0 actions!
                    evs_serr = await _run_case(11, 10, "b10")
                    assert evs_serr[-1]["type"] == "turn.failed" and evs_serr[-1]["error"]["code"] == MODEL_UNAVAILABLE
                    assert [e for e in evs_serr if e["type"] == "action"] == []

                    # 11) slow_done_850: MUST wait cleanly (no response.cancel) and publish click!
                    evs_sdone = await _run_case(12, 11, "b11")
                    assert evs_sdone[-1]["type"] == "turn.completed"
                    assert [e["action"] for e in evs_sdone if e["type"] == "action"] == [{"type": "click", "x": 318, "y": 602}]
                    assert "slow_done_850" not in state["cancels"]

                    # 12..13) statusless response.done and response.completed positive controls
                    for seq, step, tid in ((13, 12, "b12"), (14, 13, "b13")):
                        evs_ok = await _run_case(seq, step, tid)
                        assert evs_ok[-1]["type"] == "turn.completed", evs_ok
                        assert [e["action"] for e in evs_ok if e["type"] == "action"] == [{"type": "click", "x": 318, "y": 602}]

                    # 14) no_terminal_after_text_done: MUST time out at ~5s with 0 actions (no 500ms premature click!)
                    t_nt = asyncio.get_running_loop().time()
                    evs_nt = await _run_case(15, 14, "b14", wait_timeout=8.0)
                    dt_nt = asyncio.get_running_loop().time() - t_nt
                    assert evs_nt[-1]["type"] == "turn.failed" and evs_nt[-1]["error"]["code"] == MODEL_UNAVAILABLE
                    assert [e for e in evs_nt if e["type"] == "action"] == []
                    assert 4.8 <= dt_nt <= 5.5, f"Expected full 5s turn budget before timeout, got {dt_nt:.3f}s"

                    # 15) verify_not_cached_after_timeout: proves step 14 timeout did NOT cache "Original speech."!
                    evs_after_nt = await _run_case(16, 15, "b15")
                    assert evs_after_nt[-1]["type"] == "turn.completed"
                    assert "Original speech." not in state["updates"][-1]["session"]["extra_body"]["aura_user_text"]
                    assert state["appends"][-1]["is_speech"] is True
                    assert state["commits"] == len(cases)

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))


def test_aura_first_delta_uses_full_turn_budget():
    async def _run() -> None:
        click_delta = '{"action":{"type":"click","x":318,"y":602}}'

        async def health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok"})

        async def realtime_ws(req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                ev = json.loads(msg.data)
                tp = ev.get("type", "")
                if tp == "session.update":
                    await ws.send_json({"type": "session.updated", "session": {"id": "slow-first", "modalities": ["text"]}})
                elif tp == "input_audio_buffer.commit":
                    # Delay first text delta past legacy 6.0 s idle cutoff but inside the 8.0 s turn budget.
                    await asyncio.sleep(6.2)
                    await ws.send_json({"type": "response.output_text.delta", "delta": click_delta})
                    await ws.send_json({"type": "response.done", "response": {"status": "completed"}})
            return ws

        up_app = web.Application()
        up_app.router.add_get("/health", health)
        up_app.router.add_get("/v1/realtime", realtime_ws)

        async with TestServer(up_app) as up:
            reg = AdapterRegistry()
            reg.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    backend="aura",
                    duplex_mode="single",
                    turn_timeout_s=8.0,
                    mute_messages=True,
                )
            )
            gw_app = create_gateway_app(registry=reg)
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                    protocols=(GATEWAY_SUBPROTOCOL,),
                ) as ws:
                    await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                    await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    await ws.send_json({"type": "session.create", "request_id": "sf1", "mode": "step", "profile": "auto", "task": "Click"})
                    sid = (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["session_id"]
                    fmsg, _ = encode_frame_message(Image.new("RGB", (320, 180)), session_id=sid, frame_seq=1, screen_size=(1280, 720))
                    await ws.send_json(fmsg)
                    await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "tsf", "obs_seq": 1, "step": 1})
                    evs: list[dict[str, Any]] = []
                    while True:
                        ev = await asyncio.wait_for(ws.receive_json(), timeout=10.0)
                        evs.append(ev)
                        if ev["type"] in ("turn.completed", "turn.failed"):
                            break
                    assert evs[-1]["type"] == "turn.completed", evs
                    assert [e["action"] for e in evs if e["type"] == "action"] == [{"type": "click", "x": 318, "y": 602}]

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))


def test_aura_rejects_null_response_and_malformed_text_deltas_without_caching():
    async def _run() -> None:
        click_delta = '{"action":{"type":"click","x":318,"y":602}}'
        # Each case runs on a fresh continuous session with speech on Step 1 followed by
        # a valid Step 2 so we verify BOTH action rejection AND ASR cache non-pollution.
        scenarios: list[tuple[str, dict[str, Any] | None, bool, dict[str, Any] | None]] = [
            ("done_null_response", {"type": "response.done", "response": None}, False, None),
            ("completed_null_response", {"type": "response.completed", "response": None}, False, None),
            ("done_status_details_incomplete", {"type": "response.done", "response": {"status_details": {"type": "incomplete"}}}, False, None),
            ("delta_numeric", {"delta": 4}, False, None),
            ("delta_object", {"delta": {"text": "4"}}, False, None),
            ("delta_null", {"delta": None}, False, None),
            ("delta_missing", {}, False, None),
            ("delta_valid_string", {"delta": "4"}, True, {"type": "click", "x": 142, "y": 30}),
            ("delta_empty_string", {"delta": ""}, True, {"type": "click", "x": 12, "y": 30}),
        ]
        state: dict[str, Any] = {"updates": [], "appends": [], "commits": 0}
        current: dict[str, Any] = {"name": "", "step": 0}

        async def health(_req: web.Request) -> web.Response:
            return web.json_response({"status": "ok"})

        async def realtime_ws(req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                ev = json.loads(msg.data)
                tp = ev.get("type", "")
                if tp == "session.update":
                    state["updates"].append(ev)
                    await ws.send_json({"type": "session.updated", "session": {"id": "malformed", "modalities": ["text"]}})
                elif tp == "input_audio_buffer.append":
                    state["appends"].append(ev)
                elif tp == "input_audio_buffer.commit":
                    state["commits"] += 1
                    name = current["name"]
                    step = current["step"]
                    payload = current["payload"]
                    if step == 1:
                        await ws.send_json(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "Original speech.",
                            }
                        )
                        await ws.send_json(
                            {"type": "response.created", "response": {"id": f"resp-{name}", "status": "in_progress"}}
                        )
                        if name.startswith("delta_"):
                            await ws.send_json({"type": "response.output_text.delta", "delta": '{"type":"click","x":1'})
                            await ws.send_json({"type": "response.output_text.delta", **payload})
                            await ws.send_json({"type": "response.output_text.delta", "delta": '2,"y":30}'})
                            await ws.send_json({"type": "response.done", "response": {"status": "completed"}})
                        else:
                            await ws.send_json({"type": "response.output_text.delta", "delta": click_delta})
                            await ws.send_json(payload)
                    else:
                        await ws.send_json({"type": "response.output_audio_transcript.delta", "delta": click_delta})
                        # Mirror real vllm-omni muted text-only sequence (zero audio deltas, trailing audio.done marker).
                        await ws.send_json({"type": "response.output_audio.done"})
                        await ws.send_json({"type": "response.output_audio_transcript.done", "transcript": click_delta})
                        await ws.send_json({"type": "response.done", "response": {"status": "completed"}})
            return ws

        up_app = web.Application()
        up_app.router.add_get("/health", health)
        up_app.router.add_get("/v1/realtime", realtime_ws)

        async with TestServer(up_app) as up:
            reg = AdapterRegistry()
            reg.register(
                DuplexOmniAdapter(
                    model="AURA_2",
                    base_url=f"http://127.0.0.1:{up.port}/v1",
                    backend="aura",
                    duplex_mode="single",
                    turn_timeout_s=5.0,
                    mute_messages=True,
                )
            )
            gw_app = create_gateway_app(registry=reg)
            img = Image.new("RGB", (320, 180), color=(20, 30, 40))
            pcm_half_s = b"\x00\x10" * 8000
            async with TestServer(gw_app) as gw, aiohttp.ClientSession() as client:
                for idx, (name, payload, should_succeed, expected_action) in enumerate(scenarios, start=1):
                    async with client.ws_connect(
                        f"http://127.0.0.1:{gw.port}/gateway/v1/ws",
                        protocols=(GATEWAY_SUBPROTOCOL,),
                    ) as ws:
                        await ws.send_json({"v": GATEWAY_PROTOCOL_VERSION, "type": "hello"})
                        await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                        await ws.send_json(
                            {
                                "type": "session.create",
                                "request_id": f"rm{idx}",
                                "mode": "realtime",
                                "profile": "continuous",
                                "task": "",
                                "requirements": {"continuous": CONTINUOUS_EXTENSION, "vision": True, "audio": True},
                            }
                        )
                        sid = (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["session_id"]

                        f0, _ = encode_frame_message(img, session_id=sid, frame_seq=1, screen_size=(1280, 720))
                        await ws.send_json(f0)
                        await ws.send_json({"type": "media.begin", "session_id": sid, "request_id": "m1", "utterance": 1, "capture_ms": 100})
                        assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                        await ws.send_json(
                            {
                                "type": "media.append",
                                "session_id": sid,
                                "utterance": 1,
                                "offset": 0,
                                "pcm": base64.b64encode(pcm_half_s).decode("ascii"),
                            }
                        )
                        await ws.send_json({"type": "media.end", "session_id": sid, "request_id": "m2", "utterance": 1, "offset": 8000})
                        assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"
                        await ws.send_json({"type": "goal.set", "session_id": sid, "request_id": "g1", "revision": 1, "utterance": 1})
                        assert (await asyncio.wait_for(ws.receive_json(), timeout=5.0))["type"] == "media.ack"

                        async def _run_step(seq: int, step: int, tid: str) -> list[dict[str, Any]]:
                            current.update({"name": name, "step": step, "payload": payload})
                            fmsg, _ = encode_frame_message(img, session_id=sid, frame_seq=seq, screen_size=(1280, 720))
                            await ws.send_json(fmsg)
                            await ws.send_json(
                                {"type": "turn.request", "session_id": sid, "turn_id": tid, "obs_seq": seq, "step": step, "revision": 1}
                            )
                            out: list[dict[str, Any]] = []
                            while True:
                                ev = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                                out.append(ev)
                                if ev["type"] in ("turn.completed", "turn.failed"):
                                    return out

                        evs1 = await _run_step(2, 1, f"t{idx}-1")
                        if should_succeed:
                            assert evs1[-1]["type"] == "turn.completed", (name, evs1)
                            assert [e["action"] for e in evs1 if e["type"] == "action"] == [expected_action], (name, evs1)
                        else:
                            assert evs1[-1]["type"] == "turn.failed", (name, evs1)
                            assert evs1[-1]["error"]["code"] == MODEL_UNAVAILABLE, (name, evs1)
                            assert [e for e in evs1 if e["type"] == "action"] == [], (name, evs1)

                        # Step 2 on the same binding: failed Step 1 MUST NOT have cached ASR (must resend full speech!).
                        evs2 = await _run_step(3, 2, f"t{idx}-2")
                        assert evs2[-1]["type"] == "turn.completed", (name, evs2)
                        last_prompt = state["updates"][-1]["session"]["extra_body"]["aura_user_text"]
                        last_append = state["appends"][-1]
                        if should_succeed:
                            assert "Task: Original speech." in last_prompt, (name, last_prompt)
                            assert last_append["is_speech"] is False, (name, last_append)
                        else:
                            assert "Original speech." not in last_prompt, (name, last_prompt)
                            assert last_append["is_speech"] is True, (name, last_append)
                            assert len(base64.b64decode(last_append["audio"])) == len(pcm_half_s), name

    asyncio.run(asyncio.wait_for(_run(), timeout=30.0))
