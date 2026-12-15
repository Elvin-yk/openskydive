"""Comprehensive tests for openskydive.vision.v1, actions.v2, gateway.v1, GatewayClient, and TrajectoryRecorder."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client import GatewayClient, list_recordings
from openskydive.config import Settings
from openskydive.gateway import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterRegistry,
    AdapterSession,
    GatewayServer,
    InferenceAdapter,
    SessionConfig,
    StepProviderAdapter,
    TurnRequest,
    create_gateway_app,
)
from openskydive.protocol import (
    FRAME_TOO_LARGE,
    INVALID_ACTION,
    INVALID_FRAME,
    STALE_OBSERVATION,
    UNSUPPORTED_ACTION,
    UNSUPPORTED_MEDIA_TYPE,
    ProtocolError,
    action_norm1000_to_pixel,
    action_pixel_to_norm1000,
    canonicalize_key_chord,
    encode_frame_message,
    norm1000_to_pixel,
    pixel_to_norm1000,
    validate_canonical_key_chord,
    validate_frame_message,
    validate_norm1000_action,
)
from openskydive.providers.mock import MockProvider
from openskydive.store import Store


# ------------------------------------------------------------------ actions.v2
def test_norm1000_coordinate_math_and_strict_validation():
    assert pixel_to_norm1000(640, 1280) == 500
    assert pixel_to_norm1000(400, 800) == 500
    assert norm1000_to_pixel(0, 1280) == 0
    assert norm1000_to_pixel(999, 1280) == 1279
    assert abs(norm1000_to_pixel(500, 1280) - 640) <= 1

    valid = validate_norm1000_action({"type": "click", "x": 500, "y": 155, "label": "Notes"})
    assert valid == {"type": "click", "x": 500, "y": 155, "label": "Notes"}

    # Out-of-range coordinate must NOT be clamped.
    with pytest.raises(ProtocolError) as exc:
        validate_norm1000_action({"type": "click", "x": 1000, "y": 500})
    assert exc.value.code == INVALID_ACTION

    # Float / bool / string coordinates rejected.
    for bad_x in (500.0, "500", True):
        with pytest.raises(ProtocolError) as exc:
            validate_norm1000_action({"type": "click", "x": bad_x, "y": 500})
        assert exc.value.code == INVALID_ACTION

    # Unknown action type rejected with unsupported_action.
    with pytest.raises(ProtocolError) as exc:
        validate_norm1000_action({"type": "left_click", "x": 100, "y": 100})
    assert exc.value.code == UNSUPPORTED_ACTION

    # Drag optional multi-point path supported and strictly checked.
    drag = validate_norm1000_action(
        {"type": "drag", "x": 100, "y": 100, "to_x": 800, "to_y": 500, "path": [[100, 100], [450, 300], [800, 500]]}
    )
    assert len(drag["path"]) == 3


def test_canonical_key_chords_and_pixel_roundtrip():
    assert canonicalize_key_chord("Shift+Command+Return") == "shift+meta+enter"
    assert canonicalize_key_chord("Option+Control+T") == "ctrl+alt+t"
    assert validate_canonical_key_chord("ctrl+shift+s") == "ctrl+shift+s"

    with pytest.raises(ProtocolError):
        validate_canonical_key_chord("shift+ctrl+s")  # wrong modifier order
    with pytest.raises(ProtocolError):
        validate_canonical_key_chord("cmd+c")  # alias not allowed on wire

    px = Action(type="click", x=640, y=400, label="Center")
    norm = action_pixel_to_norm1000(px, 1280, 800)
    assert norm["x"] == 500 and norm["y"] == 500
    back = action_norm1000_to_pixel(norm, 1920, 1080)
    assert abs((back.x or 0) - 960) <= 2
    assert abs((back.y or 0) - 540) <= 2


# ------------------------------------------------------------------- vision.v1
def test_vision_frame_geometric_and_size_validation():
    img = Image.new("RGB", (1920, 1080), color=(20, 30, 40))
    msg, raw = encode_frame_message(img, session_id="s_1", frame_seq=1, screen_size=(1920, 1080))
    assert msg["width"] == 1280
    assert msg["height"] == 720
    assert len(raw) > 0

    pkt = validate_frame_message(msg, expected_session_id="s_1")
    assert pkt.frame_seq == 1
    assert pkt.screen_width == 1920 and pkt.screen_height == 1080

    # Aspect ratio mismatch (> 1%) must raise invalid_frame.
    bad = dict(msg, height=900)
    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(bad, expected_session_id="s_1")
    assert exc.value.code == INVALID_FRAME

    # Non-increasing frame_seq must fail.
    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(msg, expected_session_id="s_1", last_frame_seq=1)
    assert exc.value.code == INVALID_FRAME

    # Unsupported mime rejected.
    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(dict(msg, mime="image/bmp"), expected_session_id="s_1")
    assert exc.value.code == UNSUPPORTED_MEDIA_TYPE

    # Frame size limit enforced.
    with pytest.raises(ProtocolError) as exc:
        validate_frame_message(msg, expected_session_id="s_1", max_frame_bytes=10)
    assert exc.value.code == FRAME_TOO_LARGE


# ------------------------------------------------------------------ gateway.v1
class _FailingFirstAdapter(InferenceAdapter):
    route = "flaky-primary"
    profiles = ("auto",)
    priority = 1

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(vision=True, streaming_actions=True, temporal_frames=2, audio=False)

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        class _Sess(AdapterSession):
            async def push_frame(self, frame):
                return None

            async def push_audio(self, pcm16):
                return None

            async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
                yield AdapterEvent("error", {"code": "model_unavailable", "message": "primary down", "retryable": True})

            async def cancel(self, turn_id):
                return None

            async def close(self):
                return None

        return _Sess()


def test_gateway_end_to_end_with_agent_engine_and_recorder(tmp_path: Path):
    async def scenario():
        registry = AdapterRegistry()
        registry.register(_FailingFirstAdapter())
        registry.register(
            StepProviderAdapter(
                route="demo-mock",
                provider_factory=MockProvider,
                profiles=("auto", "demo"),
                priority=10,
            )
        )
        gw_app = create_gateway_app(registry=registry, auth_tokens={"secret-gw-token"})

        async with TestServer(gw_app) as server:
            gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")

            # Verify invalid token is rejected.
            bad_client = GatewayClient(gw_url, token="wrong")
            with pytest.raises(Exception):
                await bad_client.connect()

            settings = Settings(
                provider="openai",  # deliberately NOT mock; client must use gateway, zero local API key!
                api_key="",
                gateway_url=gw_url,
                gateway_token="secret-gw-token",
                gateway_profile="auto",
                cursor_speed=0,
                step_delay_ms=0,
                auto_overlay=True,
                record_trajectory=True,
            )
            runtime = VirtualRuntime()
            store = Store(tmp_path / "client.db")
            seen: list[dict[str, Any]] = []

            async def on_ev(ev: dict[str, Any]) -> None:
                seen.append(ev)

            engine = AgentEngine(
                settings,
                runtime,
                store,
                broadcaster=on_ev,
                recordings_dir=tmp_path / "recordings",
            )
            try:
                result = await engine.run_task("Write a note: hello gateway")
            finally:
                await engine.close()
                runtime.close()
                store.close()

            assert result["status"] == "done"
            assert "hello gateway" in runtime.desktop.notes_text
            event_types = [e["type"] for e in seen]
            assert "gateway_session" in event_types
            assert "auto_overlay" in event_types
            assert "recording_saved" in event_types

            recs = list_recordings(tmp_path / "recordings")
            assert len(recs) == 1
            assert recs[0]["coordinate_space"] == "norm1000"
            assert recs[0]["steps"] >= 2
            jsonl = Path(recs[0]["path"]) / "trajectory.jsonl"
            lines = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(lines) >= 2
            assert lines[0]["coordinate_space"] == "norm1000"
            assert Path(recs[0]["path"], lines[0]["image"]).exists()

    asyncio.run(scenario())


def test_gateway_stale_observation_and_resume_replay():
    async def scenario():
        registry = AdapterRegistry()
        registry.register(
            StepProviderAdapter(
                route="demo-mock",
                provider_factory=MockProvider,
                profiles=("auto",),
                priority=1,
            )
        )
        gw_app = create_gateway_app(registry=registry)

        async with TestServer(gw_app) as server:
            gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            client = GatewayClient(gw_url)
            welcome = await client.connect()
            assert welcome["type"] == "welcome"
            assert welcome["capabilities"]["coordinate_space"] == "norm1000"

            created = await client.create_session(task="Write a note: resume check", mode="step")
            sid = created["session_id"]
            assert sid
            assert "provider" not in created
            assert "api_key" not in created

            # Requesting a non-existent obs_seq triggers stale_observation.
            await client.request_turn(obs_seq=999, step=1)
            err_ev = await client.next_event(timeout=5.0)
            assert err_ev is not None and err_ev["type"] == "error"
            assert err_ev["error"]["code"] == STALE_OBSERVATION

            # Send a valid frame and run a turn so events enter the replay buffer.
            vr = VirtualRuntime()
            img = await vr.capture()
            obs_seq, _, _ = await client.send_frame(img, screen_size=vr.size)
            meta = dict(vr.metadata())
            meta["mode"] = "virtual"
            await client.request_turn(obs_seq=obs_seq, step=1, metadata=meta)
            vr.close()

            collected = []
            while True:
                ev = await client.next_event(timeout=5.0)
                assert ev is not None
                collected.append(ev)
                if ev["type"] in {"turn.completed", "turn.failed"}:
                    break
            assert any(e["type"] == "action" for e in collected)
            last_seq = client.last_event_seq
            assert last_seq >= 3

            # Simulate disconnect and reconnect with resume from seq 1.
            await client._close_transport()
            resumed = await client.connect(resume_session_id=sid, last_event_seq=1)
            assert resumed["type"] == "welcome.resume"
            assert resumed["replayed_events"] == last_seq - 1

            replayed = []
            for _ in range(resumed["replayed_events"]):
                ev = await client.next_event(timeout=5.0)
                assert ev is not None
                replayed.append(ev)
            assert len(replayed) == last_seq - 1
            assert all(e["event_seq"] > 1 for e in replayed)

            await client.close()

    asyncio.run(scenario())


def test_gateway_safety_denial_sends_cancel_and_stops_batch(tmp_path: Path):
    """When Tier-1 safety blocks/denies an action, client must report ok:false + turn.cancel."""

    class _DangerousBatchAdapter(InferenceAdapter):
        route = "danger-test"
        profiles = ("auto",)
        priority = 1

        def __init__(self) -> None:
            self.cancelled_turns: list[str] = []

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities()

        async def open(self, cfg: SessionConfig) -> AdapterSession:
            parent = self

            class _Sess(AdapterSession):
                async def push_frame(self, frame):
                    return None

                async def push_audio(self, pcm16):
                    return None

                async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
                    if req.step == 1:
                        yield AdapterEvent(
                            "action",
                            {"action": {"type": "type", "text": "rm -rf /"}, "thought": "bad", "message": ""},
                        )
                        yield AdapterEvent(
                            "action",
                            {"action": {"type": "click", "x": 500, "y": 500, "label": "should not run"}, "thought": "", "message": ""},
                        )
                        yield AdapterEvent("turn_completed", {"finish_reason": "actions", "action_count": 2})
                    else:
                        yield AdapterEvent(
                            "action",
                            {"action": {"type": "done", "text": "aborted safely"}, "thought": "", "message": ""},
                        )
                        yield AdapterEvent("turn_completed", {"finish_reason": "done", "action_count": 1})

                async def cancel(self, turn_id):
                    parent.cancelled_turns.append(turn_id)

                async def close(self):
                    return None

            return _Sess()

    async def scenario():
        adapter = _DangerousBatchAdapter()
        registry = AdapterRegistry()
        registry.register(adapter)
        gw_app = create_gateway_app(registry=registry)

        async with TestServer(gw_app) as server:
            gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            settings = Settings(
                gateway_url=gw_url,
                policy="balanced",
                cursor_speed=0,
                step_delay_ms=0,
            )
            runtime = VirtualRuntime()
            store = Store(tmp_path / "safety.db")
            engine = AgentEngine(settings, runtime, store)
            try:
                result = await engine.run_task("test safety cancel")
            finally:
                await engine.close()
                runtime.close()
                store.close()

            assert result["status"] == "done"
            assert len(adapter.cancelled_turns) >= 1
            actions = [e["data"] for e in result["events"] if e["type"] == "action"]
            assert any(a.get("blocked") for a in actions)
            assert not any(a.get("action", {}).get("label") == "should not run" for a in actions)

    asyncio.run(scenario())


def test_daemon_with_embedded_gateway_and_loopback_origin(tmp_path: Path):
    """Verify the exact Electron-shell -> Local Client Daemon -> Embedded Gateway path."""
    from openskydive.server import create_app

    async def scenario():
        settings = Settings(
            provider="mock",
            cursor_speed=0,
            step_delay_ms=0,
            auto_overlay=True,
        )
        runtime = VirtualRuntime()
        store = Store(tmp_path / "daemon.db")
        app = create_app(
            settings,
            runtime=runtime,
            store=store,
            persist_settings=False,
            embed_gateway=True,
        )

        async with TestServer(app) as server:
            # Point client daemon at its own embedded /gateway/v1/ws (same as `openskydive daemon --demo --embedded-gateway`).
            settings.gateway_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")

            async with TestClient(server) as http:
                # Loopback dev shell origin (different port) must be allowed.
                r = await http.get("/api/health", headers={"Origin": "http://127.0.0.1:5173"})
                assert r.status == 200
                body = await r.json()
                assert body["gateway_mode"] is True

                r_gw = await http.get("/gateway/v1/health")
                assert r_gw.status == 200
                gw_body = await r_gw.json()
                assert gw_body["protocol"] == "openskydive.gateway.v1"

                async with http.ws_connect("/ws", headers={"Origin": "http://127.0.0.1:5173"}) as ws:
                    snap = await ws.receive_json(timeout=5)
                    assert snap["type"] == "snapshot"
                    assert snap["data"]["status"]["gateway_mode"] is True
                    await ws.send_json({"type": "frames", "enabled": False})
                    await ws.send_json({"type": "task", "text": "Write a note: embedded e2e ok"})

                    seen_types: list[str] = []
                    while True:
                        msg = await ws.receive_json(timeout=10)
                        if msg.get("type") == "event":
                            et = msg["event"]["type"]
                            seen_types.append(et)
                            if et == "session_end":
                                assert msg["event"]["data"]["status"] == "done"
                                break

                    assert "gateway_session" in seen_types
                    assert "auto_overlay" in seen_types
                    assert "done" in seen_types
                    assert "embedded e2e ok" in runtime.desktop.notes_text

    asyncio.run(scenario())


def test_deepseek_simulated_realtime_streaming_audio_and_interrupt(tmp_path: Path):
    """End-to-end test of DeepSeek simulated realtime backend (text-only SSE + continuous frames + PCM16 + interrupt)."""
    from aiohttp import web
    from openskydive.gateway import build_default_registry

    async def scenario():
        seen_requests: list[dict[str, Any]] = []
        call_no = 0
        slow_started = asyncio.Event()

        async def fake_deepseek_chat(request: web.Request) -> web.StreamResponse:
            nonlocal call_no
            body = await request.json()
            seen_requests.append(body)
            user_content = body["messages"][-1]["content"]
            # Simulate a multimodal deepseek-flash endpoint that accepts image_url blocks!
            assert isinstance(user_content, list)
            assert any(b.get("type") == "image_url" for b in user_content)
            user_msg = "".join(b.get("text", "") for b in user_content if b.get("type") == "text")

            call_no += 1
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)

            async def send_sse(content: str, *, include_usage: bool = False, no_blank_line: bool = True, as_list: bool = False) -> None:
                chunk: dict[str, Any] = {
                    "choices": [
                        {
                            "delta": {
                                "content": [{"type": "text", "text": content}] if as_list else content,
                            },
                            "index": 0,
                        }
                    ],
                }
                if include_usage:
                    chunk["usage"] = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
                sep = "\n" if no_blank_line else "\n\n"
                await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}{sep}".encode("utf-8"))

            if call_no == 1:
                # Emit a slow turn so the client can push continuous frames, PCM16 audio, and interrupt mid-turn!
                slow_started.set()
                await send_sse('{"thought":"starting slowly",', as_list=True)
                await asyncio.sleep(1.5)
                await send_sse('"message":"waiting","action":{"type":"noop","text":"late"}}', as_list=True)
            elif "interrupt now" in user_msg:
                await send_sse(
                    json.dumps(
                        {
                            "thought": "User interrupted, click Notes icon and finish",
                            "message": "Got it, switching immediately!",
                            "actions": [
                                {"type": "click", "x": 60, "y": 95, "label": "Notes icon"},
                                {"type": "done", "text": "Adapted to interruption via DeepSeek realtime"},
                            ],
                        }
                    ),
                    include_usage=True,
                    as_list=True,
                )
            else:
                await send_sse(
                    json.dumps({"thought": "done", "message": "Finished", "action": {"type": "done", "text": "ok"}}),
                    include_usage=True,
                )
            await resp.write(b"data: [DONE]\n")
            await resp.write_eof()
            return resp

        ds_app = web.Application()
        ds_app.router.add_post("/v1/chat/completions", fake_deepseek_chat)

        async with TestServer(ds_app) as ds_server:
            ds_base_url = str(ds_server.make_url("/v1"))
            gw_settings = Settings(
                provider="deepseek",
                model="deepseek-chat",
                base_url=ds_base_url,
                api_key="sk-deepseek-test",
                fps=5,
            )
            gw_app = create_gateway_app(registry=build_default_registry(gw_settings))

            async with TestServer(gw_app) as gw_server:
                gw_url = str(gw_server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                client_settings = Settings(
                    gateway_url=gw_url,
                    gateway_profile="realtime",
                    realtime=True,
                    fps=5,
                    cursor_speed=0,
                    step_delay_ms=0,
                    auto_overlay=True,
                )
                runtime = VirtualRuntime()
                store = Store(tmp_path / "ds_rt.db")
                events: list[dict[str, Any]] = []

                async def on_ev(ev: dict[str, Any]) -> None:
                    events.append(ev)

                engine = AgentEngine(client_settings, runtime, store, broadcaster=on_ev)
                try:
                    engine.start_task("Open Notes")
                    await asyncio.wait_for(slow_started.wait(), timeout=5.0)
                    # Let the background realtime frame pump push frames + send raw PCM16 mic audio.
                    await asyncio.sleep(0.45)
                    await engine.send_audio(b"\x10\x00" * 320)
                    # Send mid-turn interruption!
                    ok = await engine.send_message("interrupt now and click Notes")
                    assert ok is True
                    assert engine._runner is not None
                    await asyncio.wait_for(engine._runner, timeout=8.0)
                    assert engine.session is not None
                    assert engine.session.status == "done"
                finally:
                    await engine.close()
                    runtime.close()
                    store.close()

        etypes = [e["type"] for e in events]
        assert "interrupted" in etypes
        assert "auto_overlay" in etypes
        assert "done" in etypes
        # Second DeepSeek prompt should reflect streamed frames, audio bytes, and the interruption text.
        assert len(seen_requests) >= 2
        second_blocks = seen_requests[-1]["messages"][-1]["content"]
        second_prompt = "".join(b.get("text", "") for b in second_blocks if b.get("type") == "text")
        assert "interrupt now" in second_prompt
        assert "mic_audio_bytes=640" in second_prompt
        assert "total_frames=" in second_prompt

    asyncio.run(scenario())


