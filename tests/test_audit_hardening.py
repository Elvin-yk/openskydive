"""Focused offline regression tests for daemon/gateway/safety/protocol hardening."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from openskydive.actions import Action, rescale_action_to_screen
from openskydive.agent import AgentEngine
from openskydive.backends.real import RealRuntime
from openskydive.backends.virtual import VirtualRuntime
from openskydive.backends.windows_uia import WindowsControls
from openskydive.cli import _run_gateway, build_parser
from openskydive.client import GatewayClient
from openskydive.compact_v2 import ActionError, _parse_int
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.server import GATEWAY_APP_KEY
from openskydive.local_commands import LocalCommandRouter
from openskydive.protocol.actions_v3 import canonicalize_key_chord
from openskydive.protocol.gateway_v1 import build_hello
from openskydive.protocol.client_v2 import (
    ProtocolError,
    _preprocess_compact_line,
    extract_json_object,
)
from openskydive.providers.base import PlanContext, Provider, ProviderError, Usage
from openskydive.providers.openai_compat import _decode_json_object
from openskydive.providers.realtime import OpenAIRealtimeSession
from openskydive.safety import SafetyPolicy
from openskydive.server import create_app
from openskydive.store import Store

from time_limits import HANG_S


def _make_daemon(tmp_path: Path, **kwargs):
    defaults = {"provider": "mock", "cursor_speed": 0, "step_delay_ms": 0}
    defaults.update(kwargs.pop("settings_overrides", {}))
    settings = Settings(**defaults)
    runtime = VirtualRuntime()
    store = Store(tmp_path / "daemon.db")
    app = create_app(settings, runtime=runtime, store=store, persist_settings=False, **kwargs)
    return app, settings, runtime, store


def _fake_stt():
    stt = MagicMock()
    stt.available = True
    stt.mode = "mock"
    stt.backend_name = "mock"
    stt.supports_streaming = False
    stt.transcribe = AsyncMock(return_value={"ok": True, "status": 200, "text": "ok", "backend": "mock"})
    return stt


# ---------------------------------------------------------------------------
# Daemon & Gateway security
# ---------------------------------------------------------------------------


def test_daemon_host_origin_headers_and_token(tmp_path: Path):
    async def scenario():
        token = "s3cr3t-daemon-token"
        app, _, runtime, store = _make_daemon(
            tmp_path,
            allowed_origins={"http://127.0.0.1:5173"},
            auth_token=token,
        )
        try:
            async with TestServer(app) as server:
                async with TestClient(server) as http:
                    # DNS-rebinding Host header rejected.
                    r = await http.get("/api/health", headers={"Host": "evil.example:9998"})
                    assert r.status == 403

                    # Unlisted cross-port loopback origin rejected.
                    r = await http.get("/api/health", headers={"Origin": "http://127.0.0.1:4173"})
                    assert r.status == 403

                    # Index sets clickjacking/MIME headers.
                    r = await http.get("/")
                    assert r.status == 200
                    assert r.headers.get("X-Frame-Options") == "DENY"
                    assert r.headers.get("X-Content-Type-Options") == "nosniff"

                    # Health stays public; other routes require bearer token.
                    assert (await http.get("/api/health")).status == 200
                    assert (await http.get("/api/status")).status == 401
                    assert (await http.get("/api/settings")).status == 401
                    assert (await http.get("/api/status", headers={"Authorization": "Bearer wrong"})).status == 401
                    assert (await http.get("/api/status", headers={"Authorization": f"Bearer {token}"})).status == 200
                    assert (await http.get("/api/settings", headers={"Authorization": f"Bearer {token}"})).status == 200

                    # OPTIONS preflight for allowlisted origin succeeds without token.
                    r_opt = await http.options("/api/status", headers={"Origin": "http://127.0.0.1:5173"})
                    assert r_opt.status == 204
                    assert r_opt.headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:5173"

                    # WebSocket requires token and allows allowlisted origin.
                    r_ws_unauth = await http.get("/ws", headers={"Origin": "http://127.0.0.1:5173"})
                    assert r_ws_unauth.status == 401
                    async with http.ws_connect(
                        f"/ws?token={token}",
                        headers={"Origin": "http://127.0.0.1:5173"},
                    ) as ws:
                        snap = await ws.receive_json(timeout=HANG_S)
                        assert snap["type"] == "snapshot"
        finally:
            runtime.close()
            store.close()

    asyncio.run(scenario())


def test_daemon_stream_test_masked_and_clear_token(tmp_path: Path):
    async def scenario():
        app, _, runtime, store = _make_daemon(
            tmp_path,
            settings_overrides={
                "gateway_url": "ws://127.0.0.1:8780/gateway/v1/ws",
                "gateway_token": "stored-gw-secret",
            },
        )
        seen_tokens: list[str] = []

        async def fake_probe(address: str, token: str) -> str:
            seen_tokens.append(token)
            return "mock-asr"

        try:
            with patch("openskydive.server.probe_stream", side_effect=fake_probe):
                async with TestServer(app) as server:
                    async with TestClient(server) as http:
                        r1 = await http.post("/api/audio/stream/test", json={
                            "voice_input": "gateway",
                            "gateway_url": "ws://127.0.0.1:8780/gateway/v1/ws",
                            "gateway_token": "••••••",
                        })
                        assert r1.status == 200
                        r2 = await http.post("/api/audio/stream/test", json={
                            "voice_input": "gateway",
                            "gateway_url": "ws://127.0.0.1:8780/gateway/v1/ws",
                            "clear_gateway_token": True,
                        })
                        assert r2.status == 200
            assert seen_tokens == ["stored-gw-secret", ""]
        finally:
            runtime.close()
            store.close()

    asyncio.run(scenario())


def test_bounded_audio_upload_daemon_and_gateway(tmp_path: Path):
    async def scenario():
        app_d, _, runtime, store = _make_daemon(
            tmp_path,
            settings_overrides={
                "provider": "openai",
                "stt_base_url": "http://127.0.0.1:9999/v1",
                "voice_input": "whisper",
            },
        )
        gw_app = create_gateway_app(stt=_fake_stt())
        try:
            for app, url in ((app_d, "/api/audio/transcribe"), (gw_app, "/gateway/v1/audio/transcriptions")):
                async with TestServer(app) as server:
                    async with TestClient(server) as http:
                        # >256 B language field -> 413
                        fd_lang = FormData()
                        fd_lang.add_field("language", "x" * 257)
                        fd_lang.add_field("file", b"RIFF", filename="a.wav", content_type="audio/wav")
                        assert (await http.post(url, data=fd_lang)).status == 413

                        # >16 multipart parts -> 400
                        fd_many = FormData()
                        fd_many.add_field("file", b"RIFF", filename="a.wav", content_type="audio/wav")
                        for i in range(16):
                            fd_many.add_field(f"f{i}", "v")
                        assert (await http.post(url, data=fd_many)).status == 400

                        # >15 MiB raw upload -> 413
                        big = b"\x00" * (15 * 1024 * 1024 + 1)
                        assert (await http.post(url, data=big, headers={"Content-Type": "audio/wav"})).status == 413

            # Gateway accepts >8 MiB raw payload without aiohttp 413.
            async with TestServer(gw_app) as server:
                async with TestClient(server) as http:
                    nine_mb = b"\x00" * (9 * 1024 * 1024)
                    r = await http.post(
                        "/gateway/v1/audio/transcriptions",
                        data=nine_mb,
                        headers={"Content-Type": "audio/wav"},
                    )
                    assert r.status == 200
        finally:
            runtime.close()
            store.close()

    asyncio.run(scenario())


def test_gateway_origin_guard_and_admission_hardening():
    async def scenario():
        class _NoopProvider(Provider):
            async def stream_raw(self, ctx):
                if False:
                    yield ""

        registry = AdapterRegistry()
        registry.register(StepProviderAdapter(route="test", provider_factory=_NoopProvider))

        # Unauthenticated gateway rejects cross-site, cross-port loopback origin, and DNS-rebinding Host.
        app_open = create_gateway_app(registry=registry)
        async with TestServer(app_open) as server:
            async with TestClient(server) as http:
                assert (await http.get("/gateway/v1/health")).status == 200
                assert (await http.get("/gateway/v1/health", headers={"Host": "evil.example:8780"})).status == 403
                assert (await http.get("/gateway/v1/health", headers={"Sec-Fetch-Site": "cross-site"})).status == 403
                assert (await http.get("/gateway/v1/health", headers={"Origin": "http://127.0.0.1:4173"})).status == 403

        # Authenticated gateway hashes token in owner_principal, caps per-connection sessions,
        # prunes idle sessions before max_sessions, and validates turn request field types.
        raw_token = "gw-top-secret-token"
        app_auth = create_gateway_app(
            registry=registry,
            auth_tokens={raw_token},
            max_sessions=1,
            max_sessions_per_connection=1,
            idle_timeout_s=0.05,
        )
        gw = app_auth[GATEWAY_APP_KEY]
        async with TestServer(app_auth) as server:
            async with TestClient(server) as http:
                async with http.ws_connect("/gateway/v1/ws", headers={"Authorization": f"Bearer {raw_token}"}) as ws:
                    await ws.send_json(build_hello(audio=False))
                    welcome = await ws.receive_json(timeout=HANG_S)
                    assert welcome["type"] == "welcome"
                    await ws.send_json({"type": "session.create", "request_id": "r1", "task": "t1"})
                    created = await ws.receive_json(timeout=HANG_S)
                    assert created["type"] == "session.created"
                    sid = created["session_id"]
                    principal = gw.sessions[sid].owner_principal
                    assert raw_token not in principal
                    assert principal.startswith("token:")

                    # Second concurrent session on same WS hits per-connection cap.
                    await ws.send_json({"type": "session.create", "request_id": "r2", "task": "t2"})
                    err_cap = await ws.receive_json(timeout=HANG_S)
                    assert err_cap["type"] == "error"

                    # Invalid turn.request field types return bad_message.
                    gw.sessions[sid].frames[1] = types.SimpleNamespace(frame_seq=1, prev_frame_seq=None)
                    for bad in (
                        {"step": "1"},
                        {"step": 1, "history": "not-a-list"},
                        {"step": 1, "user_messages": {"k": "v"}},
                        {"step": 1, "memories": 123},
                    ):
                        await ws.send_json({"type": "turn.request", "session_id": sid, "turn_id": "t_bad", "obs_seq": 1, **bad})
                        err = await ws.receive_json(timeout=HANG_S)
                        assert err["type"] == "error" and err["error"]["code"] == "bad_message"

                    # After idle_timeout_s, idle session is pruned before enforcing max_sessions=1.
                    await asyncio.sleep(0.08)
                    await ws.send_json({"type": "session.create", "request_id": "r3", "task": "t3"})
                    created2 = await ws.receive_json(timeout=HANG_S)
                    assert created2["type"] == "session.created"
                    assert sid not in gw.sessions

    asyncio.run(scenario())


def test_cli_gateway_refuses_non_loopback_unauthenticated(monkeypatch, capsys):
    monkeypatch.delenv("OPENSKYDIVE_GATEWAY_TOKEN", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_GATEWAY_ALLOW_UNAUTHENTICATED", raising=False)
    args = build_parser().parse_args(["gateway", "--demo", "--host", "0.0.0.0", "--port", "0"])
    rc = asyncio.run(_run_gateway(args))
    assert rc != 0
    assert "refusing to bind unauthenticated gateway" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# open_app safety & OS backends
# ---------------------------------------------------------------------------


def test_open_app_safety_rules_and_guide_summary():
    bal = SafetyPolicy("balanced")
    assert bal.assess(Action(type="open_app", text=r"\\server\share\a.exe")).decision == "block"
    assert bal.assess(Action(type="open_app", text="//server/share/a")).decision == "block"
    for target in ("powershell", "cmd.exe", r"C:\tools\run.bat", "/usr/bin/sh", "--flag", "Terminal"):
        assert bal.assess(Action(type="open_app", text=target)).decision == "confirm", target
    assert bal.assess(Action(type="open_app", text="Notepad")).decision == "allow"
    assert SafetyPolicy("off").assess(Action(type="open_app", text=r"\\server\share\a.exe")).decision == "allow"
    assert "read-only" in SafetyPolicy.summary("guide").lower()


def test_real_runtime_input_obscured_and_unc_block():
    rt = RealRuntime()
    try:
        from openskydive.backends.real import _ShellWindows

        hud = (100, 100, 200, 200)
        with patch.object(rt, "_shell_windows", return_value=_ShellWindows(hud=hud)):
            assert rt.input_obscured(Action(type="middle_click", x=150, y=150)) is True
            assert rt.input_obscured(Action(type="mouse_down", x=150, y=150)) is True
            assert rt.input_obscured(Action(type="mouse_up", x=150, y=150)) is True
            assert rt.input_obscured(Action(type="drag", x=10, y=10, to_x=300, to_y=300, path=[[150, 150]])) is True
            assert rt.input_obscured(Action(type="click", x=10, y=10)) is False

        with patch("openskydive.backends.real.os.startfile", create=True) as startfile:
            res = rt._open_app_win(r"\\evil\share\payload.exe")
            assert res.ok is False
            startfile.assert_not_called()
    finally:
        rt.close()


def test_windows_controls_releases_busy_on_com_init_failure():
    ctrl = WindowsControls(foreground=lambda: (1, 1), top_window=lambda x, y: 1)
    assert ctrl._busy.acquire(blocking=False)
    fut: concurrent.futures.Future = concurrent.futures.Future()
    ctrl._jobs.put((lambda c, v: "ok", fut, lambda: True))
    fake_com = types.SimpleNamespace(
        COINIT_MULTITHREADED=0,
        CoInitializeEx=lambda mode: (_ for _ in ()).throw(OSError("COM failed")),
        CoUninitialize=lambda: None,
    )
    ctrl._work(fake_com)
    assert ctrl.status == "unavailable"
    assert fut.done() and fut.result() is None
    assert ctrl._busy.acquire(blocking=False)
    ctrl._busy.release()


# ---------------------------------------------------------------------------
# Protocols, providers & codecs
# ---------------------------------------------------------------------------


def test_protocols_providers_and_codecs_hardening():
    img = Image.new("RGB", (1280, 800), (0, 0, 0))
    ctx_vo = PlanContext(task="t", step=1, screen=img, screen_size=(1280, 800), metadata={"vision_only": True})
    with pytest.raises(Exception):
        _decode_json_object(json.dumps({"action": {"type": "open_app", "text": "notepad"}}), ctx_vo)
    ctx_pixels = PlanContext(task="t", step=1, screen=img, screen_size=(1280, 800))
    with pytest.raises(Exception):
        _decode_json_object(json.dumps({"action": {"type": "click", "x": 1280, "y": 10}}), ctx_pixels)

    for bad_num in ("nan", "inf", "-inf", "1e400"):
        with pytest.raises(ActionError):
            _parse_int(bad_num)

    with pytest.raises(ProtocolError):
        _preprocess_compact_line('{"type":"click","x":10,"y":20}', "pixel", {"w": 1280, "h": 800}, False)

    extracted = extract_json_object('{"type":"done","text":"first"} ```json {"type":"noop"} ```')
    assert extracted is not None and json.loads(extracted)["text"] == "first"

    assert canonicalize_key_chord(" ") == "space"
    assert canonicalize_key_chord("+") == "+"
    assert canonicalize_key_chord("ctrl++") == "ctrl++"

    scaled = rescale_action_to_screen(
        Action(type="drag", x=100, y=50, dx=20, dy=10, radius=10, points=[[50, 50], [100, 100]]),
        (100, 100),
        (200, 400),
    )
    assert (scaled.x, scaled.y, scaled.dx, scaled.dy) == (199, 200, 40, 40)
    assert scaled.radius == 30.0
    assert scaled.points == [[100, 200], [199, 399]]

    class NormProvider(Provider):
        async def stream_raw(self, ctx: PlanContext):
            yield '{"action":{"type":"click","x":500,"y":250},"confidence":88}'

    async def run_plan():
        ctx = PlanContext(
            task="t",
            step=1,
            screen=img,
            screen_size=(1000, 800),
            response_is_norm1000=True,
            response_frame_size=None,
        )
        return await NormProvider().plan(ctx)

    plan = asyncio.run(run_plan())
    assert (plan.action.x, plan.action.y) == (500, 200)
    assert plan.confidence == 88.0

    rt_sess = OpenAIRealtimeSession(model="m&a=1?b#c", api_key="k")
    url = rt_sess._url()
    assert "model=m%26a%3D1%3Fb%23c" in url


# ---------------------------------------------------------------------------
# Agent, GatewayClient, Store, HoloWorker, Local Commands
# ---------------------------------------------------------------------------


def test_agent_post_done_drain_and_speech_reset():
    class PostDoneProvider(Provider):
        async def stream_raw(self, ctx):
            self.last_usage = Usage(input_tokens=5)
            yield json.dumps({"actions": [{"type": "done", "text": "finished"}, {"type": "click", "x": 10, "y": 10}]})

    async def scenario():
        registry = AdapterRegistry()
        registry.register(StepProviderAdapter(route="test", provider_factory=PostDoneProvider))
        async with TestServer(create_gateway_app(registry=registry)) as server:
            url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            client = GatewayClient(url)
            runtime = VirtualRuntime()
            runtime.execute = AsyncMock(wraps=runtime.execute)
            store = Store(":memory:")
            engine = AgentEngine(Settings(step_delay_ms=0, cursor_speed=0), runtime, store, gateway_client=client)
            try:
                res = await asyncio.wait_for(engine.run_task("finish now"), timeout=HANG_S)
                assert res["status"] == "done"
                assert res["input_tokens"] == 5
                runtime.execute.assert_not_awaited()

                # Post-done drain times out cleanly when turn.completed never arrives.
                from openskydive.agent import SessionInfo

                sess = SessionInfo(id="s_drain", task="t", status="running", started_at=0.0)
                engine.session = sess
                engine._turn = types.SimpleNamespace(
                    context=types.SimpleNamespace(screen_size=(1280, 800)),
                    revision=sess.revision,
                )
                fake_gw = MagicMock()
                fake_gw.session_id = "gw1"
                fake_gw.session_capabilities = {}
                fake_gw.cancel_turn = AsyncMock()
                import contextlib
                fake_gw.guard_proposal = lambda cb: contextlib.nullcontext()
                events = asyncio.Queue()
                await events.put({
                    "type": "action", "session_id": "gw1", "turn_id": "t1", "action_id": "a1",
                    "action": {"type": "done", "text": "ok"},
                })

                calls = 0

                async def fake_next():
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        sess.corrections.append("late correction")
                    return await events.get()

                fake_gw.next_event = fake_next
                with patch.object(engine, "_handle_plan", AsyncMock(return_value="done")):
                    out = await engine._consume_gateway_turn(sess, fake_gw, "t1", set(), idle_timeout_s=0.15)
                assert out == "done"
                fake_gw.cancel_turn.assert_awaited()

                # Continuous speech_ended(pcm=False) sets _speech_waiting and begin_speech failure resets speaking.
                live = types.SimpleNamespace(
                    speaking=True,
                    listening=True,
                    plan=types.SimpleNamespace(voice="stream"),
                    check=lambda: None,
                    client=types.SimpleNamespace(begin_speech=AsyncMock(side_effect=RuntimeError("boom"))),
                )
                engine._continuous = live
                engine._speech_waiting.clear()
                await engine.speech_ended(pcm=False)
                assert live.speaking is False
                assert engine._speech_waiting.is_set()
                live.plan.voice = "native"
                with pytest.raises(RuntimeError, match="boom"):
                    await engine.speech_started(pcm=True)
                assert live.speaking is False
            finally:
                engine._continuous = None
                await engine.close()
                await client.close()
                runtime.close()
                store.close()

    asyncio.run(scenario())


def test_gateway_client_ignores_stale_error_on_create_session():
    async def scenario():
        client = GatewayClient("ws://127.0.0.1:1/gateway/v1/ws")
        captured: dict[str, str] = {}

        async def fake_send(msg):
            captured["req_id"] = msg["request_id"]
            await client._events.put({"type": "error", "request_id": "old_req", "error": {"code": "bad", "message": "stale"}})
            await client._events.put({"type": "error", "session_id": "old_sess", "error": {"code": "bad", "message": "stale2"}})
            await client._events.put({
                "type": "session.created",
                "request_id": captured["req_id"],
                "session_id": "s_new",
                "event_seq": 1,
                "action_schema": "openskydive.actions.v3.1",
                "coordinate_space": "norm1000",
                "capabilities": {"action_schema": "openskydive.actions.v3.1", "coordinate_space": "norm1000"},
                "route": "mock",
            })

        client._send_json = fake_send
        ev = await client.create_session(task="hello")
        assert ev["session_id"] == "s_new"

    asyncio.run(scenario())


def test_store_get_events_returns_latest_chronological():
    store = Store(":memory:")
    try:
        store.create_session("s1", "task", mode="virtual", provider="mock", model="mock")
        for i in range(5):
            store.add_event("s1", "note", {"i": i})
        events = store.get_events("s1", limit=2)
        assert [e["data"]["i"] for e in events] == [3, 4]
    finally:
        store.close()


def test_local_commands_unquoted_type_and_zh_scroll_more():
    router = LocalCommandRouter()
    plans = router.match('type "hello"')
    assert plans is not None and plans[0].action.text == "hello"
    scroll_more = router.match("向下滚多一点")
    assert scroll_more is not None and scroll_more[0].action.type == "scroll"
    assert abs(scroll_more[0].action.amount or 0) > 3


def test_read_audio_upload_preserves_middleware_cached_body():
    from aiohttp import web
    from openskydive.providers.transcription import AudioUploadError, read_audio_upload

    async def scenario():
        @web.middleware
        async def cache_body(request, handler):
            await request.read()
            return await handler(request)

        async def upload(request):
            try:
                data, filename, content_type, _, _ = await read_audio_upload(request, max_bytes=64)
            except AudioUploadError as exc:
                return web.json_response({"error": exc.message}, status=exc.status)
            return web.json_response({
                "size": len(data),
                "filename": filename,
                "content_type": content_type,
                "matched": data == b"R" * 32,
            })

        app = web.Application(middlewares=[cache_body])
        app.router.add_post("/upload", upload)
        async with TestServer(app) as server:
            async with TestClient(server) as http:
                r_ok = await http.post("/upload", data=b"R" * 32, headers={"Content-Type": "audio/wav"})
                assert r_ok.status == 200
                body = await r_ok.json()
                assert body == {
                    "size": 32,
                    "filename": "voice.wav",
                    "content_type": "audio/wav",
                    "matched": True,
                }
                r_big = await http.post("/upload", data=b"X" * 128, headers={"Content-Type": "audio/wav"})
                assert r_big.status == 413

    asyncio.run(scenario())
