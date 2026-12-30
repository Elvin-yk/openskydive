"""Keep handshakes on the configured loopback fixture and retire interrupted clients."""

import asyncio
from contextlib import AsyncExitStack

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from benchmarks.voice_replay import open_recognizer
from openskydive.client.asr import probe_stream
from openskydive.client.gateway_client import GatewayClient, GatewayConnectionError, probe_gateway
from openskydive.gateway import AdapterRegistry, DeepSeekRealtimeSimAdapter, SessionConfig, TurnRequest
from openskydive.grounding import GroundingRefiner
from openskydive.protocol import GATEWAY_SUBPROTOCOL, ProtocolError, encode_frame_message, validate_frame_message
from openskydive.providers.realtime import GeminiLiveSession, OpenAIRealtimeSession

from time_limits import HANG_S


def _client(kind, url):
    if kind == "gateway":
        return GatewayClient(url, token="fixture")
    cls = GeminiLiveSession if kind == "gemini" else OpenAIRealtimeSession
    return cls(model="mock", api_key="fixture", url=url + "media")


@pytest.mark.parametrize("kind", ["gateway", "gemini", "openai", "probe", "asr", "replay"])
def test_handshake_does_not_follow_a_redirect_even_on_the_same_origin(kind, monkeypatch):
    async def run():
        seen = []

        async def respond(request):
            seen.append(request.path)
            if request.path == "/other":
                return web.Response(status=403)
            raise web.HTTPTemporaryRedirect("/other")

        app = web.Application()
        app.router.add_get("/{path:.*}", respond)
        async with TestServer(app) as server, AsyncExitStack() as stack:
            url = str(server.make_url("/"))
            if kind == "probe":
                report = await probe_gateway(url, token="fixture")
                assert not report["ok"] and not report["health_ok"]
                error = report["error"]
            else:
                if kind == "asr":
                    call = probe_stream(url, "fixture")
                elif kind == "replay":
                    monkeypatch.setenv("OPENSKYDIVE_ASR_TOKEN", "fixture")
                    call = open_recognizer(stack, url)
                else:
                    client = _client(kind, url)
                    stack.push_async_callback(client.close)
                    call = client.connect()
                with pytest.raises((GatewayConnectionError, ValueError, ConnectionError, RuntimeError)) as caught:
                    await asyncio.wait_for(call, HANG_S)
                error = str(caught.value)
            assert seen and len(seen) == (2 if kind == "probe" else 1)
            assert "/other" not in seen
            assert "fixture" not in error and "127.0.0.1" not in error

    asyncio.run(run())


@pytest.mark.parametrize("code", ["auth_failed", "unexpected private response", ["error"]])
def test_gateway_handshake_only_reports_a_known_code(code):
    async def scenario():
        async def reject(request):
            ws = web.WebSocketResponse(protocols=(GATEWAY_SUBPROTOCOL,))
            await ws.prepare(request)
            await ws.receive_json()
            await ws.send_json({"type": "error", "error": {"code": code, "message": "private message"}})
            await ws.close()
            return ws

        app = web.Application()
        app.router.add_get("/gateway/v1/ws", reject)
        async with TestServer(app) as server:
            client = GatewayClient(str(server.make_url("/")))
            with pytest.raises(GatewayConnectionError) as caught:
                await client.connect()
            assert caught.value.code == ("auth_failed" if code == "auth_failed" else "connection_failed")
            assert "private" not in str(caught.value)
            assert client._ws is None and client._http is None

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["gateway", "gemini", "openai"])
def test_cancelled_handshake_releases_the_client_without_waiting_for_an_answer(kind):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()

        async def pending(request):
            started.set()
            await release.wait()
            return web.Response(status=503)

        app = web.Application()
        app.router.add_get("/{path:.*}", pending)
        async with TestServer(app) as server:
            client = _client(kind, str(server.make_url("/")))
            task = asyncio.create_task(client.connect())
            try:
                await asyncio.wait_for(started.wait(), HANG_S)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
                assert not client.connected and client._ws is None
                assert getattr(client, "_http" if kind == "gateway" else "_session") is None
            finally:
                release.set()
                await client.close()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["step", "realtime"])
def test_simulated_deepseek_never_satisfies_an_audio_requirement(mode):
    async def run():
        registry = AdapterRegistry()
        adapter = DeepSeekRealtimeSimAdapter(api_key="fixture")
        registry.register(adapter)
        assert not adapter.capabilities().audio
        assert registry.resolve(mode=mode, requirements={"vision": True}) == [adapter]
        assert not registry.resolve(mode=mode, requirements={"audio": True})
        cfg = SessionConfig(session_id="test", mode=mode, task="private", requirements={"audio": True})
        with pytest.raises(ProtocolError, match="audio"):
            await adapter.open(cfg)
        session = await adapter.open(SessionConfig(session_id="keyboard", mode=mode, task="Update the view"))
        try:
            with pytest.raises(ProtocolError, match="audio"):
                await session.push_audio(bytes(640))
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("status", [300, 302, 307, 400, 422, 429, 503])
@pytest.mark.parametrize("mode", ["step", "realtime"])
def test_rejected_deepseek_image_cannot_produce_a_text_only_proposal(mode, status, caplog):
    async def run():
        paths, inputs = [], []

        async def reply(request):
            paths.append(request.path)
            if request.method == "POST":
                inputs.append((await request.json())["messages"][-1]["content"])
            headers = {"Location": "/other"} if status in (302, 307) and request.path != "/other" else {}
            return web.json_response(
                {"choices": [{"delta": {"content": '{"action":{"type":"done","text":"private reply"}}'}}]},
                status=status if request.path != "/other" else 200, headers=headers,
            )

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", reply)
        async with TestServer(app) as server:
            adapter = DeepSeekRealtimeSimAdapter(base_url=str(server.make_url("/v1")), api_key="fixture")
            session = await adapter.open(SessionConfig(session_id="s", mode=mode, task="Adjust the view"))
            try:
                msg, _ = encode_frame_message(Image.new("RGB", (80, 60)), session_id="s", frame_seq=1,
                                              screen_size=(80, 60))
                frame = validate_frame_message(msg, expected_session_id="s")
                req = TurnRequest(session_id="s", turn_id="t", obs_seq=1, step=1, frame=frame)
                events = [event async for event in session.infer(req)]
            finally:
                await session.close()
        assert paths == ["/v1/chat/completions"] * (2 if status in (400, 422) else 1)
        assert all(isinstance(c, list) and any(b["type"] == "image_url" for b in c) for c in inputs)
        assert [e.kind for e in events] == ["error"]
        assert str(status) in events[0].data["message"]
        assert "private reply" not in str(events) + caplog.text

    asyncio.run(run())


@pytest.mark.parametrize("base", ["/api/chat", "/v1"])
@pytest.mark.parametrize("status", [300, 307, 403])
def test_remote_grounder_cannot_use_points_from_unsuccessful_or_redirected_responses(base, status):
    async def run():
        paths = []

        async def reply(request):
            paths.append(request.path)
            body = {"content": "(500,500)"}
            headers = {"Location": "/other"} if status == 307 and request.path != "/other" else {}
            return web.json_response({"message": body, "choices": [{"message": body}]},
                                     status=status if request.path != "/other" else 200, headers=headers)

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", reply)
        async with TestServer(app) as server:
            refiner = GroundingRefiner(base_url=str(server.make_url(base)), model="fixture")
            try:
                assert await refiner._query_grounder(Image.new("RGB", (80, 60)), "Test") is None
                assert paths == [base if base == "/api/chat" else "/v1/chat/completions"]
            finally:
                await refiner.aclose()

    asyncio.run(run())
