"""Keep handshakes on the configured loopback fixture and retire interrupted clients."""

import asyncio
from contextlib import AsyncExitStack

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from benchmarks.voice_replay import open_recognizer
from openskydive.client.asr import probe_stream
from openskydive.client.gateway_client import GatewayClient, GatewayConnectionError, probe_gateway
from openskydive.protocol import GATEWAY_SUBPROTOCOL
from openskydive.providers.realtime import GeminiLiveSession, OpenAIRealtimeSession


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
                    await asyncio.wait_for(call, 3)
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
                await asyncio.wait_for(started.wait(), 3)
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
