"""Exercise both whole-clip routes with synthetic uploads and real HTTP responses."""

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.server import create_app
from openskydive.store import Store


async def transcribe(route, reply):
    sent = []
    recognizer = web.Application()

    async def receive(request):
        sent.append(request.path)
        assert b"fixture-speech" in await request.read()
        return reply()

    recognizer.router.add_route("*", "/{path:.*}", receive)
    async with TestServer(recognizer) as api:
        base = str(api.make_url("/"))
        if route == "gateway":
            settings = Settings(voice_input="gateway", gateway_url=base, gateway_profile="step")
            path = "/gateway/v1/audio/transcriptions"
        else:
            settings = Settings(voice_input="whisper", stt_base_url=base)
            path = "/v1/audio/transcriptions"
        app = create_app(settings, runtime=VirtualRuntime(), store=Store(":memory:"), persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/audio/transcribe", data=b"fixture-speech")
            assert sent == [path]
            return response.status, await response.json()


@pytest.mark.parametrize("route", ["whisper", "gateway"])
@pytest.mark.parametrize("status", [301, 302, 307, 308, 400, 401, 403, 404, 429, 500, 503])
def test_bad_transport_cannot_authorize_a_transcript(route, status):
    def forged():
        return web.json_response({"ok": True, "text": "private-fixture", "status": 200},
                                 status=status, headers={"Location": "/unexpected"})

    code, body = asyncio.run(transcribe(route, forged))
    assert code == body["status"] == (status if status >= 400 else 502)
    assert body["ok"] is False and body["text"] == "" and "private-fixture" not in str(body)


@pytest.mark.parametrize("route", ["whisper", "gateway"])
@pytest.mark.parametrize("reply", [
    lambda: web.Response(text="<html>invalid login</html>", content_type="text/html"),
    lambda: web.Response(text='{"text": "private-fixture"', content_type="text/plain"),
    lambda: web.Response(body=b"\xff", content_type="application/json"),
    lambda: web.json_response({"ok": False, "text": "private-fixture"}),
    lambda: web.json_response({"ok": 1, "text": "private-fixture"}),
    lambda: web.json_response({"ok": True, "status": 500, "text": "private-fixture"}),
    lambda: web.json_response({"ok": True, "error": "gateway", "text": "private-fixture"}),
    lambda: web.json_response({"ok": True, "text": ["private-fixture"]}),
    lambda: web.json_response({"ok": True, "text": "\ud800"}),
    lambda: web.json_response({"ok": True, "text": "x" * 2**20}),
])
def test_bad_reply_does_not_turn_into_a_command(route, reply):
    code, body = asyncio.run(transcribe(route, reply))
    assert code == 502 and body["ok"] is False and body["text"] == ""
    assert "private-fixture" not in str(body)


def test_service_disabled_and_legacy_plain_text_are_distinct():
    code, body = asyncio.run(transcribe("gateway", lambda: web.json_response(
        {"ok": False, "gateway_stt_unavailable": True, "error": "private-fixture"}, status=503)))
    assert code == 503 and body["gateway_stt_unavailable"] and not body["ok"]
    assert "private-fixture" not in str(body)
    for reply in (lambda: web.Response(text="听写"), lambda: web.json_response({"text": "听写"})):
        code, body = asyncio.run(transcribe("whisper", reply))
        assert code == 200 and body["text"] == "听写"
        code, body = asyncio.run(transcribe("gateway", reply))
        assert code == 502 and body["text"] == ""
