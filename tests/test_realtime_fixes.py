import asyncio

import pytest
from aiohttp import web

from openskydive.providers.realtime import GeminiLiveSession, OpenAIRealtimeSession


def test_close_with_full_event_queue_unblocks_events():
    async def main():
        session = OpenAIRealtimeSession(model="m", api_key="k")
        while True:
            try:
                session._events.put_nowait({"type": "text_delta", "text": "x"})
            except asyncio.QueueFull:
                break
        await session.close()
        received = []

        async def drain():
            async for event in session.events():
                received.append(event)

        await asyncio.wait_for(drain(), timeout=1)
        assert len(received) == session._events.maxsize - 1

    asyncio.run(main())


def test_realtime_parsers_handle_malformed_shapes():
    assert GeminiLiveSession.parse_server_message({"error": "boom"}) == [{"type": "error", "message": "boom"}]
    assert GeminiLiveSession.parse_server_message(["not", "a", "dict"]) == []
    gemini_events = GeminiLiveSession.parse_server_message(
        {
            "serverContent": {
                "modelTurn": {"parts": [None, {"text": "ok"}]},
                "inputTranscription": None,
                "outputTranscription": "bad-shape",
                "turnComplete": True,
            }
        }
    )
    assert [e["type"] for e in gemini_events] == ["text_delta", "turn_complete"]
    assert gemini_events[0]["text"] == "ok"
    assert GeminiLiveSession.parse_server_message({"toolCall": {"functionCalls": "bad"}}) == []

    assert OpenAIRealtimeSession.parse_server_message({"type": "error", "error": "boom"}) == [
        {"type": "error", "message": "boom"}
    ]
    assert OpenAIRealtimeSession.parse_server_message("bad") == []
    done = OpenAIRealtimeSession.parse_server_message({"type": "response.done", "response": "bad"})
    assert done == [{"type": "turn_complete", "response": "bad"}]
    assert OpenAIRealtimeSession.parse_server_message(
        {"type": "response.output_text.delta", "delta": "hi"}
    ) == [{"type": "text_delta", "text": "hi"}]


def test_gemini_live_url_quotes_key():
    session = GeminiLiveSession(model="m", api_key="a b&c")
    url = session._url()
    assert "key=a%20b%26c" in url
    assert "a b&c" not in url


def test_connect_failure_cleans_up_client_session():
    async def handler(request: web.Request) -> web.Response:
        return web.Response(text="not a websocket", status=400)

    async def main():
        app = web.Application()
        app.router.add_get("/ws", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/ws"
        try:
            for cls in (GeminiLiveSession, OpenAIRealtimeSession):
                session = cls(model="m", api_key="k", url=url)
                with pytest.raises(Exception):
                    await session.connect()
                assert session._session is None
                assert session._ws is None
                assert session.connected is False
        finally:
            await runner.cleanup()

    asyncio.run(main())
