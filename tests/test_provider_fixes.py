import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from PIL import Image

from openskydive.providers.anthropic import AnthropicProvider
from openskydive.providers.base import PlanContext, ProviderError
from openskydive.providers.gemini import GeminiProvider, _stream_url
from openskydive.providers.openai_compat import OpenAICompatProvider, _is_local
from openskydive.providers.sse import iter_sse_data


def make_ctx():
    img = Image.new("RGB", (64, 48), (10, 20, 30))
    return PlanContext(task="test task", step=1, screen=img, screen_size=(64, 48))


async def collect(provider, ctx):
    chunks = []
    async for chunk in provider.stream_raw(ctx):
        chunks.append(chunk)
    return "".join(chunks)


@asynccontextmanager
async def local_app(routes):
    app = web.Application()
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield port
    finally:
        await runner.cleanup()


def test_iter_sse_data_decodes_split_utf8_and_multiline_events():
    async def main():
        payload = 'data: {"text":"你好"}\n\n'.encode("utf-8")
        split_at = payload.index("你".encode("utf-8")) + 1
        parts = [
            payload[:split_at],
            payload[split_at:] + b"data: line1\ndata: line2\n\n",
        ]

        class FakeContent:
            async def iter_any(self):
                for part in parts:
                    yield part

        class FakeResp:
            content = FakeContent()

        out = [item async for item in iter_sse_data(FakeResp())]
        assert out == ['{"text":"你好"}', "line1\nline2"]

    asyncio.run(main())


def test_openai_complete_text_passes_max_tokens():
    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        assert body["max_tokens"] == 32
        assert "stream" not in body
        return web.json_response({"choices": [{"message": {"content": "ok"}}]})

    async def main():
        async with local_app([("POST", "/v1/chat/completions", handler)]) as port:
            provider = OpenAICompatProvider(model="m", base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
            assert await provider.complete_text("sys", "user", max_tokens=32) == "ok"

    asyncio.run(main())


def test_openai_stream_rejects_garbage_only_and_tolerates_bad_usage():
    async def garbage_handler(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b"data: not-json-at-all\n\n")
        await resp.write_eof()
        return resp

    async def usage_handler(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {"choices": [{"delta": {"content": '{"type":"done"}'}}]},
            {"choices": [], "usage": {"prompt_tokens": "bad", "completion_tokens": 2, "total_tokens": 3}},
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        await resp.write_eof()
        return resp

    async def main():
        async with local_app([("POST", "/v1/chat/completions", garbage_handler)]) as port:
            provider = OpenAICompatProvider(model="m", base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
            with pytest.raises(ProviderError, match="empty stream"):
                await collect(provider, make_ctx())
        async with local_app([("POST", "/v1/chat/completions", usage_handler)]) as port:
            provider = OpenAICompatProvider(model="m", base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
            assert await collect(provider, make_ctx()) == '{"type":"done"}'
            assert provider.last_usage.input_tokens == 0
            assert provider.last_usage.output_tokens == 2

    asyncio.run(main())


def test_openai_local_detection_uses_hostname():
    assert _is_local("http://localhost:1234/v1")
    assert _is_local("http://127.0.0.1:1234/v1")
    assert not _is_local("https://localhost.evil.example/v1")
    assert not _is_local("https://api.example.com/localhost/v1")


def test_openai_consume_ignores_malformed_choices():
    async def main():
        provider = OpenAICompatProvider(model="m", base_url="http://127.0.0.1:1/v1", api_key="k")
        out = []
        async for chunk in provider._consume_json_response({"choices": ["bad"]}, stream=True):
            out.append(chunk)
        async for chunk in provider._consume_json_response({"choices": [{"delta": "bad"}]}, stream=True):
            out.append(chunk)
        async for chunk in provider._consume_json_response({"choices": [{"message": "bad"}]}, stream=False):
            out.append(chunk)
        assert out == []

    asyncio.run(main())


def test_gemini_json_array_response_and_error_shape_and_url_quoting():
    async def handler(request: web.Request) -> web.Response:
        return web.json_response(
            [
                {"candidates": [{"content": {"parts": [{"text": "a"}]}}]},
                {
                    "candidates": [{"content": {"parts": [{"text": "b"}]}}],
                    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
                },
            ]
        )

    async def main():
        async with local_app([("POST", "/v1beta/models/gemini-test:streamGenerateContent", handler)]) as port:
            provider = GeminiProvider(model="models/gemini-test", base_url=f"http://127.0.0.1:{port}", api_key="a b&c")
            text = await collect(provider, make_ctx())
            assert text == "ab"
            assert provider.last_usage.input_tokens == 3
            assert provider.last_usage.output_tokens == 2
            assert provider.last_usage.total_tokens == 5

        provider = GeminiProvider(model="m", api_key="k")
        with pytest.raises(ProviderError, match="Gemini error: bad"):
            async for _ in provider._consume({"error": "bad"}):
                pass

    asyncio.run(main())
    url = _stream_url("https://example.invalid", "models/gemini-x", "a b&c")
    assert "/models/gemini-x:streamGenerateContent" in url
    assert "key=a%20b%26c" in url


def test_anthropic_complete_text():
    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        assert body["max_tokens"] == 64
        assert request.headers["x-api-key"] == "ak"
        return web.json_response({"content": [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]})

    async def main():
        async with local_app([("POST", "/v1/messages", handler)]) as port:
            provider = AnthropicProvider(model="claude-test", base_url=f"http://127.0.0.1:{port}", api_key="ak")
            assert await provider.complete_text("sys", "user", max_tokens=64) == "hello"

    asyncio.run(main())
