"""Loopback OpenAI-compatible server for scripted visual adapter tests."""

from contextlib import asynccontextmanager

from aiohttp import web
from aiohttp.test_utils import TestServer

from openskydive.config import Settings
from openskydive.gateway import build_default_registry

MODEL = "holo-3.1-4b"


def completion(text, *, reason="stop", model=MODEL, cached=576, images=1000):
    counts = {"multimodal_tokens": {"image": images}}
    if cached is not None:
        counts["cached_tokens"] = cached
    return web.json_response({
        "model": model, "choices": [{"message": {"content": text}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 3, "prompt_tokens_details": counts},
    })


@asynccontextmanager
async def engine(*answers, model=MODEL, provider="vllm", respond=None):
    calls = []
    replies = iter(answers)

    async def models(request):
        assert "Authorization" not in request.headers
        return web.json_response({"data": [{"id": model}]})

    async def generate(request):
        assert "Authorization" not in request.headers
        calls.append(await request.json())
        if respond:
            return await respond(calls[-1])
        item = next(replies)
        if callable(item):
            return await item()
        return completion(item) if isinstance(item, str) else item

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", generate)
    async with TestServer(app) as server:
        settings = Settings(provider=provider, base_url=str(server.make_url("/v1")),
                            api_key="unused", l2_base_url="https://unused.invalid/v1")
        adapter, = build_default_registry(settings, sglang_format="holo" if provider == "sglang" else None).adapters
        yield adapter, calls
