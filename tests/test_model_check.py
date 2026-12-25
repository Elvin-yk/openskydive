"""The connection check sends one drawn picture through the adapter a task would use."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers import openai_compat
from openskydive.providers.base import THINKING_TOKEN_LIMIT
from openskydive.providers.catalog import probe_provider
from openskydive.providers.check import BUTTON, try_model
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.server import create_app
from openskydive.store import Store

CENTER = ((BUTTON[0] + BUTTON[2]) // 2, (BUTTON[1] + BUTTON[3]) // 2)
NORM = (round(CENTER[0] / 1280 * 1000), round(CENTER[1] / 720 * 1000))
PATHS = {"openai": "/v1/chat/completions", "anthropic": "/v1/messages",
         "gemini": "/v1beta/models/{model}:streamGenerateContent"}


@asynccontextmanager
async def service(handler, path=PATHS["openai"]):
    app = web.Application()
    app.router.add_post(path, handler)
    async with TestServer(app) as server:
        yield str(server.make_url("")).rstrip("/")


def tool_reply(x, y):
    call = {"id": "c1", "type": "function", "function": {
        "name": "desktop", "arguments": json.dumps({"steps": [{"type": "click", "x": x, "y": y}]})}}
    return {"choices": [{"message": {"content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}]}


def text_reply(x, y):
    action = {"thought": "", "message": "", "action": {"type": "click", "x": x, "y": y}}
    return {"choices": [{"message": {"content": json.dumps(action)}, "finish_reason": "stop"}]}


def check(handler, *, path=PATHS["openai"], provider="openai", **settings):
    async def run():
        async with service(handler, path) as base:
            url = base + ("/v1" if provider == "openai" else "")
            return await try_model(Settings(**{"provider": provider, "base_url": url, "api_key": "secret-key",
                                               "model": "m", **settings}))
    return asyncio.run(run())


@pytest.mark.parametrize("tools", [True, False])
def test_check_accepts_a_click_on_the_button_and_sends_only_the_picture(tools):
    seen = []

    async def handler(request):
        seen.append(await request.json())
        return web.json_response(tool_reply(*NORM) if tools else text_reply(*CENTER))

    result = check(handler, openai_tool_calling=tools)
    assert result["ok"] is True and result["model"] == "m"
    assert len(seen) == 1
    images = [part for message in seen[0]["messages"] if isinstance(message["content"], list)
              for part in message["content"] if part["type"] == "image_url"]
    assert len(images) == 1


def test_check_reports_a_click_somewhere_else():
    async def handler(request):
        return web.json_response(tool_reply(100, 100))

    assert check(handler)["reason"] == "missed"


@pytest.mark.parametrize("status, body, reason", [
    (401, "bad", "key"), (403, "no", "key"), (404, "no model", "model"), (429, "slow down", "limit"),
    (429, '{"error":{"code":"insufficient_quota"}}', "credit"), (402, "", "credit"),
    (400, "Your credit balance is too low", "credit"), (400, '{"reason": "API_KEY_INVALID"}', "key"), (400, "no pictures", "rejected"), (503, "", "service"),
])
def test_check_explains_failures_without_repeating_remote_text(status, body, reason):
    async def handler(request):
        return web.Response(status=status, text=body + " secret-key")

    result = check(handler)
    assert (result["ok"], result["reason"]) == (False, reason)
    assert "secret-key" not in json.dumps(result)


def test_check_explains_a_missing_key_an_unusable_answer_and_an_unreachable_address():
    async def handler(request):
        return web.json_response({"choices": [{"message": {"content": "{broken"}, "finish_reason": "stop"}]})

    assert check(handler)["reason"] == "reply"
    assert check(handler, api_key="", base_url="https://models.invalid/v1")["reason"] == "no_key"
    assert check(handler, base_url="http://127.0.0.1:9/v1")["reason"] == "network"


def test_reasoning_models_get_tools_with_reasoning_off_and_keep_that_setting():
    seen = []

    async def handler(request):
        body = await request.json()
        seen.append(body.get("reasoning_effort"))
        if seen[-1] != "none":
            return web.json_response({"error": {"message": "Function tools need reasoning_effort none."}}, status=400)
        return web.json_response(tool_reply(*NORM))

    assert check(handler)["ok"] is True
    assert seen == [None, "none"]


def test_models_that_cannot_turn_reasoning_off_answer_in_json():
    seen = []

    async def handler(request):
        body = await request.json()
        seen.append((body.get("reasoning_effort"), "tools" in body))
        if "tools" in body:
            return web.json_response({"error": {"message": "Unsupported reasoning_effort."}}, status=400)
        return web.json_response(text_reply(*CENTER))

    assert check(handler)["ok"] is True
    assert seen == [(None, True), ("none", True), (None, False)]


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_models_that_reason_first_have_room_for_the_action(provider):
    limits = []
    answer = text_reply(*(CENTER if provider == "anthropic" else NORM))["choices"][0]["message"]["content"]

    async def handler(request):
        body = await request.json()
        if provider == "anthropic":
            limits.append(body["max_tokens"])
            return web.json_response({"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": answer}]})
        limits.append(body["generationConfig"]["maxOutputTokens"])
        return web.json_response({"candidates": [{"content": {"parts": [{"text": answer}]}}]})

    assert check(handler, provider=provider, path=PATHS[provider])["ok"] is True
    assert limits[0] >= 8192


def test_gemini_is_asked_for_and_read_on_its_own_coordinate_scale():
    bodies = []

    async def handler(request):
        bodies.append(await request.json())
        content = text_reply(*NORM)["choices"][0]["message"]["content"]
        return web.json_response({"candidates": [{"content": {"parts": [{"text": content}]}}]})

    assert check(handler, provider="gemini", path=PATHS["gemini"])["ok"] is True
    prompt = bodies[0]["systemInstruction"]["parts"][0]["text"]
    assert "normalized integer x, y, to_x, to_y in [0, 1000]" in prompt and "screen pixel coordinates" not in prompt
    assert bodies[0]["generationConfig"]["responseMimeType"] == "application/json"


@pytest.mark.parametrize("wrap, reason", [
    ("```json\n{}\n```", None), ("Here it is:\n```json\n{}\n```", "reply"), ("```json\n{0}\n{0}\n```", "reply"),
])
def test_json_answers_may_come_in_one_code_fence_and_nothing_else(wrap, reason):
    async def handler(request):
        reply = text_reply(*NORM)
        message = reply["choices"][0]["message"]
        message["content"] = wrap.replace("{0}", message["content"]).replace("{}", message["content"])
        return web.json_response(reply)

    result = check(handler, openai_tool_calling=False, openai_json_format="normalized")
    assert (result["ok"], result.get("reason")) == (reason is None, reason)


def test_only_openrouter_gets_a_length_limit_it_was_not_given():
    def limit(url, **options):
        return OpenAICompatProvider(base_url=url, api_key="k", model="m", **options).max_tokens

    assert limit("https://openrouter.ai/api/v1") == THINKING_TOKEN_LIMIT
    assert limit("https://openrouter.ai/api/v1", max_tokens=300) == 300
    assert limit("https://api.openai.com/v1") is None
    assert limit("https://openrouter.ai.example.test/v1") is None


def test_openai_drops_reasoning_when_it_refuses_tools_without_naming_the_setting(monkeypatch):
    """The live host is only a label here. Every request goes to the local server."""
    seen = []

    async def handler(request):
        body = await request.json()
        seen.append((body.get("reasoning_effort"), "tools" in body))
        if seen[-1] == (None, True):
            return web.json_response({"error": {"message": "Function calling is not supported here."}}, status=400)
        return web.json_response(tool_reply(*NORM))

    split = openai_compat.urlsplit
    monkeypatch.setattr(openai_compat, "urlsplit", lambda url: split(
        "https://api.openai.com/v1" if "127.0.0.1" in url else url))
    assert check(handler)["ok"] is True
    assert seen == [(None, True), ("none", True)]


def test_model_list_recognizes_a_wrong_gemini_key():
    async def handler(request):
        return web.json_response({"error": {"code": 400, "details": [{"reason": "API_KEY_INVALID"}]}}, status=400)

    async def run():
        app = web.Application()
        app.router.add_get("/v1beta/models", handler)
        async with TestServer(app) as server:
            return await probe_provider(provider="gemini", base_url=str(server.make_url("")).rstrip("/"), api_key="secret-key")

    result = asyncio.run(run())
    assert (result["ok"], result["status"]) == (False, 401)


def test_endpoint_checks_the_draft_without_saving_it_or_moving_a_saved_key(tmp_path):
    keys = []

    async def handler(request):
        keys.append(request.headers.get("Authorization"))
        return web.json_response(tool_reply(*NORM))

    async def run():
        settings = Settings(provider="openai", api_key="saved-key")
        runtime, store = VirtualRuntime(), Store(tmp_path / "check.db")
        async with service(handler) as base:
            app = create_app(settings, runtime=runtime, store=store, persist_settings=False)
            async with TestClient(TestServer(app)) as client:
                draft = {"provider": "openai", "base_url": base + "/v1", "model": "draft-model"}
                missing = await (await client.post("/api/provider/try", json=draft)).json()
                good = await (await client.post("/api/provider/try", json={**draft, "api_key": "new-key"})).json()
                bad = await client.post("/api/provider/try", json={**draft, "base_url": "file:///etc/passwd"})
                assert bad.status == 400
        runtime.close()
        store.close()
        return settings, missing, good

    settings, missing, good = asyncio.run(run())
    assert good["ok"] is True and good["model"] == "draft-model"
    assert "Bearer saved-key" not in keys and keys[-1] == "Bearer new-key"
    assert missing["ok"] is True  # A local address needs no key.
    assert settings.api_key == "saved-key" and not settings.base_url and not settings.model
