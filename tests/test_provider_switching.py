"""Exercise real HTTP clients with throwaway loopback providers only."""

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from openskydive.backends.virtual import VirtualRuntime
from openskydive.cli import _apply_overrides, build_parser
from openskydive.config import Settings, direct_providers, load_settings, save_settings
from openskydive.gateway.adapters import build_default_registry
from openskydive.providers.base import PlanContext
from openskydive.providers.factory import _create_external
from openskydive.server import create_app
from openskydive.store import Store


def _app(settings, tmp_path):
    return create_app(settings, runtime=VirtualRuntime(), store=Store(tmp_path / "db"), persist_settings=False)


def test_cli_direct_override_clears_previous_route_and_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "cloud")
    monkeypatch.setenv("MY_TEST_KEY", "mine")
    s = Settings(provider="gemini", model="prior", api_key="old", gateway_url="localhost:8780", gateway_token="gw")
    parser = build_parser()
    args = parser.parse_args(["run", "test", "--provider", "openai", "--base-url", "http://127.0.0.1:1234/v1"])
    _apply_overrides(s, args)
    assert (s.gateway_url, s.gateway_token, s.api_key, s.model) == ("", "", "", "")
    assert not s.effective_api_key
    args.api_key_env = "MY_TEST_KEY"
    _apply_overrides(s, args)
    assert s.effective_api_key == "mine"
    s.update({"base_url": ""})
    assert s.effective_api_key == "cloud"
    assert parser.parse_args(["gateway", "--provider", "sglang"]).provider == "sglang"
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "test", "--provider", "sglang"])
    assert {"mock", "sglang", "local-omni"}.isdisjoint(direct_providers())


def test_codex_is_opt_in_and_uses_its_own_login(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "cloud")
    assert Settings().provider == "openai"
    assert direct_providers()["codex"]["label"] == "Codex CLI (ChatGPT)"
    s = Settings(provider="openai", model="prior", api_key="old", gateway_url="localhost:8780", gateway_token="gw")
    args = build_parser().parse_args(["run", "test", "--virtual", "--provider", "codex"])
    _apply_overrides(s, args)
    assert s.provider == "codex" and not s.gateway_url and not s.gateway_token
    assert not any((s.effective_model, s.effective_base_url, s.effective_api_key, s.effective_stt_base_url))
    s.update({"model": "optional", "api_key": "stale", "base_url": "https://example.invalid", "api_key_env": "OPENAI_API_KEY"})
    assert s.effective_model == "optional" and not any((s.base_url, s.api_key, s.api_key_env))
    with pytest.raises(ValueError, match="direct provider"):
        build_default_registry(s)
    s.update({"provider": "openai"})
    assert s.effective_api_key == "cloud" and s.effective_model != "optional"


def test_codex_avoids_http_model_probe_and_voice_upload(tmp_path, monkeypatch):
    async def unexpected_request(**kwargs):
        pytest.fail("Codex must not submit audio or HTTP model probes")

    monkeypatch.setattr("openskydive.providers.catalog.probe_provider", unexpected_request)
    monkeypatch.setattr("openskydive.providers.openai_compat.transcribe_openai_compat", unexpected_request)

    async def scenario():
        settings = Settings(provider="gemini", api_key="old", model="previous", stt_base_url="https://example.invalid")
        async with TestClient(TestServer(_app(settings, tmp_path))) as client:
            assert "codex" in await (await client.get("/api/providers")).json()
            result = await (await client.put("/api/settings", json={"provider": "codex"})).json()
            assert result["provider"] == "codex" and not result["has_api_key"] and not result["effective_model"]
            for path, params in (("/api/provider/test", {"json": {}}), ("/api/audio/transcribe", {"data": b"test"})):
                response = await client.post(path, **params)
                assert response.status == 400 and "Codex" in (await response.json())["error"]

    asyncio.run(scenario())


def test_custom_http_credentials_do_not_enable_vendor_realtime():
    for name in ("openai", "gemini"):
        s = Settings(provider=name, base_url="https://model.example/v1", api_key="private")
        registry = build_default_registry(s)
        assert not registry.resolve(mode="realtime", profile="realtime")
        assert registry.resolve(mode="step", profile="step")[0].route == f"primary-{name}"
        s.base_url = "wss://model.example/duplex"
        assert build_default_registry(s).resolve(mode="realtime", profile="realtime")


def test_scope_each_saved_secret_and_preserve_explicit_replacements(tmp_path):
    s = Settings(api_key="direct", gateway_token="gw", gateway_url="localhost:8780",
                 l2_base_url="http://old", l2_api_key="two", grounder_base_url="http://old",
                 grounder_api_key="three", stt_api_key="transcribe")
    s.update({"gateway_url": "http://localhost:8780/gateway/v1/", "api_key": "•••"})
    assert s.gateway_token == "gw" and s.api_key == "direct"
    s.update({"gateway_url": "localhost:8781", "l2_base_url": "http://new", "l2_api_key": "***",
              "grounder_base_url": "http://next", "stt_base_url": "http://stt"})
    assert not any([s.gateway_token, s.l2_api_key, s.grounder_api_key, s.effective_stt_api_key])
    assert s.effective_api_key == "direct"
    s.update({"provider": "anthropic", "api_key": "new", "base_url": "http://server", "model": "new-model"})
    path = save_settings(s, tmp_path / "settings.json")
    loaded = load_settings(path)
    assert (loaded.api_key, loaded.base_url, loaded.model) == ("new", "http://server", "new-model")
    assert loaded.public_dict()["effective_stt_base_url"] == "http://stt"


def test_switch_protocols_list_models_and_send_images(tmp_path):
    async def scenario():
        calls = []
        app = web.Application()

        async def models(req):
            assert not await req.read()
            assert "key" not in req.query
            if req.path == "/v1beta/models":
                assert req.headers["x-goog-api-key"] == "g"
                return web.json_response({"models": [{"name": "models/vision"}]})
            if "x-api-key" in req.headers:
                assert req.headers["x-api-key"] == "a" and req.headers["anthropic-version"]
            else:
                assert req.headers.get("Authorization") == "Bearer o"
            return web.json_response({"data": [{"id": "vision"}]})

        async def send(req):
            msg = await req.json()
            calls.append(req.path)
            if req.path.endswith("/chat/completions"):
                assert req.headers["Authorization"] == "Bearer o"
                assert "image_url" in str(msg["messages"])
                return web.json_response({"choices": [{"message": {"content": "ok"}}]})
            if req.path.endswith("/messages"):
                assert req.headers["x-api-key"] == "a"
                assert msg["messages"][0]["content"][0]["type"] == "image"
                return web.json_response({"content": [{"type": "text", "text": "ok"}]})
            assert req.query["key"] == "g"
            assert "inlineData" in msg["contents"][0]["parts"][0]
            return web.json_response({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

        app.router.add_get("/v1/models", models)
        app.router.add_get("/v1beta/models", models)
        app.router.add_post("/{path:.*}", send)
        s = Settings(provider="mock", openai_tool_calling=False)
        async with TestServer(app) as local, TestClient(TestServer(_app(s, tmp_path))) as client:
            url = str(local.make_url("/")).rstrip("/")
            available = await (await client.get("/api/providers")).json()
            assert "mock" in available and "sglang" not in available
            for provider, key in (("openai", "o"), ("anthropic", "a"), ("gemini", "g")):
                config = {"provider": provider, "api_key": key, "base_url": url, "model": "vision"}
                reply = await (await client.put("/api/settings", json=config)).json()
                assert reply["provider"] == provider and reply["has_api_key"] and not reply["api_key"]
                result = await (await client.post("/api/provider/test", json={"provider": provider})).json()
                assert result["ok"] and result["models"] == ["vision"]
                model = _create_external(s)
                ctx = PlanContext(task="test", step=1, screen=Image.new("RGB", (64, 64)), screen_size=(64, 64))
                try:
                    assert "".join([part async for part in model.stream_raw(ctx)]) == "ok"
                finally:
                    await model.aclose()
            assert calls == ["/v1/chat/completions", "/v1/messages", "/v1beta/models/vision:streamGenerateContent"]
            hidden = await (await client.put("/api/settings", json={"gateway_url": "127.0.0.1:8780"})).json()
            assert hidden["provider"] == "gateway" and not hidden["provider_defaults"]
            assert not hidden["effective_stt_base_url"]
            back = await (await client.put("/api/settings", json={"gateway_url": ""})).json()
            assert back["provider"] == "gemini" and back["effective_model"] == "vision" and s.api_key == "g"
            bad = await client.put("/api/settings", json={"provider": "local-omni", "clear_api_key": True})
            assert bad.status == 400 and s.api_key == "g"
            bad = await client.put("/api/settings", json={"gateway_url": "ftp://host"})
            assert bad.status == 400 and not s.gateway_url

    asyncio.run(scenario())


def test_probe_never_forwards_old_key_or_gateway_token(tmp_path, monkeypatch):
    async def scenario():
        seen = []
        app = web.Application()

        async def probe(req):
            seen.append(req.headers.get("Authorization"))
            return web.json_response({"data": []})

        async def handshake(url, *, token):
            seen.append(token)
            return {"ok": True}

        app.router.add_get("/v1/models", probe)
        monkeypatch.setattr("openskydive.client.gateway_client.probe_gateway", handshake)
        monkeypatch.setenv("OPENAI_API_KEY", "cloud")
        settings = Settings(api_key="old")
        async with TestServer(app) as server, TestClient(TestServer(_app(settings, tmp_path))) as client:
            base = str(server.make_url("/v1"))
            for extra in ({}, {"api_key": "***"}, {"api_key": "replacement"}):
                await client.post("/api/provider/test", json={"base_url": base, **extra})
            settings.update({"gateway_url": "127.0.0.1:8780", "gateway_token": "saved"})
            for target in ("http://127.0.0.1:8780", "127.0.0.1:8781"):
                await client.post("/api/gateway/test", json={"gateway_url": target})
            assert seen == [None, None, "Bearer replacement", "saved", ""]
            assert settings.api_key == "old" and settings.gateway_token == "saved"

    asyncio.run(scenario())
