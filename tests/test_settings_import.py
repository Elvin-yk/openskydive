"""Exercise the real preview/approve/rollback boundary without starting a model."""

import asyncio
import json
import os

import pytest
from aiohttp.test_utils import TestClient, TestServer

from openskydive import server, settings_import
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings, load_settings, save_settings
from openskydive.settings_import import BACKUP
from openskydive.store import Store

URL = "/api/settings/import"
DIRECT = {"provider": "openai", "base_url": "http://localhost:8123/v1", "model": "local-vlm"}
GATEWAY = {"gateway_url": "localhost:8888", "gateway_profile": "continuous", "realtime": False}


@pytest.fixture(autouse=True)
def local_home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path))


def app(settings, *, persist=True):
    runtime = VirtualRuntime()
    store = Store(":memory:")
    engine = AgentEngine(settings, runtime, store)
    daemon = server.create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=persist)
    return TestClient(TestServer(daemon))


async def post(client, status=200, revision=0, **fields):
    response = await client.post(URL, json={"connection_revision": revision, **fields})
    data = await response.json()
    assert response.status == status, data
    assert "private-test" not in json.dumps(data)
    return data


def test_review_approve_reload_then_restore_exact_bytes(tmp_path):
    settings = Settings(gateway_url="ws://localhost:8001", gateway_profile="step", gateway_token="private-test",
                        voice_input="gateway", share_controls=True, policy="strict", focus_guard=True)
    path = save_settings(settings)
    original = path.read_bytes() + b"\r\n"
    path.write_bytes(original)
    backup = tmp_path / BACKUP

    async def scenario():
        async with app(settings) as client:
            preview = await post(client, route=GATEWAY)
            assert preview["before"]["controls_shared"] and preview["before"]["has_key"]
            assert preview["before"]["voice"] == "gateway"
            assert preview["after"]["architecture"] == "B" and preview["after"]["voice"] == "off"
            assert preview["after"]["url"] == "ws://localhost:8888/gateway/v1/ws"
            assert not preview["after"]["controls_shared"] and not preview["after"]["has_key"]
            assert preview["cleared"] == ["gateway_token"]
            assert not backup.exists() and path.read_bytes() == original
            assert settings.gateway_token == "private-test" and settings.controls_shared
            await post(client, 409, approve="wrong-preview")
            assert not backup.exists()
            data = await post(client, approve=preview["token"])
            assert data["connection_revision"] == 1 and data["connection"]["voice"] == "off"
            assert data["policy"] == "strict" and data["focus_guard"]
            await post(client, 409, revision=1, approve=preview["token"])

    asyncio.run(scenario())
    assert backup.read_bytes() == original
    if os.name != "nt":
        assert backup.stat().st_mode & 0o077 == 0
    assert not load_settings().gateway_token and not load_settings().controls_shared
    assert load_settings().to_file_dict() == settings.to_file_dict()
    backup.replace(path)
    restored = load_settings()
    assert restored.controls_shared and restored.gateway_token == "private-test"
    assert restored.voice_input == "gateway" and restored.gateway_profile == "step"


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "deepseek"])
def test_direct_change_cannot_inherit_previous_endpoint_keys(tmp_path, monkeypatch, provider):
    monkeypatch.setenv("OPENAI_API_KEY", "private-test-env")
    settings = Settings(api_key="private-test", api_key_env="OLD_CREDENTIAL",
                        stt_api_key="private-test-stt", voice_input="shared")

    async def scenario():
        async with app(settings) as client:
            preview = await post(client, route={**DIRECT, "provider": provider})
            assert preview["cleared"] == ["api_key", "api_key_env", "stt_api_key"]
            assert not preview["after"]["has_key"]
            await post(client, approve=preview["token"])

    asyncio.run(scenario())
    assert not settings.effective_api_key and not settings.effective_stt_api_key
    assert settings.provider == provider and load_settings().effective_base_url == DIRECT["base_url"]
    assert (tmp_path / BACKUP).read_bytes() == b"{}"


@pytest.mark.parametrize("profile", ["auto", "balanced", "high-accuracy", "low-latency", "local-realtime", "realtime"])
def test_preserve_keyboard_compatible_legacy_routes(profile):
    async def scenario():
        async with app(Settings()) as client:
            preview = await post(client, route={**GATEWAY, "gateway_profile": profile})
            assert preview["after"]["service"] == profile and preview["after"]["voice"] == "off"
            result = await post(client, approve=preview["token"])
            assert result["gateway_profile"] == load_settings().gateway_profile == profile

    asyncio.run(scenario())


def test_untrusted_fields_invalid_urls_and_disabled_imports_fail_closed(tmp_path):
    async def scenario():
        settings = Settings()
        async with app(settings) as client:
            for route in [
                None, [], {}, {**DIRECT, **GATEWAY}, {**DIRECT, "model": {}},
                {**DIRECT, "provider": "unknown"}, {**GATEWAY, "gateway_profile": "native-realtime"},
                {**GATEWAY, "realtime": "true"}, {**GATEWAY, "gateway_url": "ws://local:0"},
                {**DIRECT, "base_url": "file:///temp"}, {**DIRECT, "provider": "codex"},
                {**DIRECT, "base_url": "https://private-test@host/v1"}, {**DIRECT, "model": "v\nlm"},
                {**GATEWAY, "gateway_url": "ws://host/?token=private-test"},
                {**GATEWAY, "gateway_url": "ws://host/#private-test"},
                *[{**DIRECT, key: "private-test"} for key in (
                    "api_key", "api_key_env", "policy", "record_trajectory", "path", "share_controls",
                    "voice_input", "local_macros", "gateway_token", "grounder_model", "stt_base_url")],
            ]:
                await post(client, 400, route=route)
            await post(client, 409, revision=False, route=DIRECT)
            await post(client, 400, route=DIRECT, approve=True)
            await post(client, 409, approve=True)
            assert (await client.post(URL, data="{}")).status == 400
            assert (await client.post(URL, json={"route": "x" * 40000})).status == 400
            assert (await client.post(URL, json={}, headers={"Origin": "https://unrelated.invalid"})).status == 403
            assert (await client.post(URL, json={}, headers={"Host": "unrelated.invalid"})).status == 403
        async with app(settings, persist=False) as client:
            await post(client, 403, route=DIRECT)
    asyncio.run(scenario())
    assert not (tmp_path / "config.json").exists() and not (tmp_path / BACKUP).exists()


@pytest.mark.parametrize("change", ["active", "file", "live", "other", "expired", "saved"])
def test_preview_invalidated_on_concurrent_change(tmp_path, monkeypatch, change):
    settings = Settings(voice_input="off")
    path = save_settings(settings)

    async def scenario():
        async with app(settings) as client:
            preview = await post(client, route=GATEWAY)
            if change == "active":
                monkeypatch.setattr(AgentEngine, "active", property(lambda self: True))
            elif change == "file":
                path.write_bytes(b'{"policy":"strict"}')
            elif change == "live":
                settings.record_trajectory = True
            elif change == "other":
                await post(client, route=DIRECT)
            elif change == "saved":
                assert (await client.put("/api/settings", json={"auto_overlay": False})).status == 200
            original = path.read_bytes()
            await post(client, 409, approve=preview["token"])
            assert path.read_bytes() == original

    if change == "expired":
        monkeypatch.setattr(settings_import, "PREVIEW_SECONDS", 0)
    asyncio.run(scenario())
    assert not settings.gateway_url and not (tmp_path / BACKUP).exists()


@pytest.mark.parametrize("fail", ["backup", "save"])
def test_write_fault_never_applies_part_of_a_connection(tmp_path, monkeypatch, fail):
    settings = Settings(voice_input="off", api_key="private-test")
    path = save_settings(settings)
    original = path.read_bytes()

    def denied(*args):
        raise PermissionError("private-test")

    async def scenario():
        async with app(settings) as client:
            preview = await post(client, route=DIRECT)
            if fail == "backup":
                monkeypatch.setattr(settings_import, "write_private_file", denied)
            else:
                monkeypatch.setattr(server, "save_settings", denied)
            await post(client, 500, approve=preview["token"])
            await post(client, 409, approve=preview["token"])
            current = await (await client.get("/api/settings")).json()
            assert current["connection_revision"] == 0 and current["has_api_key"]

    asyncio.run(scenario())
    assert path.read_bytes() == original and settings.api_key == "private-test"
    assert not settings.base_url
    if fail == "save":
        assert (tmp_path / BACKUP).read_bytes() == original
