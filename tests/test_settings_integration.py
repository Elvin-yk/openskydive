"""End-to-end settings checks in the same isolated browser as the HUD."""

import asyncio
import json
import os

import pytest

from benchmarks.hud_replay import isolated_renderer
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings, load_settings, save_settings
from openskydive.server import create_app
from openskydive.settings_import import BACKUP
from openskydive.store import Store

pytestmark = pytest.mark.skipif(os.getenv("OPENSKYDIVE_TEST_HUD") != "1", reason="Requires built pages and Playwright")


async def select(page, data):
    await page.locator('input[type="file"]').set_input_files({
        "name": "fixture.json", "mimeType": "application/json", "buffer": json.dumps(data).encode(),
    })


@pytest.mark.parametrize("gateway,width", [(False, 465), (True, 975)])
def test_settings_import_filters_file_before_review_and_reload(tmp_path, monkeypatch, gateway, width):
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path))
    settings = Settings(api_key="original-key", gateway_url="ws://localhost:8002", gateway_profile="step",
                        gateway_token="original-token", policy="strict", voice_input="gateway",
                        l2_base_url="http://localhost:8087/v1", l2_model="fallback", tier_mode="auto")
    source = save_settings(settings)
    original = source.read_bytes()
    direct = {"provider": "openai", "base_url": "http://localhost:8088/v1", "model": "local"}
    service = {"gateway_url": "localhost:9876", "gateway_profile": "continuous", "realtime": False}
    expected = service if gateway else direct
    upload = {
        **direct, **(service if gateway else {}), "api_key": "ignored-test-key", "stt_api_key": "ignored-test-stt",
        "grounder_model": "ignored-test-path", "gateway_token": "ignored-test-token",
        "voice_input": "stream", "share_controls": True, "record_trajectory": True, "policy": "permissive",
    }
    destination = "ws://localhost:9876/gateway/v1/ws" if gateway else direct["base_url"]

    async def scenario():
        app = create_app(settings, runtime=VirtualRuntime(), store=Store(":memory:"))
        async with isolated_renderer(app, "settings", width, 740) as (page, _):
            posts = []
            page.on("request", lambda req: posts.append((req.url.split("/api/")[-1], req.post_data_json))
                    if req.method != "GET" else None)
            dialog = page.get_by_role("dialog")
            start = page.get_by_role("button", name="Import an old connection")
            approve = page.get_by_role("button", name="Back up and import")
            await start.click()
            await select(page, {**direct, "base_url": "http://ignored-test-key@localhost:8088/v1"})
            await dialog.get_by_role("alert").wait_for()
            assert not posts and not await approve.is_visible()
            await select(page, upload)
            await approve.wait_for()
            assert posts == [("settings/import", {"route": expected, "connection_revision": 0})]
            assert destination in await dialog.inner_text()
            assert ("localhost:8087" in await dialog.inner_text()) is not gateway
            assert "original-" not in await dialog.inner_text()
            assert await dialog.evaluate("d => d.scrollWidth <= d.clientWidth")
            await dialog.get_by_role("button", name="Cancel").click()
            assert not (tmp_path / BACKUP).exists() and source.read_bytes() == original
            assert not settings.record_trajectory and settings.voice_input == "gateway"
            await start.click()
            await select(page, upload)
            await approve.click()
            await page.get_by_text("Connection backed up and imported", exact=False).wait_for()
            assert len(posts) == 3 and set(posts[-1][1]) == {"connection_revision", "approve"}
            assert all(endpoint == "settings/import" for endpoint, _ in posts)
            assert "ignored-test" not in json.dumps(posts) and "original-" not in json.dumps(posts)
            assert (tmp_path / BACKUP).read_bytes() == original
            restored = load_settings()
            assert restored.voice_input == "off" and restored.policy == "strict"
            assert not restored.share_controls and not restored.record_trajectory
            assert (restored.gateway_url or restored.effective_base_url) == destination
            await page.reload()
            await start.wait_for()
            assert destination in await page.locator(".destinations").inner_text()
            assert await page.evaluate("rig.mediaRequests") == 0
            assert await page.evaluate("rig.actions.length") == 0

    asyncio.run(scenario())


def test_unsaved_edits_guarded_and_disk_change_invalidates_dialog(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path))

    async def scenario():
        settings = Settings(provider="mock")
        app = create_app(settings, runtime=VirtualRuntime(), store=Store(":memory:"))
        async with isolated_renderer(app, "settings", 860, 685) as (page, _):
            start = page.get_by_role("button", name="Import an old connection")
            await page.locator(".architectures button").last.click()
            assert await start.is_disabled()
            await page.get_by_role("button", name="Discard changes").click()
            await start.click()
            await select(page, {"gateway_url": "ws://localhost:8999", "gateway_profile": "step"})
            approve = page.get_by_role("button", name="Back up and import")
            await approve.wait_for()
            save_settings(Settings(policy="strict"))
            await approve.click()
            await page.get_by_role("alert").wait_for()
            assert not await approve.is_visible()
            assert not settings.gateway_url and not (tmp_path / BACKUP).exists()
            assert load_settings().policy == "strict"

    asyncio.run(scenario())



def test_catalog_changes_with_draft_without_sending_media_or_saving():
    from aiohttp import web

    async def scenario():
        settings = Settings(model="first", base_url="http://localhost:8122/v1", voice_input="off")
        app = create_app(settings, runtime=VirtualRuntime(), store=Store(":memory:"), persist_settings=False)
        requests = []

        async def catalog(request):
            requests.append((request.method, request.path, await request.read()))
            return web.json_response({"data": [
                {"id": "first", "architecture": {"input_modalities": ["text"]}},
                {"id": "second", "architecture": {"input_modalities": ["text", "image"]}},
            ]})

        app.router.add_get("/v1/models", catalog)
        async with isolated_renderer(app, "settings", 860, 685) as (page, _):
            await page.get_by_label("API address", exact=True).fill(await page.evaluate("location.origin + '/v1'"))
            await page.get_by_role("button", name="Check connection").click()
            await page.get_by_text("The selected model doesn't list image input", exact=False).wait_for()
            await page.get_by_label("Vision model", exact=True).select_option("second")
            await page.get_by_text("The catalog says it accepts images", exact=False).wait_for()
            assert "This model hasn't been tried yet" in await page.locator(".test").first.inner_text()
            assert not await page.get_by_text("High-resolution single-target marking", exact=True).is_visible()
            await page.get_by_text("Output and compatibility", exact=False).click()
            await page.get_by_text("High-resolution single-target marking", exact=True).wait_for()
            assert requests == [("GET", "/v1/models", b"")]
            assert settings.model == "first" and settings.base_url == "http://localhost:8122/v1"
            assert await page.evaluate("rig.mediaRequests") == 0

    asyncio.run(scenario())
