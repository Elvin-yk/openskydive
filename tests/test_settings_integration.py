"""End-to-end settings checks in the same isolated browser as the HUD."""

import asyncio
import json
import os

import pytest

from benchmarks.hud_replay import isolated_renderer
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.server import create_app
from openskydive.store import Store

pytestmark = pytest.mark.skipif(os.getenv("OPENSKYDIVE_TEST_HUD") != "1", reason="Requires built pages and Playwright")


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
            await page.get_by_text("Connection and output", exact=True).wait_for()
            await page.get_by_text("Action output", exact=False).wait_for()
            await page.get_by_text("Advanced settings", exact=True).click()
            assert not await page.get_by_text("Connection and output", exact=True).is_visible()
            assert requests == [("GET", "/v1/models", b"")]
            assert settings.model == "first" and settings.base_url == "http://localhost:8122/v1"
            assert await page.evaluate("rig.mediaRequests") == 0

    asyncio.run(scenario())
