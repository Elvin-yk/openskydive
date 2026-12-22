"""Built HUD, real daemon sockets and virtual Notes. No physical audio or desktop input."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualDesktop, VirtualRuntime
from openskydive.client.scope import TaskScope
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.stt import GatewaySTT
from openskydive.providers.base import Provider
from openskydive.server import create_app
from openskydive.store import Store

pytestmark = pytest.mark.skipif(os.getenv("OPENSKYDIVE_TEST_HUD") != "1", reason="Requires a built HUD and Playwright")
DESKTOP = Path(__file__).parents[1] / "desktop"


class Script(Provider):
    """Type a requested literal once. The independent assertion reads virtual Notes."""

    def __init__(self):
        super().__init__()
        self.tasks = []

    async def stream_raw(self, ctx):
        self.tasks.append(ctx.task)
        literal = TaskScope().restrict(ctx.task).literal
        action = {"type": "type", "text": literal} if literal and not ctx.history else {"type": "done"}
        yield json.dumps({"actions": [action]})


class Speech:
    def __init__(self):
        self.app = web.Application()
        self.app.router.add_get("/gateway/v1/audio/stream", self.stream)
        self.app.router.add_post("/{path:.*}", self.wav)
        self.peer = None
        self.transcript = ""
        self.media = asyncio.Event()
        self.bytes = 0

    async def stream(self, request):
        socket = self.peer = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.send_json({"type": "ready", "backend": "fixture", "sample_rate": 16000})
        async for msg in socket:
            if msg.type == web.WSMsgType.BINARY:
                self.bytes += len(msg.data)
                self.media.set()
        return socket

    async def wav(self, request):
        data = await request.read()
        assert b"RIFF" in data
        self.bytes += len(data)
        self.media.set()
        return web.json_response({"text": self.transcript})

    async def finish(self, text):
        await self.peer.send_json({"type": "vad", "speaking": True})
        await self.peer.send_json({"type": "vad", "speaking": False})
        await self.peer.send_json({"type": "final", "text": text})


@asynccontextmanager
async def hud(transport="direct", mode="stream", auto=True):
    from playwright.async_api import async_playwright

    built = DESKTOP / "dist"
    assert (built / "hud.html").is_file(), "Run npm --prefix desktop run build:web first"
    async with AsyncExitStack() as stack:
        speech = Speech()
        stt = await stack.enter_async_context(TestServer(speech.app))
        settings = Settings(
            provider="mock", voice_input=mode, voice_auto_send=auto, stt_base_url=str(stt.make_url("/")),
            stt_api_key="fixture", local_fast_commands=False, step_delay_ms=0, cursor_speed=0, monitor="off",
            ui_settle=False, memory_enabled=False, record_trajectory=False,
        )
        script = Script()
        if transport == "gateway":
            registry = AdapterRegistry()
            registry.register(StepProviderAdapter(route="test-only", provider_factory=lambda: script))
            gateway = create_gateway_app(registry=registry, stt=GatewaySTT(backend="off"))
            api = await stack.enter_async_context(TestServer(gateway))
            settings.update({"gateway_url": str(api.make_url("/")), "gateway_profile": "step"})
        desktop = VirtualDesktop(active_app="notes", focus="notes:editor")
        runtime = VirtualRuntime(desktop)
        store = Store(":memory:")
        engine = AgentEngine(settings, runtime, store, provider=script if transport == "direct" else None)
        app = create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=False)
        app.router.add_static("/test-hud", built)
        server = await stack.enter_async_context(TestServer(app))
        origin = str(server.make_url("/")).rstrip("/")
        driver = await stack.enter_async_context(async_playwright())
        options = {"channel": "msedge"} if sys.platform == "win32" else {}
        browser = await driver.chromium.launch(headless=True, chromium_sandbox=True, **options)
        stack.push_async_callback(browser.close)
        context = await browser.new_context(viewport={"width": 421, "height": 540}, permissions=[],
                                            accept_downloads=False, service_workers="block")
        stack.push_async_callback(context.close)
        errors = []

        async def isolate(route):
            if route.request.url.startswith(origin + "/"):
                await route.continue_()
            else:
                errors.append("unexpected nonlocal request")
                await route.abort()

        await context.route("**/*", isolate)
        page = await context.new_page()
        page.set_default_timeout(6500)
        page.on("pageerror", lambda error: errors.append(str(error)))
        await page.add_init_script(path=DESKTOP / "tests" / "hud-fixture.js")
        await page.goto(origin + "/test-hud/hud.html")
        try:
            await page.wait_for_function("rig.toggle && document.querySelector('.pill-input')?.disabled === false")
            yield SimpleNamespace(
                page=page, desktop=desktop, engine=engine, model=script, speech=speech,
                draft=page.locator(".pill-input"), review=page.locator(".review-value"),
                approve=page.locator(".confirm-box .allow"), decline=page.locator(".confirm-box .deny"),
            )
            assert not errors
        finally:
            if engine.active:
                await engine.stop()
            await page.evaluate("rig.disconnect()")
            await page.goto("about:blank")


async def start_speech(test):
    await test.page.evaluate("rig.toggle()")
    await test.page.wait_for_function("rig.processor && document.querySelector('.mic-btn.recording')")
    await test.page.evaluate("rig.feed(0, 14)")


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("auto", [False, True])
def test_hud_review_edits_only_the_literal_and_writes_it_once(transport, auto):
    async def scenario():
        async with hud(transport, auto=auto) as test:
            await start_speech(test)
            await asyncio.wait_for(test.speech.media.wait(), 3)
            transcript = "在记事本里输入南方82。"
            await test.speech.finish(transcript)
            if not auto:
                await test.page.wait_for_function("t => document.querySelector('.pill-input').value === t", arg=transcript)
                assert not await test.page.evaluate("rig.sent.length")
                await test.draft.press("Enter")
            await test.review.wait_for()
            assert test.speech.bytes > 0 and not test.model.tasks
            assert await test.review.input_value() == "南方82。"
            await test.page.get_by_role("button", name="去句点", exact=True).click()
            assert await test.review.input_value() == "南方82"
            await test.review.fill('unsafe"quote')
            assert await test.approve.is_disabled()
            await test.review.fill("北方  28")
            await test.approve.click()
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.desktop.notes_text == "北方  28" and not test.desktop.messages
            assert test.model.tasks and all("北方  28" in t and "南方" not in t for t in test.model.tasks)
            assert await test.page.evaluate("rig.sent") == ["task", "confirm"]
            assert await test.page.evaluate("rig.actions.filter(x => x !== 'done')") == ["type"]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["stream", "whisper"])
def test_hud_onset_cancels_review_and_keeps_the_next_final_as_a_draft(mode):
    async def scenario():
        async with hud(mode=mode) as test:
            await start_speech(test)
            original = asyncio.create_task(test.engine.run_task("in the team name field type rain", source="voice"))
            await test.review.wait_for()
            test.speech.transcript = "Please use a different field"
            await test.page.evaluate("rig.feed(0.4, 2)")
            assert not original.done() and not await test.page.evaluate("rig.sent.length")
            await test.page.evaluate("rig.feed(0.4, 1)")
            result = await asyncio.wait_for(original, 3)
            assert result["status"] == "stopped" and result["stop_reason"] == "speech_onset"
            await test.review.wait_for(state="hidden")
            if mode == "stream":
                await test.speech.finish(test.speech.transcript)
                await test.speech.peer.send_json({"type": "final", "text": "duplicate stale command"})
            else:
                await test.page.evaluate("rig.feed(0.4, 4); rig.feed(0, 15)")
            await test.page.wait_for_function("t => document.querySelector('.pill-input').value === t",
                                              arg=test.speech.transcript)
            assert test.speech.bytes and not test.model.tasks and not test.desktop.notes_text
            assert await test.page.evaluate("rig.sent") == ["speech_interrupt"]
            assert await test.page.evaluate("rig.interrupts.length") == 1
            assert not test.engine.active

    asyncio.run(scenario())


def test_hud_denied_microphone_preserves_keyboard_input():
    async def scenario():
        async with hud() as test:
            await test.draft.fill('Type "Test keyboard"')
            await test.page.evaluate("rig.deny = true; rig.toggle()")
            await test.page.get_by_text("无法启动麦克风", exact=False).first.wait_for()
            assert await test.draft.input_value() == 'Type "Test keyboard"'
            assert not test.speech.bytes and not test.model.tasks
            await test.draft.press("Enter")
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.desktop.notes_text == "Test keyboard" and not test.desktop.messages
            assert await test.page.evaluate("rig.sent") == ["task"]

    asyncio.run(scenario())


def test_hud_does_not_promote_a_fragment_or_its_continuation_to_a_second_task():
    async def scenario():
        async with hud("gateway") as test:
            await start_speech(test)
            await asyncio.wait_for(test.speech.media.wait(), 3)
            await test.speech.finish("在记事本里面写入。")
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.engine.stop_reason == "dictation_incomplete"
            await test.page.get_by_role("button", name="修改原话", exact=False).wait_for()
            await test.speech.finish("North Sea.")
            await test.page.wait_for_function("document.querySelector('.pill-input').value === 'North Sea.'")
            assert await test.page.evaluate("rig.sent") == ["task"]
            assert not test.model.tasks and not test.desktop.notes_text
            await test.draft.fill("在记事本里输入North Sea。")
            await test.draft.press("Enter")
            await test.review.wait_for()
            assert await test.review.input_value() == "North Sea。"
            await test.decline.click()
            await test.page.wait_for_function("rig.events.filter(x => x === 'session_end').length === 2")
            assert await test.page.evaluate("rig.sent") == ["task", "task", "confirm"]
            assert not test.model.tasks and not test.desktop.notes_text

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["connection", "recognizer"])
def test_hud_closes_capture_on_transcription_failure_or_route_change(reason):
    async def scenario():
        async with hud() as test:
            await start_speech(test)
            await asyncio.wait_for(test.speech.media.wait(), 3)
            await test.speech.peer.send_json({"type": "partial", "text": "unfinished input"})
            if reason == "connection":
                assert await test.page.evaluate("""async () => (await fetch('/api/settings', {
                    method: 'PUT', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({voice_input: 'off'})
                })).ok""")
            else:
                await test.speech.peer.send_json({"type": "error", "code": "ambiguous_form", "error": "unclear"})
                await test.page.get_by_text("表单指令前后不一致", exact=False).first.wait_for()
            await test.page.wait_for_function("rig.stopped > 0 && !document.querySelector('.mic-btn.recording')")
            assert await test.page.evaluate("rig.mediaRequests") == 1
            assert not await test.page.evaluate("rig.sent.length")
            assert not test.engine.active and not test.model.tasks and not test.desktop.notes_text
            if reason == "connection":
                await test.page.reload()
                await test.page.locator(".mic-btn[title='已选择仅键盘输入']").wait_for()
                assert not await test.page.evaluate("rig.mediaRequests")

    asyncio.run(scenario())
