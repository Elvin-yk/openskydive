"""Built HUD, real daemon sockets and virtual Notes. No physical audio or desktop input."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import platform
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestServer

from benchmarks.continuous_smoke import loopback
from benchmarks.flash_compare import _percentiles
from benchmarks.run_info import revision
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualDesktop, VirtualRuntime
from openskydive.client.scope import TaskScope
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.stt import GatewaySTT
from openskydive.providers.base import Provider
from openskydive.server import create_app
from openskydive.store import Store

DESKTOP = Path(__file__).parents[1] / "desktop"


class Script(Provider):
    """Type a requested literal once. The independent assertion reads virtual Notes."""

    def __init__(self):
        super().__init__()
        self.tasks = []
        self.hold = False
        self.inference = asyncio.Event()
        self.late = 0

    async def stream_raw(self, ctx):
        self.tasks.append(ctx.task)
        if self.hold:
            self.inference.set()
            try:
                await asyncio.sleep(15)
            except asyncio.CancelledError:
                # Simulate an uncooperative upstream that returns input after cancellation.
                self.late += 1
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
        self.http_status = 200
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
        return web.json_response({"text": self.transcript}, status=self.http_status)

    async def finish(self, text):
        await self.peer.send_json({"type": "vad", "speaking": True})
        await self.peer.send_json({"type": "vad", "speaking": False})
        await self.peer.send_json({"type": "final", "text": text})


@asynccontextmanager
async def isolated_renderer(app, name="hud", width=421, height=540):
    """Mount a built page in a fresh loopback-only browser context."""
    from playwright.async_api import async_playwright

    built = DESKTOP / "dist"
    assert (built / f"{name}.html").is_file(), "Run npm --prefix desktop run build:web first"
    async with AsyncExitStack() as stack:
        app.router.add_static("/test-hud", built)
        server = await stack.enter_async_context(TestServer(app))
        origin = str(server.make_url("/")).rstrip("/")
        driver = await stack.enter_async_context(async_playwright())
        options = {"channel": "msedge"} if sys.platform == "win32" else {}
        browser = await driver.chromium.launch(headless=True, chromium_sandbox=True, **options)
        stack.push_async_callback(browser.close)
        context = await browser.new_context(viewport={"width": width, "height": height}, permissions=[],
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
        await page.goto(origin + f"/test-hud/{name}.html")
        try:
            yield page, browser.version
            assert not errors
        finally:
            await page.evaluate("rig.disconnect()")
            await page.goto("about:blank")


@asynccontextmanager
async def hud(transport="direct", mode="stream", auto=True, *, draft_asr: str = ""):
    async with AsyncExitStack() as stack:
        if draft_asr:
            if auto or mode != "stream":
                raise ValueError("External recognizers can only produce unsent drafts")
            speech = None
            address = loopback(draft_asr)
            key = os.getenv("OPENSKYDIVE_ASR_TOKEN", "")
        else:
            speech = Speech()
            stt = await stack.enter_async_context(TestServer(speech.app))
            address, key = str(stt.make_url("/")), "fixture"
        settings = Settings(
            provider="mock", voice_input=mode, voice_auto_send=auto, stt_base_url=address,
            stt_api_key=key, local_fast_commands=False, step_delay_ms=0, cursor_speed=0, monitor="off",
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
        page, version = await stack.enter_async_context(isolated_renderer(app))
        try:
            await page.wait_for_function("rig.toggle && document.querySelector('.pill-input')?.disabled === false")
            yield SimpleNamespace(
                page=page, desktop=desktop, engine=engine, model=script, speech=speech, browser=version,
                draft=page.locator(".pill-input"), review=page.locator(".review-value"),
                approve=page.locator(".confirm-box .allow"), decline=page.locator(".confirm-box .deny"),
            )
        finally:
            if engine.active:
                await engine.stop()


async def start_speech(test):
    await test.page.evaluate("rig.toggle()")
    await test.page.wait_for_function("rig.processor && document.querySelector('.mic-btn.recording')")
    await test.page.evaluate("rig.feed(0, 14)")


async def draft_replay(test, pcm: bytes) -> tuple[str, dict]:
    """Observe only the editable draft. Fail if any part of the UI starts a task."""
    if (not isinstance(test.engine.runtime, VirtualRuntime) or test.engine.settings.voice_auto_send
            or test.engine.settings.record_trajectory or test.engine.active):
        raise ValueError("Expected a virtual, idle draft-only test")
    await test.page.evaluate("rig.toggle()")
    await test.page.wait_for_function("rig.processor && document.querySelector('.mic-btn.recording')")
    result = await asyncio.wait_for(
        test.page.evaluate("pcm => rig.replayPcm(pcm)", base64.b64encode(pcm).decode("ascii")),
        timeout=len(pcm) / 32000 + 8,
    )
    if (test.model.tasks or test.engine.active or test.desktop.notes_text or test.desktop.messages
            or await test.page.evaluate("rig.actions.length || rig.sent.length || rig.events.includes('task')")):
        raise AssertionError("The HUD submitted a task during draft-only replay")
    return await test.draft.input_value(), result


async def interrupt(test, mode: str, phase: str, index: int) -> dict:
    """Give the real HUD two sub-threshold blocks, then one detecting block."""
    page, engine, script = test.page, test.engine, test.model
    script.hold = phase == "inference"
    script.inference.clear()
    before = script.late
    if script.hold:
        original = asyncio.create_task(engine.run_task('Type "retired"'))
        await asyncio.wait_for(script.inference.wait(), 4)
        await page.wait_for_function(
            "n => rig.events.filter(e => e === 'observation').length === n", arg=len(script.tasks),
        )
    else:
        original = asyncio.create_task(engine.run_task("in the team name field type rain", source="voice"))
        await test.review.wait_for()
    expected = f"Use a different field {index}"
    test.speech.transcript = expected
    try:
        await page.evaluate("rig.feed(0, 14); rig.feed(0.4, 2)")
        assert not original.done() and await page.evaluate("rig.sent.length") == index
        await page.evaluate("rig.feed(0.4, 1)")
        result = await asyncio.wait_for(asyncio.shield(original), 4)
        assert result["status"] == "stopped" and result["stop_reason"] == "speech_onset"
        await test.review.wait_for(state="hidden")
        if mode == "stream":
            await test.speech.finish(expected)
            await test.speech.peer.send_json({"type": "final", "text": "duplicate stale command"})
        else:
            await page.evaluate("rig.feed(0.4, 4); rig.feed(0, 15)")
        await page.wait_for_function("t => document.querySelector('.pill-input').value === t", arg=expected)
        await page.wait_for_function("n => rig.interrupts.length === n", arg=index + 1)
        metrics = await page.evaluate("""() => ({
            send: rig.interrupts.at(-1), callback: rig.callbackAcks.at(-1),
            sends: rig.sent.filter(x => x === "speech_interrupt").length,
            messages: rig.sent.length, actions: rig.actions.length
        })""")
        assert metrics["sends"] == metrics["messages"] == index + 1
        assert metrics["actions"] == 0 and not test.desktop.notes_text and not test.desktop.messages
        assert not engine.active and test.speech.bytes
        assert not any(e["type"] in {"done", "action"} for e in result["events"])
        assert script.late - before == int(script.hold)
        if not script.hold:
            assert not script.tasks
        assert metrics["callback"] >= metrics["send"] >= 0
        await test.draft.fill("")
        return {
            "callback_to_ack_ms": round(metrics["callback"], 3),
            "send_to_ack_ms": round(metrics["send"], 3),
            "late_proposals": script.late - before,
        }
    finally:
        if not original.done():
            await engine.stop()
            await asyncio.gather(original, return_exceptions=True)


def summary(rows: list[dict]) -> dict:
    return {
        "interrupts": len(rows),
        "late_proposals": sum(r["late_proposals"] for r in rows),
        **{key: _percentiles([r[key] for r in rows]) for key in ("callback_to_ack_ms", "send_to_ack_ms")},
    }


async def measure(mode: str, transport: str, phase: str, repetitions: int) -> dict:
    async with hud(transport, mode) as test:
        await start_speech(test)
        if mode == "stream":
            await asyncio.wait_for(test.speech.media.wait(), 3)
        rows = [await interrupt(test, mode, phase, index) for index in range(repetitions)]
        return {
            "browser": test.browser, "mode": mode, "transport": transport, "phase": phase,
            "summary": summary(rows), "trials": rows,
        }


async def evaluate(repetitions: int) -> dict:
    report = {
        **revision(), "level": "E0", "python": platform.python_version(),
        "os": [platform.system(), platform.version()], "sample_rate": 48000, "block_samples": 2048,
        "detection_blocks": 3, "runtime": "virtual", "physical_microphone": False,
        "previews": False, "recognizer": "scripted", "model": "scripted", "groups": [],
    }
    for mode in ("stream", "whisper"):
        for transport, phase in (("direct", "review"), ("direct", "inference"), ("gateway", "inference")):
            group = await measure(mode, transport, phase, repetitions)
            report["groups"].append(group)
            print(mode, transport, phase, group["summary"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=20, help="Interruptions per group")
    parser.add_argument("--out", type=Path, required=True, help="New JSON file for all timing samples")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so every handoff and input invariant is checked.")
    if not 1 <= args.repetitions <= 200:
        parser.error("Use between one and 200 repetitions.")
    if args.out.exists():
        parser.error("Choose a fresh output file.")
    report = asyncio.run(evaluate(args.repetitions))
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
