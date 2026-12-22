"""One unchanged submission through the built renderer on private fixtures only."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import asynccontextmanager
from time import perf_counter

from benchmarks.hud_replay import isolated_renderer, observe_uploads, play_into_draft
from openskydive.server import create_app

from .browser import Form
from .isolated import PrivateControls
from .speech import agreement, check_delivery


@asynccontextmanager
async def hud_submission(engine, runtime, store, pcm: bytes | None, speech: dict):
    """The fixture owns the surface. The test daemon owns its engine and in-memory store."""
    settings, trial = engine.settings, runtime.trial
    if (not isinstance(runtime.surface, (PrivateControls, Form)) or engine.runtime is not runtime
            or settings.voice_auto_send or settings.record_trajectory or engine.active):
        raise ValueError("Expected an idle isolated trial with manual submission")
    collect = engine.broadcaster
    app = create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=False)
    publish = engine.broadcaster
    uploads = observe_uploads(app) if settings.voice_input == "whisper" else []
    delivery = speech["hud"] = {"submitted": False}
    finished = asyncio.Event()
    instruction = None
    source = "text" if pcm is None else "voice"

    async def forward(event):
        if event["type"] == "task":
            data = event["data"]
            if (trial.origin is None or delivery["submitted"] or data.get("source") != source
                    or data.get("text") != instruction):
                runtime.stop("runtime")
            else:
                delivery["submitted"] = True
        await collect(event)
        await publish(event)
        if event["type"] == "session_end":
            finished.set()

    engine.broadcaster = forward
    async with isolated_renderer(app) as (page, version):
        delivery["version"] = version
        await page.wait_for_function("rig.toggle && document.querySelector('.pill-input')?.disabled === false")
        draft = page.locator(".pill-input")

        async def submit():
            nonlocal instruction
            if pcm is None:
                instruction = trial.case.prompt
                await draft.fill(instruction)
            else:
                speech["pcm_sha256"] = hashlib.sha256(pcm).hexdigest()
                instruction, measured = await play_into_draft(page, settings.voice_input, pcm, uploads)
                delivery.update(check_delivery(settings.voice_input, measured))
                speech["finals"] = delivery["finals"]
                if delivery["failure"]:
                    trial.stop("transcription")
                    return "error"
            if (not instruction or instruction != instruction.strip() or await draft.input_value() != instruction
                    or await page.evaluate("rig.sent.length || rig.actions.length || rig.events.includes('task')")
                    or engine.active or runtime.abort.is_set()):
                trial.stop("runtime")
                return "error"
            # The final is the only speech instruction. No corrections, retries
            # or approvals. Check the references after the controller stops.
            trial.origin = perf_counter()
            try:
                await draft.press("Enter")
                await finished.wait()
                if not delivery["submitted"] or await page.evaluate("rig.sent") != ["task"]:
                    trial.stop("runtime")
                    return "error"
                return engine.session.status
            finally:
                if pcm is not None and delivery["submitted"]:
                    trial.transcript_exact = instruction == trial.case.prompt
                    trial.asr_check = agreement(trial.case, instruction)

        yield submit
