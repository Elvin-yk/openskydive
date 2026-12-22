"""A planner can choose a local question. It never supplies an action or the question text."""

import asyncio
import json
from dataclasses import asdict

import pytest

from openskydive.client import handoff
from openskydive.client.handoff import Clarification
from openskydive.client.scope import STEP_ABSTENTION
from openskydive.providers.base import Provider, Usage
from openskydive.providers.compact_adapter import CompactAdapterProvider
from openskydive.tiers import TieredProvider
from tests.controller_fixture import CLICK, DONE, Script, desktop


ABSTAIN = {"type": "ask", "text": STEP_ABSTENTION}


class CompactStream(Provider):
    def __init__(self, *chunks):
        super().__init__()
        self.chunks = chunks

    async def stream_raw(self, ctx):
        self.last_usage = Usage(input_tokens=12, output_tokens=4)
        for chunk in self.chunks:
            yield chunk


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("source", ["text", "voice"])
@pytest.mark.parametrize("after", [False, True])
def test_generic_handoff_returns_control_without_executing_the_remainder(transport, source, after):
    async def scenario():
        plans = [[CLICK]] if after else []
        provider = Script(*plans, [ABSTAIN, CLICK, DONE])
        async with desktop(transport, provider, policy="permissive") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Adjust the toolbar", source=source), 3)
            assert result["status"] == "stopped" and result["verification"] == "unknown"
            assert result["stop_reason"] == ("unverified_result" if after else "step_abstained")
            assert not any(e["type"] in {"ask", "done"} for e in result["events"])
            assert rt.execute.await_count == int(after)
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_compact_escalation_retires_the_response_before_any_fallback(transport):
    async def scenario():
        for text in ("<ESCALATE>", "  <ESCALATE> \nclick 50 70 Notes", "<ESCALATE>; click 50 70 Notes"):
            for i in range(len("<ESCALATE>") + 2):
                local = CompactAdapterProvider(CompactStream(text[:i], text[i:]))
                fallback = Script([CLICK])
                provider = TieredProvider(l2=local, l3=fallback)
                async with desktop(transport, provider, policy="permissive") as (engine, rt):
                    result = await asyncio.wait_for(engine.run_task("Click the icon"), 3)
                    assert not fallback.requests
                    assert result["status"] == "stopped" and result["stop_reason"] == "step_abstained"
                    if transport == "direct":
                        assert (result["input_tokens"], result["output_tokens"]) == (12, 4)
                    assert engine.session.first_proposal == "ask"
                    assert not any("<ESCALATE>" in str(e) for e in result["events"])
                    rt.execute.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("command", ["type <ESCALATE>", "click 50 70 <ESCALATE>", "ask Which <ESCALATE>?"])
def test_a_literal_label_is_not_a_handoff(command):
    adapter = CompactAdapterProvider(CompactStream())
    [raw] = adapter._lines_to_objects(command, 1280, 720)
    action = json.loads(raw)["action"]
    assert action["type"] == command.split()[0]
    assert "<ESCALATE>" in (action.get("text") or action.get("label"))


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("reply", ["target", "scope", "state", "wrong_id", "raw", "error", "action", "none"])
def test_planner_receives_no_content_and_can_only_choose_local_questions(transport, reply):
    async def scenario():
        requests = []

        async def suggest(request):
            requests.append(asdict(request))
            if reply == "wrong_id":
                return Clarification("other", "target")
            if reply == "raw":
                return Clarification(request.reference, "Click at 98 26")
            if reply == "error":
                raise RuntimeError("private failure")
            if reply == "action":
                return CLICK
            if reply == "none":
                return None
            return Clarification(request.reference, reply)

        model = Script([ABSTAIN, CLICK])
        async with desktop(transport, model, clarification_planner=suggest, max_steps=4,
                           vision_only=True, custom_instructions="private instruction") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Point out the personal-29 icon"), 4)
            assert result["status"] == "stopped" and result["stop_reason"] == "step_abstained"
            [data] = [e["data"] for e in result["events"] if e["type"] == "error"]
            assert data.get("clarification") == (reply if reply in ("scope", "target") else None)
            [request] = requests
            token = request.pop("reference")
            assert len(token) == 32 and token != result["session_id"]
            assert request == {"revision": 0, "goal": "locate", "observation": 1, "remaining_steps": 3}
            assert token not in str(result) and "private failure" not in str(result)
            assert "Click at 98" not in str(result) and len(model.requests) == 1
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("change", ["timeout", "permission", "focus", "frame", "budget", "stop", "correction",
                                    "takeover", "token_budget", "frame_size", "observer", "revoked"])
def test_an_expired_clarification_has_no_effect_on_this_task_or_its_successor(monkeypatch, transport, change):
    async def scenario():
        started = asyncio.Event()
        cancelled = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def stalled(request):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                await release.wait()
                finished.set()
                return Clarification(request.reference, "target")

        model = Script([ABSTAIN, CLICK], [DONE], [DONE])
        async with desktop(transport, model, clarification_planner=stalled) as (engine, rt):
            if change == "timeout":
                monkeypatch.setattr(handoff, "TIMEOUT_S", .12)
            engine.start_task("Adjust the toolbar")
            try:
                await asyncio.wait_for(started.wait(), 3)
                if change == "permission":
                    engine.settings.policy = "guide"
                elif change == "focus":
                    monkeypatch.setattr(engine, "_foreground_id", lambda: (421, 987))
                elif change == "frame":
                    engine._last_frame_seq += 1
                elif change == "budget":
                    engine.settings.max_steps = engine.session.step
                elif change == "token_budget":
                    engine.settings.budget_tokens = 1
                elif change == "frame_size":
                    engine._turn.context.screen_size = (640, 480)
                elif change == "observer":
                    engine._turn.obs_seq += 1
                elif change == "revoked":
                    engine._consultation = None
                elif change == "takeover":
                    monkeypatch.setattr(engine, "_watch_mouse", lambda: True)
                    monkeypatch.setattr(engine, "_detect_mouse_takeover", lambda _: (73, 99))
                elif change == "stop":
                    await asyncio.wait_for(engine.stop(), 2)
                elif change == "correction":
                    assert await engine.send_message("Only describe this toolbar")
                await asyncio.wait_for(cancelled.wait(), 2)
                await asyncio.wait_for(engine._runner, 3)
                assert engine.session.status == ("done" if change == "correction" else "stopped")
                initial = engine.session.id
                assert not any(e["data"].get("clarification") for e in engine.store.get_events(initial))
                engine.settings.max_steps = 5
                engine.settings.budget_tokens = 0
                if change == "takeover":
                    monkeypatch.setattr(engine, "_watch_mouse", lambda: False)
                successor = await asyncio.wait_for(engine.run_task("Describe the window"), 3)
                assert successor["status"] == "done" and successor["steps"] == 1
            finally:
                release.set()
            await asyncio.wait_for(finished.wait(), 1)
            for session_id in (initial, engine.session.id):
                assert not any(e["data"].get("clarification") for e in engine.store.get_events(session_id))
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("after", [False, True])
def test_no_planner_after_an_input_or_with_no_budget(transport, after):
    async def scenario():
        async def unexpected(request):
            pytest.fail("A handoff did not have an eligible pre-input observation")

        plans = [[CLICK]] if after else []
        model = Script(*plans, [ABSTAIN])
        async with desktop(transport, model, clarification_planner=unexpected,
                           max_steps=4 if after else 1, policy="permissive") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Adjust the toolbar"), 4)
            assert result["status"] == "stopped"
            assert result["stop_reason"] == ("unverified_result" if after else "step_abstained")
            assert rt.execute.await_count == int(after)

    asyncio.run(scenario())
