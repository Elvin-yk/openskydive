"""A planner can choose a local question. It never supplies an action or the question text."""

import asyncio
import json

import pytest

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
