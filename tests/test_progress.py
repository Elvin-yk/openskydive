"""Evidence and handoff in the shared controller. All input stays in memory."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from openskydive.backends.base import ActionResult
from openskydive.client.progress import PointerProgress

from controller_fixture import CLICK, DONE, Script, desktop


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("proposal", [
    CLICK,
    {"type": "type", "text": "one field"},
    {"type": "key", "keys": "enter"},
    {"type": "key", "keys": "delete"},
    {"type": "key", "keys": "ctrl+v"},
])
@pytest.mark.parametrize("fault", ["timeout", "receipt", "cancel"])
def test_ambiguous_model_input_cannot_be_replanned_or_completed(transport, proposal, fault):
    async def scenario():
        plan = Script([proposal], [proposal], [DONE])
        async with desktop(transport, plan, policy="permissive", loop_guard=False) as (engine, rt):
            rt.mode = "real"

            async def approve(event):
                if event["type"] == "confirm_request":
                    assert engine.resolve_confirmation(True, event["data"]["request_id"])

            engine.broadcaster = approve
            if fault == "timeout":
                rt.execute.side_effect = TimeoutError("receipt lost")
            else:
                rt.execute.return_value = ActionResult(False, "receipt lost", cancelled=fault == "cancel")
            result = await asyncio.wait_for(engine.run_task("Update the current view"), 4)
            assert result["status"] in {"error", "stopped"}
            assert len(plan.requests) == 1
            rt.execute.assert_awaited_once()
            assert not any(e["type"] == "done" for e in result["events"])
            if fault != "cancel":
                assert any(e["data"].get("code") in {"input_uncertain", "click_uncertain"} for e in result["events"])

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("change", ["none", "tiny", "correction", "stop", "disabled", "wait"])
def test_pointer_stall_hands_off_before_a_third_attempt(transport, change):
    async def scenario():
        second = {**CLICK, "x": 300}
        last = {"type": "type", "text": "unsafe third action"}
        replies = [[CLICK], [second]]
        if change == "wait":
            replies.insert(1, [{"type": "wait", "duration_ms": 10}])
        stalled = change in {"none", "wait"}
        plan = Script(*replies, [last if stalled else DONE])
        async with desktop(transport, plan, policy="permissive", loop_guard=change != "disabled") as (engine, rt):
            engine.settings.ui_settle = True
            rt.mode = "real"
            frame = Image.new("RGB", rt.size, "white")
            rt.capture = AsyncMock(side_effect=frame.copy)
            settlements = []

            async def act(action, **kwargs):
                if change == "tiny" and rt.execute.await_count == 2:
                    # Less than a thousandth of the screen, but a real change at the point.
                    frame.paste("black", (289, 92, 311, 114))
                return ActionResult()

            async def observe(event):
                if event["type"] != "ui_settle":
                    return
                settlements.append(event["data"]["screen_changed"])
                if len(settlements) == 1 and change == "correction":
                    await engine.send_message("Try the other control")
                if len(settlements) == 2 and change == "stop":
                    await engine.stop()

            rt.execute.side_effect = act
            engine.broadcaster = observe
            result = await asyncio.wait_for(engine.run_task("Adjust the toolbar"), 5)
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["click", "click"]
            if stalled:
                assert result["status"] == "stopped" and result["stop_reason"] == "no_progress"
                assert len(plan.requests) == len(replies)
                assert not any(e["type"] == "done" for e in result["events"])
            elif change == "stop":
                assert result["status"] == "stopped" and result["stop_reason"] == "user"
            else:
                assert result["status"] == "done"
                if change == "tiny":
                    assert settlements == [False, True]

    asyncio.run(scenario())


def test_pointer_evidence_is_one_per_step_local_and_monotonic():
    guard = PointerProgress()
    guard.observe(0, 1, "click", False)
    guard.observe(0, 1, "click", False)
    assert not guard.stalled(0)
    guard.observe(0, 2, "click", False, "selected")
    guard.observe(0, 3, "click", False)
    assert not guard.stalled(0)
    guard.observe(0, 4, "click", True, "control_unchanged")
    assert guard.stalled(0)
    assert not guard.stalled(1)
    guard.observe(1, 5, "click", False)
    guard.observe(0, 6, "click", False)
    assert not guard.stalled(1)
    guard.observe(1, 6, "click", None)
    guard.observe(1, 7, "drag", False)
    assert not guard.stalled(1)
    guard.observe(1, 8, "key", False)
    guard.observe(1, 9, "scroll", False)
    assert not guard.stalled(1)


@pytest.mark.parametrize(("transport", "stream"), [("direct", False), ("direct", True), ("gateway", True)])
@pytest.mark.parametrize("case", ["reject", "block"])
def test_denial_prevents_new_proposals_and_false_completion(transport, stream, case):
    async def scenario():
        first = ({"type": "key", "keys": "alt+f4"} if case == "reject"
                 else {"type": "type", "text": "rm -rf /"})
        plan = Script([first, CLICK], [CLICK], [DONE])
        async with desktop(transport, plan, policy="balanced", stream_actions=stream) as (engine, rt):
            async def reject(event):
                if event["type"] == "confirm_request":
                    assert case == "reject"
                    assert engine.resolve_confirmation(False, event["data"]["request_id"])

            engine.broadcaster = reject
            result = await asyncio.wait_for(engine.run_task("Update the current view"), 5)
            rt.execute.assert_not_awaited()
            assert result["status"] == "stopped" and len(plan.requests) == 1
            expected = "action_declined" if case == "reject" else "safety_blocked"
            assert engine.stop_reason == expected
            assert not any(e["type"] in {"done", "model_completion"} for e in result["events"])
            actions = [e["data"] for e in result["events"] if e["type"] == "action"]
            assert len(actions) == 1 and not actions[0]["ok"]
            assert actions[0]["denied" if case == "reject" else "blocked"]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("interrupt", ["stop", "correction"])
def test_stale_question_cannot_follow_an_interrupted_waiting_state(transport, interrupt):
    async def scenario():
        plan = Script([{"type": "ask", "text": "Obsolete question?"}], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            async def change(event):
                if event["type"] == "state" and event["data"]["state"] == "waiting_user":
                    if interrupt == "stop":
                        await engine.stop()
                    else:
                        assert await engine.send_message("Just explain the current view.")

            engine.broadcaster = change
            result = await asyncio.wait_for(engine.run_task("Update the current view"), 5)
            assert any(e["type"] == "state" and e["data"]["state"] == "waiting_user" for e in result["events"])
            assert not any(e["type"] == "ask" for e in result["events"])
            assert result["status"] == ("stopped" if interrupt == "stop" else "done")
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


def test_declining_a_local_shortcut_cannot_report_success_or_fall_through():
    async def scenario():
        plan = Script([DONE])
        async with desktop("direct", plan, policy="strict", vision_only=False) as (engine, rt):
            engine.settings.local_fast_commands = True

            async def reject(event):
                if event["type"] == "confirm_request":
                    assert engine.resolve_confirmation(False, event["data"]["request_id"])

            engine.broadcaster = reject
            result = await asyncio.wait_for(engine.run_task("Press Tab"), 4)
            assert result["status"] == "stopped" and not plan.requests
            assert engine.stop_reason == "action_declined"
            rt.execute.assert_not_awaited()
            assert not any(e["type"] == "done" for e in result["events"])

    asyncio.run(scenario())
