"""A user must never inherit a modifier or mouse button from a previous task."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from openskydive.actions import Action
from openskydive.backends.virtual import VirtualRuntime

from controller_fixture import DONE, Script, desktop
from time_limits import HANG_S


async def hold(rt):
    for action in (Action("key_down", keys="shift"), Action("mouse_down", button="left")):
        assert (await VirtualRuntime.execute(rt, action)).ok
    assert rt._held_keys and rt._held_mouse


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("boundary", ["finish", "error", "stop", "edit", "pause", "ask", "confirm", "cancel"])
def test_no_held_input_survives_an_ownership_boundary(transport, boundary):
    async def scenario():
        async with desktop(transport, Script([DONE])) as (engine, rt):
            seen = []
            released = []

            async def listen(event):
                kind = event["type"]
                state = event["data"].get("state")
                if state in {"waiting_confirmation", "paused", "waiting_user"} or kind in {
                        "stop_requested", "user_message"}:
                    seen.append(state or kind)
                    released.append(not rt._held_keys and not rt._held_mouse)
                    if state:
                        await engine.stop()

            async def run(session):
                await hold(rt)
                if boundary in {"finish", "error"}:
                    return "done" if boundary == "finish" else "error"
                if boundary == "stop":
                    await engine.stop()
                elif boundary == "cancel":
                    raise asyncio.CancelledError
                elif boundary == "edit":
                    await engine.send_message("Only describe the icons")
                elif boundary == "ask":
                    await engine._ask_user(session, "Which icon?")
                elif boundary == "confirm":
                    await engine._wait_for_confirmation(session, {"reason": "Needs review"})
                elif boundary == "pause":
                    await engine._wait_for_mouse_idle(session, (4, 8))
                return "stopped"

            engine._run_turns = run
            engine.broadcaster = listen
            result = await asyncio.wait_for(engine.run_task("Work with a document"), HANG_S)
            assert result["status"] == {"finish": "done", "error": "error"}.get(boundary, "stopped")
            if boundary not in {"finish", "error", "cancel"}:
                assert seen and all(released)
            assert not rt._held_keys and not rt._held_mouse
            rt.execute.assert_not_awaited()  # No model action or overlay mutation for cleanup.
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_unreleased_input_prevents_a_done_event(transport):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan) as (engine, rt):
            real_release = rt.release_inputs

            async def release():
                if plan.requests:
                    raise OSError("Could not release")
                await real_release()

            rt.release_inputs = release
            result = await asyncio.wait_for(engine.run_task("Describe this window"), HANG_S)
            assert result["status"] == "error"
            assert result["stop_reason"] == "input_release_failed"
            assert not any(e["type"] == "done" for e in result["events"])
    asyncio.run(scenario())


def test_failed_release_blocks_another_task_before_inference():
    async def scenario():
        plan = Script([DONE])
        async with desktop("direct", plan) as (engine, rt):
            await hold(rt)
            resume = rt.release_inputs
            rt.release_inputs = AsyncMock(side_effect=OSError("secret provider diagnostic"))
            result = await asyncio.wait_for(engine.run_task("Describe this window"), HANG_S)
            assert not plan.requests
            assert result["status"] == "error" and result["stop_reason"] == "input_release_failed"
            errors = [e["data"] for e in result["events"] if e["type"] == "error"]
            assert [e["code"] for e in errors] == ["input_release_failed"]
            assert "secret" not in str(errors)
            rt.release_inputs = resume
            result = await asyncio.wait_for(engine.run_task("Describe this window"), HANG_S)
            assert result["status"] == "done"
            assert not rt._held_keys and not rt._held_mouse
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_adjacent_observations_in_one_task_keep_a_matched_hold(transport):
    async def scenario():
        async with desktop(transport, Script([DONE])) as (engine, rt):
            async def run(session):
                await hold(rt)
                await rt.capture()
                assert rt._held_mouse == ["left"] and rt._held_keys == ["shift"]
                for action in (Action("key_up", keys="shift"), Action("mouse_up", button="left")):
                    assert (await VirtualRuntime.execute(rt, action)).ok
                return "done"
            engine._run_turns = run
            result = await asyncio.wait_for(engine.run_task("Work with a document"), HANG_S)
            assert result["status"] == "done"
            assert not rt._held_keys and not rt._held_mouse
    asyncio.run(scenario())
