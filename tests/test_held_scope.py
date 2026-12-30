"""Reject unreviewed compound input across observations, without a real input device."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from controller_fixture import CLICK, DONE, Script, desktop
from time_limits import HANG_S
from openskydive.actions import Action
from openskydive.backends.virtual import VirtualRuntime


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("first,follow", [
    ({"type": "key_down", "keys": "alt"}, {"type": "key", "keys": "f4"}),
    ({"type": "key_down", "keys": "meta"}, {"type": "key_down", "keys": "r"}),
    ({"type": "key_down", "keys": "ctrl"}, {"type": "type", "text": "v"}),
    ({"type": "key_down", "keys": "shift"}, CLICK),
    ({"type": "key_down", "keys": "x"}, {"type": "key", "keys": "ctrl+x"}),
    ({"type": "mouse_down", "button": "left"}, {"type": "move", "x": 200, "y": 200}),
    ({"type": "mouse_down", "button": "right"}, {"type": "key", "keys": "enter"}),
])
def test_hidden_chord_or_drag_is_rejected_before_new_input(transport, first, follow):
    async def scenario():
        plan = Script([first], [follow], [CLICK], [DONE])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            rt.execute = AsyncMock(wraps=VirtualRuntime.execute.__get__(rt))
            result = await asyncio.wait_for(engine.run_task("Use the canvas"), HANG_S)
            events = result["events"]
            assert any(e["type"] == "error" and e["data"]["code"] == "held_input_conflict"
                       for e in events), [(e["type"], e["data"].get("code")) for e in events]
            assert result["status"] != "done"
            assert not any(e["type"] == "confirm_request" for e in events)
            assert [c.args[0].type for c in rt.execute.await_args_list] == [first["type"]]
            assert not rt._held_mouse and not rt._held_keys
            assert len(plan.requests) == 2
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_explicit_full_chord_is_reviewed_after_release_and_stays_denied(transport):
    async def scenario():
        plan = Script([{"type": "key_down", "keys": "alt"}],
                      [{"type": "key", "keys": "alt+f4"}], [CLICK], [DONE])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            rt.execute = AsyncMock(wraps=VirtualRuntime.execute.__get__(rt))
            seen = []

            async def deny(event):
                if event["type"] == "confirm_request":
                    data = event["data"]
                    seen.append((rt.held_inputs(), data["action"]["keys"]))
                    assert engine.resolve_confirmation(False, data["request_id"])

            engine.broadcaster = deny
            result = await asyncio.wait_for(engine.run_task("Use the canvas"), HANG_S)
            assert result["status"] == "stopped" and result["stop_reason"] == "action_declined"
            assert seen == [(((), False), "alt+f4")]
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["key_down"]
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_hold_added_by_an_event_listener_is_checked_at_dispatch(transport):
    async def scenario():
        plan = Script([{"type": "key", "keys": "f4"}], [DONE])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            async def change(event):
                if event["type"] == "safety" and event["data"]["decision"] == "allow":
                    assert (await VirtualRuntime.execute(rt, Action("key_down", keys="alt"))).ok

            engine.broadcaster = change
            result = await asyncio.wait_for(engine.run_task("Use the canvas"), HANG_S)
            assert any(e["type"] == "error" and e["data"]["code"] == "held_input_conflict"
                       for e in result["events"])
            rt.execute.assert_not_awaited()
            assert rt.held_inputs() == ((), False)
    asyncio.run(scenario())


def test_virtual_partial_release_aliases_and_default_button():
    async def scenario():
        rt = VirtualRuntime()
        try:
            for action in (Action("key_down", keys="ctrl+shift+a"), Action("key_up", keys="a"),
                           Action("key_up", keys="control"), Action("mouse_down")):
                assert (await rt.execute(action)).ok
            assert rt.held_inputs() == (("shift",), True)
            assert (await rt.execute(Action("mouse_up"))).ok
            assert rt.held_inputs() == (("shift",), False)
            assert (await rt.execute(Action("key_up"))).ok
            assert rt.held_inputs() == ((), False)
        finally:
            rt.close()
    asyncio.run(scenario())
