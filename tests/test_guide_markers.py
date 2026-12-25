"""Verify marker coordinates by hit testing the virtual desktop after execution."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.backends.virtual import APPS, APP_TITLES, VirtualRuntime
from openskydive.client.scope import TaskScope
from openskydive.providers.mock import MockProvider
from openskydive.providers.base import PlanContext, ProviderError, ReadOnlyViolation
from openskydive.providers.openai_compat import (
    OpenAICompatProvider, _decode_inclusive, _decode_normalized, _tool_actions,
)
from openskydive.tiers import TieredProvider, TierPolicy

from controller_fixture import CLICK, DONE, Script, desktop


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("task", ["Write a note: release smoke test", "Open Notes"])
def test_a_guide_request_to_act_cannot_redraw_the_first_click_forever(transport, task):
    async def scenario():
        async with desktop(transport, MockProvider(), policy="guide", max_steps=5) as (engine, rt):
            rt.execute = AsyncMock(wraps=VirtualRuntime.execute.__get__(rt))
            result = await asyncio.wait_for(engine.run_task(task), 4)
            assert result["status"] == "stopped" and result["stop_reason"] == "guide_repeated"
            assert result["verification"] == "unknown" and result["steps"] == 2
            assert not any(e["type"] in ("done", "model_completion") for e in result["events"])
            rt.execute.assert_awaited_once()
            [marker] = rt.desktop.annotations
            assert rt.desktop._hit(marker["x"], marker["y"])[:2] == ("open", "notes")
            assert rt.desktop.active_app is None and rt.desktop.notes_text == ""

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("app", APPS)
@pytest.mark.parametrize("template", ["Point out the {} icon", "请圈出{}图标"])
def test_scripted_icon_guidance_uses_the_named_application(transport, app, template):
    async def scenario():
        async with desktop(transport, MockProvider(), policy="guide") as (engine, rt):
            rt.execute = AsyncMock(wraps=VirtualRuntime.execute.__get__(rt))
            result = await asyncio.wait_for(engine.run_task(template.format(APP_TITLES[app])), 4)
            assert result["status"] == "done" and result["steps"] == 1
            assert result["verification"] == "unknown"
            [marker] = rt.desktop.annotations
            assert rt.desktop._hit(marker["x"], marker["y"])[:2] == ("open", app)
            assert rt.desktop.active_app is None and not rt.desktop.notes_text and not rt.desktop.messages
            rt.execute.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("task", ["Point out the Missing icon", "请圈出不存在的图标"])
def test_unknown_icons_are_not_replaced_with_a_photo_task(transport, task):
    async def scenario():
        async with desktop(transport, MockProvider(), policy="guide") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task(task), 4)
            assert result["status"] != "done" and result["steps"] == 1
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("guard,offset", [(True, 0), (True, 3), (True, 14), (False, 0)])
def test_guide_preserves_distinct_markers_and_blocks_an_oscillating_plan(transport, guard, offset):
    async def scenario():
        model = Script([CLICK], [{**CLICK, "x": 312}], [{**CLICK, "x": CLICK["x"] + offset}], [DONE])
        async with desktop(transport, model, policy="guide", loop_guard=guard) as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Highlight the available icons"), 4)
            duplicate = guard and offset <= 3
            assert result["status"] == ("stopped" if duplicate else "done")
            assert len(model.requests) == (3 if duplicate else 4)
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"] * (2 if duplicate else 3)

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_a_user_correction_can_request_the_marker_again(transport):
    async def scenario():
        model = Script([CLICK], [CLICK], [DONE])
        async with desktop(transport, model, policy="guide") as (engine, rt):
            changed = []

            async def correct(event):
                if event["type"] == "action" and not changed:
                    changed.append(True)
                    await engine.send_message("Highlight both icons again")

            engine.broadcaster = correct
            result = await asyncio.wait_for(engine.run_task("Highlight both icons"), 4)
            assert result["status"] == "done" and engine.session.revision == 1
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate", "annotate"]

    asyncio.run(scenario())



@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("task", ["Point out the Notes and Files icons", "请圈出Notes和Files图标"])
def test_a_multi_target_guide_shows_each_named_app_once(transport, task):
    async def scenario():
        async with desktop(transport, MockProvider(), policy="guide") as (engine, rt):
            rt.execute = AsyncMock(wraps=VirtualRuntime.execute.__get__(rt))
            result = await asyncio.wait_for(engine.run_task(task), 4)
            assert result["status"] == "done" and result["steps"] == 3
            assert [rt.desktop._hit(a["x"], a["y"])[:2] for a in rt.desktop.annotations] == [
                ("open", "notes"), ("open", "files"),
            ]
            assert rt.desktop.active_app is None and rt.execute.await_count == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_guide_instructions_in_a_note_are_still_literal(transport):
    async def scenario():
        async with desktop(transport, MockProvider(), policy="auto") as (engine, rt):
            rt.execute = AsyncMock(wraps=VirtualRuntime.execute.__get__(rt))
            literal = "Point out the Files icon"
            result = await asyncio.wait_for(engine.run_task(f"Write a note: {literal}"), 4)
            assert result["status"] == "done" and rt.desktop.notes_text == literal
            assert not rt.desktop.annotations

    asyncio.run(scenario())


MARK = {"type": "annotate", "shape": "circle", "x": 58, "y": 125, "text": "Notes"}
PRESS = {"type": "click", "x": 58, "y": 125}


def replay(transport, actions, tools, *, policy="guide", task="Write hello in Notes", answer=None):
    """Run the real adapter against a local service that proposes these actions in order."""
    async def scenario():
        bodies = []

        async def chat(request):
            bodies.append(await request.text())
            action = actions[min(len(bodies), len(actions)) - 1]
            if tools:
                call = {"id": f"c{len(bodies)}", "type": "function",
                        "function": {"name": "desktop", "arguments": json.dumps({"steps": [action]})}}
                choice = {"message": {"content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}
            else:
                choice = {"message": {"content": json.dumps({"action": action})}, "finish_reason": "stop"}
            return web.json_response({"choices": [choice]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat)
        async with TestServer(app) as service:
            model = OpenAICompatProvider(model="m", base_url=str(service.make_url("/v1")), api_key="k",
                                         tool_calling=tools, json_format="normalized")
            async with desktop(transport, model, policy=policy, max_steps=8) as (engine, rt):
                running = asyncio.create_task(engine.run_task(task))
                if answer:
                    while engine.state != "waiting_user":
                        await asyncio.sleep(0.01)
                    await engine.send_message(answer)
                result = await asyncio.wait_for(running, 6)
                sent = [call.args[0].type for call in rt.execute.await_args_list]
        return result, sent, bodies
    return asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("tools", [True, False])
def test_saying_yes_in_guide_ends_with_an_explanation_and_no_input(transport, tools):
    ask = {"type": "ask", "text": "Should I proceed with writing anyway?"}
    result, sent, bodies = replay(transport, [MARK, ask, PRESS], tools, answer="yes")
    [error] = [event["data"] for event in result["events"] if event["type"] == "error"]
    assert (result["status"], result["stop_reason"], error["code"]) == ("stopped", "guide_only", "guide_only")
    assert sent == ["annotate"] and len(bodies) == 4


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("tools", [True, False])
def test_a_refused_click_in_guide_gets_one_chance_to_become_a_mark(transport, tools):
    result, sent, bodies = replay(transport, [PRESS, MARK, DONE], tools)
    assert result["status"] == "done" and sent == ["annotate"] and len(bodies) == 3
    assert not [event for event in result["events"] if event["type"] == "error"]


def test_a_request_only_to_look_is_not_blamed_on_the_policy():
    result, sent, _ = replay("direct", [PRESS], False, policy="balanced",
                             task="Do not click anything, describe the screen")
    assert (result["status"], result["stop_reason"], sent) == ("stopped", "read_only_task", [])


def test_every_strict_reply_format_recognizes_input_on_a_read_only_turn():
    def turn(**metadata):
        return PlanContext("Locate", 1, Image.new("RGB", (64, 64)), (64, 64), metadata=metadata)

    raw = json.dumps({"action": PRESS})
    for decode in (_decode_normalized, _decode_inclusive, lambda _, ctx: _tool_actions([PRESS], ctx)):
        with pytest.raises(ReadOnlyViolation):
            decode(raw, turn(read_only=True))
        # Another restriction is not a read-only task, so its refusal stays an error.
        with pytest.raises(ProviderError) as error:
            decode(raw, turn(entry_stage="literal"))
        assert not isinstance(error.value, ReadOnlyViolation)


@pytest.mark.parametrize("mode", ["L1", "auto"])
def test_a_refused_click_is_not_counted_as_a_failed_local_model(mode):
    class Refuses(Script):
        async def stream_raw(self, ctx):
            self.requests.append(ctx)
            raise ReadOnlyViolation()
            yield ""

    async def scenario():
        local, cloud = Refuses(), Refuses()
        tiers = TieredProvider(l2=local, l3=cloud, policy=TierPolicy(mode=mode))
        ctx = PlanContext("Locate", 1, Image.new("RGB", (64, 64)), (64, 64), metadata={"read_only": True})
        with pytest.raises(ReadOnlyViolation):
            async for _ in tiers.stream_raw(ctx):
                pytest.fail("Released a refused action")
        assert tiers.failures == 0 and len(local.requests) + len(cloud.requests) == 1

    asyncio.run(scenario())


def test_guide_tells_the_model_that_a_reply_cannot_unlock_it():
    _, _, bodies = replay("direct", [DONE], False)
    assert "Nothing the user replies can lift this" in bodies[0] and "only action types allowed" in bodies[0]
    assert "Nothing the user replies" not in TaskScope().instructions("")
