"""Verify marker coordinates by hit testing the virtual desktop after execution."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from openskydive.backends.virtual import APPS, APP_TITLES, VirtualRuntime
from openskydive.providers.mock import MockProvider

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
