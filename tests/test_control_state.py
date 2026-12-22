"""Control-level proof is local, identity-bound and distinct from task success."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from openskydive.client.control_state import StateRequest, state_request
from openskydive.client.scope import STEP_ABSTENTION, TaskScope
from openskydive.ui_elements import Control, ControlSnapshot

from controller_fixture import CLICK, DONE, Script, assisted, desktop

REQUESTS = [
    ("Check the Digest box. Do not submit the form.", "CheckBox", "Digest", "Toggle", 1, "toggled"),
    ("取消勾选每周提醒复选框，不要提交表单。", "CheckBox", "每周提醒", "Toggle", 0, "toggled"),
    ("Select Copy 02.md without opening it.", "ListItem", "Copy 02.md", "SelectionItem", 1, "selected"),
    ("请只选中报告.txt，不要打开。", "ListItem", "报告.txt", "SelectionItem", 1, "selected"),
    ("Check the Digest box; Do not submit the form.", "CheckBox", "Digest", "Toggle", 1, "toggled"),
    ("Uncheck Digest, do not submit.", "CheckBox", "Digest", "Toggle", 0, "toggled"),
]


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["original", "duplicate", "keyboard", "other", "revised", "clip", "sent",
                                  "failed", "stale", "interrupted"])
def test_abstention_can_only_offer_the_original_target_before_input(transport, case):
    async def scenario():
        prompt = 'Select "初稿📄.txt" without opening it.'
        if case == "duplicate":
            prompt = "Select Select without opening it."
        if case == "other":
            prompt = "Describe this photo only."
        source = "text" if case == "keyboard" else "voice"
        script = Script([{"type": "ask", "text": STEP_ABSTENTION}])
        async with desktop(transport, script) as (engine, rt):
            result = await asyncio.wait_for(engine.run_task(prompt, source=source), 4)
            assert result["stop_reason"] == "step_abstained"
            error, = [e["data"] for e in result["events"] if e["type"] == "error"]
            if case in {"keyboard", "other"}:
                assert "cause" not in error and "edit_range" not in error
            else:
                assert error["cause"] == "spoken_target"
                if case == "duplicate":
                    assert "edit_range" not in error
                else:
                    start, end = error["edit_range"]
                    assert prompt[start:end] == "初稿📄.txt" and "初稿" not in str(error)
            rt.execute.assert_not_awaited()
            session = engine.session
            if case not in {"keyboard", "other"}:
                assert engine._spoken_target_edit(session).get("cause") == "spoken_target"
            if case == "revised":
                session.revision += 1
            if case == "clip":
                session.spoken = True
            if case == "sent":
                session.scope = replace(session.scope, control_sent=True)
            if case == "failed":
                session.history.append({"action": {"type": "click"}, "ok": False})
            if case == "stale":
                session = replace(session, id="old")
            if case == "interrupted":
                engine._cancel.set()
            if case not in {"original", "duplicate"}:
                assert not engine._spoken_target_edit(session)
    asyncio.run(scenario())


@pytest.mark.parametrize("text,name,desired", [
    ("Uncheck Updates.", "Updates", 0),
    ("Check the Print layout checkbox", "Print layout", 1),
    ("Please check the Notes check box.", "Notes", 1),
    ("请勾选“上线提醒”", "上线提醒", 1),
    ("Select Paint.csv.", "Paint.csv", 1),
    ("Just select Blue Sky.", "Blue Sky", 1),
    ('Select "Green  Light"', "Green  Light", 1),
    ("只选中计划书点TXT。", "计划书点TXT", 1),
    ("Select Report.03.md, without opening it.", "Report.03.md", 1),
    ("Just select Blue Sky; without opening.", "Blue Sky", 1),
    ("Check the Paper trail box，do not submit.", "Paper trail", 1),
    ("Uncheck Daily news；Do NOT submit the form!", "Daily news", 0),
    ("取消勾选每日消息；不要提交。", "每日消息", 0),
    ("勾选每日消息复选框！不要提交表单。", "每日消息", 1),
    ("只选中材料.txt；不要打开。", "材料.txt", 1),
])
def test_parse_single_state_only(text, name, desired):
    goal = state_request(text)
    assert goal and (goal.name, goal.desired) == (name, desired)
    assert name not in repr(goal)
    assert TaskScope().restrict(text).control_goal == goal


@pytest.mark.parametrize("text", [
    "Where is the Digest checkbox?", "Check the weather", "Select all", "Select the next item",
    "Only select A and B", "Select A.txt and open it", "Check One and Two boxes",
    "Uncheck A then click Send", 'Type "Check the Notes box"', "Did you check the Notes box?",
    "Don't uncheck Digest", "Select the second file", "Unchecked Weekly notes.",
    "勾选订阅，然后点保存", "不要勾选通知", "只选中所有文件", "只选中它", "勾选A、B并且提交",
    "Uncheck Updates; submit the form", "Check the Updates box; Do not submit, then click Continue",
    "Select A.txt, without opening it and delete the rest", "Check A, B box; do not submit.",
])
def test_compound_and_readonly_phrases_never_certify_one_state(text):
    assert state_request(text) is None


def test_a_correction_retires_the_old_request_without_allowing_a_second_click():
    from openskydive.actions import Action

    original = TaskScope().restrict("Select Source.txt")
    updated = original.restrict("Select Target.txt")
    assert updated.control_goal.name == "Target.txt"
    assert updated.restrict("Never mind").read_only
    sent = updated.after_dispatch(Action("click", x=50, y=30))
    assert sent.control_sent
    assert sent.restrict("Select Source.txt").read_only


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("task", [
    "Check the Print preview box; Do not submit the form.", "Uncheck Print preview, do not submit.",
    "Select Print.txt, without opening it.", "只选中汇报.txt；不要打开。",
])
def test_voice_clause_disallows_enter_on_a_visual_only_turn(transport, task):
    async def scenario():
        plan = Script([{"type": "key", "keys": "enter"}], [DONE])
        async with desktop(transport, plan, policy="permissive", vision_only=True) as (engine, rt):
            result = await asyncio.wait_for(engine.run_task(task, source="voice"), 5)
            assert result["status"] == "error"
            assert any(e["data"].get("code") == "control_scope" for e in result["events"])
            assert len(plan.requests) == 1
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


def test_toggle_direction_must_agree_even_when_the_control_changed():
    goal = StateRequest("Enabled", "Toggle", 0)
    item = Control((1,), "CheckBox", "Enabled", (0, 0, 10, 10), True, "Toggle", 0)
    assert goal.result(item, "toggled") == "mismatch"
    assert goal.result(replace(item, state=1), "toggled") == "matched"
    assert goal.result(replace(item, state=2), "toggled") == "unknown"
    assert goal.result(replace(item, name="Other"), "toggled") == "unknown"


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["early_done", "passive", "wrong_parent", "missing_point", "late_stop"])
def test_existing_file_row_needs_a_resolvable_name_cell_and_a_real_state(transport, case):
    async def scenario():
        plan = Script([DONE if case == "early_done" else CLICK])
        async with desktop(transport, plan) as (engine, rt):
            controls, item = prepare(engine, rt, REQUESTS[2])
            cell = Control((123, 11), "Edit", item.name, (85, 97, 111, 117), True)
            controls.observe.return_value = replace(controls.observe.return_value, items=(cell, item))
            if case == "missing_point":
                controls.verify.return_value = False
            elif case == "wrong_parent":
                controls.foreground.return_value = (124, 12)
            elif case == "late_stop":
                async def stop(*args, **kwargs):
                    await engine.stop()
                    return True

                controls.verify.side_effect = stop
            result = await asyncio.wait_for(engine.run_task(REQUESTS[2][0]), 5)
            assert len(plan.requests) == 1
            if case == "passive":
                assert result["status"] == "done" and result["control_verification"] == "matched"
                assert controls.verify.await_args_list[0].kwargs["point"] == (93, 103)
                assert controls.verify.await_count >= 2
                rt.execute.assert_awaited_once()
            else:
                assert result["status"] != "done" and result["control_verification"] == "unknown"
                rt.execute.assert_not_awaited()

    asyncio.run(scenario())


def prepare(engine, rt, request, *, native=False):
    text, role, name, pattern, desired, signal = request
    controls = assisted(engine, rt, native=native)
    item = Control((123, 9), role, name, (80, 90, 152, 124), True, pattern, 1 - desired)
    controls.observe.return_value = ControlSnapshot((123, 12), rt.size, (item,))
    controls.read_effect = AsyncMock(return_value=signal)
    return controls, item


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("mode", ["uia", "native", "pixels"])
@pytest.mark.parametrize("task,label", [(REQUESTS[2][0], REQUESTS[2][2]), ("Click Notes", "Notes")])
@pytest.mark.parametrize("fields", [
    {"click_count": 2}, {"click_count": 3}, {"button": "right"}, {"button": "middle"},
])
def test_single_click_envelope_rejects_count_and_button(transport, mode, task, label, fields):
    async def scenario():
        plan = Script([{**CLICK, "label": label, **fields}], [DONE])
        async with desktop(transport, plan, vision_only=mode == "pixels", policy="permissive") as (engine, rt):
            if task == REQUESTS[2][0]:
                controls, _ = prepare(engine, rt, REQUESTS[2], native=mode == "native")
            else:
                controls = assisted(engine, rt, native=mode == "native")
            result = await asyncio.wait_for(engine.run_task(task), 5)
            rt.execute.assert_not_awaited()
            controls.activate.assert_not_awaited()
            assert result["status"] == "error" and len(plan.requests) == 1
            assert not any(e["type"] in {"action", "confirmation_required"} for e in result["events"])

    asyncio.run(scenario())


@pytest.mark.parametrize("button", ["middle", "right"])
def test_virtual_secondary_button_never_falls_through_to_left_click(button):
    from unittest.mock import Mock

    from openskydive.actions import Action
    from openskydive.backends.virtual import VirtualRuntime

    async def scenario():
        rt = VirtualRuntime()
        rt.desktop.click = Mock(side_effect=AssertionError("Unexpected left click"))
        try:
            action = Action("click", x=60, y=130, button=button, click_count=2)
            assert action.describe() == f"{button} click ×2 (60, 130)"
            assert (await rt.execute(action)).ok
            rt.desktop.click.assert_not_called()
        finally:
            rt.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("fields", [{"click_count": 2}, {"button": "right"}, {"button": "middle"}])
def test_general_click_is_never_replaced_by_native_activation(transport, fields):
    async def scenario():
        plan = Script([{**CLICK, **fields}], [DONE])
        async with desktop(transport, plan, policy="permissive") as (engine, rt):
            controls = assisted(engine, rt, native=True)
            await asyncio.wait_for(engine.run_task("Inspect the available menu options"), 5)
            controls.activate.assert_not_awaited()
            rt.execute.assert_awaited_once()
            dispatched = rt.execute.await_args.args[0]
            assert (dispatched.x, dispatched.y) == (CLICK["x"], CLICK["y"])
            assert all(getattr(dispatched, field) == value for field, value in fields.items())

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("request_row", REQUESTS)
@pytest.mark.parametrize("source", ["text", "voice"])
def test_verify_requested_state_once(transport, native, request_row, source):
    async def scenario():
        text, _, name, _, _, signal = request_row
        plan = Script([{**CLICK, "label": name}], [CLICK])
        async with desktop(transport, plan) as (engine, rt):
            controls, item = prepare(engine, rt, request_row, native=native)
            result = await asyncio.wait_for(engine.run_task(text, source=source), 5)
            assert result["status"] == "done", result["events"][-3:]
            assert result["verification"] == "unknown"
            assert result["control_verification"] == "matched"
            assert [e["data"]["reason"] for e in result["events"] if e["type"] == "done"] == ["control_checked"]
            assert len(plan.requests) == 1
            assert rt.execute.await_count == int(not native)
            assert controls.activate.await_count == int(native)
            controls.read_effect.assert_awaited_once_with(controls.observe.return_value, item)
            assert engine.session.history[-1].get("effect") is None
            assert "control_hints" not in plan.requests[0].metadata
            checks = [e["data"] for e in result["events"] if e["type"] == "control_verification"]
            assert checks == [{"step": 1, "status": "matched", "input_sent": True}]
            assert [e["data"]["effect"] for e in result["events"] if e["type"] == "click_effect"] == [signal]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("first", [CLICK, DONE])
@pytest.mark.parametrize("case", ["already", "wrong_name", "partial", "ambiguous", "disabled", "moved",
                                  "unknown", "indeterminate", "wrong_pattern", "stale", "missing"])
def test_no_input_when_the_named_state_is_present_or_unprovable(transport, first, case):
    async def scenario():
        request = REQUESTS[2]
        plan = Script([first], [CLICK])
        async with desktop(transport, plan, policy="permissive") as (engine, rt):
            controls, item = prepare(engine, rt, request)
            if case in {"already", "stale"}:
                item = replace(item, state=1)
            if case == "stale":
                controls.verify.return_value = False
            if case == "wrong_name":
                item = replace(item, name="Copy 2.md")
            elif case == "disabled":
                item = replace(item, enabled=False)
            elif case == "moved":
                item = replace(item, box=(200, 200, 300, 300))
            elif case == "unknown":
                item = replace(item, state=None)
            elif case == "indeterminate":
                item = replace(item, state=2)
            elif case == "wrong_pattern":
                item = replace(item, pattern="Invoke")
            items = (item, replace(item, runtime_id=(1, 2))) if case == "ambiguous" else (item,)
            if case == "missing":
                items = ()
            controls.observe.return_value = replace(controls.observe.return_value, items=items,
                                                    status="partial" if case == "partial" else "ready")
            result = await asyncio.wait_for(engine.run_task(request[0]), 5)
            assert len(plan.requests) == 1
            rt.execute.assert_not_awaited()
            controls.activate.assert_not_awaited()
            controls.read_effect.assert_not_awaited()
            if case == "already":
                controls.verify.assert_awaited_once()
                assert result["status"] == "done" and result["control_verification"] == "matched"
                assert any(e["data"].get("reason") == "control_already_set" for e in result["events"])
            else:
                assert result["status"] == "error"
                assert result["control_verification"] == "unknown"
                assert not any(e["type"] == "done" for e in result["events"])

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["unchanged", "unknown", "wrong_pattern", "stop", "foreground"])
def test_readback_never_replays_or_accepts_late_evidence(transport, case):
    async def scenario():
        plan = Script([{**CLICK, "label": "Digest"}], [CLICK], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls, _ = prepare(engine, rt, REQUESTS[0])

            async def effect(*_):
                if case == "stop":
                    await engine.stop()
                    return "toggled"
                if case == "foreground":
                    controls.foreground.return_value = (123, 20)
                    return "toggled"
                return "selected" if case == "wrong_pattern" else case

            controls.read_effect.side_effect = effect
            result = await asyncio.wait_for(engine.run_task(REQUESTS[0][0]), 5)
            assert len(plan.requests) == 1
            rt.execute.assert_awaited_once()
            assert result["status"] == "stopped"
            assert result["control_verification"] == ("mismatch" if case == "unchanged" else "unknown")
            assert not any(e["type"] == "done" for e in result["events"])

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("proposal", [DONE, CLICK, {"type": "double_click", "x": 80, "y": 100},
                                      {"type": "key", "keys": "enter"}, {"type": "type", "text": "anything"}])
def test_vision_only_never_inspects_controls_opens_files_or_repeats_clicks(transport, proposal):
    async def scenario():
        plan = Script([proposal], [CLICK], [DONE])
        async with desktop(transport, plan, vision_only=True, policy="permissive") as (engine, rt):
            controls, _ = prepare(engine, rt, REQUESTS[2], native=True)
            result = await asyncio.wait_for(engine.run_task(REQUESTS[2][0]), 5)
            assert rt.execute.await_count == int(proposal == CLICK)
            assert result["status"] == "error" and result["control_verification"] == "unknown"
            controls.observe.assert_not_awaited()
            controls.verify.assert_not_awaited()
            controls.activate.assert_not_awaited()
            controls.read_effect.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("request_index", [0, 1, 2, 3])
@pytest.mark.parametrize("interrupt", [False, True])
def test_visual_completion_after_one_desktop_click_needs_proof(transport, request_index, interrupt):
    async def scenario():
        request = REQUESTS[request_index]
        plan = Script([CLICK], [DONE])
        async with desktop(transport, plan, vision_only=True, policy="permissive") as (engine, rt):
            controls, _ = prepare(engine, rt, request, native=True)
            events = []

            async def observe(event):
                events.append(event)
                if interrupt and event["type"] == "model_completion":
                    await engine.stop("takeover")

            engine.broadcaster = observe
            result = await asyncio.wait_for(engine.run_task(request[0]), 5)
            assert len(plan.requests) == 2
            rt.execute.assert_awaited_once()
            assert result["status"] == "stopped" and result["control_verification"] == "unknown"
            assert result["stop_reason"] == ("takeover" if interrupt else "control_state_unknown")
            assert sum(e["type"] == "model_completion" for e in events) == 1
            assert [e["data"]["action"]["type"] for e in events if e["type"] == "action"] == ["click"]
            assert not any(e["type"] == "done" for e in events)
            checks = [e["data"] for e in events if e["type"] == "control_verification"]
            assert len(checks) == int(not interrupt)
            if checks:
                assert checks[0]["status"] == "unknown" and checks[0]["input_sent"]
            for call in (controls.observe, controls.verify, controls.activate, controls.read_effect):
                call.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("answer", ["approve", "decline", "repaint", "takeover", "keyboard"])
def test_unverified_spoken_selection_reviews_actual_name_and_point(transport, answer):
    from PIL import Image

    async def scenario():
        plan = Script([{**CLICK, "label": "Model says verified"}], [DONE])
        async with desktop(transport, plan, vision_only=True, policy="permissive") as (engine, rt):
            controls, _ = prepare(engine, rt, REQUESTS[2], native=True)
            frame = Image.new("RGB", rt.size, "black")
            rt.capture = AsyncMock(side_effect=frame.copy)
            rt.capture_target = AsyncMock(side_effect=frame.copy)
            reviews, responses = [], []

            async def review(event):
                if event["type"] != "confirm_request":
                    return
                data = event["data"]
                reviews.append(data)
                responses.extend([await engine.send_message("好"), engine.resolve_confirmation(True),
                                  engine.resolve_confirmation(True, "older")])
                if answer == "repaint":
                    frame.paste("white", (0, 0, *rt.size))
                if answer == "takeover":
                    await engine.stop("takeover")
                responses.append(engine.resolve_confirmation(answer != "decline", data["request_id"]))

            engine.broadcaster = review
            source = "text" if answer == "keyboard" else "voice"
            result = await asyncio.wait_for(engine.run_task(REQUESTS[2][0], source=source), 5)
            assert len(reviews) == int(answer != "keyboard")
            if reviews:
                question = reviews[0]
                assert question["category"] == "voice_selection"
                point = question["action"]
                assert f'({point["x"]}, {point["y"]})' in question["describe"]
                assert "Copy 02.md" in question["describe"] and "Model says" not in question["describe"]
                assert responses == [False, False, False, answer != "takeover"]
                assert not engine.resolve_confirmation(True, question["request_id"])
            assert rt.execute.await_count == int(answer in {"approve", "keyboard"})
            if answer in {"decline", "takeover"}:
                assert result["status"] == "stopped" and len(plan.requests) == 1
            if answer in {"approve", "keyboard"}:
                assert result["status"] == "stopped" and result["stop_reason"] == "control_state_unknown"
                assert not any(e["type"] == "done" for e in result["events"])
            assert result["control_verification"] == "unknown"
            controls.observe.assert_not_awaited()
            controls.verify.assert_not_awaited()
            controls.activate.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_spoken_selection_in_an_answer_retains_voice_protection(transport):
    async def scenario():
        plan = Script([{"type": "ask", "text": "Which file?"}], [CLICK], [DONE])
        async with desktop(transport, plan, vision_only=True, policy="permissive") as (engine, rt):
            controls, _ = prepare(engine, rt, REQUESTS[2])
            observed = []

            async def reply(event):
                if event["type"] == "ask":
                    observed.append(await engine.send_message(REQUESTS[2][0], source="voice"))
                if event["type"] == "confirm_request":
                    observed.append(event["data"]["category"])
                    engine.resolve_confirmation(False, event["data"]["request_id"])

            engine.broadcaster = reply
            result = await asyncio.wait_for(engine.run_task("Help with files"), 5)
            assert observed == [True, "voice_selection"]
            assert result["status"] == "stopped" and len(plan.requests) == 2
            rt.execute.assert_not_awaited()
            controls.observe.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("source", ["text", "voice"])
@pytest.mark.parametrize("request_row", REQUESTS)
@pytest.mark.parametrize("already", [False, True])
def test_local_native_state_uses_user_goal_and_never_opens_a_model_turn(transport, source, request_row, already):
    async def scenario():
        plan = Script([CLICK], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            engine.settings.local_fast_commands = True
            controls, item = prepare(engine, rt, request_row, native=True)
            engine._open_gateway = AsyncMock(side_effect=AssertionError("Unexpected gateway connection"))
            if already:
                item = replace(item, state=request_row[4])
                controls.observe.return_value = replace(controls.observe.return_value, items=(item,))
            result = await asyncio.wait_for(engine.run_task(request_row[0], source=source), 5)
            engine._open_gateway.assert_not_awaited()
            assert not plan.requests and result["status"] == "done", result["events"][-3:]
            assert result["control_verification"] == "matched" and result["verification"] == "unknown"
            assert engine.session.planner == "l0" and engine.session.first_proposal == ""
            assert not any(e["type"] in {"model_proposal", "model_completion"} for e in result["events"])
            assert [e["data"]["planner"] for e in result["events"] if e["type"] == "observation"] == ["l0"]
            assert [e["data"]["tier"] for e in result["events"] if e["type"] == "tier"] == ["L0"]
            assert controls.activate.await_count == int(not already)
            rt.execute.assert_not_awaited()
            if not already:
                snapshot = controls.observe.return_value
                assert controls.activate.await_args.args[:2] == (snapshot, item)
                assert controls.verify.await_args_list[0].kwargs["point"] == item.center
                controls.read_effect.assert_awaited_once_with(snapshot, item)
            else:
                controls.verify.assert_awaited_once()
                controls.read_effect.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", [
    "partial", "duplicate", "missing", "disabled", "unknown", "wrong_hit", "stopped", "corrected",
    "decline", "revoked", "revoked_worker", "unknown_effect", "unchanged", "uncertain", "late",
])
def test_local_native_state_never_retries_or_substitutes_a_pointer(transport, case):
    from openskydive.backends.base import ActionResult

    async def scenario():
        plan = Script([CLICK], [DONE])
        async with desktop(transport, plan, policy="strict" if case in {"decline", "revoked"} else "balanced") as (engine, rt):
            engine.settings.local_fast_commands = True
            controls, item = prepare(engine, rt, REQUESTS[2], native=True)
            observed = controls.observe.return_value
            engine._open_gateway = AsyncMock(side_effect=AssertionError("Unexpected gateway connection"))
            if case == "partial":
                controls.observe.return_value = replace(observed, status="partial")
            elif case == "duplicate":
                controls.observe.return_value = replace(observed, items=(item, replace(item, runtime_id=(123, 17))))
            elif case == "missing":
                controls.observe.return_value = replace(observed, items=(replace(item, name="Copy 01.md"),))
            elif case == "disabled":
                controls.observe.return_value = replace(observed, items=(replace(item, enabled=False),))
            elif case == "unknown":
                controls.observe.return_value = replace(observed, items=(replace(item, state=None),))
            elif case == "wrong_hit":
                controls.verify.return_value = False
            elif case in {"stopped", "corrected"}:
                async def interrupt(*args):
                    if case == "stopped":
                        await engine.stop()
                    else:
                        await engine.send_message("Select another.txt")
                    return observed

                controls.observe.side_effect = interrupt
            elif case in {"decline", "revoked"}:
                async def answer(event):
                    if event["type"] == "confirm_request":
                        if case == "revoked":
                            engine.settings.windows_uia_actions = False
                        engine.resolve_confirmation(case != "decline", event["data"]["request_id"])

                engine.broadcaster = answer
            elif case in {"revoked_worker", "uncertain"}:
                async def dispatch(_, target, allowed):
                    assert allowed()
                    if case == "revoked_worker":
                        engine.settings.windows_uia_actions = False
                        assert not allowed()
                    return ActionResult(False, "No proof", cancelled=True)

                controls.activate.side_effect = dispatch
            elif case == "late":
                async def late(*args):
                    await engine.stop()
                    return "selected"

                controls.read_effect.side_effect = late
            else:
                controls.read_effect.return_value = "unknown" if case == "unknown_effect" else "unchanged"
            result = await asyncio.wait_for(engine.run_task(REQUESTS[2][0]), 5)
            assert result["status"] in {"error", "stopped"} and result["control_verification"] != "matched"
            assert not any(e["type"] == "done" for e in result["events"])
            if case in {"revoked", "decline"}:
                assert any(e["type"] == "confirm_request" for e in result["events"])
            assert controls.activate.await_count == int(case in {
                "unknown_effect", "unchanged", "revoked_worker", "uncertain", "late",
            })
            assert controls.observe.await_count == 1
            engine._open_gateway.assert_not_awaited()
            assert not plan.requests
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("change", ["local_fast_commands", "windows_uia_actions", "grounding_anchor", "policy",
                                    "vision_only", "takeover_guard", "focus_guard"])
def test_guarded_list_shortcut_rechecks_opt_in_after_pointer_motion(transport, change):
    from openskydive.backends.base import ActionResult

    async def scenario():
        plan = Script([CLICK])
        async with desktop(transport, plan) as (engine, rt):
            controls, item = prepare(engine, rt, REQUESTS[2], native=True)
            engine.settings.local_fast_commands = True
            item = replace(item, pointer_only=True)
            controls.observe.return_value = replace(controls.observe.return_value, items=(item,))
            seen = []

            async def execute(action, *, target_guard, **kwargs):
                assert (action.x, action.y) == item.center
                before = await asyncio.to_thread(target_guard)
                setattr(engine.settings, change, "guide" if change == "policy" else change == "vision_only")
                after = await asyncio.to_thread(target_guard)
                seen.append((before, after))
                return ActionResult(False, "Revoked", cancelled=True)

            rt.execute.side_effect = execute
            result = await asyncio.wait_for(engine.run_task(REQUESTS[2][0]), 5)
            assert seen == [(True, False)] and not plan.requests
            assert result["status"] != "done"
            controls.activate.assert_not_awaited()
            controls.read_effect.assert_not_awaited()
            rt.execute.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("off", ["uia", "l0", "vision", "guide", "assistance"])
def test_local_control_shortcut_is_not_a_default_or_guide_source(transport, off):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan, vision_only=off == "vision",
                           policy="guide" if off == "guide" else "balanced") as (engine, rt):
            controls, _ = prepare(engine, rt, REQUESTS[2], native=off != "uia")
            engine.settings.local_fast_commands = off != "l0"
            engine.settings.grounding_anchor = off != "assistance"
            await asyncio.wait_for(engine.run_task(REQUESTS[2][0]), 5)
            assert len(plan.requests) == 1 and engine.session.planner != "l0"
            rt.execute.assert_not_awaited()
            controls.activate.assert_not_awaited()

    asyncio.run(scenario())
