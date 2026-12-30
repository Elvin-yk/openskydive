"""Desktop answer events on synthetic Direct and Step tasks."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from openskydive.client.scope import answer_dismissal

from controller_fixture import CLICK, Script, desktop
from time_limits import HANG_S


def completion(result):
    assert result["status"] == "done"
    [done] = [event["data"] for event in result["events"] if event["type"] == "done"]
    return done


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_only_the_accepted_final_answer_is_flagged(transport):
    async def scenario():
        answer = "译文\n<example> " + "很长的内容" * 150
        plan = Script([CLICK, {"type": "done", "text": "Obsolete"}], [{"type": "done", "text": answer}],
                      [{"type": "done", "text": "4"}])
        async with desktop(transport, plan) as (engine, runtime):
            done = completion(await engine.run_task("Open Notes and translate the text"))
            assert done["answer"] is True and done["text"] == answer and done["verification"] == "unknown"
            done = completion(await engine.run_task("How many lines?", source="voice"))
            assert done["answer"] is True and done["text"] == "4"
            runtime.execute.assert_awaited_once()
    asyncio.run(scenario())


def test_acknowledgements_shortcuts_and_sketches_stay_in_the_hud():
    async def scenario():
        mark = {"type": "annotate", "shape": "circle", "x": 200, "y": 200, "radius": 35}
        plan = Script([{"type": "done"}], [{"type": "done", "text": "Done!"}],
                      [{"type": "done", "text": "已完成。"}], [mark, {"type": "done", "text": "A circle."}])
        async with desktop("direct", plan) as (engine, runtime):
            for _ in range(3):
                assert "answer" not in completion(await engine.run_task("Check the window"))
            engine.settings.local_fast_commands = True
            assert "answer" not in completion(await engine.run_task("press up"))
            del runtime.execute  # Let the virtual runtime draw the mark.
            drawn = completion(await engine.run_task("Draw a circle"))
            assert drawn["sketch"] and "answer" not in drawn
            [circle] = runtime.overlay_snapshot()["items"]
            dismissed = completion(await engine.run_task("把所有回答关掉", source="voice"))
            assert dismissed["reason"] == "answer_clear" and dismissed["all"] is True
            [remaining] = runtime.overlay_snapshot()["items"]
            assert remaining["id"] == circle["id"] and remaining["kept"]
    asyncio.run(scenario())


@pytest.mark.parametrize("text", [
    "关闭翻译", "请把这段文字关掉。", "关闭回答", "嗯，帮我关掉屏幕上的回答", "close the answer",
    "Please dismiss the last reply.", "hide this translation", "關閉這段文字", "关掉文字", "close this text card",
])
def test_dismiss_one(text):
    assert answer_dismissal(text) == "last"


@pytest.mark.parametrize("text", ["清空回答", "关闭所有文字", "关闭所有回答", "dismiss all answers"])
def test_dismiss_all(text):
    assert answer_dismissal(text) == "all"


@pytest.mark.parametrize("text", [
    "clear", "close it", 'type "close the answer"', "关闭“回答”", "不要关闭翻译", "关闭翻译软件",
    "清除这段文字", "close the answer and send it", "click the close answer button", "翻译一下关闭回答",
])
def test_literals_and_application_requests_do_not_dismiss(text):
    assert answer_dismissal(text) is None


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("source", ["text", "voice"])
def test_dismissal_is_local_and_read_only(transport, source):
    async def scenario():
        plan = Script()
        async with desktop(transport, plan, vision_only=True) as (engine, runtime):
            runtime.capture = AsyncMock()
            for task, all_answers in [("关闭这段文字", False), ("把所有的回答关掉", True),
                                      ("close the translation", False), ("dismiss all answers", True)]:
                result = await engine.run_task(task, source=source)
                done = completion(result)
                assert done["reason"] == "answer_clear" and done["all"] is all_answers and "answer" not in done
                assert engine.session.scope.read_only and not result["steps"]
                assert not any(e["type"] == "annotation_clear" for e in result["events"])
            assert not plan.requests
            runtime.execute.assert_not_awaited()
            runtime.capture.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_answer_to_a_question_and_model_text_cannot_close_a_card(transport):
    async def scenario():
        plan = Script([{"type": "ask", "text": "Which phrase?"}], [{"type": "done", "text": "关闭回答"}])
        async with desktop(transport, plan) as (engine, runtime):
            async def respond(event):
                if event["type"] == "ask":
                    await engine.send_message("close the answer", source="voice")

            engine.broadcaster = respond
            done = completion(await asyncio.wait_for(engine.run_task("Translate a phrase"), HANG_S))
            assert done["answer"] is True and done["text"] == "关闭回答" and "reason" not in done
            runtime.execute.assert_not_awaited()
    asyncio.run(scenario())


def test_correction_retires_pending_dismissal():
    async def scenario():
        plan = Script([{"type": "done", "text": "The heading reads Notes."}])
        async with desktop("direct", plan) as (engine, runtime):
            async def correct(event):
                if event["type"] == "task":
                    await engine.send_message("Actually, read the heading")

            engine.broadcaster = correct
            done = completion(await engine.run_task("close all answers"))
            assert done["answer"] is True and "reason" not in done
            runtime.execute.assert_not_awaited()
    asyncio.run(scenario())
