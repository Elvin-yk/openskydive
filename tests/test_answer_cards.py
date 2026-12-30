"""Desktop answer events on synthetic Direct and Step tasks."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from openskydive.client.scope import answer_dismissal, requests_text_answer

from controller_fixture import CLICK, Script, desktop
from time_limits import HANG_S


def completion(result):
    assert result["status"] == "done"
    [done] = [event["data"] for event in result["events"] if event["type"] == "done"]
    return done


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("source", ["text", "voice"])
def test_descriptive_action_receipts_do_not_create_answers(transport, source):
    async def scenario():
        cases = [
            ("帮我打开记事本", {"type": "open_app", "text": "notepad"}, "已打开记事本，可以开始编辑。"),
            ("点击查看详情", CLICK, "详情页显示了今天的全部订单。"),
            ("Press Enter", {"type": "key", "keys": "enter"}, "I pressed Enter to confirm."),
            ("打开翻译软件", None, "翻译软件已经在前台了。"),
        ]
        steps = []
        for _, action, receipt in cases:
            if action:
                steps.append([action])
            steps.append([{"type": "done", "text": receipt}])
        async with desktop(transport, Script(*steps)) as (engine, runtime):
            for task, _, receipt in cases:
                done = completion(await engine.run_task(task, source=source))
                assert "answer" not in done and done["text"] == receipt
            assert runtime.execute.await_count == 3

    asyncio.run(scenario())


@pytest.mark.parametrize("task", [
    "帮我打开计算器", "点击查看", "选择总结按钮", "按一下回车键", "打开翻译软件", "双击工作总结.docx",
    "输入“帮我翻译这段英文”", "在记事本里输入：总结一下", "你能打开浏览器吗？", "不用总结，只打开文件",
    "点击翻译按钮", "点一下查看详情", "向下滚动", "画个太阳", "打开窗口", "翻到下一页",
    "用中文输入这段话", "不要再总结了", "把翻译软件打开", "把计算器打开", "请按几个回车",
    "在搜索框输入什么是人工智能",
    "Open the translation app", "Click the Translate button", "Press Enter", 'Type "What is this?"',
    "Could you open Notes?", "Click on Summary", "Select all and copy", "Open the file without summarizing",
])
def test_action_labels_and_literals_are_not_text_requests(task):
    assert not requests_text_answer(task)


@pytest.mark.parametrize("task", [
    "帮我翻译一下", "把这段英文译成中文", "请查看屏幕上的报错", "帮我看看这个页面", "总结一下",
    "打开这份文件，然后总结要点", "先点进去再帮我翻译", "打开文档并查看标题", "告诉我这段话的意思",
    "这是什么意思？", "为什么会报错", "一共有多少条记录", "比较这两列数据", "提取图片里的文字",
    "請幫我翻譯這段話", "分析这段代码", "帮我把这段话润色一下", "计算一下总价",
    "Translate this paragraph", "Open Notes and translate the text", "Click the link, then summarize it",
    "Could you explain this?", "What is on the screen?", "How many lines?", "Read the heading",
    "Give me a summary of this document", "Compare the two columns", "Polish this paragraph",
    "帮我看一看这段代码", "用中文回答这个问题", "Check the status of the deployment",
    "帮忙查看这段报错", "这段话帮我翻译一下", "打开文档后总结一下内容", "帮我把这段话转成英文",
    "Open the file. Summarize it.",
])
def test_information_requests_and_mixed_tasks_want_text(task):
    assert requests_text_answer(task)


@pytest.mark.parametrize("original, correction, answer", [
    ("打开浏览器", "改成总结这个网页", True),
    ("总结这个网页", "不对，只打开浏览器", False),
])
def test_revised_instruction_controls_whether_text_is_pinned(original, correction, answer):
    async def scenario():
        async with desktop("direct", Script([{"type": "done", "text": "This page is open."}])) as (engine, _):
            async def correct(event):
                if event["type"] == "task":
                    assert await engine.send_message(correction)

            engine.broadcaster = correct
            done = completion(await engine.run_task(original))
            assert bool(done.get("answer")) == answer

    asyncio.run(scenario())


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
