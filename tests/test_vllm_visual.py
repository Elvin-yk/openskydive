"""Local HTTP contract for the Holo visual worker. No weights or devices required."""

from __future__ import annotations

import asyncio
import io

import pytest
from aiohttp import web
from PIL import Image

from openskydive.cli import _run_gateway, build_parser
from openskydive.config import DIRECT_PROVIDERS, Settings
from openskydive.gateway import build_default_registry
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.gateway.continuous import ContinuousInput
from openskydive.gateway.vllm_visual import HoloVllmAdapter
from openskydive.holo_grounding import location_prompt
from openskydive.protocol import FramePacket, ProtocolError

from vllm_fixture import MODEL, completion, engine


def frame(seq=1, color="white"):
    buf = io.BytesIO()
    Image.new("RGB", (96, 60), color).save(buf, "PNG")
    return FramePacket("s", seq, seq, "image/png", 96, 60, 96, 60, buf.getvalue())


async def turn(session, image, **kwargs):
    req = TurnRequest("s", "t", image.frame_seq, 1, image, **kwargs)
    return [event async for event in session.infer(req)]


@pytest.mark.parametrize("provider", ["sglang", "vllm"])
@pytest.mark.parametrize("marker", [True, False])
def test_holo_hints_only_appear_in_the_pinned_policy_and_location_requests(provider, marker):
    async def scenario():
        responses = ['{"x":999,"y":0}'] if marker else ["Click: Print", '{"x":999,"y":0}']
        async with engine(*responses, *responses, provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="Mark Print" if marker else "Click Print"))
            try:
                hints = {"control_hints": [["Button", "Print page", 999, 0]], "control_feedback": "distance"}
                for i, meta in enumerate([hints, {}], 1):
                    events = await turn(session, frame(i), metadata=meta)
                    assert events[0].data["action"]["type"] == ("annotate" if marker else "click")
                    assert len(calls) == i * len(responses)
                    for call in calls[-len(responses):]:
                        message, = call["messages"]
                        prompt = message["content"][1]["text"]
                        assert message["role"] == "user"
                        assert ('"Print page",999,0]' in prompt) == (i == 1)
                        assert ("No input was sent" in prompt) == (i == 1)
            finally:
                await session.close()

    asyncio.run(scenario())


def test_explicit_visual_route_and_native_rejection():
    assert "vllm" not in DIRECT_PROVIDERS
    registry = build_default_registry(Settings(provider="vllm", l2_base_url="http://127.0.0.1:1111/v1"))
    visual, = registry.resolve(mode="realtime", profile="continuous")
    assert registry.resolve(mode="step", profile="step") == [visual]
    assert visual.model == MODEL and visual.url == "http://127.0.0.1:8000/v1"
    caps = visual.capabilities()
    assert caps.live_vision and not caps.incremental_audio and caps.max_frame_width == 1920
    for mode, profile in [("step", "step"), ("realtime", "continuous")]:
        assert not registry.resolve(mode=mode, profile=profile, requirements={"audio": True})
    for url in ("https://example.com/v1", "http://127.0.0.1:8@remote/v1", "http://127.0.0.1:8000/v1?key=1",
                "http://127.0.0.1:70000/v1", "http://localhost:8000/v1"):
        with pytest.raises(ValueError):
            HoloVllmAdapter(url, MODEL)


def test_holo_sglang_is_explicit_visual_only_and_never_uses_a_fallback(monkeypatch):
    settings = Settings(provider="sglang")
    monkeypatch.setenv("OPENSKYDIVE_SGLANG_FORMAT", "compact")
    assert not build_default_registry(settings).resolve(mode="realtime", profile="continuous")
    monkeypatch.setenv("OPENSKYDIVE_SGLANG_FALLBACK_BASE_URL", "https://unused.invalid/v1")
    registry = build_default_registry(settings, sglang_format="holo", include_mock_fallback=True)
    adapter, = registry.adapters
    assert adapter.route == "sglang-holo" and adapter.model == MODEL
    assert adapter.url == "http://127.0.0.1:30000/v1"
    assert registry.resolve(mode="realtime", profile="continuous") == [adapter]
    assert not registry.resolve(mode="realtime", profile="continuous", requirements={"audio": True})
    assert not registry.resolve(mode="step", profile="step", requirements={"audio": True})
    settings.base_url = "https://unused.invalid/v1"
    with pytest.raises(ValueError, match="127.0.0.1"):
        build_default_registry(settings, sglang_format="holo")


@pytest.mark.parametrize("backend", [["vllm"], ["sglang", "--sglang-format", "holo"]])
@pytest.mark.parametrize("options", [
    ["--compact"], ["--adapter", "lora"], ["--kv-mode", "stateful"], ["--stt-backend", "remote"],
    ["--api-key", "private"], ["--l2-base-url", "http://127.0.0.1:9000/v1"],
])
def test_mixed_options_fail_before_opening_a_listener(backend, options, monkeypatch):
    monkeypatch.setattr("openskydive.cli.load_settings", lambda: pytest.fail("loaded dormant credentials"))
    args = build_parser().parse_args(["gateway", "--provider", *backend, *options])
    assert asyncio.run(_run_gateway(args)) == 2


def test_missing_served_model_fails_before_media():
    async def scenario():
        async with engine(model="another-model") as (adapter, calls):
            with pytest.raises(ProtocolError) as exc:
                await adapter.open(SessionConfig("s"))
            assert exc.value.code == "model_unavailable" and not calls
            with pytest.raises(ValueError, match="Start the local vLLM"):
                await asyncio.to_thread(adapter.preload)

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
@pytest.mark.parametrize("history,expected", [
    ([], "ask"), ([{"action": {"type": "key"}, "ok": False}], "ask"),
    ([{"action": {"type": "click"}}], "ask"), ([{"action": {"type": "annotate"}, "ok": True}], "ask"),
    ([{"action": {"type": "click", "label": "Options"}, "ok": True}], "done"),
])
def test_holo_step_does_not_claim_initial_or_failed_input_was_a_success(provider, history, expected):
    async def scenario():
        async with engine("Done", provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="Open options"))
            try:
                events = await turn(session, frame(), history=history)
                assert events[0].data["action"]["type"] == expected
                assert len(calls) == 1
            finally:
                await session.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
def test_same_image_warmup_is_discarded_and_salt_is_private_to_each_session(provider):
    async def scenario():
        progress = asyncio.Queue()
        cfg = SessionConfig("s", mode="realtime", media=ContinuousInput(False, progress.put))
        async with engine(completion("Click", reason="length"), completion('{"x":4,"y":7}', reason="length"), "Click: Print",
                          '{"x":0,"y":1000}', completion("Done", cached=None), "Ask", provider=provider) as (adapter, calls):
            await asyncio.to_thread(adapter.preload)
            probe = calls.pop()
            constraint = "regex" if provider == "sglang" else "structured_outputs"
            assert probe["max_tokens"] == 1 and constraint in probe
            assert ({"regex", "structured_outputs"} & probe.keys()) == {constraint}
            session = await adapter.open(cfg)
            try:
                await session.push_frame(frame())
                event = await asyncio.wait_for(progress.get(), 2)
                assert event["stage"] == "vision" and event["samples"] == 0
                await session.push_frame(frame(2))
                assert len(calls) == 1 and calls[0]["max_tokens"] == 1
                cfg.task = "Click Print"
                events = await turn(session, frame(2))
                assert [event.kind for event in events] == ["action", "usage", "turn_completed"]
                assert events[0].data["action"] == {"type": "click", "label": "Print", "x": 0, "y": 1000}
                assert events[1].data["total_tokens"] == 2406
                bind = progress.get_nowait()
                assert bind["frame_seq"] == 2 and bind["cached_tokens"] == 576 and bind["reused"]
                prompts = [call["messages"][0]["content"] for call in calls]
                assert all(p[0]["image_url"]["url"] == "data:image/png;base64," + frame().to_base64()
                           for p in prompts)
                assert prompts[1][1]["text"].startswith(prompts[0][1]["text"])
                assert "Print" not in prompts[0][1]["text"]
                assert prompts[2][1]["text"] == location_prompt("Print")
                assert constraint in calls[1] and all(call["model"] == MODEL for call in calls)
                assert constraint not in calls[2]
                await session.clear_goal()
                cfg.task = "Check status"
                await turn(session, frame(3))
                assert "Print" not in str(calls[-1])
                assert "reused" not in progress.get_nowait()
                assert len({call["cache_salt"] for call in calls}) == 1
                assert calls[0]["cache_salt"] != probe["cache_salt"]
            finally:
                await session.close()
            assert session.http.closed and not session.frames
            step = await adapter.open(SessionConfig("s", task="Check status"))
            try:
                await step.push_frame(frame())
                await turn(step, frame())
                assert len(calls) == 5 and calls[-1]["cache_salt"] != calls[0]["cache_salt"]
            finally:
                await step.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("answer", "expected"), [
    (lambda: completion('{"x":1,"y":2}', reason="length"), "invalid_action"),
    (lambda: completion('{"x":1001,"y":0}'), "invalid_action"),
    (lambda: completion('{"x":0.5,"y":1}'), "invalid_action"),
    (lambda: completion('{"x":2,"x":1,"y":1}'), "invalid_action"),
    (lambda: completion("PRIVATE MODEL OUTPUT"), "invalid_action"),
    (lambda: completion('{"x":1,"y":2}', model="wrong"), "model_unavailable"),
    (lambda: completion('{"x":1,"y":2}', images=0), "model_unavailable"),
    (lambda: web.Response(status=503, text="PRIVATE SERVER ERROR"), "model_unavailable"),
    (lambda: web.Response(status=307, headers={"Location": "/v1/chat/completions"}), "model_unavailable"),
])
def test_broken_grounding_cannot_dispatch_or_replay(answer, expected):
    async def scenario():
        async with engine(answer()) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="Point out the Print icon"))
            try:
                event, = await turn(session, frame())
                assert event.kind == "error" and event.data["code"] == expected
                assert not event.data["retryable"] and "PRIVATE" not in str(event.data)
                assert len(calls) == 1
            finally:
                await session.close()

    asyncio.run(scenario())


def test_foreground_supersedes_a_blocked_prefetch_without_replacing_pixels():
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def blocked():
            started.set()
            await release.wait()
            return completion("Click", reason="length")

        async with engine(blocked, '{"x":12,"y":36}') as (adapter, calls):
            session = await adapter.open(SessionConfig("s", mode="realtime", task="Point out the Print icon"))
            try:
                await session.push_frame(frame())
                await asyncio.wait_for(started.wait(), 2)
                pinned = frame(2, "black")
                await session.push_frame(pinned)
                events = await asyncio.wait_for(turn(session, pinned), 2)
                assert events[0].data["action"]["type"] == "annotate"
                assert len(calls) == 2 and calls[0]["max_tokens"] == 1
                content = calls[1]["messages"][0]["content"]
                assert content[0]["image_url"]["url"].endswith(pinned.to_base64())
                assert session._worker is None and len(session.frames) == 1
            finally:
                release.set()
                await session.close()

    asyncio.run(scenario())


def _sized_frame(size):
    buf = io.BytesIO()
    image = Image.new("RGB", size, "white")
    image.paste("black", (0, 0, 24, 24))
    image.paste("red", (size[0] - 24, size[1] - 24, *size))
    image.save(buf, "PNG")
    return FramePacket("s", 1, 1, "image/png", *size, *size, buf.getvalue())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
@pytest.mark.parametrize("task,mode,size,point_size", [
    ("Select Day.txt", "step", (768, 416), (1152, 624)),
    ("Select Day.txt", "step", (1024, 512), (1536, 768)),
    ("Select Day.txt", "step", (641, 353), (962, 530)),
    ("Select Day.txt", "step", (1024, 513), None),
    ("Select Day.txt", "step", (1025, 280), None),
    ("Select Day.txt", "step", (128, 64), None),
    ("Select Day.txt", "realtime", (768, 416), None),
    ("Click Day.txt", "step", (768, 416), None),
])
def test_only_the_small_step_selection_point_uses_the_enlarged_image(provider, task, mode, size, point_size):
    import base64

    async def scenario():
        async with engine("Click: Day.txt", '{"x":0,"y":1000}', provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task, mode=mode))
            try:
                original = _sized_frame(size)
                events = await turn(session, original)
                action = events[0].data["action"]
                assert (action["type"], action["x"], action["y"]) == ("click", 0, 1000)
                assert len(calls) == 2
                urls = [call["messages"][0]["content"][0]["image_url"]["url"] for call in calls]
                assert urls[0].endswith(original.to_base64())
                if point_size is None:
                    assert urls[0] == urls[1]
                else:
                    assert urls[1].startswith("data:image/jpeg;base64,")
                    with Image.open(io.BytesIO(base64.b64decode(urls[1].split(",")[1]))) as enlarged:
                        assert enlarged.size == point_size
                        assert max(enlarged.getpixel((4, 4))) < 15
                        r, g, b = enlarged.getpixel((enlarged.width - 5, enlarged.height - 5))
                        assert r > 235 and max(g, b) < 30
            finally:
                await session.close()

    asyncio.run(scenario())


def test_cancellation_during_small_selection_resize_cannot_start_a_point_call(monkeypatch):
    import threading
    from openskydive.gateway.holo_visual import HoloFrame

    entered, release = threading.Event(), threading.Event()
    original = HoloFrame.enlarge

    def blocked(self, packet):
        entered.set()
        assert release.wait(3)
        return original(self, packet)

    monkeypatch.setattr(HoloFrame, "enlarge", blocked)

    async def scenario():
        async with engine("Click: Day.txt", '{"x":400,"y":300}') as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="Select Day.txt"))
            try:
                pending = asyncio.create_task(turn(session, _sized_frame((768, 416))))
                assert await asyncio.to_thread(entered.wait, 2)
                await session.cancel("t")
                release.set()
                assert not await asyncio.wait_for(pending, 2)
                assert len(calls) == 1
            finally:
                release.set()
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
@pytest.mark.parametrize("label", ["Budget.txt", "Budget  01.txt", "Budget 01.csv", "预算.txt", "Report.txt"])
def test_holo_step_drops_conflicting_single_selection_before_point_request(provider, label):
    async def scenario():
        async with engine("Click: " + label, '{"x":500,"y":500}', provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="Select Budget 01.txt without opening it."))
            try:
                result = await turn(session, frame(), metadata={"selection_only": True})
                assert result[0].data["action"]["type"] == "ask"
                assert len(calls) == 1
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
@pytest.mark.parametrize("reply,expected", [
    ("Budget 01.txt", "done"), ("budget 01.TXT", "done"), ("Budget 01", "ask"), ("Budget  01.txt", "ask"),
    ("Budget 02.txt", "ask"), ("Click: Budget 01.txt", "ask"), ("Unknown", "ask"), ("Done", "ask"),
    ("Budget 01.txt\nBudget 02.txt", "ask"),
])
def test_holo_step_reads_the_highlight_without_the_goal(provider, reply, expected):
    async def scenario():
        async with engine(reply, provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="Select Budget 01.txt without opening it.",
                                                       instructions="Never echo private preferences"))
            try:
                receipt = {"ok": True, "action": {"type": "click", "label": "Budget 01.txt", "x": 701, "y": 702}}
                result = await turn(session, frame(2), history=[receipt], metadata={
                    "selection_only": True, "control_hints": [["ListItem", "Budget 01.txt", 701, 702]],
                })
                assert result[0].data["action"]["type"] == expected
                assert len(calls) == 1
                message, = calls[0]["messages"]
                question = message["content"][1]["text"].lower()
                assert "highlight" in question
                assert all(s not in question for s in ("budget", "preferences", "701", "702", "listitem", "without opening"))
                assert "structured_outputs" not in calls[0] and "regex" not in calls[0]
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["failed", "wrong", "extra", "no_label", "right_click", "twice", "missing", "opaque"])
def test_holo_step_abstains_on_inconsistent_selection_history(case):
    async def scenario():
        async with engine("Done") as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="只选中会议记录.txt"))
            try:
                action = {"type": "click", "label": "会议记录.txt"}
                history = [{"ok": True, "action": action}]
                if case == "failed":
                    history[0]["ok"] = False
                elif case == "wrong":
                    action["label"] = "记录.txt"
                elif case == "extra":
                    history = history * 2
                elif case == "no_label":
                    del action["label"]
                elif case == "right_click":
                    action["button"] = "right"
                elif case == "twice":
                    action["click_count"] = 2
                elif case == "missing":
                    del history[0]["ok"]
                else:
                    history = ["stale"]
                result = await turn(session, frame(2), history=history)
                assert result[0].data["action"]["type"] == "ask" and not calls
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["sglang", "vllm"])
@pytest.mark.parametrize("task", [
    "点击搜索结果的第一条链接。", "打开搜索结果的第一条链接。", "打开右侧的链接", "打开浏览器搜索天气",
    "Click the first search result", "Open the first search result", "Open the selected tab",
    "Open Chrome to search for the weather",
])
def test_descriptions_are_not_exact_launch_names(provider, task):
    async def scenario():
        async with engine("Click: Visible title", '{"x":500,"y":400}', provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task))
            try:
                events = await turn(session, frame())
                assert events[0].data["action"]["type"] == "click" and len(calls) == 2
                assert task in calls[0]["messages"][0]["content"][1]["text"]
                assert "Visible title" in calls[1]["messages"][0]["content"][1]["text"]
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("task", ["Open Cal.", 'Open "First Result".', "打开“第一条链接”。"])
def test_ambiguous_launch_does_not_ground_an_unrelated_item(task):
    async def scenario():
        async with engine("Click: Settings") as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task))
            try:
                events = await turn(session, frame())
                assert events[0].data["action"]["type"] == "ask" and len(calls) == 1
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["sglang", "vllm"])
@pytest.mark.parametrize("task,expected", [
    ("找一下任务栏的 sublime text 在哪", "annotate"),
    ("搜索框在哪里呢？", "annotate"),
    ("Where is the clock?", "annotate"),
    ("收件箱和发件箱在哪", "ask"),
    ("只用文字告诉我保存按钮在哪", "ask"),
    ("取消标注，保存按钮在哪", "ask"),
])
def test_holo_location_questions_are_read_only(provider, task, expected):
    async def scenario():
        async with engine('{"x":100,"y":966}', provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task))
            try:
                events = await turn(session, frame())
                assert events[0].data["action"]["type"] == expected
                assert len(calls) == int(expected == "annotate")
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
@pytest.mark.parametrize("task,token,key,value", [
    ('在记事本当前文档末尾追加“现场校验”。', "GoToEnd", "ctrl+end", "现场校验"),
    ('Replace all text in the current Notepad document with "Revised.".', "SelectAll", "ctrl+a", "Revised."),
])
def test_document_edits_require_a_new_proposal_after_the_preparation(provider, task, token, key, value):
    async def scenario():
        async with engine(token, "Type", value, provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task))
            try:
                first = (await turn(session, frame()))[0].data["action"]
                assert first == {"type": "key", "keys": key}
                for bad in ({"action": first, "ok": False}, {"action": {"type": "key", "keys": "ctrl+s"}, "ok": True}):
                    assert (await turn(session, frame(2), history=[bad]))[0].data["action"]["type"] == "ask"
                sent = [{"action": first, "ok": True}]
                assert (await turn(session, frame(2), history=sent * 2))[0].data["action"]["type"] == "ask"
                second = (await turn(session, frame(3, "gray"), history=sent))[0].data["action"]
                assert second == {"type": "type", "text": value}
                sent.append({"action": second, "ok": True})
                invalid = [sent[0], dict(sent[1], ok=False)]
                refused = await turn(session, frame(4), history=invalid, metadata={"text_submitted": True})
                assert refused[0].data["action"]["type"] == "ask"
                final = await turn(session, frame(4, "red"), history=sent, metadata={"text_submitted": True})
                assert final[0].data["action"]["type"] == "done" and len(calls) == 3
                assert calls[0]["messages"][0]["content"][0] != calls[1]["messages"][0]["content"][0]
                assert value not in calls[-1]["messages"][0]["content"][1]["text"]
            finally:
                await session.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("reply,expected", [
    ("Field Trips", "done"), ("Field Tips", "ask"), ("field trips", "ask"),
    ("Field Trips.", "ask"), ("Unknown", "ask"), ("Click: Next", "ask"),
])
def test_holo_field_review_hides_the_reference_and_never_repeats_the_write(reply, expected):
    async def scenario():
        async with engine(reply) as (adapter, calls):
            cfg = SessionConfig("s", task="Do not submit the form. In the Team field, type Field Trips",
                                instructions="Field Trips is correct.")
            session = await adapter.open(cfg)
            try:
                history = [{"action": {"type": "click", "label": "Team"}, "ok": True},
                           {"action": {"type": "type", "text": "Field Trips"}, "ok": True}]
                events = await turn(session, frame(3), history=history, metadata={"text_submitted": True})
                action = events[0].data["action"]
                assert action["type"] == expected and reply not in str(action)
                question = calls[0]["messages"][0]["content"][1]["text"]
                assert '"Team"' in question and "Field Trips" not in question
                assert "structured_outputs" not in calls[0] and len(calls) == 1
            finally:
                await session.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("task,reply,expected", [
    ("Uncheck Hotel news. Do not submit the form.", "Unchecked", "done"),
    ("uncheck hotel news do not submit the form", "Checked", "ask"),
    ("Check the Hotel news checkbox.", "Checked", "done"),
    ("Check the Hotel news box; Do not submit the form.", "Checked", "done"),
    ("Uncheck Hotel news, Do not submit the form.", "Checked", "ask"),
    ("check the hotel news box do not submit the form", "Unchecked", "ask"),
    ("Check the Hotel news box.", "Unknown", "ask"),
])
def test_holo_checkbox_review_only_classifies_state(task, reply, expected):
    async def scenario():
        async with engine(reply) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task=task))
            try:
                events = await turn(session, frame(2), history=[{"action": {"type": "click"}, "ok": True}])
                assert events[0].data["action"]["type"] == expected and len(calls) == 1
                assert calls[0]["structured_outputs"]["regex"] == "(Checked|Unchecked|Unknown)"
                question = calls[0]["messages"][0]["content"][1]["text"].lower()
                assert '"hotel news"' in question and task.lower() not in question
            finally:
                await session.close()
    asyncio.run(scenario())


def test_holo_specialized_review_needs_the_corresponding_receipt_and_single_target():
    from openskydive.client.scope import TaskScope
    from openskydive.gateway.holo_visual import _visual_review

    click = {"action": {"type": "click"}, "ok": True}
    for task in ("Check my account", "Check Hotel news and Flight reminders boxes", "Uncheck news then submit",
                 "Check the Hotel news box; Submit the form.", "Uncheck Hotel news, then send it."):
        assert _visual_review(task, TaskScope().restrict(task), [click], False) is None
    for label in ("Password", "Team"):
        task = f"In the {label} field, type Group A"
        scope = TaskScope().restrict(task)
        sent = {"action": {"type": "type", "text": "Group A"}, "ok": True}
        assert _visual_review(task, scope, [click, sent], False) is None
        assert bool(_visual_review(task, scope, [click, sent], True)) == (label == "Team")
        for invalid in ([], [sent], [click, dict(sent, ok=False)],
                        [click, {"action": {"type": "type", "text": "Group B"}, "ok": True}]):
            assert _visual_review(task, scope, invalid, True) is None


def test_holo_field_requires_focus_and_never_supplies_the_literal():
    async def scenario():
        async with engine("Click: Alias", '{"x":250,"y":420}', "Type") as (adapter, calls):
            session = await adapter.open(SessionConfig("s", task="In the Alias field, type My notes"))
            try:
                first = (await turn(session, frame()))[0].data["action"]
                assert first["type"] == "click"
                assert "Type" not in calls[0]["structured_outputs"]["regex"]
                second = await turn(session, frame(2), history=[{"action": first, "ok": True}])
                assert second[0].data["action"] == {"type": "type", "text": "My notes"}
            finally:
                await session.close()
    asyncio.run(scenario())


def test_only_the_user_can_supply_text_and_read_only_is_sticky():
    async def scenario():
        async with engine("Type", "Type", "Type", '{"x":9,"y":33}') as (adapter, calls):
            cfg = SessionConfig("s", task="Open editor and type Hello")
            session = await adapter.open(cfg)
            try:
                first = await turn(session, frame())
                action = first[0].data["action"]
                assert action == {"type": "type", "text": "Hello"}
                assert (await turn(session, frame(2), history=[{"action": action}]))[0].data["action"]["type"] == "ask"
                events = await turn(session, frame(3), user_messages=["Wait for a correction"])
                assert events[0].data["action"]["type"] == "ask"
                await session.clear_goal()
                cfg.metadata = {"read_only": True}
                events = await turn(session, frame(4), metadata={"read_only": False})
                assert events[0].data["action"]["type"] == "ask" and len(calls) == 3
                cfg.metadata["requires_annotation"] = True
                events = await turn(session, frame(5))
                assert events[0].data["action"] == {"type": "annotate", "shape": "circle", "x": 9, "y": 33}
            finally:
                await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("provider", ["vllm", "sglang"])
@pytest.mark.parametrize("operation", ["cancel", "replace", "changed", "shutdown"])
def test_no_stale_or_late_proposal(operation, provider):
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def slow():
            started.set()
            await release.wait()
            return completion('{"x":10,"y":20}')

        async with engine(slow, provider=provider) as (adapter, calls):
            session = await adapter.open(SessionConfig("s", mode="realtime", task="Point out the Print icon"))
            try:
                if operation == "shutdown":
                    await session.push_frame(frame())
                else:
                    pending = asyncio.create_task(turn(session, frame()))
                await asyncio.wait_for(started.wait(), 2)
                if operation == "shutdown":
                    await asyncio.wait_for(session.close(), 2)
                    assert session.http.closed and not session.frames
                    return
                if operation == "cancel":
                    await session.cancel("t")
                elif operation == "replace":
                    await session.clear_goal()
                else:
                    await session.push_frame(frame(2, "black"))
                release.set()
                results = await pending
                if operation == "changed":
                    assert results[0].data["code"] == "stale_observation"
                else:
                    assert not results
            finally:
                release.set()
                await session.close()

    asyncio.run(scenario())
