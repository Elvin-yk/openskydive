"""Offline Tide protocol and Direct vision checks. No real desktop or paid endpoint."""

import asyncio
import base64
import hashlib
from io import BytesIO
import json
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
import pytest

from benchmarks import realtime_bench as bench
from openskydive.actions import Action
from openskydive.config import Settings
from openskydive.providers.base import PlanContext, ProviderError

from time_limits import HANG_S

SIZE = (320, 180)
SHEET = {
    "protocol_version": "0.3.0", "rules": "turn_based", "clock": "wall",
    "observation": "screenshot", "ended_by": "referee", "time_limit_s": 30,
    "seat_id": "private-seat", "action_types": ["click", "key", "wait"],
    "screen": {"width": SIZE[0], "height": SIZE[1]}, "goal": "Operate the visible controls.",
}


def assessment(*statuses, completed=True, **fields):
    return {
        "task_completed": completed,
        "checks": [{"id": i, "status": status, "evidence": "private-model-fact"}
                   for i, status in enumerate(statuses, 1)],
        **fields,
    }


def frame(n, *, shade=None):
    buf = BytesIO()
    Image.new("RGB", SIZE, (n, 0, 0) if shade is None else shade).save(buf, "PNG")
    raw = buf.getvalue()
    return {
        "kind": "frame", "decision_id": str(n), "frame_id": f"private-frame-{n}",
        "geometry": {"image_size": SIZE, "screen_size": SIZE, "capture_bbox_screen": (0, 0, *SIZE)},
        "screenshot": {"encoding": "png", "sha256": hashlib.sha256(raw).hexdigest(),
                       "data": base64.urlsafe_b64encode(raw).decode()},
        "remaining_s": 30 - n,
    }


def receipt(body):
    return {"kind": "turn_settled", "decision": {
        "decision_id": body["decision_id"], "reply": "accepted", "action_id": body["action_id"],
        "execution": {"status": "none" if body["action"]["type"] == "no_action" else "applied"},
    }}


@pytest.mark.parametrize("tools,split,adaptive,focus", [
    (False, False, False, False), (True, False, False, False), (True, True, False, False),
    (True, True, True, False), (True, True, False, True), (True, True, False, "feedback"),
])
def test_direct_tide_episode(monkeypatch, capsys, tools, split, adaptive, focus):
    async def exercise():
        seen, looks, inputs = [], [], []
        finished = asyncio.Event()
        emit = bench.log

        def record(event, **fields):
            emit(event, **fields)
            if event == "controller":
                finished.set()

        monkeypatch.setattr(bench, "log", record)

        async def chat(request):
            assert request.headers["Authorization"] == "Bearer model-secret"
            assert request.keep_alive
            payload = await request.json()
            assert payload["model"] == "deepseek-flash"
            if "response_format" in payload:
                assert payload["response_format"] == {"type": "json_object"}
                assert payload["thinking"] == {"type": "enabled"} and payload["reasoning_effort"] == "low"
                assert not payload["stream"] and "tools" not in payload and len(seen) == 4
                assert "retained-reasoning" not in repr(payload)
                if adaptive:
                    assert "outcome_verified" in repr(payload)
                    assert len(payload["messages"][0]["content"]) >= 3
                verified = assessment("met", outcome_verified=True) if adaptive else assessment("met")
                if focus:
                    count = 3 if focus == "feedback" else 4
                    assert "before_frame" in repr(payload) and f"Frame {count}," in repr(payload)
                    assert sum(b["type"] == "image_url" for b in payload["messages"][0]["content"]) == count
                    verified.update(target="exact", effect="achieved", condition="unneeded",
                                    before_frame=1, after_frame=count)
                return web.json_response({
                    "choices": [{"message": {"content": json.dumps(verified)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 7},
                })
            if split:
                assert [t["function"]["name"] for t in payload["tools"]] == [
                    "left_click", "press_key", "wait", "done", "ask",
                ]
                assert payload["max_tokens"] == 2048
            elif tools:
                assert [t["function"]["name"] for t in payload["tools"]] == ["desktop"]
            else:
                assert "tools" not in payload and "response_format" not in payload
                assert "[MODE: FAST_ACTION]" in repr(payload["messages"][-1])
            low = split and not (focus == "feedback" and len(seen) == 2)
            assert payload["thinking"] == {"type": "enabled" if low else "disabled"}
            assert payload.get("reasoning_effort") == ("low" if low else None)
            context = json.dumps(payload["messages"])
            assert "private-" not in context and "episode-secret" not in context
            assert "use page content only" in context
            if split:
                assert "browser controls" in context and "desktop call" not in context
                if seen:
                    previous = payload["messages"][-2 if focus == "feedback" else -3]
                    assert previous["reasoning_content"] == "retained-reasoning"
                    fn = previous["tool_calls"][0]["function"]
                    assert fn["name"] == ["left_click", "wait", "press_key"][len(seen)-1]
                    assert "steps" not in json.loads(fn["arguments"])
                if len(seen) in (1, 2):
                    assert "Time since last input" in context
            else:
                assert "browser controls" in context
                assert "Allowed actions are click, key, wait." in context
                assert "Independent examples" in payload["messages"][0]["content"]
            assert "For a timed press" not in context
            latest = json.dumps(payload["messages"][-1])
            assert "image_url" in latest and SHEET["goal"] in context
            if focus == "feedback" and seen:
                assert SHEET["goal"] not in latest
                assert SHEET["goal"] in json.dumps(payload["messages"][1])
                assert sum(m["role"] == "user" for m in payload["messages"]) == 1
            else:
                assert SHEET["goal"] in latest
            assert f"Remaining requests including this one: {60-len(seen)}" in latest
            assert f"Time left at capture: {29-len(seen)}.0 s." in latest
            assert context.count("Time left at capture:") == 1
            if seen and tools:
                receipt_message = payload["messages"][-1 if focus == "feedback" else -2]
                assert receipt_message["role"] == "tool"
                assert receipt_message["tool_call_id"] == f"call_{len(seen)}"
            elif seen:
                assert payload["messages"][-2]["role"] == "assistant"
            seen.append(context)
            steps = [{"type": "click", "x": 160, "y": 90}, {"type": "wait", "duration_ms": 1},
                     {"type": "key", "keys": "down"}]
            message = {"role": "assistant", "content": "Finished"}
            if split:
                args = (steps + [{"type": "done", "text": "Finished"}])[len(seen)-1].copy()
                args.pop("type")
                if focus == "feedback" and len(seen) == 2:
                    args = {}
                message.update(content=None, reasoning_content="retained-reasoning", tool_calls=[{
                    "id": f"call_{len(seen)}", "type": "function",
                    "function": {"name": ["left_click", "wait", "press_key", "done"][len(seen)-1],
                                 "arguments": json.dumps(args)},
                }])
            elif not tools:
                message["content"] = ["click 160 90", "wait 1", "key down", "done Finished"][len(seen)-1]
            elif len(seen) <= len(steps):
                message.update(content=None, tool_calls=[{
                    "id": f"call_{len(seen)}", "type": "function",
                    "function": {"name": "desktop", "arguments": json.dumps({"steps": [steps[len(seen)-1]]})},
                }])
            return web.json_response({
                "choices": [{"message": message, "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "prompt_cache_hit_tokens": 50},
            })

        async def tide(request):
            assert request.headers["Authorization"] == "Bearer episode-secret"
            assert request.headers["Realtime-Protocol-Version"] == "0.3.0"
            if request.path != "/notices":
                assert not request.keep_alive
            if request.path == "/sheet":
                return web.json_response(SHEET)
            if request.path == "/notices":
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                await finished.wait()
                await ws.send_json({"kind": "ended", "cause": "time_limit"})
                return ws
            body = await request.json()
            if request.path == "/look":
                looks.append(body)
                # A new visible result immediately follows the deliberate wait.
                shade = "white" if focus == "feedback" and len(looks) == 3 else None
                return web.json_response(frame(len(looks), shade=shade))
            assert request.path == "/act"
            inputs.append(body)
            return web.json_response(receipt(body))

        model, episode = web.Application(), web.Application()
        model.router.add_post("/v1/chat/completions", chat)
        episode.router.add_route("*", "/{tool}", tide)
        async with TestServer(model) as server, TestServer(episode) as env:
            monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
            settings = bench.flash_settings()
            assert settings.vision_only and not settings.local_fast_commands and settings.policy == "balanced"
            assert not settings.openai_tool_calling and settings.openai_json_format == "compact"
            assert settings.system2_verify_done == "always"
            settings.openai_tool_calling = tools
            # Keep the official Flash message policy but send requests only to the test server.
            monkeypatch.setattr("openskydive.providers.openai_compat._chat_url",
                                lambda _: str(server.make_url("/v1/chat/completions")))
            monkeypatch.setattr(bench, "flash_settings", lambda: settings)
            await asyncio.wait_for(bench.run(str(env.make_url("")).rstrip("/"), "episode-secret",
                                             split_low=split and not (adaptive or focus), adaptive=adaptive,
                                             focus=focus), HANG_S)
        assert len(seen) == 4
        assert looks == [{}, {"acknowledge": "1"}, {"acknowledge": "2"}, {"acknowledge": "3"}]
        assert [x["basis_frame_id"] for x in inputs] == [f"private-frame-{i}" for i in (1, 2, 3)]
        assert [x["action"] for x in inputs] == [
            {"type": "click", "parameters": {"x": 160, "y": 90, "button": "left"}},
            {"type": "no_action"}, {"type": "key", "parameters": {"key": "down"}},
        ]

    asyncio.run(exercise())
    output = capsys.readouterr().out
    assert "secret" not in output and "private-" not in output and "retained-reasoning" not in output
    rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert [r["tools"] for r in rows if r["event"] == "request"] == [tools] * 4 + [False]
    if adaptive:
        assert [r["strategy"] for r in rows if r["event"] == "request"] == ["workflow"] * 4 + ["review"]
    assert [r["output"] for r in rows if r["event"] == "request"] == ["tools" if tools else "compact"] * 4 + ["review"]
    assert [(r["thinking"], r["reasoning_effort"]) for r in rows if r["event"] == "request"] == [
        ("enabled", "low") if split and not (focus == "feedback" and i == 2) else ("disabled", None)
        for i in range(4)
    ] + [("enabled", "low")]
    assert [r["tool_call"] for r in rows if r["event"] == "response"] == [tools, tools, tools, split, False]
    assert sum(r["input_tokens"] for r in rows if r["event"] == "response") == 480
    assert [r["verdict"] for r in rows if r["event"] == "review"] == ["confirmed"]
    assert '"requests": 5' in output
    assert output.index('"event": "controller"') < output.index('"event": "referee"')


def test_unverified_or_premature_done_needs_new_evidence(monkeypatch):
    async def exercise():
        events, looks, inputs, requests = [], [], [], []
        finished = asyncio.Event()

        def record(event, **values):
            events.append((event, values))
            if event == "controller":
                finished.set()

        async def notices():
            await finished.wait()
            yield SimpleNamespace(json=lambda: {"kind": "ended", "cause": "task"})

        async def call(path, body):
            if path == "/look":
                looks.append(body)
                return frame(len(looks))
            inputs.append(body["action"])
            return receipt(body)

        async def chat(request):
            body = await request.json()
            requests.append(body)
            n = len(requests)
            assert "private-frame" not in repr(body)
            if n % 2:
                return web.json_response({"choices": [{"message": {"content": "done Finished"}}]})
            if n == 2:
                report = assessment("pending", completed=False, next_action_plan="private-model-hint")
                return web.json_response({"choices": [{"message": {"content": json.dumps(report)}}]})
            if n == 4:
                return web.json_response({"choices": [{"finish_reason": "length",
                                           "message": {"content": '{"task_completed":true}'}}]})
            if n == 6:
                return web.json_response({"error": "unavailable"}, status=503)
            return web.json_response({"choices": [{"message": {"content": json.dumps(assessment("met"))}}]})

        monkeypatch.setattr(bench, "log", record)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
        app = web.Application()
        app.router.add_post("/local", chat)
        async with TestServer(app) as server:
            monkeypatch.setattr("openskydive.providers.openai_compat._chat_url", lambda _: str(server.make_url("/local")))
            await asyncio.wait_for(bench.play(SHEET, call, notices(), bench.flash_settings()), HANG_S)
        assert len(requests) == 8 and len(looks) == 4
        assert inputs == [{"type": "no_action"}] * 3
        assert "private-model-hint" not in repr(requests) + repr(events)
        assert "private-model-fact" not in repr(requests) + repr(events)
        assert len(requests[1]["messages"]) == 1 and "Finished" not in repr(requests[1])
        assert "1=pending" in repr(requests[2])
        assert "Completion unconfirmed" in repr(requests[2]["messages"][-1])
        assert [x["verdict"] for k, x in events if k == "review"] == ["incomplete", "unknown", "unknown", "confirmed"]
        assert [x["reason"] for k, x in events if k == "reobserve"] == [
            "system2_rejected_done", "system2_unverified", "system2_unverified"]
        assert [x["status"] for k, x in events if k == "controller"] == ["done"]
        assert sum(k == "done" for k, _ in events) == 1

    asyncio.run(exercise())


def test_compact_review_requires_every_visible_condition_and_resets_on_correction(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    provider = bench.EpisodeFlash(bench.flash_settings(), bench.TideRuntime(SHEET, None))
    ctx = PlanContext("Check 1.25 units. Preserve the other row.", 8, Image.new("RGB", SIZE),
                      SIZE, metadata={"vision_only": True})
    state = provider.progress
    state.sync(ctx, ())
    assert state.clauses == ("Check 1.25 units.", "Preserve the other row.")
    for bad in (None, {"task_completed": True}, assessment("met"), assessment("met", "done"),
                assessment("met", "met", checks=[{"id": 1, "status": "met", "evidence": "ok"}] * 2),
                assessment("met", "met", checks=[{"id": i, "status": "met", "evidence": " "} for i in (1, 2)])):
        assert state.accept(bad, 8) is None
    # Even a positive overall verdict must not outrank an unmet constraint.
    assert state.accept(assessment("met", "unknown", focus=1, strategy="private-hint"), 8) is False
    assert state.focus == 2 and "Preserve the other row." in state.prompt(9)
    assert "private-" not in state.prompt(9)
    assert state.accept(assessment("met", "met"), 9)
    ctx.corrections = ["Keep both rows unchanged."]
    payload = provider._direct_compact_payload(ctx)[0]
    assert not state.statuses and not state.focus and "Earlier visual check" not in repr(payload)
    assert "Keep both rows unchanged." in state.review_prompt()
    assert state.accept(assessment("met", "met"), 10) is None


def test_compact_auto_spares_opening_deadline_budget_and_slow_turns(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    runtime = bench.TideRuntime(SHEET, None)
    provider = bench.EpisodeFlash(bench.flash_settings(), runtime)
    ctx = PlanContext("If ready, proceed.", 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})

    def mode():
        return provider._direct_compact_payload(ctx)[0]["thinking"]["type"]

    assert mode() == "disabled" and provider._fast_reason == "opening"
    ctx.step = 3
    ctx.history = [{"ok": True, "action": {"type": "click", "x": 102, "y": 91}}] * 2
    runtime.remaining_s = 28
    assert mode() == "enabled"
    runtime.remaining_s = 8
    assert mode() == "disabled" and provider._fast_reason == "deadline"
    runtime.remaining_s = 28
    provider.requests = 7
    provider.progress.record_low(7, 5)
    assert mode() == "disabled" and provider._fast_reason == "cooldown"
    provider.requests = 14
    assert mode() == "enabled"
    provider.requests = 57
    assert mode() == "disabled" and provider._fast_reason == "budget"
    provider.requests = 15
    ctx.metadata["retry_envelope"] = True
    assert mode() == "disabled"
    ctx.metadata.clear()
    ctx.task = "Get to the finish within 15 seconds."
    runtime.remaining_s = 22
    assert mode() == "disabled" and provider._fast_reason == "deadline"
    ctx.task = "Continue while the timer is running."
    assert mode() == "enabled"


def test_stalled_review_consumes_frame_and_restarts_without_old_actions(monkeypatch):
    async def exercise():
        monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
        sent, looks, actions, events = [], [], [], []
        finished = asyncio.Event()

        def record(event, **fields):
            events.append((event, fields))
            if event == "controller":
                finished.set()

        async def notices():
            await finished.wait()
            yield SimpleNamespace(json=lambda: {"kind": "ended", "cause": "task"})

        async def call(path, body):
            if path == "/look":
                looks.append(body)
                # Alternate bright and dark frames so the ordinary static-screen
                # recovery path never masks the repeating sequence.
                n = len(looks)
                return frame(240 - n if n % 2 else n) | {"remaining_s": 90 - n}
            actions.append(body)
            return receipt(body)

        async def chat(request):
            body = await request.json()
            sent.append(body)
            if "response_format" in body:
                msg = json.dumps(assessment("pending", "unknown", focus=2, strategy="alternate")
                                 if len(sent) == 7 else assessment("met", "met"))
            else:
                msg = (["click 40 60", "click 100 60", "click 160 60"] * 2 +
                       ["unused", "click 230 60", "done Claimed"])[len(sent) - 1]
            return web.json_response({"choices": [{"message": {"content": msg}}],
                                      "usage": {"prompt_tokens": 40, "completion_tokens": 5}})

        monkeypatch.setattr(bench, "log", record)
        app = web.Application()
        app.router.add_post("/chat", chat)
        async with TestServer(app) as server:
            monkeypatch.setattr("openskydive.providers.openai_compat._chat_url", lambda _: str(server.make_url("/chat")))
            sheet = dict(SHEET, goal="Prepare the form. Confirm the second field.")
            await asyncio.wait_for(bench.play(sheet, call, notices(), bench.flash_settings()), HANG_S)
        assert len(looks) == 9 and len(sent) == 10
        assert [(r["trigger"], r["verdict"]) for k, r in events if k == "review"] == [
            ("stalled", "incomplete"), ("done", "confirmed")]
        assert [r["reason"] for k, r in events if k == "reobserve"] == ["progress_review"]
        assert actions[6]["action"] == {"type": "no_action"}
        assert actions[7]["basis_frame_id"] == "private-frame-8"
        assert actions[7]["action"]["parameters"]["x"] == 230 and len(actions) == 8
        assert len(sent[6]["messages"]) == 1 and len(sent[7]["messages"]) == 2
        assert "click 40 60" not in repr(sent[7]) and "private-model-" not in repr(sent)
        assert "different visible route" in repr(sent[7]) and "2=unknown" in repr(sent[7])
        assert "Claimed" not in repr(sent[-1]) and "2=unknown" not in repr(sent[-1])
        assert sent[7]["thinking"] == {"type": "disabled"}
        assert sum(x["context_restart"] for k, x in events if k == "request") == 1

    asyncio.run(exercise())


def test_progress_checkpoints_are_bounded_and_never_issued_on_waits_or_retries(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    provider = bench.EpisodeFlash(bench.flash_settings(), bench.TideRuntime(SHEET, None))
    ctx = PlanContext("Use both dates. Preserve the address.", 12, Image.new("RGB", SIZE),
                      SIZE, metadata={"vision_only": True})
    state = provider.progress
    state.sync(ctx, ())
    for kind in ("wait", "scroll", "key"):
        ctx.history = [{"action": {"type": kind}, "ok": True}] * 11
        assert not state.checkpoint(ctx, "")
    ctx.history = [{"action": {"type": "click"}, "ok": True}] * 11
    assert state.checkpoint(ctx, "") == "progress"
    ctx.metadata["retry_envelope"] = True
    assert not state.checkpoint(ctx, "cycle")
    ctx.metadata.clear()
    state.checked_step = 12
    assert not state.checkpoint(ctx, "cycle")
    state.checkpoints = 3
    ctx.step = 37
    assert not state.checkpoint(ctx, "repeated_text")


def test_review_budget_and_route_are_shared_with_compact(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    provider = bench.EpisodeFlash(bench.flash_settings(), bench.TideRuntime(SHEET, None))
    provider.requests = 59
    payload = dict(thinking={"type": "enabled"}, reasoning_effort="low",
                   response_format={"type": "json_object"}, stream=False)
    for changed in (dict(reasoning_effort=None), dict(tools=[]), dict(stream=True), dict(response_format={})):
        with pytest.raises(ProviderError):
            provider._verification_headers(dict(payload, **changed))
    assert provider.requests == 59
    provider._verification_headers(payload)
    ctx = PlanContext("Visible controls", 1, Image.new("RGB", SIZE), SIZE)
    provider._direct_compact_payload(ctx)
    with pytest.raises(ProviderError, match="budget closed"):
        provider._headers()
    with pytest.raises(ProviderError, match="budget closed"):
        provider._verification_headers(payload)
    assert provider.requests == 60


def test_referee_cancels_pending_request(monkeypatch):
    async def exercise():
        started, cancelled = asyncio.Event(), asyncio.Event()
        paths = []

        async def call(path, body):
            paths.append(path)
            return frame(1)

        async def stream(self, ctx):
            started.set()
            try:
                await asyncio.Event().wait()
                yield "key down"
            finally:
                cancelled.set()

        async def notices():
            await started.wait()
            yield SimpleNamespace(json=lambda: {"kind": "ended", "cause": "task"})

        monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
        monkeypatch.setattr(bench.EpisodeFlash, "stream_raw", stream)
        await asyncio.wait_for(bench.play(SHEET, call, notices(), bench.flash_settings()), HANG_S)
        assert cancelled.is_set() and paths == ["/look"]

    asyncio.run(exercise())


@pytest.mark.parametrize("wake,n", [("activity", 3), ("revision", 2), ("near_end", 2), ("bound", 8)])
def test_visual_wait_returns_only_a_fresh_frame_and_never_acts(wake, n):
    async def exercise():
        actions, messages, observations = [], [], []

        async def call(path, body):
            if path == "/act":
                actions.append((body["decision_id"], body["action"]["type"]))
                return receipt(body)
            i = len(observations) + 1
            observations.append(body.get("acknowledge"))
            packet = frame(i)
            if wake == "revision" and i == 2:
                packet["user_messages"] = [{"text": "New instruction"}]
            if wake == "near_end" and i == 2:
                packet["remaining_s"] = 4
            return packet

        async def revise(text):
            messages.append(text)
            return True

        runtime = bench.TideRuntime(SHEET, call)
        runtime.engine = SimpleNamespace(send_message=revise)
        runtime.after_wait = (8, lambda screen: wake != "activity" or screen.getpixel((0, 0))[0] < n)
        result = await runtime.capture()
        assert result.getpixel((0, 0))[0] == n
        assert runtime.after_wait is None and runtime.pending[0] == str(n)
        assert messages == (["New instruction"] if wake == "revision" else [])
        assert observations == [None, *(str(i) for i in range(1, n))]
        assert actions == [(str(i), "no_action") for i in range(1, n)]
        await runtime.capture()
        assert len(observations) == n + 1
        assert actions[-1] == (str(n), "no_action")

    asyncio.run(exercise())


@pytest.mark.parametrize("bad", ["page", "digest", "replay"])
def test_tide_rejects_mixed_corrupt_or_replayed_frames(bad):
    async def exercise():
        packets = [frame(1), frame(2), frame(1)]
        if bad == "page":
            packets[2]["page"] = {"text": "hidden answer"}
            packets[2]["decision_id"] = "3"
        if bad == "digest":
            packets[2]["screenshot"]["sha256"] = "0" * 64
            packets[2]["decision_id"] = "3"

        async def call(path, body):
            return packets.pop(0) if path == "/look" else receipt(body)

        runtime = bench.TideRuntime(SHEET, call)
        await runtime.capture()
        await runtime.capture()
        with pytest.raises(ValueError):
            await runtime.capture()
        assert runtime.pending is None

    asyncio.run(exercise())


@pytest.mark.parametrize("error,stage", [
    (bench.aiohttp.ServerDisconnectedError, "transport"), (asyncio.TimeoutError, "timeout"), (ValueError, "response"),
])
def test_tide_uncertain_reply_never_resends_input(error, stage, capsys):
    async def exercise():
        writes = []

        async def call(path, body):
            if path == "/look":
                return frame(1)
            writes.append(body)
            raise error("private diagnostics")

        runtime = bench.TideRuntime({**SHEET, "action_types": ["type"]}, call)
        await runtime.capture()
        action = Action("type", text="private payload")
        with pytest.raises(error):
            await runtime.execute(action)
        assert not (await runtime.execute(action)).ok
        assert len(writes) == 1 and runtime.ack is None and runtime.pending is None

    asyncio.run(exercise())
    output = capsys.readouterr().out
    assert "private" not in output
    assert json.loads(output.splitlines()[0]) == {"event": "dispatch_error", "stage": stage}


def test_tide_stale_receipt_and_duplicate_dispatch():
    async def exercise():
        writes = []

        async def call(path, body):
            if path == "/look":
                return frame(1)
            writes.append(body)
            result = receipt(body)
            result["decision"]["action_id"] = "expired"
            return result

        runtime = bench.TideRuntime(SHEET, call)
        await runtime.capture()
        for _ in range(2):
            assert not (await runtime.execute(Action("click", x=1, y=1))).ok
        assert len(writes) == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("change", [{"observation": "som"}, {"rules": "streaming"}, {"clock": "paused"}])
def test_tide_refuses_incompatible_sheet(change):
    with pytest.raises(ValueError):
        bench.TideRuntime({**SHEET, **change}, None)


def test_flash_auto_thinking_follows_direct_recovery(monkeypatch, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
    provider = bench.EpisodeFlash(bench.flash_settings(), bench.TideRuntime(SHEET, None))
    ctx = PlanContext("Visible controls", 1, Image.new("RGB", SIZE), SIZE)
    for history, metadata, enabled in [
        ([], {}, False),
        ([{"ok": False}], {}, True),
        ([{"ok": False}], {"retry_envelope": True}, False),
        ([{"ok": True, "repeat_warning": True}], {}, True),
        ([{"ok": True, "screen_changed": True}], {}, False),
    ]:
        ctx.history, ctx.metadata = history, metadata
        payload = provider._direct_compact_payload(ctx)[0]
        assert payload["thinking"] == {"type": "enabled" if enabled else "disabled"}
        assert payload.get("reasoning_effort") == ("low" if enabled else None)
        provider._headers()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["reasoning_effort"] for r in rows] == [None, "low", None, "low", None]


@pytest.mark.parametrize("tools", [False, True])
def test_flash_cap_and_binding(monkeypatch, tools):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    saved = Settings(provider="deepseek", base_url="https://unrelated.invalid", api_key="private-key")
    monkeypatch.setattr(bench, "load_settings", lambda: saved)
    with pytest.raises(ValueError):
        bench.flash_settings()
    saved.base_url = "https://api.deepseek.com/v1"
    settings = bench.flash_settings()
    settings.openai_tool_calling = tools
    provider = bench.EpisodeFlash(settings, bench.TideRuntime(SHEET, None))

    def request_payload(enabled):
        if tools:
            return provider._tool_payload([], thinking_enabled=enabled)
        ctx = PlanContext("Visible controls", 1, Image.new("RGB", SIZE), SIZE)
        ctx.history = [{"ok": False}] if enabled else []
        return provider._direct_compact_payload(ctx)[0]

    payload = request_payload(True)
    del payload["reasoning_effort"]
    with pytest.raises(ProviderError, match="thinking"):
        provider._headers()
    payload = request_payload(False)
    payload["reasoning_effort"] = "low"
    with pytest.raises(ProviderError, match="thinking"):
        provider._headers()
    payload = request_payload(False)
    if tools:
        provider._tools_supported = False
    else:
        payload["response_format"] = {"type": "json_object"}
    with pytest.raises(ProviderError, match="requires tools" if tools else "requires Compact"):
        provider._headers()
    provider._tools_supported = tools
    request_payload(False)
    assert provider.requests == 0
    for _ in range(60):
        provider._headers()
    with pytest.raises(ProviderError):
        provider._headers()
    assert provider.requests == 60


def test_tide_coordinates_and_wheel_units():
    assert bench.tide_action(Action("scroll", amount=3), SIZE)["parameters"] == {"dx": 0, "dy": -3}
    assert bench.tide_action(Action("drag", x=0, y=0, to_x=319, to_y=179), SIZE)["parameters"]["x2"] == 319
    with pytest.raises(ValueError):
        bench.tide_action(Action("click", x=320, y=5), SIZE)
    with pytest.raises(ValueError):
        bench.tide_action(Action("open_app", text="example"), SIZE)


def adaptive_provider(monkeypatch, keys=None, strategy=bench.Strategy):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
    settings = bench.flash_settings()
    settings.openai_tool_calling = True
    return bench.SplitFlash(settings, bench.TideRuntime(SHEET, None), strategy=strategy(keys))


@pytest.mark.parametrize("keys,goal,expected", [
    (None, "Watch for changes.", {"left_click", "press_key"}),
    ([], "Use a pointer.", {"left_click"}),
    (["ArrowUp"], "Use the keyboard only.", {"press_key"}),
    (["ArrowUp"], "Use both controls.", {"left_click", "press_key"}),
])
def test_adaptive_controls_from_capabilities(monkeypatch, keys, goal, expected):
    provider = adaptive_provider(monkeypatch, keys)
    ctx = PlanContext(goal, 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
    msg = provider._build_tool_messages(ctx)
    payload = provider._tool_payload(msg, frame_size=SIZE, vision_only=True)
    assert payload["thinking"] == {"type": "enabled" if keys is None else "disabled"}
    assert {t["function"]["name"] for t in payload["tools"]} == expected | {"wait", "ask", "done"}
    provider._headers()
    payload.update(thinking={"type": "enabled" if keys is not None else "disabled"},
                   reasoning_effort="low" if keys is not None else None)
    with pytest.raises(ProviderError):
        provider._headers()
    assert provider.requests == 1
    if keys:
        def press(key):
            call = provider._new_desktop_call(ctx)
            call.feed([{"function": {"name": "press_key", "arguments": json.dumps({"keys": key})}}])
            return call.finish()["steps"][0]["keys"]
        assert press("ArrowUp") == press("up") == "up"
        with pytest.raises(ProviderError):
            press("down")


@pytest.mark.parametrize("focus", [False, True])
def test_adaptive_memory_compacts_and_clears(monkeypatch, focus):
    provider = adaptive_provider(monkeypatch, strategy=bench.Focus if focus else bench.Strategy)
    ctx = PlanContext("Start task", 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
    for step in range(1, 25):
        ctx.step = step
        messages = provider._build_tool_messages(ctx)
        pairs = [m for m in messages if m["role"] == "tool"]
        limit = 5 if focus else 18
        assert [p["tool_call_id"] for p in pairs] == [str(i) for i in range(max(1, step-limit), step)]
        if focus:
            assert repr(messages).count("Start task") == 1
        assert sum(p.get("type") == "image_url" for m in messages if m["role"] == "user"
                   for p in m["content"]) == min(step, 3 if focus else 4)
        provider._last_tool_call_id = str(step)
        provider._last_history_len = len(ctx.history)
        provider._conv_messages = messages + [{
            "role": "assistant", "reasoning_content": "old-thought", "content": None,
            "tool_calls": [{"id": str(step), "type": "function",
                            "function": {"name": "left_click", "arguments": '{"x":1,"y":2}'}}],
        }]
        ctx.history.append({"ok": True, "action": {"type": "click", "x": 1, "y": 2}})
    ctx.corrections = ["New requirement"]
    ctx.step += 1
    latest = provider._build_tool_messages(ctx)
    assert "old-thought" not in repr(latest)
    assert len(latest) == 2 and not provider.strategy.turns and not provider.strategy.before


def test_adaptive_recovery_is_advisory_and_redacted(monkeypatch):
    provider = adaptive_provider(monkeypatch)
    ctx = PlanContext("Find the setting", 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
    provider._build_tool_messages(ctx)
    for offset in (0, 20):
        for i in (1, 2, 3, 4):
            ctx.history.append({"ok": True, "action": {"type": "click", "x": i*50+offset, "y": i*15}})
        ctx.history.append({"ok": True, "action": {"type": "type", "text": "hidden-value"}})
        ctx.step += 5
        messages = provider._build_tool_messages(ctx)
        assert ("similar five-input" in repr(messages)) == bool(offset)
        assert "hidden-value" not in repr(messages)
    assert provider.strategy.mode == "recovery"
    assert provider.requests == 0
    ctx.history.extend([{"ok": True, "action": {"type": "wait"}}] * 3)
    assert "similar five-input" not in repr(provider._build_tool_messages(ctx))


def test_feedback_new_detail_preserves_native_coordinates_and_input_receipts(monkeypatch):
    p = adaptive_provider(monkeypatch, strategy=bench.Feedback)
    p.strategy.image_limit = 1
    ctx = PlanContext("Wait for the new entry.", 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
    assert p.strategy.request_timeout == 15
    for step, name in enumerate(("left_click", "wait", "wait", "left_click", "wait"), 1):
        ctx.step = step
        ctx.screen = Image.new("RGB", SIZE)
        if step >= 4:
            ctx.screen.paste("white", (240, 140, 280, 160))
        assert not asyncio.run(p.review_progress(ctx))
        msg = p._build_tool_messages(ctx)
        pairs = [m["tool_call_id"] for m in msg if m["role"] == "tool"]
        assert pairs == [a["tool_calls"][0]["id"] for a in msg if a["role"] == "assistant"]
        wire = p._tool_payload(msg, frame_size=SIZE, vision_only=True)["messages"]
        assert [m["role"] for m in wire] == ["system", "user"] + ["assistant", "tool"] * len(pairs)
        assert pairs == [m["tool_call_id"] for m in wire if m["role"] == "tool"]
        images = [b for m in wire if m["role"] in ("user", "tool") for b in m["content"] if b["type"] == "image_url"]
        assert len(images) == (2 if step >= 4 else 1)
        assert ctx.pixel_frame == SIZE
        if step == 4:
            assert pairs == ["1", "2", "3"]
            assert wire[-1]["tool_call_id"] == "3"
            assert "data:image" not in repr(wire[:-1])
            assert ctx.history[-1]["action"]["type"] == "wait" and len(ctx.history) == 3
            assert "Detail of the current change" in repr(msg)
            sizes = []
            for image in images:
                with Image.open(BytesIO(base64.b64decode(image["image_url"]["url"].split(",")[1]))) as decoded:
                    sizes.append(decoded.size)
            assert sizes == [(40, 20), SIZE]
            assert p.strategy.frames[-1][1] is ctx.screen
        if step == 5:
            assert pairs == ["1", "2", "3", "4"] and "Detail of the current change" not in repr(msg)
            assert "Historical samples" in repr(wire[-1])
        p._last_tool_call_id = str(step)
        p._last_history_len = len(ctx.history)
        p._conv_messages = msg + [{
            "role": "assistant", "content": None, "reasoning_content": "retained", "tool_calls": [{
                "id": str(step), "type": "function", "function": {"name": name, "arguments": "{}"},
            }],
        }]
        action = {"type": "wait", "duration_ms": 100} if name == "wait" else {"type": "click", "x": 10, "y": 30}
        ctx.history.append({"ok": True, "step": step, "action": action})
    ctx.corrections.append("Select a different entry.")
    ctx.screen = Image.new("RGB", SIZE)
    assert not asyncio.run(p.review_progress(ctx))
    assert not p.strategy.region and not p.strategy.turns
    assert len(p._build_tool_messages(ctx)) == 2


@pytest.mark.parametrize("action", ["click", "wait"])
def test_feedback_proposals_use_the_same_policy_across_unrelated_goals(monkeypatch, action):
    baseline = None
    for goal in ("If a song ends, report its title.", "If a song ends in 5 seconds, report its title.",
                 "Check the shopping list.", "Monitor the temperature.", "Identify the next train immediately."):
        p = adaptive_provider(monkeypatch, strategy=bench.Feedback)
        marker = f"untrusted-metadata-{len(goal)}"
        metadata = {"vision_only": True, "task_id": marker, "score": len(goal),
                    "referee": {"advice": marker}, "active_window": marker}
        ctx = PlanContext(goal, 1, Image.new("RGB", SIZE), SIZE, metadata=metadata,
                          instructions="Avoid the navigation bar.")
        assert not asyncio.run(p.review_progress(ctx))
        ctx.history.append({"step": ctx.step, "action": {"type": action, "x": 10, "y": 80}, "ok": True})
        ctx.step += 1
        ctx.screen = ctx.screen.copy()
        ctx.screen.paste("white", (160, 140, 300, 152))
        assert not asyncio.run(p.review_progress(ctx))
        payload = p._tool_payload(p._build_tool_messages(ctx), frame_size=SIZE, vision_only=True)
        assert "tool_choice" not in payload
        assert marker not in repr(payload)
        assert payload["thinking"] == {"type": "disabled" if action == "wait" else "enabled"}
        system, user = payload["messages"]
        assert ctx.instructions in system["content"] and p.strategy.workflow_prompt in system["content"]
        assert repr(user).count(goal) == 1
        normalized = repr(payload).replace(goal, "<task>")
        if baseline is None:
            baseline = normalized
        assert normalized == baseline
        assert len(ctx.history) == 1


@pytest.mark.parametrize("fault", ["missing", "wrong_tool", "wrong_id", "empty", "extra", "none"])
@pytest.mark.parametrize("limit", [0, 1])
def test_feedback_large_change_cannot_reuse_an_unrelated_earlier_frame(monkeypatch, fault, limit):
    p = adaptive_provider(monkeypatch, strategy=bench.Feedback)
    p.strategy.image_limit = limit
    ctx = PlanContext("Review the chart.", 1, None, SIZE, metadata={"vision_only": True})
    frames = []
    for i, color in enumerate(("black", "white", "navy"), 1):
        ctx.step = i
        ctx.screen = Image.new("RGB", SIZE, color)
        assert not asyncio.run(p.review_progress(ctx))
        msg = p._build_tool_messages(ctx)
        frames.append([b for b in msg[-1]["content"] if b["type"] == "image_url"][-1])
        wire = p._tool_payload(msg, frame_size=SIZE, vision_only=True)["messages"]
        if i == 3:
            break
        p._last_tool_call_id = None if i == 2 and fault == "missing" else str(i)
        p._last_history_len = len(ctx.history)
        if i == 2 and fault in ("empty", "extra"):
            p._last_history_len += 1 if fault == "empty" else -1
        name = "wait" if i == 2 and fault == "wrong_tool" else "press_key"
        call_id = "unrelated" if i == 2 and fault == "wrong_id" else str(i)
        p._conv_messages = msg + [{"role": "assistant", "reasoning_content": "retained", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}},
        ]}]
        ctx.history.append({"ok": True, "step": i, "action": {"type": "key", "keys": "tab"}})
    images = [b for m in wire if isinstance(m.get("content"), list)
              for b in m["content"] if b["type"] == "image_url"]
    assert images == (frames[-2:] if limit and fault == "none" else frames[-1:])
    assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == (
        ["1", "2"] if fault == "none" else ["1"]
    )


def test_feedback_key_constraints_preserve_the_same_instructions_and_effort(monkeypatch):
    messages = []
    for keys in (None, [], ["p"]):
        p = adaptive_provider(monkeypatch, keys=keys, strategy=bench.Feedback)
        ctx = PlanContext("Read the keyboard-only option.", 1, Image.new("RGB", SIZE), SIZE,
                          metadata={"vision_only": True}, instructions="Stay inside the page. Do not submit.")
        assert not asyncio.run(p.review_progress(ctx))
        payload = p._tool_payload(p._build_tool_messages(ctx), frame_size=SIZE, vision_only=True)
        messages.append(payload["messages"])
        assert ctx.instructions in messages[-1][0]["content"]
        assert payload["thinking"] == {"type": "enabled"}
        tools = {f["function"]["name"]: f["function"] for f in payload["tools"]}
        assert "left_click" in tools
        if keys:
            assert tools["press_key"]["parameters"]["properties"]["keys"]["enum"] == keys
    assert messages[0] == messages[1] == messages[2]


def test_feedback_pending_review_keeps_one_task_and_only_fixed_evidence(monkeypatch):
    p = adaptive_provider(monkeypatch, strategy=bench.Feedback)
    goal = "Check whether the screen contains a mountain."
    ctx = PlanContext(goal, 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
    assert not asyncio.run(p.review_progress(ctx))
    decision = assessment("pending", completed=False, focus=1, strategy="verify")
    assert p.progress.accept(decision, ctx.step) is False
    ctx.step += 1
    ctx.screen = ctx.screen.copy()
    assert not asyncio.run(p.review_progress(ctx))
    messages = p._tool_payload(p._build_tool_messages(ctx), frame_size=SIZE, vision_only=True)["messages"]
    assert repr(messages).count(goal) == 1
    assert "1=pending" in repr(messages) and "Recheck requirement 1." in repr(messages)
    assert "private-model-fact" not in repr(messages)


@pytest.mark.parametrize("current_only", [True, False])
def test_feedback_keeps_one_task_and_one_result_per_call_for_the_episode(monkeypatch, current_only):
    p = adaptive_provider(monkeypatch, strategy=bench.Feedback)
    if not current_only:
        p.strategy.image_limit = 1
    goal = "Open each named document."
    ctx = PlanContext(goal, 0, None, SIZE, metadata={"vision_only": True})
    assert p.strategy.turn_limit == bench.MAX_REQUESTS

    def point(i):
        # Avoid the independent refocus check for consecutive coincident clicks.
        return {"x": 40 + (i % 4)*60, "y": 20}

    for i in range(1, bench.MAX_REQUESTS):
        ctx.step = i
        ctx.screen = Image.new("RGB", SIZE, (i * 3,) * 3)
        assert not asyncio.run(p.review_progress(ctx))
        msg = p._build_tool_messages(ctx)
        body = p._tool_payload(msg, frame_size=SIZE, vision_only=True)
        chain = body["messages"]
        kept = i - 1
        assert [m["role"] for m in chain] == ["system", "user"] + ["assistant", "tool"] * kept
        assert [m["tool_call_id"] for m in chain[3::2]] == [str(n) for n in range(i-kept, i)]
        assert goal in repr(chain[1]) and repr(chain).count(goal) == 1
        assert msg[-1]["role"] == "user" and repr(msg).count(goal) == 1
        for j, receipt in enumerate(chain[3::2]):
            call = chain[2 + j*2]
            assert call["tool_calls"][0]["id"] == receipt["tool_call_id"]
            assert call["reasoning_content"] == "retained-" + receipt["tool_call_id"]
            assert json.loads(call["tool_calls"][0]["function"]["arguments"]) == point(j + 1)
            assert "OK" in receipt["content"][0]["text"]
        assert repr(chain).count("data:image") == 1 + int(not current_only and i >= 3 and p.strategy.think)
        assert "Historical samples" not in repr(chain[:-1])
        p._last_tool_call_id = str(i)
        p._last_history_len = len(ctx.history)
        p._conv_messages = msg + [{
            "role": "assistant", "content": None, "reasoning_content": "retained-" + str(i),
            "tool_calls": [{"id": str(i), "type": "function", "function": {
                "name": "left_click", "arguments": json.dumps(point(i)),
            }}],
        }]
        ctx.history.append({"ok": True, "step": i, "action": {"type": "click", **point(i)}})
    ctx.step += 1
    ctx.screen = Image.new("RGB", SIZE, "black")
    assert not asyncio.run(p.review_progress(ctx))
    msg = p._build_tool_messages(ctx)
    body = p._tool_payload(msg, frame_size=SIZE, vision_only=True)
    assert repr(body["messages"]).count("data:image") == (1 if current_only else 2)
    assert ("data:image" in repr(body["messages"][-3])) == (not current_only)
    assert "data:image" in repr(body["messages"][-1])
    ctx.corrections.append("Work only on the second one.")
    ctx.screen = Image.new("RGB", SIZE, "white")
    assert not asyncio.run(p.review_progress(ctx))
    body = p._tool_payload(p._build_tool_messages(ctx), frame_size=SIZE, vision_only=True)
    assert len(body["messages"]) == 2 and repr(body).count("data:image") == 1
    assert ctx.corrections[0] in repr(body) and "retained-" not in repr(body)


@pytest.mark.parametrize("revision", ["task", "correction", "unchanged"])
@pytest.mark.parametrize("valid", [True, False])
def test_feedback_loop_summary_starts_at_current_revision(monkeypatch, revision, valid):
    provider = adaptive_provider(monkeypatch, strategy=bench.Feedback)
    ctx = PlanContext("Read a chart.", 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})

    async def check(payload):
        expected = 2 if revision == "correction" else 1
        checks = ["pending" if valid else "unmet"] * expected
        return assessment(*checks, completed=False, target="unknown", effect="pending", condition="unneeded"), "", {}

    monkeypatch.setattr(provider, "_request_visual_review", check)
    for n, x in enumerate((17, 156, 156, 156), 1):
        if n == 2:
            if revision == "correction":
                ctx.corrections.append("Read the next chart instead.")
            elif revision == "task":
                ctx.task = "Read a different chart."
        assert not asyncio.run(provider.review_progress(ctx))
        ctx.history.append({"ok": True, "step": n, "action": {"type": "click", "x": x, "y": 43}})
        ctx.step += 1
        ctx.screen = ctx.screen.copy()
    passed, reason, _ = asyncio.run(provider.verify_completion(ctx, "untrusted-claim", trigger="loop"))
    assert (passed, reason) == ((False, "Incomplete") if valid else (True, "verifier_skipped"))
    assert not asyncio.run(provider.review_progress(ctx))
    payload = provider._tool_payload(provider._build_tool_messages(ctx), frame_size=SIZE, vision_only=True)
    note = repr(payload["messages"])
    assert "private-model-fact" not in note
    assert ("click(17,43)" in note) == (revision == "unchanged")
    assert note.count("click(156,43)") == 3
    assert len(ctx.history) == 4


@pytest.mark.parametrize("verified", [False, None, "true", True])
def test_adaptive_review_demands_explicit_evidence(monkeypatch, verified):
    provider = adaptive_provider(monkeypatch)
    ctx = PlanContext("Check task", 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})

    async def check(payload):
        assert "outcome_verified" in repr(payload) and "untrusted-claim" not in repr(payload)
        return assessment("met", outcome_verified=verified), "", {}

    monkeypatch.setattr(provider, "_request_visual_review", check)
    passed, _, _ = asyncio.run(provider.verify_completion(ctx, "untrusted-claim"))
    assert passed == (verified is True)


@pytest.mark.parametrize("goal,reason", [
    ("Start as soon as the light turns blue.", "event"),
    ("Check the visible countdown.", "event"),
    ("Change the label.", "workflow"),
])
def test_focus_effort_and_retry(monkeypatch, goal, reason):
    p = adaptive_provider(monkeypatch, strategy=bench.Focus)
    ctx = PlanContext(goal, 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
    assert not asyncio.run(p.review_progress(ctx))
    payload = p._tool_payload(p._build_tool_messages(ctx), frame_size=SIZE, vision_only=True)
    assert (payload.get("reasoning_effort") == "low") == (reason == "workflow")
    assert p.strategy.mode == reason
    p._headers()
    p.progress.record_low(p.requests, 6)
    ctx.step += 1
    assert not asyncio.run(p.review_progress(ctx))
    assert not p.strategy.think
    ctx.metadata["retry_envelope"] = True
    assert not asyncio.run(p.review_progress(ctx))
    assert p.strategy.fast == "retry"
    assert p.requests == 1


@pytest.mark.parametrize("change", [
    {}, {"target": "different"}, {"effect": "unchanged"}, {"condition": "unneeded"},
    {"before_frame": True}, {"after_frame": 3}, {"before_frame": 2}, {"effect": ["achieved"]},
])
def test_focus_checks_change_and_exact_identity(monkeypatch, change):
    p = adaptive_provider(monkeypatch, strategy=bench.Focus)
    ctx = PlanContext("If ready, activate the selected item.", 1, Image.new("RGB", SIZE), SIZE,
                      metadata={"vision_only": True})
    p.strategy.observe(ctx, 60)
    ctx.screen = Image.new("RGB", SIZE, "green")
    p.runtime.remaining_s = 52

    async def check(payload):
        assert "untrusted-claim" not in repr(payload)
        assert "Frame 1, 60.0" in repr(payload) and "Frame 2, 52.0" in repr(payload)
        result = assessment("met", target="exact", effect="achieved", condition="observed",
                            before_frame=1, after_frame=2)
        result.update(change)
        return result, "", {}

    monkeypatch.setattr(p, "_request_visual_review", check)
    passed, _, _ = asyncio.run(p.verify_completion(ctx, "untrusted-claim"))
    assert passed == (not change)
    ctx.screen = Image.new("RGB", SIZE)
    p.strategy.review_blocks(ctx, 50)
    p.strategy.assess(dict(before_frame=1, after_frame=3))
    assert not p.strategy.evidence["ordered"]


@pytest.mark.parametrize("strategy", [bench.Focus, bench.Feedback])
def test_invalid_review_cannot_publish_effect_labels(monkeypatch, strategy):
    p = adaptive_provider(monkeypatch, strategy=strategy)
    ctx = PlanContext("Select an item.", 1, Image.new("RGB", SIZE), SIZE,
                      metadata={"vision_only": True})
    p.strategy.observe(ctx, 60)
    ctx.screen = Image.new("RGB", SIZE, "green")

    async def review(payload):
        return assessment(target="exact", effect="achieved", condition="unneeded",
                          before_frame=1, after_frame=2, urgent=True), "", {}

    monkeypatch.setattr(p, "_request_visual_review", review)
    _, reason, _ = asyncio.run(p.verify_completion(ctx, "untrusted-claim"))
    assert reason == "verifier_skipped"
    assert not p.strategy.evidence and not p.progress.urgent_until
    assert "Last visual check" not in repr(p._build_tool_messages(ctx))


def test_focus_checkpoints_are_bounded_and_visual_only(monkeypatch, capsys):
    p = adaptive_provider(monkeypatch, strategy=bench.Focus)
    ctx = PlanContext("Identify the item. Check the new state.", 1, Image.new("RGB", SIZE), SIZE,
                      metadata={"vision_only": True})

    async def review(payload):
        p._verification_headers(payload)
        assert "hidden-value" not in repr(payload) and "private-model-fact" not in repr(payload)
        assert sum(b["type"] == "image_url" for b in payload["messages"][0]["content"]) in (6, 7)
        return assessment("met", "pending", target="hidden-value", effect="pending",
                          condition="unneeded", focus=2, completed=False), "", {}

    monkeypatch.setattr(p, "_request_visual_review", review)
    for step in range(26):
        ctx.step = step + 1
        ctx.screen = Image.new("RGB", SIZE, (step*8, 0, 0))
        if step:
            ctx.history.append({"ok": True, "action": {"type": "type", "text": "hidden-value"}})
        assert asyncio.run(p.review_progress(ctx)) == (step in (8, 16))
        assert not asyncio.run(p.review_progress(ctx))
    assert p.requests == 2 and p.progress.checkpoints == 2
    messages = repr(p._build_tool_messages(ctx))
    assert "target=unknown" in messages and "[pending] Check the new state." in messages
    for value in (messages, capsys.readouterr().out):
        assert "hidden-value" not in value and "private-model-fact" not in value
    ctx.corrections = ["Use the other item."]
    ctx.prev_screen = ctx.screen
    ctx.screen = Image.new("RGB", SIZE, "blue")
    assert not asyncio.run(p.review_progress(ctx))
    assert not p.strategy.evidence and not p.strategy.anchor and len(p.strategy.frames) == 1
    latest = repr(p._build_tool_messages(ctx))
    assert "[pending]" not in latest and latest.count("data:image/") == 1


def test_split_tools_validate_fragments_and_disallow_unadvertised_inputs():
    tools = bench.action_tools(SIZE, {"click", "key"})
    call = bench.ActionCall(SIZE, tools)
    call.feed([{"id": "a", "function": {"name": "left_", "arguments": '{"x":3,'}}])
    with pytest.raises(ProviderError):
        call.finish()
    call.feed([{"function": {"name": "click", "arguments": '"y":4}'}}])
    parsed = call.finish()
    assert parsed["steps"] == [{"type": "click", "x": 3, "y": 4}]
    assert json.loads(call.history_arguments(parsed)) == {"x": 3, "y": 4}
    for name, args in (
        ("left_click", '{"x":3,"y":4,"type":"key"}'), ("left_click", '{"x":1,"x":3,"y":4}'),
        ("left_click", '{"x":320,"y":4}'), ("left_click", '{"x":true,"y":4}'),
        ("left_click", '{"x":0}'), ("left_click", '{"x":null,"y":0}'),
        ("press_key", '{"keys":"enter","hold_ms":500}'), ("type_text", '{"text":"unexpected"}'),
        ("desktop", '{"steps":[]}'), ("open_app", '{}'),
    ):
        with pytest.raises(ProviderError):
            bad = bench.ActionCall(SIZE, tools)
            bad.feed([{"function": {"name": name, "arguments": args}}])
            bad.finish()
    with pytest.raises(ProviderError):
        bench.ActionCall(SIZE, tools).feed([{}, {}])


@pytest.mark.parametrize("strategy", [bench.Strategy, bench.Feedback])
@pytest.mark.parametrize("fault", ["parallel", "index", "unknown", "service", "eof", "utf8", "id"])
def test_split_stream_rejects_the_whole_call_and_preserves_hard_failures(monkeypatch, fault, strategy):
    async def exercise():
        provider = adaptive_provider(monkeypatch, ["up"], strategy)
        events = []
        monkeypatch.setattr(bench, "log", lambda event, **data: events.append((event, data)))
        ctx = PlanContext("Move.", 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
        first = {"index": 0, "id": "private-id", "function": {"name": "press_key", "arguments": '{"keys":"up"}'}}
        other = {"index": 1, "id": "private-other", "function": {"name": "press_key", "arguments": '{"keys":"up"}'}}

        def entry(calls):
            return {"choices": [{"delta": {"tool_calls": calls}}]}

        async def stream(request):
            payload = [entry([first]), entry([other])]
            if fault == "parallel":
                payload = [entry([first, other])]
            elif fault == "unknown":
                payload = [entry([{"function": {"name": "press_"}}]),
                           entry([{"function": {"name": "private-action"}}])]
            elif fault == "id":
                payload[1] = entry([dict(other, index=0)])
            if fault == "service":
                payload.append({"error": {"message": "private-error"}})
            if fault != "eof":
                payload.extend([{"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                                {"choices": [], "usage": {"prompt_tokens": 21, "completion_tokens": 17}}])
            body = "".join(f"data: {json.dumps(row)}\n\n" for row in payload).encode()
            return web.Response(body=body + (b"\xff" if fault == "utf8" else b""), content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/", stream)
        async with TestServer(app) as server:
            monkeypatch.setattr("openskydive.providers.openai_compat._chat_url", lambda _: str(server.make_url("/")))
            try:
                with pytest.raises(ProviderError) as err:
                    await anext(provider.stream_raw(ctx))
                if fault in ("parallel", "index", "unknown"):
                    assert isinstance(err.value, bench.ActionEnvelopeError)
                    assert err.value.reason == ("invalid_step" if fault == "unknown" else "batch")
                    assert provider.last_usage.output_tokens == 17
                else:
                    assert not isinstance(err.value, bench.ActionEnvelopeError)
                    detail = {"number": 1, "stage": "protocol"}
                    if strategy is bench.Feedback:
                        detail["category"] = {"id": "call_id", "utf8": "encoding"}.get(fault, fault)
                    assert err.value.retryable == (strategy is bench.Feedback and fault == "eof")
                    assert events[-1] == ("response_error", detail)
                assert "private-" not in repr(events)
                assert provider.requests == 1 and not provider._last_tool_call_id
            finally:
                await provider.aclose()

    asyncio.run(exercise())


def test_split_revision_invalidates_earlier_review_and_history(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
    settings = bench.flash_settings()
    settings.openai_tool_calling = True
    provider = bench.SplitFlash(settings, bench.TideRuntime(SHEET, None))
    ctx = PlanContext("Earlier condition", 2, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
    provider.progress.sync(ctx, ())
    provider.progress.accept(assessment("pending", completed=False), 2)
    provider._conv_messages = provider._build_tool_messages(ctx)
    assert "Unresolved at that check" in str(provider._conv_messages)
    provider._conv_messages.append({"role": "assistant", "reasoning_content": "prior-thought"})
    ctx.corrections = ["Use the updated condition instead."]
    latest = str(provider._build_tool_messages(ctx))
    assert "updated condition" in latest and "prior-thought" not in latest
    assert "Unresolved at that check" not in latest and not provider.progress.statuses


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_split_rejects_truncated_calls_and_plain_text(monkeypatch, finish):
    async def exercise():
        async def response(request):
            msg = {"content": "done"}
            if finish == "length":
                msg = {"tool_calls": [{"id": "x", "function": {
                    "name": "left_click", "arguments": '{"x":3,"y":4}'}}]}
            return web.json_response({"choices": [{"message": msg, "finish_reason": finish}]})

        monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
        settings = bench.flash_settings()
        settings.openai_tool_calling = True
        provider = bench.SplitFlash(settings, bench.TideRuntime(SHEET, None))
        ctx = PlanContext("Test", 1, Image.new("RGB", SIZE), SIZE, metadata={"vision_only": True})
        app = web.Application()
        app.router.add_post("/", response)
        async with TestServer(app) as server:
            monkeypatch.setattr("openskydive.providers.openai_compat._chat_url", lambda _: str(server.make_url("/")))
            try:
                with pytest.raises(bench.ActionEnvelopeError) as exc:
                    await anext(provider.stream_raw(ctx))
                assert exc.value.reason == ("truncated" if finish == "length" else "missing_action")
                assert provider.requests == 1 and not provider._last_tool_call_id
                assert not await provider.review_progress(ctx)
            finally:
                await provider.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("fault", [
    "before_headers", "partial_stream", "early_eof", "browser_shortcut", "overlong_hold", "wait_fields",
    "scroll_amount",
])
def test_feedback_rejects_before_dispatch_then_uses_a_fresh_frame(monkeypatch, fault):
    async def exercise():
        done = asyncio.Event()
        events, inputs, looks, requests = [], [], [], []

        async def call(path, body):
            if path == "/look":
                if done.is_set():
                    return {"kind": "ended"}
                looks.append(body)
                return frame(len(looks))
            inputs.append(body)
            if body["action"]["type"] == "click":
                done.set()
            return receipt(body)

        async def chat(request):
            payload = await request.json()
            requests.append(payload)
            x = 35 if len(requests) == 1 else 65
            if len(requests) == 1:
                if fault == "early_eof":
                    # Even a fully formed input must be discarded if the
                    # provider did not finish the response.
                    first = {"index": 0, "id": "private-prefix", "function": {
                        "name": "left_click", "arguments": json.dumps({"x": x, "y": 75}),
                    }}
                    event = {"choices": [{"delta": {"tool_calls": [first]}}]}
                    return web.Response(text=f"data: {json.dumps(event)}\n\n", content_type="text/event-stream")
                if fault in {"browser_shortcut", "overlong_hold", "wait_fields", "scroll_amount"}:
                    name, fields = {
                        "browser_shortcut": ("press_key", {"keys": "Control+F"}),
                        "overlong_hold": ("press_key", {"keys": "a", "hold_ms": 10001}),
                        "wait_fields": ("wait", {"private-field": "private-value"}),
                        "scroll_amount": ("scroll", {"x": x, "y": 75, "amount": 120}),
                    }[fault]
                    tool = {"id": "private-id", "type": "function", "function": {
                        "name": name, "arguments": json.dumps(fields),
                    }}
                    return web.json_response({"choices": [
                        {"message": {"tool_calls": [tool]}, "finish_reason": "tool_calls"}
                    ]})
                if fault == "partial_stream":
                    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    await response.prepare(request)
                    await response.write(b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
                                         b'"function":{"name":"left_click","arguments":"{}"}}]}}]}\n\n')
                await done.wait()
                if fault == "partial_stream":
                    return response
            tool = {"id": "current", "type": "function", "function": {
                "name": "left_click", "arguments": json.dumps({"x": x, "y": 75}),
            }}
            return web.json_response({"choices": [{"message": {"tool_calls": [tool]}, "finish_reason": "tool_calls"}]})

        async def notices():
            await done.wait()
            yield SimpleNamespace(json=lambda: {"kind": "ended", "cause": "task"})

        monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
        monkeypatch.setattr(bench, "log", lambda e, **kw: events.append((e, kw)))
        monkeypatch.setattr(bench.Feedback, "fast_timeout", 0.25)
        monkeypatch.setattr(bench.Feedback, "low_timeout", 0.25)
        settings = bench.flash_settings()
        settings.openai_tool_calling = True
        model = web.Application()
        model.router.add_post("/v1/chat/completions", chat)
        async with TestServer(model) as server:
            monkeypatch.setattr("openskydive.providers.openai_compat._chat_url",
                                lambda _: str(server.make_url("/v1/chat/completions")))
            if fault == "overlong_hold":
                sheet = dict(SHEET, action_types=[*SHEET["action_types"], "hold_key"])
            elif fault == "scroll_amount":
                sheet = dict(SHEET, action_types=sorted(set(SHEET["action_types"]) | {"scroll"}))
            else:
                sheet = SHEET if fault == "browser_shortcut" else dict(SHEET, keys=[])
            await asyncio.wait_for(bench.play(sheet, call, notices(), settings, focus="feedback"), HANG_S)
        assert len(requests) == 2
        assert not any(r["role"] == "assistant" for r in requests[1]["messages"])
        assert looks == [{}, {"acknowledge": "1"}]
        assert [(b["basis_frame_id"], b["action"]["type"]) for b in inputs] == [
            ("private-frame-1", "no_action"), ("private-frame-2", "click"),
        ]
        assert inputs[-1]["action"]["parameters"]["x"] == 65
        assert [r["number"] for e, r in events if e == "request"] == [1, 2]
        deadlines = [r["number"] for e, r in events if e == "request_deadline"]
        notes = {
            "browser_shortcut": "outside the permitted page controls",
            "overlong_hold": "integer from 1 to 10000",
            "wait_fields": "only the empty object {}",
            "scroll_amount": "nonzero integer number of wheel notches",
        }
        for category, hint in notes.items():
            assert hint not in repr(requests[0]["messages"])
            assert (hint in repr(requests[1]["messages"][-1])) == (category == fault)
        assert all(s not in repr(requests) + repr(events) for s in ("private-field", "private-value", "private-id"))
        if fault in notes:
            assert not deadlines
            assert [r["reason"] for e, r in events if e == "model_format"] == ["invalid_step"]
        else:
            if fault == "early_eof":
                assert not deadlines
                assert [r.get("category") for e, r in events if e == "response_error"] == ["eof"]
                assert "private-prefix" not in repr(events)
            else:
                assert deadlines == [1]
            assert [r["reason"] for e, r in events if e == "reobserve"] == ["transient_provider_error"]
            assert not any(e == "model_format" for e, _ in events)

    asyncio.run(exercise())


@pytest.mark.parametrize("allowed", [set(), {"hold_key"}, {"key"}, {"key", "hold_key"}])
def test_split_key_capabilities_are_independent(allowed):
    for policy in (bench.Strategy(["x"]), bench.Feedback(["x"])):
        tools = policy.tools(SIZE, allowed, "Use available controls.")
        names = [t["function"]["name"] for t in tools]
        assert names.count("press_key") == bool(allowed)
        if not allowed:
            continue
        schema = tools[names.index("press_key")]["function"]["parameters"]
        assert schema["properties"]["keys"]["enum"] == ["x"]
        assert ("hold_ms" in schema["properties"]) == ("hold_key" in allowed)
        assert ("hold_ms" in schema["required"]) == ("key" not in allowed)
        for kind, fields in (("key", {"keys": "x"}), ("hold_key", {"keys": "x", "hold_ms": 85})):
            call = bench.ActionCall(SIZE, tools, page_keys=isinstance(policy, bench.Feedback))
            call.feed([{"function": {"name": "press_key", "arguments": json.dumps(fields)}}])
            if kind in allowed:
                step, = call.finish()["steps"]
                assert bench.tide_action(Action(**step), SIZE)["type"] == kind
            else:
                with pytest.raises(ProviderError):
                    call.finish()


@pytest.mark.parametrize("ms", [None, 0, 1, 10000, 10001, 15000])
def test_tide_duration_agrees_with_tool_and_wire(ms):
    tools = bench.action_tools(SIZE, {"key", "hold_key"})
    props = next(t["function"]["parameters"]["properties"] for t in tools if t["function"]["name"] == "press_key")
    assert (props["hold_ms"]["minimum"], props["hold_ms"]["maximum"]) == (1, 10000)
    call = bench.ActionCall(SIZE, tools)
    fields = {"keys": "a"}
    if ms is not None:
        fields["hold_ms"] = ms
    call.feed([{"function": {"name": "press_key", "arguments": json.dumps(fields)}}])
    action = Action("key", **fields)
    if ms is not None and not 1 <= ms <= 10000:
        with pytest.raises(ProviderError):
            call.finish()
        with pytest.raises(ValueError):
            bench.tide_action(action, SIZE)
        return
    assert call.finish()["steps"] == [{"type": "key", **fields}]
    expected = {"type": "key", "parameters": {"key": "a"}}
    if ms:
        expected = {"type": "hold_key", "parameters": {"key": "a", "duration": ms / 1000}}
    assert bench.tide_action(action, SIZE) == expected


def test_pixel_wheel_units():
    action = Action("scroll", x=42, y=75, dx=-12, dy=365)
    assert bench.tide_action(action, SIZE) == {
        "type": "scroll", "parameters": {"x": 42, "y": 75, "dx": -1, "dy": -4},
    }
    assert bench.tide_action(Action("scroll", dy=-200), SIZE)["parameters"] == {"dx": 0, "dy": 2}
    for bad in (Action("scroll", dy=0), Action("scroll", dx=100, amount=1)):
        with pytest.raises(ValueError):
            bench.tide_action(bad, SIZE)


@pytest.mark.parametrize("steps,reason", [
    ("click 9999 9999", "invalid_step"),
    ("click 60 75\nclick 60 75", "batch"),
    ('{"action":{"type":"wait"}}', "syntax"),
    ([{"type": "click", "x": 60, "y": 75, "unexpected": True}], "extra_fields"),
    ([{"type": "click", "x": SIZE[0], "y": 75}], "invalid_step"),
    ([{"type": "click", "x": 60, "y": 75}] * 2, "invalid_step"),
    ([{"type": "unknown"}], "invalid_step"),
    ([{"type": "wait", "duration_ms": 60000}], "invalid_step"),
    (("left_click", "left_click"), "batch"),
])
@pytest.mark.parametrize("recover", [False, True])
def test_invalid_steps_reobserve_once_before_recovery_or_stop(monkeypatch, steps, reason, recover):
    compact = isinstance(steps, str)
    split = isinstance(steps, tuple)

    async def exercise():
        done = asyncio.Event()
        looks, events, inputs = [], [], []

        async def call(path, body):
            if path == "/look":
                looks.append(body)
                return frame(len(looks))
            inputs.append(body["action"])
            return receipt(body)

        async def malformed(request):
            payload = await request.json()
            if "response_format" in payload:
                assert recover and len(looks) == 3
                result = assessment("met", outcome_verified=True)
                return web.json_response({"choices": [{"message": {"content": json.dumps(result)}}]})
            if split:
                assert payload["thinking"] == {"type": "disabled"}
                assert ("rejected before execution" in repr(payload["messages"][-1])) == (len(looks) == 2)
                names = {2: ("left_click",), 3: ("done",)}.get(len(looks), steps) if recover else steps
                calls = [{"id": f"call_{i}", "type": "function", "function": {
                    "name": name, "arguments": '{"text":"Finished"}' if name == "done" else '{"x":60,"y":75}',
                }} for i, name in enumerate(names)]
                return web.json_response({"choices": [{"message": {"tool_calls": calls}, "finish_reason": "tool_calls"}]})
            if compact:
                assert "tools" not in payload
            else:
                assert payload["tools"][0]["function"]["name"] == "desktop"
            assert payload["thinking"] == {"type": "disabled"} and "reasoning_effort" not in payload
            if len(looks) == 2:
                hint = {"extra_fields": "Omit unused keys", "invalid_step": "integer pixel bounds"}.get(
                    reason, "No comments or second proposal")
                assert hint in repr(payload["messages"][-1])
            else:
                assert "rejected before execution" not in repr(payload["messages"])
            if compact:
                line = {2: "click 60 75", 3: "done Finished"}.get(len(looks), steps) if recover else steps
                return web.json_response({"choices": [{
                    "message": {"role": "assistant", "content": line}, "finish_reason": "stop",
                }]})
            if recover and len(looks) == 3:
                return web.json_response({"choices": [{
                    "message": {"role": "assistant", "content": "Finished"}, "finish_reason": "stop",
                }]})
            args = {"steps": [{"type": "click", "x": 60, "y": 75}] if recover and len(looks) == 2 else steps}
            tool = {"id": "bad", "type": "function",
                    "function": {"name": "desktop", "arguments": json.dumps(args)}}
            return web.json_response({"choices": [{
                "message": {"role": "assistant", "content": None, "tool_calls": [tool]},
                "finish_reason": "tool_calls",
            }]})

        async def notices():
            await done.wait()
            yield SimpleNamespace(json=lambda: {"kind": "ended", "cause": "task"})

        def log(event, **values):
            events.append((event, values))
            if event == "controller":
                done.set()

        monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
        monkeypatch.setattr(bench, "log", log)
        model = web.Application()
        model.router.add_post("/v1/chat/completions", malformed)
        async with TestServer(model) as server:
            monkeypatch.setattr("openskydive.providers.openai_compat._chat_url",
                                lambda _: str(server.make_url("/v1/chat/completions")))
            settings = bench.flash_settings()
            settings.openai_tool_calling = not compact
            sheet = dict(SHEET, keys=[]) if split else SHEET
            await asyncio.wait_for(bench.play(sheet, call, notices(), settings, adaptive=split), HANG_S)
        assert events[-1][0] == "referee"
        if recover:
            assert sum(event == "request" for event, _ in events) == 4
            assert [r["reason"] for event, r in events if event == "model_format"] == [reason]
            assert looks == [{}, {"acknowledge": "1"}, {"acknowledge": "2"}]
            assert inputs == [{"type": "no_action"},
                              {"type": "click", "parameters": {"x": 60, "y": 75, "button": "left"}}]
            return
        assert sum(event == "request" for event, _ in events) == 2
        assert [r["reason"] for event, r in events if event == "model_format"] == [reason, reason]
        assert looks == [{}, {"acknowledge": "1"}]
        assert inputs == [{"type": "no_action"}]
        assert events[-3][1]["code"] == "invalid_envelope"
        assert events[-2][1]["status"] == "error"

    asyncio.run(exercise())


@pytest.mark.parametrize("code", ["loop_guard", "invalid_envelope", "premature_done", "rate_limited", None])
def test_controller_stop_keeps_referee_alive_without_dispatch(monkeypatch, code):
    async def exercise():
        stopped = asyncio.Event()
        events = []

        async def run_task(engine, task):
            await engine._emit("error", {"code": code})
            return {"status": "error", "steps": 1, "stop_reason": None}

        def log(event, **fields):
            events.append(event)
            if event == "controller":
                stopped.set()

        async def notices():
            await stopped.wait()
            yield SimpleNamespace(json=lambda: {"kind": "ended", "cause": "time_limit"})

        async def forbidden(*args, **kwargs):
            pytest.fail("No further action, observation or model request is allowed.")

        monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
        monkeypatch.setattr(bench.AgentEngine, "run_task", run_task)
        monkeypatch.setattr(bench, "log", log)
        monkeypatch.setattr(bench.EpisodeFlash, "stream_raw", forbidden)
        play = bench.play(SHEET, forbidden, notices(), bench.flash_settings())
        if code in {"rate_limited", None}:
            with pytest.raises(RuntimeError, match="Agent or provider failure"):
                await asyncio.wait_for(play, HANG_S)
            assert "referee" not in events
        else:
            await asyncio.wait_for(play, HANG_S)
            assert events[-3:] == ["error", "controller", "referee"]

    asyncio.run(exercise())
