import asyncio
import json

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers.base import PlanContext, Provider, Usage
from openskydive.store import Store


def make_engine(tmp_path, *, provider=None, settings=None, runtime=None):
    settings = settings or Settings(provider="mock", step_delay_ms=0, cursor_speed=0)
    runtime = runtime or VirtualRuntime()
    store = Store(tmp_path / "agent.db")
    events = []
    control = {"approve": True, "on_event": None}
    holder = {}

    async def broadcaster(ev):
        events.append(ev)
        cb = control.get("on_event")
        if cb is not None:
            await cb(ev)
        if ev["type"] == "confirm_request":
            asyncio.get_running_loop().call_soon(holder["engine"].resolve_confirmation, control["approve"])

    engine = AgentEngine(settings, runtime, store, broadcaster=broadcaster, provider=provider)
    holder["engine"] = engine
    return engine, runtime, store, events, control


class UsageDoneProvider(Provider):
    name = "usage-done"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        self.last_usage = Usage(input_tokens=8, output_tokens=5, total_tokens=13)
        yield json.dumps({"action": {"type": "done", "text": "ok"}})


def test_non_streaming_usage_is_counted_once(tmp_path):
    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, stream_actions=False)
    engine, rt, store, events, control = make_engine(tmp_path, provider=UsageDoneProvider(), settings=settings)
    result = asyncio.run(engine.run_task("usage"))
    assert result["status"] == "done"
    assert result["input_tokens"] == 8
    assert result["output_tokens"] == 5
    usage_events = [e for e in events if e["type"] == "usage"]
    assert len(usage_events) == 1
    assert usage_events[0]["data"]["total_tokens"] == 13


class NoopThenDoneProvider(Provider):
    name = "noop-then-done"
    streaming = True

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def stream_raw(self, ctx: PlanContext):
        self.calls += 1
        self.last_usage = Usage(input_tokens=8, output_tokens=5, total_tokens=13)
        if self.calls == 1:
            yield json.dumps({"action": {"type": "noop", "text": "first"}})
        else:
            yield json.dumps({"action": {"type": "done", "text": "second"}})


def test_budget_enforced_between_non_streaming_turns(tmp_path):
    provider = NoopThenDoneProvider()
    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, stream_actions=False, budget_tokens=10)
    engine, rt, store, events, control = make_engine(tmp_path, provider=provider, settings=settings)
    result = asyncio.run(engine.run_task("budget"))
    assert result["status"] == "stopped"
    assert result["stop_reason"] == "budget"
    assert provider.calls == 1
    assert any(e["type"] == "usage_limit" for e in events)
    assert not any(e["type"] == "action" for e in events)


class AskProvider(Provider):
    name = "ask"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        yield json.dumps({"action": {"type": "ask", "text": "Need input"}})


def test_stop_while_waiting_for_user_input(tmp_path):
    async def scenario():
        engine, rt, store, events, control = make_engine(tmp_path, provider=AskProvider())
        asked = asyncio.Event()

        async def on_event(ev):
            if ev["type"] == "ask":
                asked.set()

        control["on_event"] = on_event
        engine.start_task("ask me")
        await asyncio.wait_for(asked.wait(), timeout=2)
        await asyncio.wait_for(engine.stop("user"), timeout=2)
        assert engine.session.status == "stopped"
        assert engine.state == "idle"
        assert any(e["type"] == "stopped" for e in events)

    asyncio.run(scenario())


def test_confirmation_request_id_validation_and_pending_snapshot(tmp_path):
    async def scenario():
        engine, rt, store, events, control = make_engine(tmp_path)
        checked = asyncio.Event()
        seen = {}

        async def on_event(ev):
            if ev["type"] == "confirm_request":
                rid = ev["data"]["request_id"]
                seen["rid"] = rid
                snapshot = engine.status()["confirmation"]
                assert snapshot is not None and snapshot["request_id"] == rid
                seen["wrong"] = engine.resolve_confirmation(True, "not-the-id")
                seen["right"] = engine.resolve_confirmation(True, rid)
                checked.set()

        control["on_event"] = on_event
        result = await asyncio.wait_for(engine.run_task("Send a message: confirm me"), timeout=4)
        assert checked.is_set()
        assert seen["wrong"] is False
        assert seen["right"] is True
        assert result["status"] == "done"
        assert rt.desktop.messages == ["confirm me"]
        assert engine.status()["confirmation"] is None

    asyncio.run(scenario())


class BlockedChunkProvider(Provider):
    name = "blocked-chunk"
    streaming = True

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def stream_raw(self, ctx: PlanContext):
        self.calls += 1
        if self.calls == 1:
            yield json.dumps(
                {
                    "thought": "batch",
                    "message": "",
                    "actions": [
                        {"type": "type", "text": "rm -rf /"},
                        {"type": "done", "text": "must not run in the same chunk"},
                    ],
                }
            )
            return
        yield json.dumps({"action": {"type": "done", "text": "safe finish"}})


def test_action_chunk_cannot_bypass_safety(tmp_path):
    provider = BlockedChunkProvider()
    engine, rt, store, events, control = make_engine(tmp_path, provider=provider)
    result = asyncio.run(engine.run_task("chunk safety"))
    assert result["status"] == "done"
    assert provider.calls == 2
    blocked = [e for e in events if e["type"] == "action" and e["data"].get("blocked")]
    assert len(blocked) == 1
    assert blocked[0]["data"]["action"]["type"] == "type"
    assert not any(e["type"] == "confirm_request" for e in events)
    assert any(e["type"] == "done" and e["data"]["text"] == "safe finish" for e in events)


class MalformedActionProvider(Provider):
    name = "malformed"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        yield json.dumps({"action": {"type": "click"}})


def test_streaming_malformed_action_reports_error(tmp_path):
    engine, rt, store, events, control = make_engine(tmp_path, provider=MalformedActionProvider())
    result = asyncio.run(engine.run_task("bad action"))
    assert result["status"] == "error"
    errors = [e for e in events if e["type"] == "error"]
    assert errors and "invalid JSON action" in errors[0]["data"]["message"]


class SlowNonStreamProvider(Provider):
    name = "slow-non-stream"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        await asyncio.sleep(10)
        yield json.dumps({"action": {"type": "done", "text": "never"}})


def test_stop_cancels_inflight_non_streaming_provider(tmp_path):
    async def scenario():
        settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, stream_actions=False)
        engine, rt, store, events, control = make_engine(tmp_path, provider=SlowNonStreamProvider(), settings=settings)
        engine.start_task("wait forever without streaming")
        await asyncio.sleep(0.1)
        await asyncio.wait_for(engine.stop("user"), timeout=2)
        assert engine.session.status == "stopped"
        assert engine.state == "idle"
        assert engine._stream_task is None

    asyncio.run(scenario())


class SlowProvider(Provider):
    name = "slow"
    streaming = True

    async def stream_raw(self, ctx: PlanContext):
        await asyncio.sleep(10)
        yield json.dumps({"action": {"type": "done", "text": "never"}})


class TakeoverRuntime(VirtualRuntime):
    mode = "real"

    def __init__(self):
        super().__init__()
        self._i = 0

    def cursor_pos(self):
        pos = (0, 0) if self._i == 0 else (100, 0)
        self._i += 1
        return pos


def test_mouse_takeover_pauses_and_stop_cleans_up(tmp_path):
    async def scenario():
        runtime = TakeoverRuntime()
        engine, rt, store, events, control = make_engine(tmp_path, provider=SlowProvider(), runtime=runtime)
        paused = asyncio.Event()

        async def on_event(ev):
            if ev["type"] == "state" and ev["data"].get("state") == "paused":
                paused.set()

        control["on_event"] = on_event
        engine.start_task("wait for tokens")
        await asyncio.wait_for(paused.wait(), timeout=3)
        assert engine.state == "paused"
        await asyncio.wait_for(engine.stop("user"), timeout=2)
        assert engine.session.status == "stopped"
        assert engine.state == "idle"

    asyncio.run(scenario())
