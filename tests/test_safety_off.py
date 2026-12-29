"""Explicit unsafe policy='off' opt-in and default-safe regression coverage."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

from aiohttp.test_utils import TestClient, TestServer

from controller_fixture import DONE, Script, assisted, desktop
from time_limits import HANG_S
from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client.scope import TaskScope
from openskydive.config import Settings, load_settings, save_settings
from openskydive.monitor import TwoTierSafety
from openskydive.safety import SafetyPolicy
from openskydive.server import create_app
from openskydive.store import Store


class SpyMonitor:
    def __init__(self):
        self.calls = 0

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        self.calls += 1
        return json.dumps({"decision": "block", "category": "other", "reason": "must not run"})


def test_default_settings_and_bad_legacy_values_remain_protected():
    settings = Settings()
    assert settings.policy == "balanced"
    assert settings.safety_guards_enabled is True
    assert settings.active_takeover_guard is True
    assert settings.active_focus_guard is True
    assert settings.active_loop_guard is True
    public = settings.public_dict()
    assert public["safety_guards_enabled"] is True
    assert public["policies"][-1] == "off"

    # Missing or invalid legacy values still fail closed to the default policy.
    assert Settings(policy="legacy-invalid").policy == "balanced"
    assert Settings(policy="legacy-invalid").safety_guards_enabled is True


def test_off_policy_settings_file_round_trip_and_legacy_fallback(tmp_path):
    path = tmp_path / "config.json"
    save_settings(Settings(provider="mock", policy="off"), path)
    loaded = load_settings(path)
    assert loaded.policy == "off"
    assert loaded.safety_guards_enabled is False
    assert loaded.active_takeover_guard is False
    assert loaded.active_focus_guard is False
    assert loaded.active_loop_guard is False
    assert loaded.public_dict()["safety_guards_enabled"] is False

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.pop("policy", None)
    path.write_text(json.dumps(raw), encoding="utf-8")
    legacy = load_settings(path)
    assert legacy.policy == "balanced" and legacy.safety_guards_enabled is True


def test_off_policy_allows_everything_including_catastrophic_and_guide_is_separate():
    off = SafetyPolicy("off")
    for action in (
        Action(type="type", text="rm -rf /"),
        Action(type="type", text="shutdown /s"),
        Action(type="key", keys="ctrl+alt+delete"),
        Action(type="click", x=1, y=1, label="Pay invoice"),
        Action(type="open_app", text="Terminal"),
    ):
        verdict = off.assess(action, active_window="1Password", point_context="Send message")
        assert (verdict.decision, verdict.category) == ("allow", "disabled")
    assert SafetyPolicy("off", vision_only=True).assess(Action(type="open_app", text="Terminal")).decision == "allow"
    assert SafetyPolicy.summary("off").startswith("UNSAFE")

    # Default and Guide behavior did not change.
    assert SafetyPolicy().assess(Action(type="type", text="rm -rf /")).decision == "block"
    assert SafetyPolicy("balanced").assess(Action(type="click", x=1, y=1, label="Pay now")).decision == "confirm"
    guide = SafetyPolicy("guide")
    assert guide.assess(Action(type="click", x=1, y=1)).category == "guide_readonly"
    assert guide.assess(Action(type="type", text="hello")).decision == "block"
    assert SafetyPolicy("invalid").assess(Action(type="type", text="rm -rf /")).decision == "block"


def test_off_policy_never_escalates_to_monitor():
    action = Action(type="type", text="rm -rf /")
    spy = SpyMonitor()
    off_safety = TwoTierSafety(SafetyPolicy("off"), monitor_provider=spy, mode="auto")
    assert off_safety.mode == "off"
    verdict, trace = asyncio.run(off_safety.assess(action, task="danger"))
    assert verdict.decision == "allow" and verdict.category == "disabled"
    assert spy.calls == 0 and len(trace) == 1

    # The same monitor still reviews and blocks under the default policy.
    default_spy = SpyMonitor()
    verdict, trace = asyncio.run(
        TwoTierSafety(SafetyPolicy("balanced"), monitor_provider=default_spy, mode="auto").assess(action)
    )
    assert verdict.decision == "block" and default_spy.calls == 1 and len(trace) == 2


def test_off_preserves_guide_and_explicit_read_only_task_scope():
    scope = TaskScope().restrict("只标注设置图标的位置，不要点击")
    assert scope.read_only
    downgraded = scope.propose(Action(type="click", x=10, y=10), (1280, 800))
    assert downgraded.type == "annotate"


def test_off_agent_executes_blocked_action_without_confirmation_and_reports_status():
    async def scenario():
        plan = Script([{"type": "type", "text": "rm -rf /"}], [DONE])
        async with desktop("direct", plan, policy="off") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Run the command"), HANG_S)
            assert result["status"] == "done"
            assert not any(e["type"] == "confirm_request" for e in result["events"])
            assert not any(e["type"] == "action" and e["data"].get("blocked") for e in result["events"])
            typed = [
                e["data"] for e in result["events"]
                if e["type"] == "action" and e["data"]["action"]["type"] == "type"
            ]
            assert typed and typed[0]["ok"] and not typed[0].get("blocked")
            assert rt.execute.await_count == 1
            safety = [e["data"] for e in result["events"] if e["type"] == "safety"]
            assert safety[0]["decision"] == "allow" and safety[0]["category"] == "disabled"
            assert safety[0]["policy"] == "off" and safety[0]["safety_guards_enabled"] is False
            running = next(
                e["data"] for e in result["events"]
                if e["type"] == "state" and e["data"].get("state") == "running"
            )
            assert running["policy"] == "off" and running["safety_guards_enabled"] is False
            status = engine.status()
            assert status["policy"] == "off" and status["safety_guards_enabled"] is False

    asyncio.run(scenario())


def test_off_agent_skips_confirmation_for_risky_click_and_model_confirm():
    async def scenario():
        plan = Script(
            [{"type": "click", "x": 500, "y": 300, "label": "Pay now"}],
            [{"type": "confirm", "x": 500, "y": 300, "duration_ms": 500, "label": "continue the payment"}],
            [DONE],
        )
        async with desktop("direct", plan, policy="off") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Click pay"), HANG_S)
            assert result["status"] == "done"
            assert not any(e["type"] == "confirm_request" for e in result["events"])
            actions = [e["data"] for e in result["events"] if e["type"] == "action"]
            assert any(a["action"]["type"] == "click" and a["ok"] for a in actions)
            assert any(a["action"]["type"] == "confirm" and a["ok"] for a in actions)
            assert rt.execute.await_count == 1

    asyncio.run(scenario())


def test_default_policy_agent_still_blocks_catastrophic_action():
    async def scenario():
        plan = Script([{"type": "type", "text": "rm -rf /"}])
        async with desktop("direct", plan) as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Run the command"), HANG_S)
            assert result["status"] == "stopped" and result["stop_reason"] == "safety_blocked"
            rt.execute.assert_not_awaited()
            assert not any(e["type"] == "confirm_request" for e in result["events"])
            safety = [e["data"] for e in result["events"] if e["type"] == "safety"]
            assert safety[0]["decision"] == "block"
            assert safety[0]["policy"] == "balanced" and safety[0]["safety_guards_enabled"] is True

    asyncio.run(scenario())


def test_off_agent_does_not_construct_or_call_monitor():
    async def scenario():
        spy = SpyMonitor()
        settings = Settings(
            provider="mock", local_fast_commands=False, cursor_speed=0, step_delay_ms=0,
            grounding_anchor=False, ui_settle=False, policy="off", monitor="auto",
            takeover_guard=True, focus_guard=True, loop_guard=True,
        )
        runtime = VirtualRuntime()
        runtime.execute = AsyncMock(return_value=ActionResult())
        store = Store(":memory:")
        plan = Script([{"type": "type", "text": "rm -rf /"}], [DONE])
        engine = AgentEngine(settings, runtime, store, provider=plan, monitor_provider=spy)
        try:
            result = await asyncio.wait_for(engine.run_task("Run the command"), HANG_S)
            assert result["status"] == "done"
            assert spy.calls == 0
            assert engine._monitor_provider is None
            assert engine._safety is not None and engine._safety.policy == "off"
            assert not any(e["type"] == "confirm_request" for e in result["events"])
        finally:
            await engine.close()
            store.close()

    asyncio.run(scenario())


class MovingCursorRuntime(VirtualRuntime):
    mode = "real"

    def __init__(self):
        super().__init__()
        self._i = 0

    def cursor_pos(self):
        pos = (0, 0) if self._i == 0 else (400, 0)
        self._i += 1
        return pos


def test_off_disables_mouse_takeover_guard_without_changing_saved_toggle():
    async def scenario():
        settings = Settings(
            provider="mock", local_fast_commands=False, cursor_speed=0, step_delay_ms=0,
            grounding_anchor=False, ui_settle=False, policy="off", takeover_guard=True,
        )
        runtime = MovingCursorRuntime()
        store = Store(":memory:")
        plan = Script([{"type": "key", "keys": "left"}], [DONE])
        engine = AgentEngine(settings, runtime, store, provider=plan)
        try:
            result = await asyncio.wait_for(engine.run_task("Press left"), HANG_S)
            assert result["status"] == "done"
            assert not any(
                e["type"] == "state" and e["data"].get("state") == "paused" for e in result["events"]
            )
            assert engine.settings.takeover_guard is True
            assert engine.settings.active_takeover_guard is False
        finally:
            await engine.close()
            store.close()

    asyncio.run(scenario())


def test_off_disables_focus_guard_input_block():
    async def scenario():
        plan = Script([{"type": "type", "text": "stray text"}], [DONE])
        async with desktop(
            "direct", plan, policy="off", focus_guard=True, focus_guard_windows="Confidential",
        ) as (engine, rt):
            assisted(engine, rt)
            title = "Confidential - Chromium"
            rt.foreground_window_title = lambda: title
            rt.capture_foreground = lambda: (title, False)
            result = await asyncio.wait_for(engine.run_task("Type stray text"), HANG_S)
            events = [e["data"] for e in result["events"] if e["type"] == "action"]
            assert any(
                e["action"]["type"] == "type" and e["ok"] and not e.get("focus_blocked")
                for e in events
            )
            rt.execute.assert_awaited()
            assert engine.settings.focus_guard is True
            assert engine.settings.active_focus_guard is False

    asyncio.run(scenario())


def test_desktop_settings_expose_off_policy_with_visible_warning_and_type():
    root = Path(__file__).resolve().parents[1]
    types = (root / "desktop/src/shared/types.ts").read_text(encoding="utf-8")
    ui = (root / "desktop/src/settings/SettingsApp.tsx").read_text(encoding="utf-8")
    assert 'export type SafetyPolicy = "strict" | "balanced" | "permissive" | "guide" | "off";' in types
    assert "policy: SafetyPolicy;" in types
    assert "safety_guards_enabled?: boolean;" in types
    assert '<option value="off">' in ui
    assert 'className="safety-warning" role="alert"' in ui


def test_settings_api_accepts_off_validates_and_reports_status_and_health():
    async def scenario():
        settings = Settings(provider="mock", voice_input="off")
        runtime = VirtualRuntime()
        store = Store(":memory:")
        app = create_app(settings, runtime=runtime, store=store, persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            health = await (await client.get("/api/health")).json()
            assert health["policy"] == "balanced" and health["safety_guards_enabled"] is True
            payload = await (await client.get("/api/status")).json()
            assert payload["settings"]["policy"] == "balanced"
            assert payload["settings"]["safety_guards_enabled"] is True
            assert payload["status"]["policy"] == "balanced"
            assert payload["status"]["safety_guards_enabled"] is True

            for invalid in ({"policy": "unsafe"}, {"policy": 1}, {"policy": None}):
                r = await client.put("/api/settings", json=invalid)
                assert r.status == 400, (invalid, await r.text())
                assert settings.policy == "balanced"

            r = await client.put("/api/settings", json={"policy": "off"})
            assert r.status == 200
            data = await r.json()
            assert data["policy"] == "off" and data["safety_guards_enabled"] is False
            assert "off" in data["policies"]
            assert settings.policy == "off" and settings.safety_guards_enabled is False

            health = await (await client.get("/api/health")).json()
            assert health["policy"] == "off" and health["safety_guards_enabled"] is False
            payload = await (await client.get("/api/status")).json()
            assert payload["status"]["policy"] == "off"
            assert payload["status"]["safety_guards_enabled"] is False
            assert payload["settings"]["policy"] == "off"

            r = await client.put("/api/settings", json={"policy": "guide"})
            assert r.status == 200
            data = await r.json()
            assert data["policy"] == "guide" and data["safety_guards_enabled"] is True

    asyncio.run(scenario())
