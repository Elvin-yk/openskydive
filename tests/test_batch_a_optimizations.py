"""Focused unit tests for Batch A optimizations (UX, UIPI, security, VAD fallback, telemetry)."""

from __future__ import annotations

import asyncio
import ctypes
from ctypes import wintypes
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from PIL import Image
import pytest

from openskydive.actions import Action
from openskydive.agent import AgentEngine, SessionInfo
from openskydive.backends import permissions, real
from openskydive.backends.base import ActionResult
from openskydive.backends.real import RealRuntime
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway.server import _gateway_origin_ok
from openskydive.gateway.streaming_asr import _EnergyVadFallback, _find_sensevoice_base_files
from openskydive.local_commands import LocalCommandRouter
from openskydive.providers.base import ParsedPlan, PlanContext, Usage, build_system_prompt
from openskydive.providers.openai_compat import OpenAICompatProvider, _build_tool_system_prompt, _extract_cached_tokens
from openskydive.safety import SafetyPolicy
from openskydive.server import _same_origin_ok
from openskydive.store import Store


def _engine(runtime=None, settings=None):
    events: list[dict] = []

    async def broadcast(ev):
        events.append(ev)

    eng = AgentEngine(
        settings or Settings(provider="mock", step_delay_ms=0, cursor_speed=0),
        runtime or VirtualRuntime(),
        Store(":memory:"),
        broadcaster=broadcast,
    )
    eng._safety = SafetyPolicy(eng.settings.policy, vision_only=eng.settings.vision_only)
    return eng, events


def test_settle_skips_wait_and_gives_ctrl_t_extra_focus_time():
    async def scenario():
        rt = VirtualRuntime()
        rt.mode = "real"
        sleeps: list[int] = []

        async def fake_sleep(ms, interrupted):
            sleeps.append(ms)
            return False

        rt.sleep_interruptible = fake_sleep
        eng, events = _engine(rt, Settings(provider="mock", ui_settle=True, ui_settle_timeout_ms=500))
        await eng._settle_observation(SimpleNamespace(history=[{"action": {"type": "wait", "duration_ms": 500}}], revision=0))
        assert sleeps == [] and events == []
        await eng._settle_observation(SimpleNamespace(history=[{"action": {"type": "key", "keys": "ctrl+t"}}], revision=0))
        assert sleeps == [350]
        assert events[0]["data"]["settle_cap_ms"] == 350

    asyncio.run(scenario())


def test_l0_arrow_keys_60s_reverse_scroll_and_repeat_nav():
    now = [100.0]
    router = LocalCommandRouter(clock=lambda: now[0])
    for phrase, expected in [("按左方向键", "left"), ("按一下右方向键", "right"), ("左方向键", "left")]:
        plans = router.match(phrase, runtime_mode="real")
        assert plans is not None and plans[0].action.type == "key" and plans[0].action.keys == expected

    router.record_completed(Action(type="scroll", x=100, y=100, amount=8))
    now[0] += 45.0  # within 60s window
    rev = router.match("滚多了", runtime_mode="real")
    assert rev is not None and rev[0].action.type == "scroll" and rev[0].action.amount == -4
    rep = router.match("再来一次", runtime_mode="real")
    assert rep is not None and rep[0].action.type == "scroll" and rep[0].action.amount == 8

    router.record_completed(Action(type="key", keys="pagedown"))
    now[0] += 50.0
    rep_key = router.match("again", runtime_mode="real")
    assert rep_key is not None and rep_key[0].action.type == "key" and rep_key[0].action.keys == "pagedown"

    now[0] += 61.0
    assert router.match("again", runtime_mode="real") is None


def test_cached_tokens_extraction_and_usage_event():
    assert _extract_cached_tokens({"prompt_cache_hit_tokens": 512}) == 512
    assert _extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 256}}) == 256
    assert _extract_cached_tokens({}) == 0

    async def scenario():
        eng, events = _engine()
        session = SessionInfo(id="u1", task="test", started_at=0.0)
        await eng._apply_usage(session, Usage(input_tokens=100, output_tokens=20, total_tokens=120, cached_input_tokens=64))
        assert events[-1]["data"]["prompt_cache_hit_tokens"] == 64
        await eng._apply_usage(session, Usage(input_tokens=10, output_tokens=5, total_tokens=15))
        assert "prompt_cache_hit_tokens" not in events[-1]["data"]

    asyncio.run(scenario())


@pytest.mark.skipif(not real.IS_WIN, reason="Windows pointer dispatch")
def test_uipi_and_obstruction_checks_share_the_same_window_from_point_signature(monkeypatch):
    # A plain Python stub would accept any structure even if a preflight
    # changed the shared ctypes signature between moving and pressing.
    user32 = SimpleNamespace(
        WindowFromPoint=ctypes.CFUNCTYPE(wintypes.HWND, wintypes.POINT)(lambda point: point.x),
        GetAncestor=lambda hwnd, flags: hwnd,
    )
    monkeypatch.setattr(ctypes.windll, "user32", user32)
    monkeypatch.setattr(real, "_user32", user32)
    monkeypatch.setattr(permissions, "win_window_elevated", lambda hwnd: hwnd == 101)
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "91")
    rt = RealRuntime.__new__(RealRuntime)
    rt._shell_windows = lambda: SimpleNamespace(masks=())
    rt._window_identity = lambda hwnd: (hwnd, 91 if hwnd == 102 else 10)
    rt._window_title_win = lambda hwnd: "OpenSkydive"
    events = []
    rt._move_to_win = lambda *args, **kwargs: events.append("move")
    rt._win_button_down = lambda *args: events.append("down")
    rt._win_button_up = lambda *args: events.append("up")

    click = Action("click", x=100, y=200)
    for _ in range(2):
        assert not rt.input_obscured(click)
        result = rt._execute_windows(click, 0)
        assert result.ok, result.detail
    elevated = rt._execute_windows(Action("click", x=101, y=200), 0)
    assert not elevated.ok and elevated.code == "uipi_elevation_required"
    obscured = rt._execute_windows(Action("click", x=102, y=200), 0)
    assert not obscured.ok and obscured.cancelled
    assert events == ["move", "down", "up"] * 2


def test_uipi_precheck_blocks_and_stops_engine_immediately():
    rt = RealRuntime.__new__(RealRuntime)
    with patch("openskydive.backends.real.win_point_elevated", return_value=True):
        res = rt._check_uipi_win(Action(type="click", x=100, y=200))
    assert res is not None and not res.ok and res.code == "uipi_elevation_required"

    async def scenario():
        v = VirtualRuntime()

        async def blocked_exec(action, **kwargs):
            return ActionResult(False, "Target window is running as administrator.", code="uipi_elevation_required")

        v.execute = blocked_exec
        eng, events = _engine(v, Settings(provider="mock", step_delay_ms=0, cursor_speed=0, vision_only=True))
        session = SessionInfo(id="s-uipi", task="Click", started_at=0.0)
        ctx = PlanContext("Click", 1, Image.new("RGB", (1280, 720)), (1280, 720))
        outcome = await eng._handle_plan(session, ctx, ParsedPlan(action=Action(type="click", x=10, y=20)))
        assert outcome == "stopped"
        assert eng.stop_reason == "uipi_elevation_required"
        assert any(e["type"] == "error" and e["data"]["code"] == "uipi_elevation_required" for e in events)

    asyncio.run(scenario())


def test_dns_rebinding_origin_hardening():
    ok_req = make_mocked_request("GET", "/api/health", headers={"Host": "127.0.0.1:9998", "Origin": "http://127.0.0.1:9998"})
    bad_scheme = make_mocked_request("GET", "/api/health", headers={"Host": "127.0.0.1:9998", "Origin": "file://127.0.0.1:9998"})
    evil_origin = make_mocked_request("GET", "/api/health", headers={"Host": "127.0.0.1:9998", "Origin": "http://evil.example:9998"})
    evil_host = make_mocked_request("GET", "/api/health", headers={"Host": "evil.example:9998", "Origin": "http://evil.example:9998"})
    with patch.object(type(ok_req), "remote", "127.0.0.1"):
        assert _same_origin_ok(ok_req) is True
        assert _same_origin_ok(bad_scheme) is False
        assert _same_origin_ok(evil_origin) is False
        assert _same_origin_ok(evil_host) is False
        assert _gateway_origin_ok(ok_req) is True
        assert _gateway_origin_ok(bad_scheme) is False
        assert _gateway_origin_ok(evil_origin) is False
        assert _gateway_origin_ok(evil_host) is False
        # Explicitly allowlisted origin still passes _same_origin_ok.
        assert _same_origin_ok(evil_origin, {"http://evil.example:9998"}) is True


def test_quoted_script_targets_require_confirmation_in_open_app():
    policy = SafetyPolicy("balanced")
    for target in ('"run.bat"', "'deploy.ps1'", '"helper.cmd"', '"tool.vbs"'):
        verdict = policy.assess(Action(type="open_app", text=target))
        assert verdict.decision == "confirm", target


def test_energy_vad_fallback_and_base_files_without_silero(tmp_path):
    vad = _EnergyVadFallback(threshold=0.02, hangover_frames=2)
    silence = np.zeros(512, dtype=np.float32)
    loud = np.full(512, 0.1, dtype=np.float32)
    vad.accept_waveform(silence)
    assert vad.is_speech_detected() is False
    vad.accept_waveform(loud)
    assert vad.is_speech_detected() is True
    vad.accept_waveform(silence)
    assert vad.is_speech_detected() is True  # hangover 1
    vad.accept_waveform(silence)
    assert vad.is_speech_detected() is True  # hangover 2
    vad.accept_waveform(silence)
    assert vad.is_speech_detected() is False

    (tmp_path / "model.int8.onnx").write_bytes(b"m")
    (tmp_path / "tokens.txt").write_text("a\n", encoding="utf-8")
    base = _find_sensevoice_base_files(tmp_path)
    assert base is not None and base[2] is None


def test_click_win_waits_hover_delay_before_mouse_down():
    rt = RealRuntime.__new__(RealRuntime)
    events: list[str] = []
    rt._cursor_pos_win = lambda: (50, 60)
    rt._move_to_win = lambda *a, **kw: events.append("move")
    rt.input_obscured = lambda action: False
    rt._win_button_down = lambda *a, **kw: events.append("down")
    rt._win_button_up = lambda *a, **kw: events.append("up")
    with patch("openskydive.backends.real._input_delay", side_effect=lambda s, *a: events.append(f"delay:{s}")):
        with patch("openskydive.backends.real.time.sleep"):
            rt._click_win(50, 60, "left", 1, 0)
    assert events.index("move") < events.index("delay:0.015") < events.index("down")


def test_prompt_rules_cover_overlays_and_select_all():
    ctx = PlanContext("Edit", 1, Image.new("RGB", (1280, 720)), (1280, 720))
    for text in (build_system_prompt(ctx, single_action=True), _build_tool_system_prompt(ctx)):
        assert "excluded from screenshots" in text
        assert "select all first" in text.lower()
