"""Holo4-35B-A3B client routing, frame-width plumbing and capability probe tests.

All gateway tests use loopback aiohttp fixtures with a fake adapter. No model
weights, GPU, network or credentials are required.
"""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer

from openskydive import server
from openskydive.actions import Action, ParsedPlan
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.cli import _client_profile, build_parser
from openskydive.client.gateway_client import GatewayClient, probe_gateway
from openskydive.client.turns import GatewayTurns
from openskydive.config import Settings, load_settings, save_settings
from openskydive.gateway import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterRegistry,
    AdapterSession,
    InferenceAdapter,
    create_gateway_app,
)
from openskydive.protocol import ProtocolError
from openskydive.routing import HOLO4_PROFILE, resolve_connection
from openskydive.store import Store


def _daemon(settings: Settings):
    runtime, store = VirtualRuntime(), Store(":memory:")
    engine = AgentEngine(settings, runtime, store)
    app = server.create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=False)
    return TestClient(TestServer(app)), engine


def test_holo4_routing_and_import_preview_stay_keyboard_safe():
    from openskydive.settings_import import import_patch

    patch = import_patch({"gateway_url": "http://localhost:8780", "gateway_profile": "holo4", "realtime": False})
    assert patch == {"gateway_url": "http://localhost:8780", "gateway_profile": "holo4",
                     "realtime": False, "voice_input": "off"}
    resolved = resolve_connection(Settings(**patch))
    assert resolved.architecture == "A" and resolved.mode == "step" and resolved.voice == "off"


def test_holo4_routing_is_step_with_external_stt_fallback_and_fail_closed_native():
    settings = Settings(gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE)
    plan = resolve_connection(settings)
    assert plan.architecture == "A" and plan.transport == "gateway"
    assert plan.profile == HOLO4_PROFILE and plan.mode == "step"
    assert plan.voice == "gateway" and not plan.problem and plan.holo4

    # External STT fallback: a configured URL selects independent transcription.
    whisper = resolve_connection(Settings(
        gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE,
        stt_base_url="http://localhost:8178/v1",
    ))
    assert whisper.voice == "whisper" and not whisper.problem
    stream = resolve_connection(Settings(
        gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE,
        voice_input="stream", stt_base_url="http://localhost:17881",
    ))
    assert stream.voice == "stream" and not stream.problem

    # Explicit CrossLink/native audio is a request; the gateway still negotiates
    # audio support and fails closed if the adapter does not advertise it.
    native = resolve_connection(Settings(
        gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE, voice_input="native",
    ))
    assert native.mode == "step" and native.voice == "native" and not native.problem
    assert native.accepts_live_pcm

    # A leftover realtime flag from another route cannot turn Holo4 into B.
    stale = resolve_connection(Settings(
        gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE,
        realtime=True, temporal_context=True,
    ))
    assert stale.mode == "step" and not stale.continuous

    # Whole-clip Omni audio remains a step-profile-only compatibility path.
    clip = resolve_connection(Settings(
        gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE, voice_input="clip",
    ))
    assert clip.voice == "unavailable" and clip.problem


def test_cli_holo4_profile_requires_gateway_and_forces_step():
    parser = build_parser()
    settings = Settings(gateway_url="http://localhost:8780", gateway_profile="continuous",
                        realtime=True, temporal_context=True)
    _client_profile(parser.parse_args(["daemon", "--profile", "holo4"]), settings)
    assert settings.gateway_profile == HOLO4_PROFILE
    assert not settings.realtime and not settings.temporal_context
    assert resolve_connection(settings).mode == "step"
    with pytest.raises(ValueError, match="gateway URL"):
        _client_profile(parser.parse_args(["daemon", "--profile", "holo4"]), Settings())
    with pytest.raises(ValueError, match="cannot be combined"):
        _client_profile(parser.parse_args(["daemon", "--profile", "holo4", "--realtime"]),
                        Settings(gateway_url="http://localhost:8780"))


def test_gateway_frame_width_round_trip_normalization_and_settings_api(tmp_path):
    target = tmp_path / "config.json"
    save_settings(Settings(gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE,
                           gateway_frame_width=1280), target)
    loaded = load_settings(target)
    assert loaded.gateway_frame_width == 1280
    assert loaded.public_dict()["gateway_frame_width"] == 1280
    assert Settings(gateway_frame_width=1024).gateway_frame_width == 0
    assert Settings(gateway_frame_width=True).gateway_frame_width == 0
    assert Settings(gateway_frame_width=1920).gateway_frame_width == 1920

    async def scenario():
        settings = Settings(gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE,
                            voice_input="off", gateway_frame_width=0)
        client, engine = _daemon(settings)
        async with client:
            response = await client.put("/api/settings", json={"gateway_frame_width": 1920})
            assert response.status == 200 and settings.gateway_frame_width == 1920
            for invalid in (1024, True, "1280", None, -1):
                response = await client.put("/api/settings", json={"gateway_frame_width": invalid})
                assert response.status == 400, invalid
                assert settings.gateway_frame_width == 1920
            response = await client.put("/api/settings", json={"gateway_frame_width": 1280})
            assert response.status == 200 and settings.gateway_frame_width == 1280
        await engine.close()

    asyncio.run(scenario())


def test_gateway_client_frame_width_is_explicit_and_still_capped_by_session():
    ws = "ws://127.0.0.1:8780/gateway/v1/ws"
    assert GatewayClient.desktop(ws, profile=HOLO4_PROFILE).max_width == 1920
    assert GatewayClient.desktop(ws, profile=HOLO4_PROFILE, max_width=1280).max_width == 1280
    assert GatewayClient.desktop("ws://example.invalid/gateway/v1/ws", profile=HOLO4_PROFILE).max_width == 1280
    assert GatewayClient.desktop(
        "ws://example.invalid/gateway/v1/ws", profile=HOLO4_PROFILE, max_width=1920,
    ).max_width == 1920
    assert GatewayClient.continuous(ws, max_width=1280).max_width == 1280


class _FixtureSession(AdapterSession):
    def __init__(self):
        self.closed = False

    async def push_frame(self, frame):
        return None

    async def push_audio(self, pcm16):
        return None

    async def infer(self, req):
        if False:  # pragma: no cover - capability preflight never requests a turn
            yield AdapterEvent("turn_completed", {})

    async def cancel(self, turn_id):
        return None

    async def close(self):
        self.closed = True


class _FixtureHolo4Adapter(InferenceAdapter):
    route = "holo4"
    profiles = ("auto", "holo4")

    def __init__(self):
        self.opened = 0
        self.sessions: list[_FixtureSession] = []
        self._caps = AdapterCapabilities(
            modes=("step",), live_vision=False, streaming_actions=False, temporal_frames=1,
            max_actions=3, confidence=True, mtp=False, mtp_layers=0, max_frame_width=1920,
            audio=False, incremental_audio=False, actions=("click", "key", "done"),
            model={
                "id": "Holo4-35B-A3B", "repository": "Hcompany/Holo4-35B-A3B",
                "output": {"default_format": "compact", "max_actions": 3, "confidence_head": False},
                "features": {"audio_crosslink": False, "mtp": False, "confidence_head": False},
            },
        )

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    def runtime_status(self):
        return {
            "route": self.route,
            "model": self._caps.model,
            "readiness": {"state": "ready", "checked": True, "detail": "fixture ready", "checked_at": 1.0},
            "capabilities": {"actions": ["click", "key", "done"], "max_actions": 3,
                             "confidence": True, "mtp": False, "mtp_layers": 0, "max_frame_width": 1920},
        }

    async def open(self, cfg):
        self.opened += 1
        session = _FixtureSession()
        self.sessions.append(session)
        return session


def test_probe_gateway_holo4_step_session_is_capability_only_and_fails_closed():
    async def scenario():
        adapter = _FixtureHolo4Adapter()
        registry = AdapterRegistry()
        registry.register(adapter)
        app = create_gateway_app(registry=registry)
        async with TestServer(app) as test_server:
            ws_url = str(test_server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            report = await probe_gateway(ws_url, profile="holo4", probe_step_session=True)
            assert report["ok"] is True
            assert report["route"] == "holo4"
            assert report["capabilities"]["actions"] == ["click", "key", "done"]
            assert report["capabilities"]["max_actions"] == 3
            assert report["capabilities"]["confidence"] is True
            assert report["capabilities"]["audio"] is False
            assert report["capabilities"]["max_frame_width"] == 1920
            assert report["model"]["id"] == "Holo4-35B-A3B"
            assert report["readiness"]["state"] == "ready"
            assert report["adapters"][0]["route"] == "holo4"
            assert adapter.opened == 1 and all(session.closed for session in adapter.sessions)

            # A missing explicit profile fails closed instead of selecting another adapter.
            missing = await probe_gateway(ws_url, profile="missing-profile", probe_step_session=True)
            assert missing["ok"] is False

            # Native audio requests fail closed when the adapter does not advertise audio.
            client = GatewayClient(ws_url)
            await client.connect()
            try:
                try:
                    await client.create_session(task="Native click", mode="step", profile="holo4", audio=True)
                except ProtocolError as exc:
                    assert exc.code == "unsupported_capability"
                else:  # pragma: no cover
                    raise AssertionError("audio request should fail closed")
            finally:
                await client.close()

    asyncio.run(scenario())


def test_daemon_gateway_test_uses_holo4_step_capability_probe(monkeypatch):
    calls = []

    async def fake_probe(gateway_url, *, token="", timeout_s=8.0, continuous_audio=None,
                         profile=None, probe_step_session=False):
        calls.append((gateway_url, token, continuous_audio, profile, probe_step_session))
        return {"ok": True, "latency_ms": 1, "gateway_url": gateway_url, "modes": ["step"], "capabilities": {}}

    monkeypatch.setattr("openskydive.client.gateway_client.probe_gateway", fake_probe)

    async def scenario():
        settings = Settings(voice_input="off")
        client, engine = _daemon(settings)
        async with client:
            response = await client.post("/api/gateway/test", json={
                "gateway_url": "localhost:8780", "gateway_profile": "holo4",
                "gateway_token": "fixture", "probe_session": True,
            })
            assert response.status == 200
        await engine.close()

    asyncio.run(scenario())
    assert calls == [("ws://localhost:8780/gateway/v1/ws", "fixture", None, "holo4", True)]


def test_gateway_turns_open_forwards_holo4_model_identity_and_readiness():
    class FakeClient:
        connected = True

        def __init__(self):
            self.kwargs = None

        async def connect(self):
            return {}

        async def create_session(self, **kwargs):
            self.kwargs = kwargs
            return {
                "session_id": "s1", "mode": "step", "route": "holo4",
                "capabilities": {"actions": ["click"], "audio": False, "max_actions": 3, "confidence": True},
                "model": {"id": "Holo4-35B-A3B", "repository": "Hcompany/Holo4-35B-A3B"},
                "readiness": {"state": "ready", "checked": True},
            }

    settings = Settings(gateway_url="http://localhost:8780", gateway_profile=HOLO4_PROFILE, voice_input="off")
    plan = resolve_connection(settings, gateway=True)
    client = FakeClient()
    link = GatewayTurns(client, settings, plan)
    created = asyncio.run(link.open("Click Notes", instructions="", transcript=False, has_audio=False, metadata={}))
    assert client.kwargs["profile"] == HOLO4_PROFILE and client.kwargs["mode"] == "step"
    assert created["model"]["id"] == "Holo4-35B-A3B"
    assert created["readiness"]["state"] == "ready"
    assert created["capabilities"]["max_actions"] == 3


def test_agent_action_metadata_forwards_response_confidence_and_chunk_size():
    plan = ParsedPlan(action=Action(type="click", x=1, y=2), confidence=82.4, response_action_count=3)
    assert AgentEngine._plan_meta(plan) == {"confidence": 82.4, "response_action_count": 3}
    assert AgentEngine._plan_meta(ParsedPlan(action=Action(type="done"))) == {}
