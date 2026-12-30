"""One A/B contract used by the daemon and desktop/tests/voice-input.test.mjs."""

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from openskydive import cli, server
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client.asr import selects_local_asr
from openskydive.config import Settings, load_settings, save_settings
from openskydive.routing import resolve_connection
from openskydive.store import Store

from time_limits import HANG_S


CASES = json.loads(Path(__file__).with_name("connection_cases.json").read_text("utf-8"))


@pytest.mark.parametrize("name,fields,architecture,mode,voice", CASES, ids=[row[0] for row in CASES])
def test_connection_round_trip(tmp_path, name, fields, architecture, mode, voice):
    initial = Settings(**fields)
    path = save_settings(initial, tmp_path / "settings.json")
    assert not {"architecture", "connection", "preset"} & json.loads(path.read_text("utf-8")).keys()
    settings = load_settings(path)
    route = resolve_connection(settings)
    assert route == resolve_connection(initial)
    assert (route.architecture, route.mode, route.voice) == (architecture, mode, voice)
    assert bool(route.problem) == (voice == "unavailable")
    assert selects_local_asr(route.voice, settings.stt_base_url, settings.stt_api_key) == name.startswith("local-asr-")
    public = settings.public_dict()
    assert public["connection"] == route.public()
    assert "speech-test" not in json.dumps(public)
    if mode == "step":
        assert not route.accepts_live_pcm


def test_transcription_secrets_stay_bound_to_the_selected_service():
    settings = Settings(provider="openai", api_key="vision-test", base_url="http://localhost:8000/v1",
                        stt_base_url="http://localhost:8178/v1", stt_api_key="speech-test", voice_input="shared")
    assert settings.effective_stt_base_url == settings.effective_base_url
    assert settings.effective_stt_api_key == "vision-test"
    settings.update({"gateway_url": "localhost:8780", "gateway_profile": "step", "voice_input": "gateway"})
    settings.update({"voice_input": "whisper"})
    assert settings.effective_stt_api_key == "speech-test"
    settings.update({"stt_base_url": "http://localhost:9000/v1", "stt_api_key": "******"})
    assert not settings.effective_stt_api_key
    assert settings.api_key == "vision-test"
    settings.update({"stt_base_url": settings.effective_base_url})
    assert not settings.effective_stt_api_key
    settings.update({"voice_input": "shared"})
    assert settings.effective_stt_api_key == "vision-test"


def test_gateway_optional_review_discloses_origin_only(monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_MONITOR_BASE_URL", "http://user:secret@[::1]:8500/v1/path?key=secret")
    monkeypatch.delenv("OPENSKYDIVE_MONITOR_MODEL", raising=False)
    assert not server._gateway_monitor_origin()
    monkeypatch.setenv("OPENSKYDIVE_MONITOR_MODEL", "review")
    assert server._gateway_monitor_origin() == "http://[::1]:8500"
    monkeypatch.setenv("OPENSKYDIVE_MONITOR_BASE_URL", "https://example.com:invalid/private")
    assert server._gateway_monitor_origin() == "OPENSKYDIVE_MONITOR_BASE_URL"


@pytest.mark.parametrize("command", ["serve", "run", "daemon"])
def test_cli_profile_flags_match_the_ui(command):
    flags = [command] + (["Inspect window"] if command == "run" else [])
    settings = Settings(gateway_url="localhost:8780", gateway_profile="continuous", temporal_context=True)
    parser = cli.build_parser()
    cli._client_profile(parser.parse_args([*flags, "--profile", "step"]), settings)
    assert resolve_connection(settings).mode == "step"
    assert not settings.temporal_context and not settings.realtime
    continuous = parser.parse_args([*flags, "--profile", "continuous"])
    cli._client_profile(continuous, settings)
    assert resolve_connection(settings).continuous and resolve_connection(settings).voice == "off"
    assert settings.realtime and not settings.temporal_context and settings.voice_input == "auto"
    cli._client_profile(parser.parse_args([*flags, "--profile", "continuous", "--realtime"]), settings)
    assert settings.realtime and not settings.temporal_context
    settings.temporal_context = True
    cli._client_profile(continuous, settings)
    assert settings.temporal_context
    prior = Settings(gateway_url="localhost:8780", voice_input="whisper", stt_base_url="http://localhost:8181")
    with pytest.raises(ValueError, match="voice input"):
        cli._client_profile(continuous, prior)
    assert prior.voice_input == "whisper"
    with pytest.raises(ValueError, match="gateway URL"):
        cli._client_profile(parser.parse_args([*flags, "--profile", "continuous"]), Settings())
    with pytest.raises(ValueError, match="cannot be combined"):
        cli._client_profile(parser.parse_args([*flags, "--realtime", "--profile", "step"]), settings)


def _app(settings):
    runtime, store = VirtualRuntime(), Store(":memory:")
    engine = AgentEngine(settings, runtime, store)
    app = server.create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=False)
    return TestClient(TestServer(app)), engine


def test_hint_consent_api_rejects_non_boolean_and_stale_edits_and_resets_on_route_change():
    async def scenario():
        settings = Settings(voice_input="off", grounding_anchor=False)
        client, engine = _app(settings)
        async with client:
            for invalid in (1, "yes", "true", [], None):
                response = await client.put("/api/settings", json={"share_controls": invalid})
                assert response.status == 400 and not settings.controls_shared
            async def save(revision, expected, **fields):
                response = await client.put("/api/settings", json={
                    "share_controls": True, "connection_revision": revision, **fields,
                })
                data = await response.json()
                assert response.status == 200, data
                assert data["share_controls"] is settings.controls_shared is expected
                assert "control_consent" not in data
                return data["connection_revision"]

            revision = await save(0, True)
            assert not settings.grounding_anchor
            revision = await save(revision, False, gateway_url="localhost:8780", gateway_profile="step")
            stale = await client.put("/api/settings", json={"share_controls": True, "connection_revision": 0})
            assert stale.status == 409 and not settings.controls_shared
            revision = await save(revision, True)
            revision = await save(revision, True, stt_base_url="http://localhost:8178")
            revision = await save(revision, False, gateway_profile="continuous")
            revision = await save(revision, True)
            revision = await save(revision, False, vision_only=True)
            assert (await client.put("/api/settings", json={"vision_only": False})).status == 200
            assert not settings.controls_shared
            await engine.close()

    asyncio.run(scenario())


def test_active_task_keeps_inference_and_privacy_fields_fixed():
    async def scenario():
        settings = Settings(provider="mock", voice_input="off", policy="strict")
        client, engine = _app(settings)
        async with client:
            engine.start_task("Delete roadmap.md")
            try:
                for patch in [
                    {"monitor": "auto"}, {"policy": "permissive"}, {"voice_input": "whisper", "stt_base_url": "http://localhost:9001"},
                    {"grounder_api_key_env": "ALTERNATE_KEY"}, {"loop_guard": False}, {"budget_tokens": 500},
                    {"gateway_profile": "step", "gateway_url": "127.0.0.1:18780"},
                ]:
                    previous = settings.to_file_dict()
                    response = await client.put("/api/settings", json=patch)
                    assert response.status == 409 and settings.to_file_dict() == previous
                response = await client.put("/api/settings", json={"voice_tts": True})
                assert response.status == 200 and settings.voice_tts
            finally:
                await engine.stop("fixture complete")
                await engine.close()

    asyncio.run(scenario())


def test_invalid_or_stale_selection_is_atomic_and_never_opens_an_audio_route():
    async def scenario():
        settings = Settings(voice_input="off", policy="guide", api_key="old")
        client, engine = _app(settings)
        async with client:
            original = settings.to_file_dict()
            for invalid in (
                {"voice_input": "clip"}, {"voice_input": "gateway"}, {"voice_input": "whisper"},
                {"voice_input": "x"}, {"voice_input": "shared", "gateway_url": "localhost:8780"},
                {"voice_input": "whisper", "stt_base_url": "https://key@invalid.example.org/v1"},
                {"voice_input": "whisper", "stt_base_url": "file:///tmp/demo"},
            ):
                r = await client.put("/api/settings", json={**invalid, "policy": "permissive", "api_key": "new"})
                assert r.status == 400, (invalid, await r.text())
                assert settings.to_file_dict() == original

            class RealtimeHook:
                async def send_audio(self, _):
                    raise AssertionError("disabled audio sent to hook")

            engine.realtime = RealtimeHook()
            await engine.send_audio(b"\x10\x00" * 320)
            r = await client.post("/api/audio/transcribe", data=b"unused")
            assert r.status == 409
            r = await client.put("/api/settings", json={"connection_revision": 0, "voice_input": "shared"})
            assert (await r.json())["connection_revision"] == 1
            r = await client.put("/api/settings", json={"connection_revision": 0, "voice_input": "off"})
            assert r.status == 409 and settings.voice_input == "shared"
            r = await client.post("/api/audio/transcribe?revision=0", data=b"unused")
            assert r.status == 409
            r = await client.post("/api/session/start", json={"text": "stale", "revision": 0})
            assert r.status == 409
            assert not engine.active

    asyncio.run(scenario())


def test_policy_change_keeps_speech_and_drafts_but_waits_for_the_task(monkeypatch):
    async def scenario():
        received, release = asyncio.Event(), asyncio.Event()

        async def transcribe(**kwargs):
            received.set()
            await release.wait()
            return {"ok": True, "text": "show the clock"}

        monkeypatch.setattr("openskydive.providers.openai_compat.transcribe_openai_compat", transcribe)
        settings = Settings(voice_input="whisper", stt_base_url="http://localhost:8178/v1")
        client, engine = _app(settings)
        async with client:
            speech = asyncio.create_task(client.post("/api/audio/transcribe?revision=0", data=b"sample"))
            await asyncio.wait_for(received.wait(), HANG_S)
            data = await (await client.put("/api/settings", json={"policy": "guide"})).json()
            assert (data["policy"], data["connection_revision"]) == ("guide", 0)
            release.set()
            response = await speech
            assert response.status == 200 and (await response.json())["text"] == "show the clock"

            # A draft opened earlier can still be saved, and it leaves the policy alone.
            data = await (await client.put("/api/settings", json={"connection_revision": 0, "max_steps": 9})).json()
            assert (data["policy"], data["connection_revision"]) == ("guide", 1)
            # Anything beyond the policy still counts as a new connection.
            data = await (await client.put("/api/settings", json={"policy": "strict", "voice_input": "off"})).json()
            assert (data["policy"], data["connection_revision"]) == ("strict", 2)

            monkeypatch.setattr(type(engine), "active", property(lambda self: True))
            for policy in ("guide", "balanced", "off"):
                assert (await client.put("/api/settings", json={"policy": policy})).status == 409
            assert settings.policy == "strict"

    asyncio.run(scenario())


@pytest.mark.parametrize("interrupt", ["settings", "stop"])
def test_in_flight_transcription_expires_after_a_change_or_stop(monkeypatch, interrupt):
    async def scenario():
        received, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def transcribe(**kwargs):
            calls.append(kwargs["base_url"])
            received.set()
            await release.wait()
            return {"ok": True, "text": "old instruction"}

        monkeypatch.setattr("openskydive.providers.openai_compat.transcribe_openai_compat", transcribe)
        settings = Settings(voice_input="whisper", stt_base_url="http://localhost:8178/v1")
        client, engine = _app(settings)
        async with client:
            task = asyncio.create_task(client.post("/api/audio/transcribe?revision=0", data=b"sample"))
            await asyncio.wait_for(received.wait(), HANG_S)
            if interrupt == "settings":
                r = await client.put("/api/settings", json={"voice_input": "off"})
            else:
                r = await client.post("/api/session/stop")
                assert not (await r.json())["stopped"]  # No active task yet.
            assert r.status == 200
            release.set()
            stale = await asyncio.wait_for(task, HANG_S)
            assert stale.status == 409 and "old instruction" not in await stale.text()
            assert calls == ["http://localhost:8178/v1"]
            assert not engine.active

    asyncio.run(scenario())
