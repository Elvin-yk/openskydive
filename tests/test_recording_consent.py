"""Consent changes during synthetic tasks. No host desktop, user files or microphone."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from openskydive import server
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings, load_settings, save_settings
from openskydive.store import Store
from tests.controller_fixture import CLICK, DONE, Script

from time_limits import HANG_S, HOLD_S


@asynccontextmanager
async def fixture(home, monkeypatch, *, enabled=True, persist=True):
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(home))
    settings = Settings(provider="mock", policy="permissive", record_trajectory=enabled,
                        cursor_speed=0, local_fast_commands=False, monitor="off", ui_settle=False)
    if persist:
        save_settings(settings)
    runtime, store = VirtualRuntime(), Store(":memory:")
    engine = AgentEngine(settings, runtime, store, provider=Script([CLICK], [DONE], [DONE]))
    app = server.create_app(settings, runtime=runtime, engine=engine, store=store, persist_settings=persist)
    async with TestClient(TestServer(app)) as client:
        yield engine, client


async def recording_event(socket, kind):
    for _ in range(80):
        event = await socket.receive_json(timeout=HANG_S)
        if event["type"] == kind:
            return event
    pytest.fail("Missing recording acknowledgement")


@pytest.mark.parametrize("endpoint", ["http", "settings", "ws"])
def test_disabling_during_a_task_never_records_another_step(tmp_path, monkeypatch, endpoint):
    async def scenario():
        async with fixture(tmp_path, monkeypatch) as (engine, client):
            original = engine._provider_override.stream_raw
            entered = asyncio.Event()
            release = asyncio.Event()

            async def hold(ctx):
                entered.set()
                await release.wait()
                async for part in original(ctx):
                    yield part

            monkeypatch.setattr(engine._provider_override, "stream_raw", hold)
            task = asyncio.create_task(engine.run_task("Adjust the toolbar"))
            try:
                await asyncio.wait_for(entered.wait(), HANG_S)
                assert engine.status()["recording_active"]
                recorder = engine._recorder
                root = recorder.root
                assert len(list(recorder.frames_dir.glob("*.jpg"))) == 1
                if endpoint == "http":
                    response = await client.post("/api/recording", json={"enabled": False})
                    assert not (await response.json())["recording_active"]
                elif endpoint == "settings":
                    response = await client.put("/api/settings", json={"record_trajectory": False})
                    assert not (await response.json())["recording_active"]
                else:
                    async with client.ws_connect("/ws?frames=0") as socket:
                        await socket.send_json({"type": "recording", "enabled": False})
                        assert not (await recording_event(socket, "settings"))["data"]["recording_active"]
                assert not engine.recording_active and not load_settings().record_trajectory
                assert json.loads(recorder.meta_path.read_text("utf-8"))["status"] == "revoked"
                assert not recorder.evidence_path.exists()
                snapshot = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
                response = await client.post("/api/recording", json={"enabled": True})
                assert not (await response.json())["recording_active"] and load_settings().record_trajectory
            finally:
                release.set()
                result = await asyncio.wait_for(task, HANG_S)
            assert result["status"] == "done"
            assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == snapshot
            assert not recorder.jsonl_path.exists()
            second = await engine.run_task("Check the toolbar")
            assert second["status"] == "done" and not engine.recording_active
            assert len(list((tmp_path / "recordings").glob("*/meta.json"))) == 2

    asyncio.run(scenario())


def test_no_new_recorder_until_next_task_and_no_implicit_opt_in(tmp_path, monkeypatch):
    async def scenario():
        async with fixture(tmp_path, monkeypatch, enabled=False) as (engine, client):
            for value in (None, "true", "false", 1, 0, {}, []):
                assert (await client.post("/api/recording", json={"enabled": value})).status == 400
                assert (await client.put("/api/settings", json={"record_trajectory": value})).status == 400
            assert (await client.post("/api/recording", json={})).status == 400
            async with client.ws_connect("/ws?frames=0") as socket:
                await socket.send_json({"type": "recording"})
                assert "boolean" in (await recording_event(socket, "error"))["message"]
            assert not load_settings().record_trajectory and not engine.recording_active
            engine.start_task("Adjust the toolbar")
            assert (await client.post("/api/recording", json={"enabled": True})).status == 200
            await asyncio.wait_for(engine._runner, HANG_S)
            assert load_settings().record_trajectory and not (tmp_path / "recordings").exists()

    asyncio.run(scenario())


def test_revocation_waits_for_one_started_write_and_blocks_late_work(tmp_path, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    write = Path.write_bytes

    def held(path, data):
        if path.suffix == ".jpg":
            started.set()
            assert release.wait(HOLD_S)
        return write(path, data)

    async def scenario():
        async with fixture(tmp_path, monkeypatch) as (engine, client):
            monkeypatch.setattr(Path, "write_bytes", held)
            task = asyncio.create_task(engine.run_task("Adjust the toolbar"))
            try:
                assert await asyncio.to_thread(started.wait, HANG_S)
                recorder = engine._recorder
                disabled = asyncio.create_task(client.post("/api/recording", json={"enabled": False}))
                assert await asyncio.to_thread(recorder._revoked.wait, HANG_S)
                assert not disabled.done() and not engine.recording_active
            finally:
                release.set()
            assert (await disabled).status == 200
            await asyncio.wait_for(task, HANG_S)
            assert recorder.save_frame(901, b"late") is None
            recorder.record_step(step=1, frame_seq=902, frame_rel=None, prev_frame_rel=None, action_norm1000=DONE)
            recorder.finish("done")
            assert not recorder.jsonl_path.exists()
            assert len(list(recorder.frames_dir.iterdir())) == 1
            assert json.loads(recorder.meta_path.read_text("utf-8"))["status"] == "revoked"

    asyncio.run(scenario())


@pytest.mark.parametrize("enabled", [True, False])
def test_recording_persistence_failure_cannot_start_or_extend_collection(tmp_path, monkeypatch, enabled):
    def deny(*args):
        raise PermissionError("private-path")

    async def scenario():
        async with fixture(tmp_path, monkeypatch, enabled=enabled) as (engine, client):
            monkeypatch.setattr(server, "save_settings", deny)
            engine.start_task("Adjust the toolbar")
            response = await client.post("/api/recording", json={"enabled": not enabled})
            assert response.status == 500 and "private-path" not in await response.text()
            assert not engine.recording_active and not engine.settings.record_trajectory
            assert load_settings().record_trajectory is enabled
            await asyncio.wait_for(engine._runner, HANG_S)

    asyncio.run(scenario())
