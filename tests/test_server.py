import asyncio
import json

from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers.base import Provider
from openskydive.server import create_app
from openskydive.store import Store

from time_limits import HANG_S


def test_pointer_edits_sync_clients_and_reject_stale_or_malformed_input():
    async def main():
        runtime = VirtualRuntime()
        overlay = runtime.drawing_overlay()
        overlay.begin_drawing(name="Draw a flag")
        overlay.apply(Action("ink", tool="pen", points=[[200, 200], [200, 300]], color="red"))
        overlay.apply(Action("annotate", shape="rect", x=200, y=200, to_x=260, to_y=230, fill="red"))
        overlay.finish_drawing(None)
        app = create_app(Settings(provider="mock"), runtime=runtime, store=Store(":memory:"), persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/ws?frames=0")
            other = await client.ws_connect("/ws?frames=0")
            start = (await ws.receive_json(timeout=HANG_S))["data"]["overlay"]["items"]
            assert (await other.receive_json(timeout=HANG_S))["data"]["overlay"]["items"] == start
            group = start[0]["group_id"]

            async def sync(socket):
                event = (await socket.receive_json(timeout=HANG_S))["event"]
                assert event["type"] == "overlay_snapshot"
                return event["data"]

            async def edit(**fields):
                await ws.send_json({"type": "edit_drawing", "group_id": group, **fields})
                return await sync(ws)

            for bad in ({"remove": 1}, {"remove": True, "dx": 1, "dy": 1}, {"dx": True, "dy": 0},
                        {"dx": 1.5, "dy": 0}, {"dx": 10, "dy": 0, "scale": 2}, {"dx": 10},
                        {"dx": 0, "dy": 0}, {"dx": 10**100, "dy": 1}, {"remove": True, "group_id": None}):
                rejected = await edit(**bad)
                assert rejected["snapshot"]["items"] == start and "drawing_focus_ms" not in rejected
            moved = await edit(dx=100, dy=-50)
            assert moved == await sync(other) and moved["drawing_focus_ms"] > 50_000
            ink, flag = moved["snapshot"]["items"]
            assert ink["points"] == [[300, 150], [300, 250]] and (flag["to_x"], flag["to_y"]) == (360, 180)
            assert (await edit(dx=100, dy=-50))["snapshot"]["items"] == [ink, flag]
            assert (await edit(remove=True))["snapshot"]["items"] == [ink, flag]
            await other.close()
            other = await client.ws_connect("/ws?frames=0")
            assert (await other.receive_json(timeout=HANG_S))["data"]["overlay"]["items"] == [ink, flag]
            closed = await edit(group_id=ink["group_id"], remove=True)
            assert closed == await sync(other) and not closed["snapshot"]["items"]
            assert closed["drawing_focus_ms"] > 50_000
            assert not (await (await client.get("/api/sessions")).json())["sessions"]
            await ws.close()
            await other.close()

    asyncio.run(main())


def test_http_stop_fallback_is_authenticated_idempotent_and_bound_to_the_original_task():
    class Waiting(Provider):
        async def stream_raw(self, ctx):
            ready.set()
            await asyncio.Event().wait()
            yield ""

    async def main():
        settings = Settings(provider="mock")
        runtime, store = VirtualRuntime(), Store(":memory:")
        engine = AgentEngine(settings, runtime, store, provider=Waiting())
        app = create_app(settings, runtime=runtime, store=store, engine=engine, persist_settings=False,
                         auth_token="local-test")
        headers = {"Authorization": "Bearer local-test"}
        async with TestClient(TestServer(app)) as client:
            sid = engine.start_task("Read the page")
            await asyncio.wait_for(ready.wait(), HANG_S)
            path = f"/api/sessions/{sid}/stop"
            assert (await client.post(path)).status == 401
            assert engine.active
            for _ in range(2):
                response = await client.post(path, headers=headers)
                assert await response.json() == {"session_id": sid, "stopped": True}
                assert not engine.active
            ready.clear()
            next_id = engine.start_task("Read the next page")
            await asyncio.wait_for(ready.wait(), HANG_S)
            assert (await client.post(path, headers=headers)).status == 409
            assert engine.session.id == next_id and engine.active

            # A second stop can arrive while the runner is still releasing input.
            releasing, resume = asyncio.Event(), asyncio.Event()
            release = runtime.release_inputs

            async def delayed_release():
                if engine.session.status == "stopped":
                    releasing.set()
                    await resume.wait()
                await release()

            runtime.release_inputs = delayed_release
            stopping = asyncio.create_task(engine.stop())
            path = f"/api/sessions/{next_id}/stop"
            try:
                await asyncio.wait_for(releasing.wait(), HANG_S)
                response = await client.post(path, headers=headers)
                assert not (await response.json())["stopped"]
            finally:
                resume.set()
                await stopping
            response = await client.post(path, headers=headers)
            assert (await response.json())["stopped"]

    ready = asyncio.Event()
    asyncio.run(main())


def test_http_and_websocket_flow(tmp_path):
    async def main():
        settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0, fps=10)
        runtime = VirtualRuntime()
        store = Store(tmp_path / "server.db")
        app = create_app(settings, runtime=runtime, store=store, persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            r = await client.get("/api/health")
            assert r.status == 200 and (await r.json())["ok"] is True
            r = await client.get("/api/status")
            data = await r.json()
            assert data["runtime"]["mode"] == "virtual"
            assert data["settings"]["provider"] == "mock"
            assert data["streaming"]["last"] is None and data["streaming"]["keyframes_buffered"] == 0

            r = await client.get("/")
            assert r.status == 200 and "OpenSkydive" in await r.text()
            r = await client.get("/static/app.js")
            assert r.status == 200

            r = await client.put("/api/settings", json={"policy": "strict", "fps": 6, "api_key": "********"})
            data = await r.json()
            assert data["policy"] == "strict" and data["fps"] == 6
            await client.put("/api/settings", json={"policy": "balanced"})

            r = await client.post("/api/memories", json={"text": "prefers dark mode"})
            assert r.status == 200
            r = await client.get("/api/memories")
            mems = (await r.json())["memories"]
            assert mems[0]["text"] == "prefers dark mode"
            r = await client.delete(f"/api/memories/{mems[0]['id']}")
            assert (await r.json())["ok"] is True

            r = await client.get("/api/frame.jpg")
            assert r.status == 200 and r.content_type == "image/jpeg"
            assert len(await r.read()) > 1000

            ws = await client.ws_connect("/ws")
            snapshot = await ws.receive_json(timeout=HANG_S)
            assert snapshot["type"] == "snapshot"
            assert snapshot["data"]["settings"]["provider"] == "mock"
            assert snapshot["data"]["overlay"]["items"] == []

            frame_left = False
            for _ in range(30):
                msg = await ws.receive(timeout=HANG_S)
                if msg.type == WSMsgType.TEXT:
                    payload = json.loads(msg.data)
                    if payload["type"] == "frame":
                        streaming = payload["data"]["streaming"]
                        if streaming is None:
                            continue  # initial replayed frame before the frame loop ran
                        frame_left = True
                        assert streaming["seq"] >= 1 and streaming["keyframe"] is True
                        break
            assert frame_left, "expected at least one streamed frame"

            await ws.send_json({"type": "task", "text": "Write a note: server ws test"})
            done = False
            for _ in range(120):
                msg = await ws.receive(timeout=HANG_S)
                if msg.type != WSMsgType.TEXT:
                    continue
                payload = json.loads(msg.data)
                if payload["type"] == "event":
                    ev = payload["event"]
                    if ev["type"] == "done":
                        done = True
                        break
                    if ev["type"] == "error":
                        raise AssertionError(ev["data"])
            assert done
            assert runtime.desktop.notes_text == "server ws test"

            # Confirmation flow over WebSocket.
            await ws.send_json({"type": "task", "text": "Send a message: ws confirm"})
            approved = False
            finished = False
            for _ in range(200):
                msg = await ws.receive(timeout=HANG_S)
                if msg.type != WSMsgType.TEXT:
                    continue
                payload = json.loads(msg.data)
                if payload["type"] == "event":
                    ev = payload["event"]
                    if ev["type"] == "confirm_request":
                        await ws.send_json({"type": "confirm", "approved": True, "request_id": ev["data"]["request_id"]})
                        approved = True
                    elif ev["type"] == "done":
                        finished = True
                        break
            assert approved and finished
            assert runtime.desktop.messages == ["ws confirm"]
            await ws.close()

            r = await client.get("/api/sessions")
            sessions = (await r.json())["sessions"]
            assert any(s["task"] == "Write a note: server ws test" and s["status"] == "done" for s in sessions)
            sid = sessions[0]["id"]
            r = await client.get(f"/api/sessions/{sid}")
            detail = await r.json()
            assert detail["session"]["id"] == sid and len(detail["events"]) > 0

            r = await client.post("/api/session/stop")
            assert (await r.json())["ok"] is True

    asyncio.run(main())
