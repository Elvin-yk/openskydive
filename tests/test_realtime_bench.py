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
from openskydive.providers.base import ProviderError
from openskydive.providers.openai_compat import _decode_direct_compact

from time_limits import HANG_S

SIZE = (320, 180)
SHEET = {
    "protocol_version": "0.3.0", "rules": "turn_based", "clock": "wall",
    "observation": "screenshot", "ended_by": "referee", "time_limit_s": 30,
    "seat_id": "private-seat", "action_types": ["click", "key", "wait"],
    "screen": {"width": SIZE[0], "height": SIZE[1]}, "goal": "Operate the visible controls.",
}


def frame(n):
    buf = BytesIO()
    Image.new("RGB", SIZE, (n, 0, 0)).save(buf, "PNG")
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


def test_direct_tide_episode(monkeypatch, capsys):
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
            payload = await request.json()
            assert payload["model"] == "deepseek-flash"
            context = json.dumps(payload["messages"])
            assert "private-" not in context and "episode-secret" not in context
            assert "image_url" in context and SHEET["goal"] in context
            seen.append(context)
            commands = ["click 160 90", "wait 1", "key down", "done Finished"]
            return web.json_response({
                "choices": [{"message": {"role": "assistant", "content": commands[len(seen)-1]},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "prompt_cache_hit_tokens": 50},
            })

        async def tide(request):
            assert request.headers["Authorization"] == "Bearer episode-secret"
            assert request.headers["Realtime-Protocol-Version"] == "0.3.0"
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
                return web.json_response(frame(len(looks)))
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
            settings.base_url = str(server.make_url("/v1"))
            settings.api_key = "model-secret"
            monkeypatch.setattr(bench, "flash_settings", lambda: settings)
            await asyncio.wait_for(bench.run(str(env.make_url("")).rstrip("/"), "episode-secret"), HANG_S)
        assert len(seen) == 4
        assert looks == [{}, {"acknowledge": "1"}, {"acknowledge": "2"}, {"acknowledge": "3"}]
        assert [x["basis_frame_id"] for x in inputs] == [f"private-frame-{i}" for i in (1, 2, 3)]
        assert [x["action"] for x in inputs] == [
            {"type": "click", "parameters": {"x": 160, "y": 90, "button": "left"}},
            {"type": "no_action"}, {"type": "key", "parameters": {"key": "down"}},
        ]

    asyncio.run(exercise())
    output = capsys.readouterr().out
    assert "secret" not in output and "private-" not in output
    rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert sum(r["input_tokens"] for r in rows if r["event"] == "response") == 400
    assert '"requests": 4' in output
    assert output.index('"event": "controller"') < output.index('"event": "referee"')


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


def test_flash_cap_and_binding(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    saved = Settings(provider="deepseek", base_url="https://unrelated.invalid", api_key="private-key")
    monkeypatch.setattr(bench, "load_settings", lambda: saved)
    with pytest.raises(ValueError):
        bench.flash_settings()
    saved.base_url = "https://api.deepseek.com/v1"
    provider = bench.EpisodeFlash(bench.flash_settings(), bench.TideRuntime(SHEET, None))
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


def test_pixel_wheel_units():
    action = Action("scroll", x=42, y=75, dx=-12, dy=365)
    assert bench.tide_action(action, SIZE) == {
        "type": "scroll", "parameters": {"x": 42, "y": 75, "dx": -1, "dy": -4},
    }
    assert bench.tide_action(Action("scroll", dy=-200), SIZE)["parameters"] == {"dx": 0, "dy": 2}
    for bad in (Action("scroll", dy=0), Action("scroll", dx=100, amount=1)):
        with pytest.raises(ValueError):
            bench.tide_action(bad, SIZE)


def test_invalid_steps_stop_after_reobservation_and_wait_for_verdict(monkeypatch):
    async def exercise():
        done = asyncio.Event()
        looks, events, inputs = [], [], []

        async def call(path, body):
            if path == "/look":
                looks.append(body)
                return frame(len(looks))
            inputs.append(body["action"])
            return receipt(body)

        async def malformed(self, ctx):
            yield _decode_direct_compact("unknown_action", ctx)

        async def notices():
            await done.wait()
            yield SimpleNamespace(json=lambda: {"kind": "ended", "cause": "task"})

        def log(event, **values):
            events.append((event, values))
            if event == "controller":
                done.set()

        monkeypatch.setenv("DEEPSEEK_API_KEY", "model-secret")
        monkeypatch.setattr(bench, "log", log)
        monkeypatch.setattr(bench.EpisodeFlash, "stream_raw", malformed)
        await asyncio.wait_for(bench.play(SHEET, call, notices(), bench.flash_settings()), HANG_S)
        assert looks == [{}, {"acknowledge": "1"}]
        assert inputs == [{"type": "no_action"}]
        assert events[-3][1]["code"] == "invalid_envelope"
        assert events[-2][1]["status"] == "error"
        assert events[-1][0] == "referee"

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
