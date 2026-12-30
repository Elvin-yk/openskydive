"""Real client and WebSocket transports. Model and desktop are isolated doubles."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, JpegImagePlugin

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.backends.windows_uia import WindowsControls
from openskydive.client.gateway_client import GatewayClient, GatewayConnectionError
from openskydive.config import Settings
from openskydive.drawing import SKETCH_GUIDE, TARGET_GUIDE
from openskydive.gateway import AdapterRegistry, create_gateway_app
from openskydive.gateway.continuous import ContinuousInput
from openskydive.gateway.local_omni import LocalOmniAdapter, TurnCancelledError, _LocalOmniRuntime
from openskydive.gateway.omni_live import MediaPrefix
from openskydive.gateway.server import GATEWAY_APP_KEY
from openskydive.gateway.stt import GatewaySTT
from openskydive.protocol import ProtocolError
from openskydive.protocol.gateway_v1 import MAX_SPEECH_SAMPLES
from openskydive.server import create_app
from openskydive.store import Store
from openskydive.ui_elements import Control, ControlSnapshot

from time_limits import HANG_S, HOLD_S


class ProbeRuntime:
    """Exercise the real prefill mailbox and decoder scheduling without torch."""

    compact = False
    kv_mode = "prefix"

    def __init__(self):
        self._lock = threading.Lock()
        self.frames = []
        self.goals = []
        self.observations = []
        self.guidance = []
        self.decoding = threading.Event()
        self.hold = threading.Event()
        self.hold_prefill = threading.Event()
        self.prefilling = threading.Event()
        self.fail = False
        self.reply = {"action": {"type": "click", "x": 34, "y": 42}}

    def ensure_loaded(self):
        pass

    def prefetch_vision(self, state, jpeg):
        self.frames.append((jpeg, b""))
        return True

    def prefill_media(self, state, jpeg, pcm, previous, *, visual=None, speech=None, prior=None):
        self.prefilling.set()
        if self.fail:
            raise RuntimeError("unavailable")
        deadline = time.monotonic() + HOLD_S
        while self.hold_prefill.is_set() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.frames.append((jpeg, pcm))
        if visual is not None:
            assert visual.cache == (jpeg, b"", previous)
        else:
            visual = MediaPrefix((jpeg, b"", previous), 8, 8)
        if speech is not None:
            assert pcm and speech == {"pcm": pcm}
        return MediaPrefix((jpeg, pcm, previous), 10, 10, visual, {"pcm": pcm}) if pcm else visual

    def generate(self, *, session_state, task, curr_jpeg, audio_pcm16, cancel_event, **kwargs):
        with self._lock:
            live = session_state.live
            pcm = audio_pcm16 or b""
            prev = kwargs["prev_jpeg"] or b""
            assert live.bind(curr_jpeg, pcm, prev).cache == (curr_jpeg, pcm, prev)
            self.goals.append((task, pcm, curr_jpeg))
            self.observations.append(kwargs.get("observation", ""))
            self.guidance.append(kwargs.get("user_messages", []))
            self.decoding.set()
            deadline = time.monotonic() + HOLD_S
            while self.hold.is_set() and time.monotonic() < deadline:
                if cancel_event.wait(0.005):
                    raise TurnCancelledError
                live.between_tokens()
            return json.dumps(self.reply), 10, 5, 0


@asynccontextmanager
async def deployment(*, native=True, vision=True, tokens=None, max_sessions=None, runtime=None):
    registry = AdapterRegistry()
    adapter = LocalOmniAdapter(kv_mode="prefix", route="probe")
    adapter._runtime = probe = runtime if runtime is not None else ProbeRuntime()
    adapter._caps = replace(adapter.capabilities(), live_vision=vision, incremental_audio=native)
    registry.register(adapter)
    app = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"),
                             auth_tokens=tokens, max_sessions=max_sessions)
    async with TestServer(app) as server:
        try:
            yield str(server.make_url("/")).rstrip("/"), probe, app[GATEWAY_APP_KEY]
        finally:
            if hasattr(probe, "unblock"):
                probe.unblock()


@asynccontextmanager
async def session(url, audio=True):
    client = GatewayClient(url)
    try:
        await client.connect()
        await client.create_session(mode="realtime", profile="continuous", task="", audio=audio)
        yield client
    finally:
        await client.close()


async def frame(client, color="white"):
    image = Image.new("RGB", (320, 192), color)
    seq, _, jpeg = await client.send_frame(image, screen_size=image.size)
    return seq, jpeg


async def wait_until(condition, seconds=HANG_S):
    async def wait():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), seconds)


async def progress(client, stage="prefill", **fields):
    async def wait():
        while True:
            e = await client.media_events.get()
            if e["stage"] == stage and all(e.get(k) == v for k, v in fields.items()):
                return e

    return await asyncio.wait_for(wait(), HANG_S)


async def drain(client, until="turn.completed"):
    events = []
    while True:
        e = await client.next_event(timeout=HANG_S)
        assert e, events
        events.append(e)
        if e["type"] == until:
            return events
        assert e["type"] not in {"turn.failed", "error", "turn.cancelled"}, e


@pytest.mark.parametrize("profile", ["step", "continuous"])
def test_idle_session_closes_cleanly_without_cancelling_a_pending_receive(profile):
    async def run():
        async with deployment() as (url, _, gateway):
            client = GatewayClient(url)
            await client.connect()
            await client.create_session(
                task="Check connection" if profile == "step" else "", profile=profile,
                mode="step" if profile == "step" else "realtime", audio=False,
            )
            socket = client._ws
            await asyncio.wait_for(client.close(), HANG_S)
            assert socket.closed and socket.close_code == 1000
            assert client._reader_task is None and not client.session_id
            await wait_until(lambda: not gateway.sessions)
            await client.close()

    asyncio.run(run())


def test_continuous_and_step_compete_for_one_slot_and_release_it_on_disconnect():
    async def run():
        async with deployment(max_sessions=1) as (url, _, gateway):
            keyboard = GatewayClient(url)
            try:
                await keyboard.connect()
                async with session(url) as live:
                    with pytest.raises(ProtocolError) as error:
                        await keyboard.create_session(task="Read the clock", mode="step", profile="step")
                    assert error.value.code == "rate_limited" and list(gateway.sessions) == [live.session_id]
                    await live._close_transport()
                    await wait_until(lambda: not gateway.sessions)
                await keyboard.create_session(task="Read the clock", mode="step", profile="step")
                with pytest.raises(ProtocolError) as error:
                    async with session(url):
                        pytest.fail("Gateway admitted a second model session")
                assert error.value.code == "rate_limited" and list(gateway.sessions) == [keyboard.session_id]
            finally:
                await keyboard.close()

    asyncio.run(run())


def test_no_implicit_route_or_placeholder_task():
    async def run():
        async with deployment(native=False) as (url, probe, _):
            async with session(url, audio=False) as client:
                assert client.session_capabilities["live_vision"]
                assert not client.session_capabilities["incremental_audio"]
                with pytest.raises(GatewayConnectionError):
                    await client.begin_speech(0)
            async with deployment(vision=False) as (other, _, _):
                with pytest.raises(ProtocolError):
                    async with session(other, audio=False):
                        pytest.fail("clip-only adapter accepted a continuous session")
            with pytest.raises(ProtocolError):
                async with session(url):
                    pytest.fail("visual adapter accepted speech")
            client = GatewayClient(url)
            try:
                await client.connect()
                with pytest.raises(ProtocolError):
                    await client.create_session(mode="realtime", profile="continuous", task="placeholder")
            finally:
                await client.close()
            assert not probe.goals

    asyncio.run(run())


def test_media_sequence_and_revision_validation():
    media = ContinuousInput(True, AsyncMock())
    start = dict(type="media.begin", utterance=1, capture_ms=1)
    pcm = b"\x02\x01" * 1600
    chunk = dict(type="media.append", utterance=1, offset=0, pcm=base64.b64encode(pcm).decode())
    end = dict(type="media.end", utterance=1, offset=1600)
    with pytest.raises(ProtocolError):
        media.audio(chunk)
    media.audio(start)
    assert media.audio(chunk)
    assert not media.audio(chunk)
    for invalid in [
        start, dict(chunk, offset=1601), dict(chunk, pcm="!"), dict(chunk, pcm="AA=="),
        dict(chunk, pcm="AAAAAA=="), dict(chunk, utterance=2), dict(chunk, offset=True),
        dict(end, offset=1601), dict(end, offset=0), dict(chunk, pcm="A" * 45_000),
    ]:
        with pytest.raises(ProtocolError):
            media.audio(invalid)
    assert bytes(media.pcm) == pcm
    with pytest.raises(ProtocolError):
        media.activate({"revision": 1, "text": "early"}, 0)
    assert media.audio(end)
    with pytest.raises(ProtocolError):
        media.activate({"revision": 1, "text": "substitution"}, 0)
    assert media.activate({"revision": 1, "utterance": 1}, 5) == ""
    for request, seq in [({"revision": 1}, 5), ({"revision": 0}, 6), ({}, 8)]:
        with pytest.raises(ProtocolError):
            media.require_goal(request, seq)
    media.require_goal({"revision": 1}, 6)
    with pytest.raises(ProtocolError):
        media.require_goal({"revision": 1}, 6)
    media.clear()
    assert not media.pcm
    with pytest.raises(ProtocolError):
        media.activate({"revision": 1, "text": "stale"}, 6)
    with pytest.raises(ProtocolError):
        media.audio(start)
    media.audio(dict(start, utterance=2))
    media.pcm.extend(bytes(MAX_SPEECH_SAMPLES * 2))
    with pytest.raises(ProtocolError):
        media.audio(dict(chunk, utterance=2, offset=MAX_SPEECH_SAMPLES))


def test_incremental_media_before_goal_and_while_decoding():
    async def run():
        async with deployment() as (url, probe, gw), session(url) as client:
            sid = client.session_id
            _, pinned = await frame(client)
            await progress(client, samples=0)
            await client.begin_speech(100)
            pcm = b"\x01\x02" * 8000
            await client.send_audio(pcm)
            await progress(client, samples=8000, utterance=1, visual_reused=True)
            assert probe.frames[-1] == (pinned, pcm)
            assert not probe.goals and not gw.sessions[sid].live.media.complete
            await client.send_audio(pcm[:1600])
            await client.end_audio()
            await progress(client, samples=8800, visual_reused=True)
            assert not probe.goals
            await client.set_goal("", spoken=True)
            seq, _ = await frame(client)
            probe.hold.set()
            await client.request_turn(obs_seq=seq, step=1, include_prev=False)
            await progress(client, "bind", reused=True)
            await wait_until(probe.decoding.is_set)
            changed, new_frame = await frame(client, "red")
            await progress(client, "vision", frame_seq=changed, samples=0)
            probe.hold.clear()
            events = await drain(client)
            assert all(e["revision"] == 1 for e in events)
            assert [e["type"] for e in events].count("action") == 1
            assert probe.goals == [("", pcm + pcm[:1600], pinned)]
            assert probe.frames[-1][0] == new_frame
            await client.media_control("goal.clear")
            assert not gw.sessions[sid].live.media.pcm
            await client.set_goal("new goal")
            seq, new_frame = await frame(client, "blue")
            await client.request_turn(obs_seq=seq, step=1, include_prev=False)
            assert all(e["revision"] == 2 for e in await drain(client))
            assert probe.goals[-1] == ("new goal", b"", new_frame)
        assert not gw.sessions

    asyncio.run(run())


def test_reject_early_or_stale_turn_and_late_pcm():
    async def run():
        async with deployment() as (url, probe, gw):
            for state in ("before", "stale", "gap"):
                async with session(url) as client:
                    sid = client.session_id
                    seq, _ = await frame(client)
                    if state == "gap":
                        await client.begin_speech(0)
                        await client._send_json({"type": "media.append", "session_id": sid,
                                                 "utterance": 1, "offset": 10, "pcm": "AAAAAA=="})
                    else:
                        if state == "stale":
                            await client.set_goal("click")
                        await client.request_turn(obs_seq=seq, step=1, include_prev=False)
                    await wait_until(lambda: client.media_error)
                    await wait_until(lambda: sid not in gw.sessions)
                    with pytest.raises(GatewayConnectionError):
                        await client.set_goal("retired")
            assert not probe.goals

    asyncio.run(run())


def test_bounded_prefill_cancellation_and_isolation():
    async def run():
        async with deployment() as (url, probe, gw), session(url) as a, session(url, False) as b:
            probe.hold_prefill.set()
            await frame(a)
            await wait_until(probe.prefilling.is_set)
            await a.begin_speech(1)
            await a.send_audio(b"\x01\x00" * 8000)
            for i in range(16):
                seq, latest = await frame(a, (i * 10, 0, 0))
            await wait_until(lambda: gw.sessions[a.session_id].last_frame_seq == seq)
            probe.hold_prefill.clear()
            e = await progress(a, frame_seq=seq)
            assert e["coalesced"] >= 15 and not e["visual_reused"]
            assert len(probe.frames) == 2 and probe.frames[-1][0] == latest
            await b.set_goal("first")
            seq, _ = await frame(b)
            probe.hold.set()
            turn = await b.request_turn(obs_seq=seq, step=1, include_prev=False)
            await wait_until(probe.decoding.is_set)
            await b.cancel_turn(turn)
            events = await drain(b, "turn.cancelled")
            assert not any(e["type"] == "action" for e in events)
            await b.media_control("goal.clear")
            assert probe.goals[-1][1] == b""
            assert gw.sessions[a.session_id].live.media.samples == 8000
            probe.hold.clear()
            await b.set_goal("replacement")
            seq, _ = await frame(b)
            await b.request_turn(obs_seq=seq, step=1, include_prev=False)
            assert any(e["type"] == "action" for e in await drain(b))
            assert probe.goals[-1][:2] == ("replacement", b"")

    asyncio.run(run())


@asynccontextmanager
async def daemon(url, voice="native", **options):
    settings = Settings(**{
        "gateway_url": url, "gateway_profile": "continuous", "voice_input": voice, "vision_only": True,
        "realtime": True, "policy": "guide", "monitor": "off", "fps": 4, "step_delay_ms": 0,
        "cursor_speed": 0, "max_steps": 1, **options,
    })
    settings.normalize()
    runtime = VirtualRuntime()
    runtime.execute = AsyncMock(wraps=runtime.execute)
    store = Store(":memory:")
    engine = AgentEngine(settings, runtime, store)
    app = create_app(settings, runtime=runtime, engine=engine, store=store, persist_settings=False)
    async with TestClient(TestServer(app)) as http:
        async with http.ws_connect("/ws") as ws:
            yield engine, ws, http


async def state(ws, value, **fields):
    await ws.send_json(dict(type="voice_state", state=value, revision=0, **fields))


async def receive_type(ws, kind):
    async def get():
        while True:
            msg = await ws.receive_json()
            if msg["type"] == kind:
                return msg

    return await asyncio.wait_for(get(), HANG_S)


@pytest.mark.parametrize("url,advertised,expected", [
    ("localhost:17880", 1920, 1920),
    ("ws://[::1]:17880", 2560, 1920),
    ("127.0.0.1:17880", 960, 960),
    ("127.0.0.1:17880", None, 1280),
    ("wss://localhost.example.org", 1920, 1280),
])
@pytest.mark.parametrize("profile", ["continuous", "step", "auto", "realtime"])
def test_high_resolution_stream_requires_loopback_and_a_matching_budget(url, advertised, expected, profile):
    async def run():
        client = (GatewayClient.continuous(url) if profile == "continuous"
                  else GatewayClient.desktop(url, profile=profile))
        client._ws = SimpleNamespace(closed=False, send_str=AsyncMock())
        client.session_id = "test"
        if advertised is not None:
            client.session_capabilities["max_frame_width"] = advertised
        for source in (3840, 640):
            img = Image.new("RGB", (source, source * 9 // 16))
            _, _, jpeg = await client.send_frame(img, screen_size=img.size)
            with Image.open(io.BytesIO(jpeg)) as wire:
                limit = expected if profile in {"step", "continuous"} else min(1280, expected)
                assert wire.width == min(source, limit)
                assert wire.height == wire.width * 9 // 16
        assert GatewayClient(url).max_width == 1280

    asyncio.run(run())
    assert LocalOmniAdapter(image_max_pixels=2359296).capabilities().max_frame_width == 1920
    assert LocalOmniAdapter().capabilities().max_frame_width == 1280


def test_moving_previews_are_isolated_from_pinned_pixels_and_settle_on_full_resolution(monkeypatch):
    from openskydive.gateway import omni_live

    def sample(seq, color):
        buf = io.BytesIO()
        Image.new("RGB", (1920, 1080), color).save(buf, format="JPEG")
        return SimpleNamespace(data=buf.getvalue(), frame_seq=seq, width=1920, height=1080,
                               screen_width=1920, screen_height=1080)

    async def run():
        clock = [1.0]
        monkeypatch.setattr(omni_live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
        probe = ProbeRuntime()
        probe.wide_decoder, probe.image_max_pixels = True, 2359296
        media = ContinuousInput(True, AsyncMock(), temporal=True)
        live = omni_live.LiveOmniInput(media, probe, None)
        first, moved = sample(1, "red"), sample(2, "blue")
        try:
            live.offer(first)
            live._prepare()
            assert probe.frames[-1][0] == first.data
            media.previous = first
            media.pcm.extend(b"\x01\x02" * 8000)
            clock[0] += 0.25
            live.offer(moved)
            live._prepare()
            preview = live._prefix[1]
            for jpeg in (preview.cache[0], preview.cache[2]):
                with Image.open(io.BytesIO(jpeg)) as image:
                    assert image.size == (640, 360)
            pinned = live.bind(moved.data, bytes(media.pcm), first.data)
            assert pinned is not preview and pinned.visual is not preview.visual
            assert pinned.cache == (moved.data, bytes(media.pcm), first.data)
            assert live.bind(moved.data, bytes(media.pcm), first.data) is pinned
            clock[0] += 1
            live.offer(moved)
            live._prepare()
            assert live._prefix[1] is pinned
            live.clear_goal()
            live.offer(first)
            live._prepare()
            assert probe.frames[-1][0] == first.data
        finally:
            await live.close()

    asyncio.run(run())


def test_short_decode_prefetches_new_pixels_without_replacing_requested_observation(monkeypatch):
    from openskydive.gateway import omni_live

    async def run():
        clock = [3.0]
        monkeypatch.setattr(omni_live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
        probe = ProbeRuntime()
        live = omni_live.LiveOmniInput(ContinuousInput(False, AsyncMock()), probe, None)
        try:
            live.begin_turn("first", 1)
            pinned = live.bind(b"requested", b"")
            for seq, pixels in enumerate((b"requested", b"new", b"old", b"latest"), 2):
                live.offer(SimpleNamespace(frame_seq=seq, data=pixels))
                live.between_tokens()
            assert probe.frames == [(b"requested", b""), (b"new", b"")]
            clock[0] += 0.5
            live.between_tokens()
            assert probe.frames[-1] == (b"latest", b"") and len(probe.frames) == 3
            assert live.bind(b"requested", b"") is pinned
            live.end_turn("first")
            live.begin_turn("second", 6)
            live.offer(SimpleNamespace(frame_seq=7, data=b"next"))
            live.between_tokens()
            assert probe.frames[-1] == (b"next", b"")
        finally:
            await live.close()

    asyncio.run(run())


@pytest.mark.parametrize("title,owned,reason", [
    ("openskydive", False, ""),
    ("OpenSkydive source code - Example Browser", False, ""),
    ("OpenSkydive", None, ""),
    ("OpenSkydive HUD", True, ""),
    ("OpenSkydive 设置", True, "client_caption"),
    ("OpenSkydive 设置", False, "client_caption"),
    ("OpenSkydive — real-time computer-use console - Browser", False, "client_caption"),
    (r"C:\Test\.openskydive\config.json - Editor", False, "settings"),
    ("config.json - openskydive - Editor", False, "settings"),
    ("Confidential - openskydive", False, "protected_title"),
])
def test_keyboard_location_query_checks_client_ownership_before_capture(title, owned, reason):
    async def run():
        async with deployment(native=False) as (url, probe, _), daemon(
            url, "off", focus_guard_windows="Confidential", takeover_guard=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.capture_foreground = lambda: (title, owned)
            runtime.foreground_window_title = lambda: title
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "white"))
            probe.reply = {"action": {"type": "annotate", "shape": "circle", "x": 310, "y": 976}}
            task = "找一下任务栏的 sublime text 在哪"
            result = await asyncio.wait_for(engine.run_task(task), HANG_S)
            if reason:
                assert result["status"] == "error"
                error, = [e["data"] for e in result["events"] if e["type"] == "error"]
                assert error["reason"] == reason
                assert error["code"] == ("protected_document" if reason == "settings" else "protected_screen")
                assert not probe.frames and not probe.goals
                runtime.capture.assert_not_awaited()
                runtime.execute.assert_not_awaited()
            else:
                assert result["status"] == "done"
                assert len(probe.goals) == 1 and probe.goals[0][:2] == (task, b"")
                assert [call.args[0].type for call in runtime.execute.await_args_list] == ["annotate"]
                assert any(e["data"].get("reason") == "preview_only" for e in result["events"])

    asyncio.run(run())


@pytest.mark.parametrize("policy", ["guide", "balanced"])
def test_loopback_read_only_command_works_with_focused_hud_but_never_clicks(policy):
    async def run():
        async with deployment(native=False) as (url, probe, _), daemon(
            url, "stream", stt_base_url=url, policy=policy, takeover_guard=False,
        ) as (engine, _, http):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.capture_foreground = lambda: ("OpenSkydive HUD", True)
            runtime.foreground_window_title = lambda: "OpenSkydive HUD"
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "white"))
            probe.hold.set()
            task = asyncio.create_task(engine.run_task("找一下任务栏的 chrome 在哪"))
            await wait_until(probe.decoding.is_set)
            assert not engine._suspend_capture()
            assert (await http.get("/api/frame.jpg")).status == 403
            probe.hold.clear()
            result = await asyncio.wait_for(task, HANG_S)
            assert result["status"] == "done" and len(probe.goals) == 1
            # The model proposed a click. The client must downgrade it to a marker.
            assert [call.args[0].type for call in runtime.execute.await_args_list] == ["annotate"]

    asyncio.run(run())


@pytest.mark.parametrize("case", ["control", "external", "voice"])
def test_read_only_hud_exception_does_not_grant_other_access(case):
    async def run():
        async with deployment(native=False) as (url, probe, _), daemon(
            url, "off", policy="balanced", takeover_guard=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.capture_foreground = lambda: ("OpenSkydive HUD", True)
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "white"))
            if case == "external":
                engine.settings.gateway_url = "wss://example.invalid/gateway/v1/ws"
            command = "Click Chrome" if case == "control" else "Where is Chrome?"
            result = await asyncio.wait_for(engine.run_task(command, source="voice" if case == "voice" else "text"), HANG_S)
            assert any(e["data"].get("reason") == "client_window" for e in result["events"])
            assert not probe.goals and not probe.frames
            runtime.capture.assert_not_awaited()
            runtime.execute.assert_not_awaited()

    asyncio.run(run())


def test_continuous_drawing_cannot_send_an_unstable_capture():
    from openskydive.backends.windows_display import DisplayUnavailable

    async def run():
        async with deployment() as (url, probe, _), daemon(url, "off", takeover_guard=False) as (engine, _, _):
            runtime = engine.runtime
            runtime.capture = AsyncMock(side_effect=DisplayUnavailable(client_moving=True))
            result = await asyncio.wait_for(engine.run_task("Draw a flower"), HANG_S)
            assert result["status"] == "error" and not probe.frames and not probe.goals
            errors = [e["data"]["code"] for e in result["events"] if e["type"] == "error"]
            assert errors == ["client_obscured"]
            runtime.execute.assert_not_awaited()

    asyncio.run(run())


def test_continuous_capture_discards_frame_when_settings_take_focus():
    async def run():
        async with deployment(native=False) as (url, probe, _), daemon(
            url, "off", takeover_guard=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.capture_foreground = lambda: ("openskydive", False)

            async def changed():
                runtime.capture_foreground = lambda: ("OpenSkydive 设置", True)
                return Image.new("RGB", runtime.size, "white")

            runtime.capture = changed
            result = await asyncio.wait_for(engine.run_task("Show me where the clock is"), HANG_S)
            assert result["status"] == "error" and not probe.frames and not probe.goals
            runtime.execute.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("native", [False, True])
def test_continuous_drawing_receives_fresh_pixels_and_normalized_strokes(native):
    from openskydive.gateway.local_omni import _TruncatedAction

    class DrawingProbe(ProbeRuntime):
        compact = True

        def __init__(self):
            super().__init__()
            self.budgets = []
            self.instructions = []

        def generate(self, **kwargs):
            super().generate(**kwargs)
            self.budgets.append(kwargs["session_state"].drawing_tokens)
            self.instructions.append(kwargs["instructions"])
            if not native or len(self.goals) > 2:
                assert not kwargs["prev_jpeg"]
                assert "current desktop plus your visible marks" in kwargs["instructions"]
            assert kwargs["on_line"] is None
            if len(self.goals) == 1:
                raise _TruncatedAction("action cut off")
            if len(self.goals) == 2:
                return "pen color=#ff0000 width=8 100,500 900,500", 10, 5, 0
            if len(self.goals) == 3:
                return "pen7 900,500 100,500", 10, 5, 0
            return "done Finished", 10, 5, 0

    async def run():
        probe = DrawingProbe()
        async with deployment(runtime=probe) as (url, _, _), daemon(
            url, "native" if native else "off", takeover_guard=False, max_steps=5, ui_settle=False,
            temporal_context=True,
        ) as (engine, ws, _):
            runtime = engine.runtime
            runtime.mode = "real"
            desktop = (24, 220, 160)
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, desktop))
            if native:
                await state(ws, "listening")
                await wait_until(lambda: probe.frames)
                await state(ws, "speaking")
                pcm = b"\x35\x00" * 8000
                await ws.send_bytes(pcm)
                await ws.send_json({"type": "audio_end", "revision": 0})
                await wait_until(lambda: probe.goals and not engine.active)
                assert probe.goals[0][:2] == ("", pcm)
                assert "8 points" in probe.instructions[1]
            else:
                probe.hold.set()
                task = asyncio.create_task(engine.run_task("在屏幕上画一朵花。"))
                await wait_until(lambda: probe.decoding.is_set())
                # Hold the first turn for longer than one background frame interval.
                await asyncio.sleep(0.32)
                probe.hold.clear()
                result = await asyncio.wait_for(task, HANG_S)
                assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
                assert "24 points" in probe.observations[1]
                # The local preview independently subscribes to desktop frames.
                # Inspect every frame reaching the model, including background prefill.
                assert probe.frames
                for jpeg, _ in probe.frames:
                    with Image.open(io.BytesIO(jpeg)) as image:
                        assert image.getpixel((5, 5))[1] > 190
            assert probe.budgets == [384, 768, 384, 384]
            assert "already drawn" not in probe.observations[-1]
            assert "2 drawing actions" in probe.observations[-1]
            assert SKETCH_GUIDE in probe.observations[-1]
            assert (TARGET_GUIDE in probe.observations[-1]) == native
            assert "(cx-rx,cy-ry)" in probe.instructions[-1]
            assert "bare name=value" in probe.instructions[-1]
            stroke, reverse = [call.args[0] for call in runtime.execute.await_args_list]
            assert stroke.type == "ink" and stroke.points == [[128, 400], [1151, 400]]
            assert reverse.tool == "pen7" and reverse.points == stroke.points[::-1]
            for index, (_, _, frame) in enumerate(probe.goals):
                with Image.open(io.BytesIO(frame)) as image:
                    center = image.getpixel((image.width // 2, image.height // 2))
                    assert (center[1] < 120) == (index >= 2)
                    assert image.getpixel((5, 5))[0] < 50
            assert runtime.capture.return_value.getpixel((640, 400)) == desktop
            assert all(item["kept"] for item in runtime.overlay_snapshot()["items"])

    asyncio.run(run())


def test_continuous_excluded_shell_uses_live_pixels_under_translucent_ink():
    class Probe(ProbeRuntime):
        compact = True

        def generate(self, **kwargs):
            super().generate(**kwargs)
            assert "diagonal stripes" not in kwargs["instructions"]
            if len(self.goals) == 1:
                return "circle 500 500 70 fill=#ff000080", 10, 5, 0
            return "done Finished", 10, 4, 0

    async def run():
        probe = Probe()
        async with deployment(runtime=probe) as (url, _, _), daemon(
            url, "off", takeover_guard=False, ui_settle=False, max_steps=4,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.mode = "real"

            async def capture():
                frame = Image.new("RGB", runtime.size, "blue" if probe.goals else "white")
                frame.info["_client_obstructions"] = ((0, 0, 64, 64),)
                return frame

            runtime.capture = capture
            result = await asyncio.wait_for(engine.run_task("Draw a red circle in the center"), HANG_S)
            assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
            assert len(probe.goals) == 2
            with Image.open(io.BytesIO(probe.goals[0][2])) as first:
                assert first.getpixel((10, 10)) == pytest.approx((255, 255, 255), abs=4)
            with Image.open(io.BytesIO(probe.goals[1][2])) as next_frame:
                assert next_frame.getpixel((10, 10)) == pytest.approx((0, 0, 255), abs=4)
                point = next_frame.width // 2, next_frame.height // 2
                assert next_frame.getpixel(point) == pytest.approx((128, 0, 127), abs=4)
            runtime.execute.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize("obstruction_key", ["_client_masks", "_client_obstructions"])
def test_continuous_mark_requires_the_target_to_be_visible_in_the_original_observation(obstruction_key):
    from openskydive.backends.real import RealRuntime, _ShellWindows

    class CoveredProbe(ProbeRuntime):
        compact = True

        def generate(self, **kwargs):
            super().generate(**kwargs)
            if len(self.goals) <= 2:
                return "circle 500 500 50", 10, 5, 0
            return "done Finished", 10, 4, 0

    async def run():
        probe = CoveredProbe()
        async with deployment(runtime=probe) as (url, _, _), daemon(
            url, "off", takeover_guard=False, ui_settle=False, max_steps=4,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.mode = "real"
            runtime.execute = AsyncMock(wraps=runtime.execute)
            # The controller moved away after the grab, before inference returned.
            first = Image.new("RGB", runtime.size, "blue")
            first.info[obstruction_key] = ((500, 300, 800, 500),)
            runtime.capture = AsyncMock(side_effect=lambda: first if not probe.goals else Image.new("RGB", runtime.size))
            runtime._shell_windows = _ShellWindows
            runtime.input_obscured = RealRuntime.input_obscured.__get__(runtime)
            result = await asyncio.wait_for(engine.run_task("Draw a circle in the center"), HANG_S)
            assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
            assert "was covered" in probe.observations[1]
            assert runtime.execute.await_count == 1
            assert any(e["type"] == "reobserve" and e["data"].get("reason") == "obscured_mark"
                       for e in result["events"])

    asyncio.run(run())


def test_continuous_compact_uses_the_negotiated_eight_mark_limit(tmp_path):
    from training.export_drawing import export_drawing

    class GroupProbe(ProbeRuntime):
        compact = True

        def generate(self, **kwargs):
            super().generate(**kwargs)
            if len(self.goals) == 1:
                assert "at most 8" in kwargs["observation"]
                return "\n".join(f"circle {100 * i} 500 25" for i in range(1, 9)), 10, 44, 0
            assert "at most 1" in kwargs["observation"]
            return "done Finished", 10, 4, 0

    async def run():
        probe = GroupProbe()
        async with deployment(runtime=probe) as (url, _, _), daemon(
            url, "off", takeover_guard=False, max_steps=9, ui_settle=False, record_trajectory=True,
        ) as (engine, _, _):
            engine._recordings_dir = tmp_path
            runtime = engine.runtime
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "blue"))
            result = await asyncio.wait_for(engine.run_task("Draw eight circles"), HANG_S)
            assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
            assert len(probe.goals) == 2
            sent = [call.args[0] for call in runtime.execute.await_args_list]
            assert len(sent) == 8 and all(mark.shape == "circle" for mark in sent)
            assert [mark.x for mark in sent] == [round(1279 * i / 10) for i in range(1, 9)]
            session, = tmp_path.iterdir()
            turns = [json.loads(line) for line in (session / "drawing_turns.jsonl").read_text("utf-8").splitlines()]
            assert [t["codec"] for t in turns] == ["gateway_norm1000", "gateway_norm1000"]
            assert [a["x"] for a in turns[0]["proposal"]] == list(range(100, 801, 100))
            assert turns[1]["history"][0] == "circle 100 500 25"
            assert turns[1]["proposal"] == [{"type": "done", "text": "Finished"}]
            dest = tmp_path / "reviewed"
            assert export_drawing(session, dest, approved_turns=[t["frame_seq"] for t in turns]) == 4
            rows = [json.loads(line) for line in (dest / "examples.jsonl").read_text("utf-8").splitlines()]
            assert rows[0]["compact_v2"].splitlines()[0] == rows[-1]["history"][0] == "circle 100 500 25"
            assert rows[-1]["compact_v2"] == "done Finished"

    asyncio.run(run())


@pytest.mark.parametrize("copies", [1, 3], ids=["single", "repaint"])
def test_continuous_preserves_opaque_layers_without_forcing_a_redraw_after_done(copies):
    class LayerProbe(ProbeRuntime):
        compact = True

        def generate(self, **kwargs):
            super().generate(**kwargs)
            center = "circle 500 500 42 fill=#522211"
            assert len(self.goals) == 1
            return (f"{center}\n" * copies + "ellipse 380 380 500 620 fill=#ffd54f\n"
                    "ellipse 500 380 620 620 fill=#ffd54f\ndone Done"), 10, 7, 0

    async def run():
        probe = LayerProbe()
        async with deployment(runtime=probe) as (url, _, _), daemon(
            url, "off", takeover_guard=False, max_steps=6, ui_settle=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "blue"))
            runtime.execute = AsyncMock(wraps=runtime.execute)
            result = await asyncio.wait_for(engine.run_task("Draw a badge"), HANG_S)
            assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
            assert len(probe.goals) == 1
            sent = [call.args[0] for call in runtime.execute.await_args_list]
            assert [a.shape for a in sent] == ["circle"] * copies + ["ellipse", "ellipse"]
            assert [e["data"]["marks"] for e in result["events"] if e["type"] == "drawing_checked"] == [copies + 2]

    asyncio.run(run())


@pytest.mark.parametrize("case", ["bounds", "decimal_radius", "limit", "syntax", "brackets", "truncated", "twice"])
def test_continuous_repair_is_bounded_and_commits_only_the_validated_group(case):
    class RepairProbe(ProbeRuntime):
        compact = True

        def generate(self, **kwargs):
            super().generate(**kwargs)
            if len(self.goals) == 1:
                return "line 100 300 100 600", 10, 4, 0
            if len(self.goals) == 2 and case == "truncated":
                from openskydive.gateway.local_omni import _TruncatedAction
                raise _TruncatedAction("action cut off")
            if len(self.goals) == 2 or case == "twice":
                bad = {
                    "bounds": "pen 0,0 1001,500",
                    "decimal_radius": "circle 250 300 20.0",
                    "limit": "circle 230 200 20\n" * 4,
                    "syntax": "oops_untrusted 1",
                    "brackets": "circle 210 200 20 [color=red]",
                    "twice": "oops_untrusted 1",
                }[case]
                return "circle 200 200 20\n" + bad, 10, 6, 0
            return "circle 300 300 20\ncircle 400 400 20\ndone Finished", 10, 6, 0

    async def run():
        probe = RepairProbe()
        async with deployment(runtime=probe) as (url, _, _), daemon(
            url, "off", takeover_guard=False, max_steps=5, ui_settle=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "blue"))
            runtime.execute = AsyncMock(wraps=runtime.execute)
            result = await asyncio.wait_for(engine.run_task("Draw a shape with two rings"), HANG_S)
            assert len(probe.goals) == 3, [e["data"] for e in result["events"] if e["type"] == "error"]
            text = probe.observations[-1]
            assert "Completed 1 drawing action" in text and "at most 3 commands" in text
            assert "oops_untrusted" not in text and "rejected before execution" in text
            if case == "limit":
                assert "exceeded the command limit" in text
            if case == "truncated":
                assert "token limit" in text and "24 points" in text and "one short action" not in text
            if case in {"bounds", "decimal_radius"}:
                assert "out of bounds" in text and "integers without decimal points" in text
            xs = [call.args[0].x for call in runtime.execute.await_args_list]
            assert (result["status"] == "done") == (case != "twice")
            assert xs == ([128] if case == "twice" else [128, 384, 512])

    asyncio.run(run())


@pytest.mark.parametrize("case", ["marks", "mixed", "finish", "early_done"])
def test_continuous_compact_group_uses_one_observation_and_rejects_mixed_input(case):
    class GroupProbe(ProbeRuntime):
        compact = True

        def generate(self, **kwargs):
            super().generate(**kwargs)
            if len(self.goals) == 1:
                assert "one per line" in kwargs["instructions"]
                tail = "click 900 500 Save" if case == "mixed" else "ellipse 200 200 400 400 fill=#ff0000"
                if case == "finish":
                    tail += "\ndone Finished"
                if case == "early_done":
                    tail = "done Finished\n" + tail
                return f"pen color=#00ff00 width=9 100,500 900,500\n{tail}", 10, 8, 0
            history = "\n".join(kwargs["history_lines"])
            # Preserve the original anchors even when native pixels have a coarser grid.
            assert "ellipse 200 200 400 400 fill=#ff0000" in history
            assert "pen color=#00ff00 width=9 100,500 900,500" in history
            assert "1151,400" not in history
            return "done Finished", 10, 4, 0

    async def run():
        probe = GroupProbe()
        async with deployment(runtime=probe) as (url, _, _), daemon(
            url, "off", takeover_guard=False, max_steps=4, ui_settle=False,
        ) as (engine, _, _):
            runtime = engine.runtime
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "blue"))
            result = await asyncio.wait_for(engine.run_task("Draw two colored marks"), HANG_S)
            if case in {"mixed", "early_done"}:
                runtime.execute.assert_not_awaited()
                assert result["status"] != "done"
                return
            assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
            assert len(probe.goals) == (1 if case == "finish" else 2)
            pen, oval = [call.args[0] for call in runtime.execute.await_args_list]
            assert pen.points == [[128, 400], [1151, 400]]
            assert oval.shape == "ellipse" and (oval.x, oval.y) == (256, 160)
            frames = [e["data"] for e in result["events"] if e["type"] in {"observation", "drawing_checked"}]
            assert [row["drawing_stats"]["held_marks"] for row in frames] == [0, 2]
            waits = [e["data"] for e in result["events"] if e["type"] == "action" and "proposal_ms" in e["data"]]
            assert [a["step"] for a in waits] == ([1] if case == "finish" else [1, 3])
            assert waits[0]["proposal_ms"] >= 0
            if case == "finish":
                assert any(e["type"] == "drawing_checked" for e in result["events"])
                return
            with Image.open(io.BytesIO(probe.goals[1][2])) as shot:
                assert JpegImagePlugin.get_sampling(shot) == 0
                assert shot.getpixel((5, 5))[2] > 220
                assert shot.getpixel((shot.width // 2, shot.height // 2))[1] > 180
                assert shot.getpixel((shot.width * 3 // 10, shot.height * 3 // 10))[0] > 180
            assert runtime.capture.return_value.getpixel((640, 400)) == (0, 0, 255)

    asyncio.run(run())


def test_native_free_shape_switches_to_the_drawing_layer_after_the_first_proposal():
    class ShapeProbe(ProbeRuntime):
        compact = True

        def generate(self, **kwargs):
            super().generate(**kwargs)
            if len(self.goals) == 1:
                return "ellipse 250 300 750 700 fill=#ff0000", 10, 5, 0
            assert not kwargs["prev_jpeg"]
            return "done Finished", 10, 5, 0

    async def run():
        probe = ShapeProbe()
        async with deployment(runtime=probe) as (url, _, _), daemon(
            url, max_steps=3, temporal_context=True, ui_settle=False,
        ) as (engine, ws, _):
            runtime = engine.runtime
            runtime.capture = AsyncMock(return_value=Image.new("RGB", runtime.size, "blue"))
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            await state(ws, "speaking")
            await ws.send_bytes(b"\x35\x00" * 8000)
            await ws.send_json({"type": "audio_end", "revision": 0})
            await wait_until(lambda: probe.goals and not engine.active)
            assert engine.session.status == "done" and len(probe.goals) == 2
            runtime.execute.assert_awaited_once()
            with Image.open(io.BytesIO(probe.goals[0][2])) as before:
                assert before.getpixel((5, 5))[0] < 20
            with Image.open(io.BytesIO(probe.goals[1][2])) as canvas:
                assert canvas.getpixel((5, 5))[2] > 230
                r, g, b = canvas.getpixel((canvas.width // 2, canvas.height // 2))
                assert r > 210 and g < 40 and b < 40

    asyncio.run(run())


def test_daemon_native_audio_barge_in_and_disconnect():
    async def run():
        async with deployment() as (url, probe, gw), daemon(url) as (engine, ws, http):
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            assert not engine.active and not probe.goals
            link = engine._continuous
            assert not engine.settings.temporal_context
            assert link.client.session_capabilities["temporal_frames"] == 1
            sid = link.client.session_id
            async with http.ws_connect("/ws") as other:
                await state(other, "listening")
                assert "owns" in (await receive_type(other, "error"))["message"]
                await other.send_bytes(b"\x78\x01" * 1600)
            probe.hold.set()
            await ws.send_json({"type": "task", "text": "click a button", "revision": 0})
            await wait_until(probe.decoding.is_set)
            pcm = b"\x35\x00" * 8000
            await state(ws, "speaking")
            await ws.send_bytes(pcm)
            await wait_until(lambda: not engine.active and probe.frames[-1][1] == pcm)
            assert engine._continuous is link and link.speaking
            assert len(probe.goals) == 1 and not engine.runtime.execute.called
            probe.hold.clear()
            await ws.send_json({"type": "audio_end", "revision": 0})
            await wait_until(lambda: len(probe.goals) == 2 and not engine.active)
            assert probe.goals[-1][:2] == ("", pcm)
            assert engine._continuous is link and not gw.sessions[sid].live.media.pcm
            assert [c.args[0].type for c in engine.runtime.execute.await_args_list] == ["annotate"]
            await state(ws, "speaking")
            await ws.send_bytes(pcm)
            await wait_until(lambda: gw.sessions[sid].live.media.samples == 8000)
            await ws.close()
            await wait_until(lambda: not gw.sessions and not engine.status()["continuous"])
            assert len(probe.goals) == 2

    asyncio.run(run())


def test_stream_asr_credentials_isolation_and_late_results():
    async def run():
        received = []
        headers = []

        async def speech(request):
            headers.append(request.headers.get("Authorization"))
            stream = web.WebSocketResponse()
            await stream.prepare(request)
            await stream.send_json({"type": "ready", "backend": "test-only"})
            async for packet in stream:
                received.append(packet.data)
                for msg in [{"type": "vad", "speaking": True}, {"type": "partial", "text": "not yet"},
                            {"type": "vad", "speaking": False}, {"type": "final", "text": "click a button"}]:
                    await stream.send_json(msg)
            return stream

        service = web.Application()
        service.router.add_get("/gateway/v1/audio/stream", speech)
        async with (TestServer(service) as stt, deployment(native=False, tokens={"model-only"}) as (url, probe, gw),
                    daemon(url, "stream", gateway_token="model-only", stt_base_url=str(stt.make_url("/")),
                           stt_api_key="asr-only") as (engine, ws, http)):
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            await state(ws, "listening")
            async with http.ws_connect("/ws/audio?revision=0") as audio:
                assert (await audio.receive_json())["type"] == "ready"
                pcm = b"\x05\x01" * 1024
                await audio.send_bytes(pcm)
                await ws.send_json({"type": "speech_interrupt", "revision": 0})
                assert (await receive_type(audio, "vad"))["speaking"] is True
                await state(ws, "speaking", utterance="first")
                await receive_type(audio, "partial")
                assert not engine.active
                assert (await receive_type(audio, "vad"))["speaking"] is False
                await state(ws, "listening")
                final = await receive_type(audio, "final")
                assert not probe.goals
                command = dict(type="task", source="voice", revision=0, utterance="first", text=final["text"])
                await ws.send_json(command)
                await wait_until(lambda: probe.goals and not engine.active)
                assert probe.goals[0][:2] == (final["text"], b"")
                assert not any(frame[1] for frame in probe.frames)
                assert headers == ["Bearer asr-only"] and received == [pcm]
                await ws.send_json(command)
                assert "Expired" in (await receive_type(ws, "error"))["message"]
                await state(ws, "speaking", utterance="second")
                await state(ws, "listening")
                await ws.send_json({"type": "stop"})
                await audio.receive(timeout=HANG_S)
                await ws.send_json(dict(command, utterance="second"))
                assert "Expired" in (await receive_type(ws, "error"))["message"]
                await wait_until(lambda: not gw.sessions)
                assert len(probe.goals) == 1

    asyncio.run(run())


def test_continuous_final_transcript_replaces_withdrawn_target_before_planning():
    async def run():
        async with (deployment(native=False) as (url, probe, _),
                    daemon(url, "stream", stt_base_url=url, policy="permissive") as (engine, ws, _)):
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            await state(ws, "speaking", utterance="repair")
            await state(ws, "listening")
            text = "点击红色按钮等等，改成只标注右边的蓝色按钮。"
            await ws.send_json(dict(type="task", source="voice", revision=0, utterance="repair", text=text))
            await wait_until(lambda: probe.goals and not engine.active)
            assert engine.session.scope.read_only and engine.session.task == text
            assert probe.goals[0][:2] == ("只标注右边的蓝色按钮。", b"")
            assert [c.args[0].type for c in engine.runtime.execute.await_args_list] == ["annotate"]

    asyncio.run(run())


def test_continuous_step_abstention_is_handled_as_regular_question():
    from openskydive.client.scope import STEP_ABSTENTION

    async def run():
        async with (deployment(native=False) as (url, probe, _),
                    daemon(url, "stream", stt_base_url=url, policy="permissive") as (engine, ws, _)):
            probe.reply = {"action": {"type": "ask", "text": STEP_ABSTENTION}}
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            task = asyncio.create_task(engine.run_task("Select report.txt", source="voice"))
            try:
                await wait_until(lambda: engine.state == "waiting_user")
                session_id = engine.session.id
                assert engine.stop_reason is None
                assert probe.goals and probe.goals[0][:2] == ("Select report.txt", b"")
                assert engine.runtime.execute.await_count == 0
                await engine.stop("user")
                result = await asyncio.wait_for(task, HANG_S)
            finally:
                if not task.done():
                    await engine.stop("user")
                    await asyncio.wait_for(task, HANG_S)
            assert engine.session.id == session_id
            assert result["stop_reason"] == "user"
            assert engine.runtime.execute.await_count == 0
            asks = [e for e in result["events"] if e["type"] == "ask"]
            assert len(asks) == 1 and asks[0]["data"]["text"] == STEP_ABSTENTION
            assert all(e["data"].get("spoken_draft") is None for e in result["events"] if isinstance(e.get("data"), dict))
            assert all(
                e["data"].get("code") not in {"step_abstained", "unverified_result"}
                for e in result["events"] if e["type"] == "error"
            )

    asyncio.run(run())


def test_continuous_capture_failure_stops_media_before_prefill_and_reports_the_filter():
    from openskydive.backends.windows_capture import CaptureUnavailable

    async def run():
        async with deployment() as (url, probe, gateway), daemon(url) as (engine, ws, _):
            runtime = engine.runtime
            runtime.capture = AsyncMock(side_effect=CaptureUnavailable(hresult=-2147024891))
            await state(ws, "listening")
            event = await receive_type(ws, "error")
            assert event == {"type": "error", "code": "capture_unavailable", "message": CaptureUnavailable.message}
            await wait_until(lambda: not gateway.sessions and not engine.status()["continuous"])
            assert not probe.frames and not probe.goals and not engine.active
            runtime.execute.assert_not_awaited()

    asyncio.run(run())


def test_fail_closed_on_model_prefill_error():
    async def run():
        async with deployment() as (url, probe, gw), daemon(url) as (engine, ws, _):
            probe.fail = True
            await state(ws, "listening")
            await wait_until(probe.prefilling.is_set)
            await wait_until(lambda: not gw.sessions and not engine.status()["continuous"])
            assert not probe.goals and not engine.active

    asyncio.run(run())


def test_continuous_ink_uses_the_full_normalized_grid_even_on_a_small_frame():
    async def run():
        async with deployment() as (url, probe, _), session(url, False) as client:
            stroke = {"type": "ink", "tool": "pen", "points": [[0, 0], [500, 500], [1000, 1000]]}
            probe.reply = {"action": stroke}
            await client.set_goal("Draw a stroke on the overlay")
            seq, _ = await frame(client)
            await client.request_turn(obs_seq=seq, step=1, include_prev=False)
            events = await drain(client)
            assert [e["action"] for e in events if e["type"] == "action"] == [stroke]

    asyncio.run(run())


def test_multiple_proposals_need_a_fresh_frame():
    async def run():
        async with deployment() as (url, probe, _), session(url, False) as client:
            probe.reply = {"actions": [{"type": "click", "x": 34, "y": 42}, {"type": "key", "keys": "enter"}]}
            await client.set_goal("click")
            seq, _ = await frame(client)
            await client.request_turn(obs_seq=seq, step=1, include_prev=False)
            events = await drain(client)
            assert [e["action"]["type"] for e in events if e["type"] == "action"] == ["click"]
            assert events[-1]["action_count"] == 1

    asyncio.run(run())


def test_temporal_reference_uses_only_acknowledged_goals_and_survives_streaming():
    async def run():
        async with deployment() as (url, probe, gw), session(url, False) as client:
            media = gw.sessions[client.session_id].live.media
            await client.set_goal("click")
            seq, first = await frame(client)
            turn = await client.request_turn(obs_seq=seq, step=1, include_prev=True)
            event = next(e for e in await drain(client) if e["type"] == "action")
            assert (await progress(client, "bind"))["images"] == 1
            await client.send_action_result(turn_id=turn, action_id="old", ok=True, detail="")
            for color in ("red", "green", "blue"):
                await frame(client, color)
            assert media.previous is None
            await client.send_action_result(turn_id=turn, action_id=event["action_id"], ok=True, detail="")
            await wait_until(lambda: media.previous is not None)
            assert media.previous.data == first
            seq, _ = await frame(client, "yellow")
            await progress(client, frame_seq=seq, images=2)
            await client.request_turn(obs_seq=seq, step=2, include_prev=True)
            assert (await progress(client, "bind", images=2))["reused"]
            await drain(client)
            await client.media_control("goal.clear")
            assert media.previous is media.pending is None
            await client.set_goal("replacement")
            seq, _ = await frame(client, "yellow")
            await client.request_turn(obs_seq=seq, step=1, include_prev=True)
            assert (await progress(client, "bind"))["images"] == 1
            await drain(client)

    asyncio.run(run())


def test_negotiation_probes_do_not_transmit_audio_or_screen_pixels():
    async def run():
        async with deployment(native=False) as (url, probe, gw), daemon(url) as (_, ws, http):
            live = {"gateway_url": url, "gateway_profile": "continuous"}
            for voice, ok in (("off", True), ("native", False)):
                async with http.post("/api/gateway/test", json=dict(live, voice_input=voice)) as response:
                    result = await response.json()
                    assert result["ok"] is ok
                    if ok:
                        assert result["capabilities"]["continuous"] == "continuous.v1"
            async with http.post("/api/audio/stream/test", json=dict(live, voice_input="gateway")) as response:
                assert not (await response.json())["ok"]
            await wait_until(lambda: not gw.sessions)
            assert not probe.frames and not probe.goals
            await state(ws, "listening")
            assert "stopped" in (await receive_type(ws, "error"))["message"]

    asyncio.run(run())


@pytest.mark.parametrize("changed", [False, True])
def test_live_repeat_guard_allows_under_four_clicks_without_pixel_diff_abort(changed):
    async def run():
        async with deployment() as (url, probe, _), daemon(
            url, "off", policy="balanced", max_steps=2, temporal_context=False,
        ) as (engine, ws, _):
            runtime = engine.runtime

            async def capture():
                img = Image.new("RGB", runtime.size, "white")
                if runtime.execute.await_count:
                    w, h = img.size
                    img.paste("black", (0 if changed else w // 2, 0, w, h))
                return img

            runtime.capture = capture
            engine.start_task("click a button")
            await wait_until(lambda: not engine.active)
            assert len(probe.goals) == 2
            assert runtime.execute.await_count == 2

    asyncio.run(run())


def _foreground_controls(engine):
    rt = engine.runtime
    rt.mode = "real"
    rt.capture_foreground = lambda: ("Test application", False)
    rt.foreground_window_title = lambda: "Test application"
    rt.metadata = lambda: {"mode": "real"}
    rt.capture = AsyncMock(return_value=Image.new("RGB", rt.size, "white"))
    item = Control((90, 120), "Button", "Notes", (6, 16, 96, 86), True, "Invoke")
    ready = ControlSnapshot((91, 18), rt.size, (item,))
    controls = rt.controls = WindowsControls(lambda: ready.window, lambda x, y: 91)
    controls.model_hints = AsyncMock(side_effect=[
        [["Button", "Previous label", 40, 60]], [["Button", "Current label", 40, 60]],
    ])
    controls.verify = AsyncMock(return_value=True)
    controls.activate = AsyncMock(side_effect=AssertionError("Continuous must use the pointer"))
    rt.execute = AsyncMock(return_value=SimpleNamespace(ok=True, detail="Sent", cancelled=False))
    return rt, controls, ready, item


@pytest.mark.parametrize("case", ["cancel", "vision"])
def test_continuous_hints_belong_to_requested_frames_and_retries_only(case):
    async def run():
        async with deployment() as (url, probe, gateway), daemon(
            url, "off", policy="balanced", max_steps=3, vision_only=case == "vision",
            share_controls=case != "off", windows_uia_actions=True, takeover_guard=False, ui_settle=False,
        ) as (engine, _, _):
            rt, controls, ready, item = _foreground_controls(engine)
            dup = replace(ready, items=(item, replace(item, runtime_id=(90, 121))))
            controls.observe = AsyncMock(side_effect=[dup, dup if case == "repeat" else ready])
            link = await engine.open_media(listening=False)
            await wait_until(lambda: len(probe.frames) > 0)
            controls.observe.assert_not_awaited()
            assert not probe.observations
            probe.hold.set()
            if case == "vision":
                probe.reply = {"action": {"type": "done"}}
            task = asyncio.create_task(engine.run_task("Click Notes"))
            await wait_until(probe.decoding.is_set)
            server_session = gateway.sessions[link.client.session_id]
            assert "control_hints" not in server_session.metadata
            assert "control_hints" not in server_session.live.metadata
            assert controls.observe.await_count == int(case != "vision")
            if case == "cancel":
                await engine.stop()
            probe.hold.clear()
            result = await asyncio.wait_for(task, HANG_S)
            controls.activate.assert_not_awaited()
            trace = [e["data"] for e in result["events"] if e["type"] == "model_proposal"]
            assert [d["planner"] for d in trace] == ([] if case == "cancel" else ["continuous"])
            if case == "cancel":
                assert result["status"] == "stopped" and len(probe.goals) == 1
                rt.execute.assert_not_awaited()
            elif case == "vision":
                assert probe.observations == [""]
                assert result["status"] == "done"
                controls.observe.assert_not_awaited()
            else:
                assert len(probe.observations) == 2, result["events"][-4:]
                first, second = probe.observations
                assert "Previous label" not in second
                assert ("Previous label" in first) == (case != "off")
                assert ("Current label" in second) == (case != "off")
                assert "No input was sent" in second
                if case == "repeat":
                    assert result["status"] == "error"
                    rt.execute.assert_not_awaited()
                else:
                    assert result["status"] == "done", result["events"][-3:]
                    rt.execute.assert_awaited_once()
                    assert rt.execute.await_args.args[0].x == item.center[0]
            assert "Previous label" not in str(result["events"])

    asyncio.run(run())


def test_lost_asr_connection_stops_capture_and_invalidates_unsubmitted_transcript():
    async def run():
        disconnect = asyncio.Event()

        async def upstream(request):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            await socket.send_json({"type": "ready", "backend": "test-only"})
            await disconnect.wait()
            await socket.close()
            return socket

        app = web.Application()
        app.router.add_get("/gateway/v1/audio/stream", upstream)
        async with (TestServer(app) as stt, deployment(native=False) as (url, probe, gw),
                    daemon(url, "stream", stt_base_url=str(stt.make_url("/"))) as (engine, ws, http),
                    http.ws_connect("/ws/audio?revision=0") as audio):
            await receive_type(audio, "ready")
            await state(ws, "listening")
            await wait_until(lambda: probe.frames)
            await state(ws, "speaking", utterance="lost")
            await state(ws, "listening")
            await ws.send_json({"type": "ping"})
            await receive_type(ws, "pong")
            disconnect.set()
            await wait_until(lambda: not gw.sessions and engine._continuous is None)
            await ws.send_json({"type": "task", "source": "voice", "revision": 0,
                                "utterance": "lost", "text": "click"})
            assert "Expired" in (await receive_type(ws, "error"))["message"]
            assert not probe.goals and not engine.runtime.execute.called

    asyncio.run(run())


def test_image_and_speech_reuse_match_only_their_own_bytes_and_goal():
    async def run():
        async with deployment() as (url, _, _), session(url) as client:
            await frame(client)
            await progress(client, samples=0)
            await client.begin_speech(10)
            pcm = b"\x01\x02" * 8000
            await client.send_audio(pcm)
            await progress(client, samples=8000, visual_reused=True, speech_reused=False)
            await client.send_audio(pcm)
            await progress(client, samples=16000, visual_reused=True, speech_reused=False)
            await client.end_audio()
            red, _ = await frame(client, "red")
            await progress(client, frame_seq=red, samples=16000, visual_reused=False, speech_reused=True)
            await client.set_goal("", spoken=True)
            await client.media_control("goal.clear")
            await client.begin_speech(20)
            await client.send_audio(pcm + pcm)
            await progress(client, utterance=2, samples=16000, visual_reused=False, speech_reused=False)
        assert client._media_closed.is_set()

    asyncio.run(run())


def test_cancelled_microphone_stop_still_drains_the_detached_transport():
    async def run():
        async with deployment() as (url, _, gw), daemon(url) as (engine, _, _):
            live = await engine.open_media()
            client = live.client
            http = client._http
            closing, release = asyncio.Event(), asyncio.Event()
            original = client.close_session

            async def delayed_close():
                closing.set()
                await release.wait()
                await original()

            client.close_session = delayed_close
            handler = asyncio.create_task(engine.stop("microphone_closed"))
            try:
                await asyncio.wait_for(closing.wait(), HANG_S)
                assert engine._continuous is None
                # The HUD can go away before its last idle message returns.
                handler.cancel()
                await asyncio.sleep(0)
                shutdown = asyncio.create_task(engine.close())
                await asyncio.sleep(0)
                assert not shutdown.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await handler
                await asyncio.wait_for(shutdown, HANG_S)
                assert http.closed and client._http is None and client._reader_task is None
                assert not gw.sessions
            finally:
                release.set()
                await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("direct_gateway", [False, True])
def test_silent_continuous_utterance_cannot_bind_a_goal_or_reuse_previous_voice(direct_gateway):
    async def run():
        async with deployment() as (url, probe, gw), session(url) as client:
            sid = client.session_id
            await frame(client)
            padding = bytes(6400)
            await client.begin_speech(0)
            for samples in (padding, b"\x20\x00\x41\x01" * 1600, padding):
                await client.send_audio(samples)
            await client.end_audio()
            await client.set_goal("", spoken=True)
            await client.media_control("goal.clear")

            await client.begin_speech(1000)
            await client.send_audio(padding)
            await client.send_audio(padding)
            if direct_gateway:
                # Emulate a client without the local check.
                with pytest.raises(GatewayConnectionError):
                    await client.media_control("media.end", utterance=2, offset=6400)
                await wait_until(lambda: sid not in gw.sessions)
            else:
                with pytest.raises(GatewayConnectionError, match="silent"):
                    await client.end_audio()
            with pytest.raises(GatewayConnectionError):
                await client.set_goal("", spoken=True)
            assert not probe.goals
        assert not gw.sessions

    asyncio.run(run())


def test_continuous_rejection_ends_goal_before_another_turn():
    async def run():
        async with deployment() as (url, probe, _), daemon(
            url, "off", policy="strict", max_steps=3,
        ) as (engine, ws, _):
            task = asyncio.create_task(engine.run_task("Update the current view"))
            await wait_until(lambda: engine.status()["confirmation"])
            rid = engine.status()["confirmation"]["request_id"]
            probe.reply = {"action": {"type": "done", "text": "Unexpected second turn"}}
            await ws.send_json({"type": "confirm", "request_id": rid, "approved": False})
            result = await asyncio.wait_for(task, HANG_S)
            assert result["status"] == "stopped" and len(probe.goals) == 1
            assert engine.stop_reason == "action_declined"
            assert not engine.resolve_confirmation(True, rid)
            engine.runtime.execute.assert_not_awaited()
            assert not any(e["type"] in {"done", "model_completion"} for e in result["events"])

    asyncio.run(run())


def test_gateway_pinned_frame_ring_retains_active_obs_seq():
    async def run():
        async with deployment(native=False) as (url, probe, gw), session(url, audio=False) as client:
            sid = client.session_id
            assert sid is not None
            await client.set_goal("Wait and click", spoken=False)
            seq1, _ = await frame(client, "red")
            probe.hold.set()
            await client.request_turn(obs_seq=seq1, step=1)
            await wait_until(probe.decoding.is_set)
            sess = gw.sessions[sid]
            assert seq1 in sess.pinned_frames
            for color in ("blue", "green", "yellow", "purple", "orange", "black", "cyan", "white"):
                await frame(client, color)
            await wait_until(lambda: seq1 not in sess.frames)
            assert seq1 not in sess.frames
            cur, _ = sess.snapshot_frames(seq1, include_prev=False)
            assert cur.frame_seq == seq1
            probe.hold.clear()
            await wait_until(lambda: sess.active_turn_task is None)
            assert seq1 not in sess.pinned_frames

    asyncio.run(run())


def test_continuous_recoverable_protocol_error_keeps_session_alive():
    async def run():
        async with deployment(native=False) as (url, probe, gw), session(url, audio=False) as client:
            sid = client.session_id
            assert sid is not None
            await client.set_goal("Recoverable error test", spoken=False)
            await frame(client, "white")
            await client._send_json({
                "type": "turn.request", "session_id": sid, "turn_id": "t_bad", "obs_seq": 999, "step": 1,
            })
            err = await client.next_event(timeout=HANG_S)
            assert err["type"] == "error" and err["error"]["code"] == "stale_observation"
            assert sid in gw.sessions and not gw.sessions[sid].closed
            seq2, _ = await frame(client, "blue")
            await client.request_turn(obs_seq=seq2, step=1)
            await wait_until(lambda: len(probe.goals) == 1)

    asyncio.run(run())


@pytest.mark.parametrize("text", ["Actually finish now", "不对"])
def test_continuous_speech_interrupt_steers_same_session_without_goal_clear(text):
    async def run():
        service = web.Application()

        async def speech(request):
            stream = web.WebSocketResponse()
            await stream.prepare(request)
            await stream.send_json({"type": "ready", "backend": "test-only"})
            async for _ in stream:
                await asyncio.sleep(0.05)
            return stream

        service.router.add_get("/gateway/v1/audio/stream", speech)
        async with (TestServer(service) as stt, deployment(native=False) as (url, probe, gw),
                    daemon(url, "stream", stt_base_url=str(stt.make_url("/")), max_steps=3) as (engine, ws, _)):
            await state(ws, "listening")
            probe.hold.set()
            task = asyncio.create_task(engine.run_task("Initial goal"))
            await wait_until(probe.decoding.is_set)
            orig_sid = engine.session.id
            gw_sid = engine._continuous.client.session_id
            await ws.send_json({"type": "speech_interrupt", "revision": 0})
            await wait_until(lambda: not engine._speech_waiting.is_set())
            assert engine.active and engine.session.id == orig_sid
            assert gw_sid in gw.sessions
            probe.hold.clear()
            probe.reply = {"action": {"type": "done", "text": "steered"}}
            await state(ws, "speaking", utterance="steer1")
            await state(ws, "listening")
            # A recognizer can send silence long before it has a transcript.
            await ws.send_json({"type": "task", "source": "voice", "revision": 0,
                                "utterance": "wrong", "text": "unrelated"})
            assert "Expired" in (await receive_type(ws, "error"))["message"]
            assert not engine._speech_waiting.is_set() and not engine._continuous.speaking
            assert len(probe.goals) == 1 and not engine.runtime.execute.called
            await ws.send_json({
                "type": "task", "source": "voice", "revision": 0, "utterance": "steer1", "text": text,
            })
            result = await asyncio.wait_for(task, HANG_S)
            assert result["status"] == "done"
            assert result["session_id"] == orig_sid
            assert len(probe.goals) >= 2
            assert any(text in msgs for msgs in probe.guidance)

    asyncio.run(run())


@pytest.mark.parametrize("endpoint", [False, True])
def test_missing_continuous_correction_stops_goal_and_late_final_cannot_start_or_steer(monkeypatch, endpoint):
    monkeypatch.setattr("openskydive.agent._SPEECH_FINAL_TIMEOUT_S", 0.15)

    async def run():
        async with (deployment(native=False) as (url, probe, _),
                    daemon(url, "stream", stt_base_url=url, policy="balanced") as (engine, ws, _)):
            await state(ws, "listening")
            await receive_type(ws, "voice_state")
            probe.hold.set()
            original = asyncio.create_task(engine.run_task("Original goal"))
            await wait_until(probe.decoding.is_set)
            await state(ws, "speaking", utterance="lost")
            if endpoint:
                await state(ws, "listening")
            await wait_until(lambda: not engine._speech_waiting.is_set())
            probe.hold.clear()
            result = await asyncio.wait_for(original, HANG_S)
            assert (result["status"], result["stop_reason"]) == ("stopped", "speech_timeout")
            assert not engine.runtime.execute.called and len(probe.goals) == 1
            assert engine._continuous.listening and not engine._continuous.speaking
            late = dict(type="task", source="voice", revision=0, utterance="lost", text="Old correction")
            await ws.send_json(late)
            assert "Expired" in (await receive_type(ws, "error"))["message"]
            assert not engine.active and engine.session.id == result["session_id"]

            probe.hold.set()
            probe.decoding.clear()
            probe.reply = {"action": {"type": "done", "text": "complete"}}
            replacement = asyncio.create_task(engine.run_task("Different goal"))
            await wait_until(probe.decoding.is_set)
            await ws.send_json(late)
            assert "Expired" in (await receive_type(ws, "error"))["message"]
            assert engine.session.revision == 0
            probe.hold.clear()
            assert (await asyncio.wait_for(replacement, HANG_S))["status"] == "done"
            assert len(probe.goals) == 2 and not any(probe.guidance)

            # A new recognized phrase still works without a local onset signal.
            await state(ws, "speaking", utterance="fresh")
            await state(ws, "listening")
            await ws.send_json(dict(late, utterance="fresh", text="Fresh goal"))
            await wait_until(lambda: len(probe.goals) == 3 and not engine.active)
            assert probe.goals[-1][0] == "Fresh goal"

    asyncio.run(run())


@pytest.mark.parametrize("change", ["revision", "session", "disconnect", "late_onset"])
def test_continuous_correction_is_bound_to_original_goal_and_revision(change):
    async def run():
        async with (deployment(native=False) as (url, probe, gw),
                    daemon(url, "stream", stt_base_url=url, policy="balanced") as (engine, ws, _)):
            await state(ws, "listening")
            await receive_type(ws, "voice_state")
            probe.hold.set()
            original = asyncio.create_task(engine.run_task("Original goal"))
            await wait_until(probe.decoding.is_set)
            if change == "late_onset":
                await ws.send_json({"type": "speech_interrupt", "revision": 0})
            else:
                await state(ws, "speaking", utterance="old")
                if change != "session":  # The user can cancel before the endpoint.
                    await state(ws, "listening")
            await ws.send_json({"type": "ping"})
            await receive_type(ws, "pong")
            assert not engine._speech_waiting.is_set()
            if change == "disconnect":
                await ws.close()
                result = await asyncio.wait_for(original, HANG_S)
                assert result["stop_reason"] == "microphone_disconnected"
                await wait_until(lambda: not gw.sessions and engine._continuous is None)
                assert not engine.runtime.execute.called
                return

            probe.decoding.clear()
            probe.reply = {"action": {"type": "done", "text": "complete"}}
            if change in {"session", "late_onset"}:
                await engine.stop("user", keep_listening=True)
                assert (await original)["status"] == "stopped"
                assert engine._continuous.listening and not engine._continuous.speaking
                current = asyncio.create_task(engine.run_task("New task"))
            else:
                assert await engine.send_message("New typed guidance")
                current = original
            await wait_until(probe.decoding.is_set)
            revision = engine.session.revision
            if change == "late_onset":
                await state(ws, "speaking", utterance="old")
                await state(ws, "listening")
            await ws.send_json(dict(type="stop", reason="voice_stop", revision=0,
                                    utterance="old", keep_listening=True))
            assert (await receive_type(ws, "error"))["code"] == "voice_stop_stale"
            await ws.send_json(dict(type="task", source="voice", revision=0,
                                    utterance="old", text="Old correction"))
            assert "Expired" in (await receive_type(ws, "error"))["message"]
            assert engine.session.revision == revision
            probe.hold.clear()
            assert (await asyncio.wait_for(current, HANG_S))["status"] == "done"
            assert all("Old correction" not in guidance for guidance in probe.guidance)
            assert not engine.runtime.execute.called

    asyncio.run(run())


@pytest.mark.parametrize("voice, phase", [("stream", "partial"), ("gateway", "final"), ("stream", "legacy")])
def test_continuous_voice_stop_is_scoped_to_the_current_utterance_and_owner(voice, phase):
    async def run():
        async with (deployment(native=False) as (url, probe, _),
                    daemon(url, voice, stt_base_url=url) as (engine, ws, http)):
            await state(ws, "listening")
            await receive_type(ws, "voice_state")
            probe.hold.set()
            task = asyncio.create_task(engine.run_task("Original goal"))
            await wait_until(probe.decoding.is_set)
            await state(ws, "speaking", utterance="current")
            if phase == "final":
                await state(ws, "listening")
            stop = dict(type="stop", reason="voice_stop", keep_listening=True)
            scoped = dict(stop, revision=0, utterance="current")
            for invalid in (dict(stop, utterance="current"), dict(scoped, revision=False),
                            dict(scoped, revision=1), dict(scoped, utterance="earlier"),
                            dict(scoped, session_id="other"), dict(scoped, reply_revision=1)):
                await ws.send_json(invalid)
                assert (await receive_type(ws, "error"))["code"] == "voice_stop_stale"
            async with http.ws_connect("/ws?frames=0") as other:
                await other.send_json(scoped)
                assert (await receive_type(other, "error"))["code"] == "voice_stop_stale"
            assert engine.active and not engine._speech_waiting.is_set()
            assert engine._continuous.speaking == (phase != "final")
            await ws.send_json(stop if phase == "legacy" else scoped)
            result = await asyncio.wait_for(task, HANG_S)
            assert result["status"] == "stopped" and result["stop_reason"] == "voice_stop"
            assert engine._continuous.listening and not engine._continuous.speaking
            assert not engine.runtime.execute.called
            await ws.send_json(scoped)
            assert (await receive_type(ws, "error"))["code"] == "voice_stop_stale"

    asyncio.run(run())


class _LiveContentionRuntime(_LocalOmniRuntime):
    """Uses real _LocalOmniRuntime.generate and _lock; doubles load, prefill, and _generate_live."""

    def __init__(self):
        super().__init__(adapter_id=None, kv_mode="prefix", compact=False, device="cpu", load_in_4bit=False)
        self._probe = ProbeRuntime()
        self.replies = {}
        self.hold_decode = set()
        self.hold_prefill = set()
        self.release_decode = threading.Event()
        self.release_prefill = threading.Event()
        self.decode_entered = threading.Event()
        self.prefill_entered = threading.Event()
        self.waiting = threading.Event()
        self.calls = []
        self.prefill_calls = []
        self.prefetch_calls = []

    def reset_events(self):
        for event in (self.decode_entered, self.prefill_entered, self.waiting,
                      self.release_decode, self.release_prefill):
            event.clear()

    def unblock(self):
        self.release_decode.set()
        self.release_prefill.set()

    def ensure_loaded(self):
        if self._lock.locked():
            self.waiting.set()

    def prefetch_vision(self, state, jpeg):
        self.prefetch_calls.append((id(state), jpeg))
        return self._probe.prefetch_vision(state, jpeg)

    def prefill_media(self, state, jpeg, pcm, previous, *, visual=None, speech=None, prior=None):
        self.prefill_calls.append((id(state), jpeg, pcm))
        if (jpeg, pcm) in self.hold_prefill:
            self.prefill_entered.set()
            assert self.release_prefill.wait(HOLD_S), "timed out waiting to release held prefill"
        return self._probe.prefill_media(state, jpeg, pcm, previous, visual=visual, speech=speech, prior=prior)

    def _generate_live(self, state, task, screen_size, jpeg, previous, pcm, history_lines,
                       user_messages, instructions, cancel, on_line, t0, observation="",
                       stop_event=None):
        assert state.live.bind(jpeg, pcm, previous).cache == (jpeg, pcm, previous)
        self.calls.append((id(state), task, pcm, jpeg, previous))
        if (jpeg, pcm) in self.hold_decode:
            self.decode_entered.set()
            deadline = time.monotonic() + HOLD_S
            while not self.release_decode.is_set() and time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    raise TurnCancelledError()
                if stop_event is not None and stop_event.is_set():
                    break
                if cancel is not None and cancel.wait(0.005):
                    raise TurnCancelledError()
                state.live.between_tokens()
            if cancel is not None and cancel.is_set():
                raise TurnCancelledError()
            assert self.release_decode.is_set() or (stop_event is not None and stop_event.is_set()), (
                "timed out waiting to release held decode"
            )
        if cancel is not None and cancel.is_set():
            raise TurnCancelledError()
        return json.dumps(self.replies[(jpeg, pcm)]), 10, 5, 0


def _pcm(lo, hi, samples=8000):
    return bytes((lo, hi)) * samples


async def _expect_rate_limited(url):
    with pytest.raises(ProtocolError) as error:
        async with session(url):
            pytest.fail("Gateway admitted a session past max_sessions")
    assert error.value.code == "rate_limited"


async def _bind_spoken_frame(client, pcm, color, *, capture_ms, utterance, wait_frame=False):
    await client.begin_speech(capture_ms)
    await client.send_audio(pcm)
    await client.end_audio()
    await progress(client, samples=len(pcm) // 2, utterance=utterance)
    await client.set_goal("", spoken=True)
    seq, jpeg = await frame(client, color)
    if wait_frame:
        await progress(client, frame_seq=seq, samples=len(pcm) // 2, utterance=utterance)
    return seq, jpeg


def _assert_click(events, point, *, revision):
    actions = [e["action"] for e in events if e["type"] == "action"]
    # Continuous replies are already in the wire grid, even on a 320x192 frame.
    assert len(actions) == 1 and (actions[0]["x"], actions[0]["y"]) == point
    assert all(e["revision"] == revision for e in events if "revision" in e)


def _assert_cancelled(events, *, revision):
    assert not any(e["type"] == "action" for e in events)
    assert all(e["revision"] == revision for e in events if "revision" in e)


def test_two_native_sessions_cancel_active_and_waiting_with_matching_sequences():
    async def run():
        async with deployment(max_sessions=2, runtime=_LiveContentionRuntime()) as (url, probe, gw):
            async with session(url) as a, session(url) as b:
                await _expect_rate_limited(url)
                # Interleave identical utterance=1 speech on distinct frames and PCM.
                _, fa0 = await frame(a, "red")
                _, fb0 = await frame(b, "blue")
                await progress(a, frame_seq=1, samples=0, utterance=0)
                await progress(b, frame_seq=1, samples=0, utterance=0)

                pcm_a1, pcm_a2 = _pcm(1, 2), _pcm(3, 4, 800)
                pcm_b1, pcm_b2 = _pcm(5, 6), _pcm(7, 8, 800)
                pcm_a, pcm_b = pcm_a1 + pcm_a2, pcm_b1 + pcm_b2
                await a.begin_speech(100)
                await b.begin_speech(100)
                await a.send_audio(pcm_a1)
                await b.send_audio(pcm_b1)
                await progress(a, samples=8000, utterance=1, visual_reused=True)
                await progress(b, samples=8000, utterance=1, visual_reused=True)
                await a.send_audio(pcm_a2)
                await b.send_audio(pcm_b2)
                await a.end_audio()
                await b.end_audio()
                await progress(a, samples=8800, utterance=1, visual_reused=True)
                await progress(b, samples=8800, utterance=1, visual_reused=True)
                assert not probe.calls and fa0 != fb0 and pcm_a != pcm_b

                # Active session cancelled while peer waits on real _LocalOmniRuntime._lock.
                await a.set_goal("", spoken=True)
                await b.set_goal("", spoken=True)
                seq_a, fa1 = await frame(a, "darkred")
                seq_b, fb1 = await frame(b, "darkblue")
                await progress(a, frame_seq=seq_a, samples=8800, utterance=1)
                await progress(b, frame_seq=seq_b, samples=8800, utterance=1)
                probe.replies[(fa1, pcm_a)] = {"action": {"type": "click", "x": 11, "y": 22}}
                probe.replies[(fb1, pcm_b)] = {"action": {"type": "click", "x": 77, "y": 88}}
                probe.hold_decode = {(fa1, pcm_a)}

                await a.request_turn(obs_seq=seq_a, step=1, turn_id="same", include_prev=False)
                await wait_until(probe.decode_entered.is_set)
                await b.request_turn(obs_seq=seq_b, step=1, turn_id="same", include_prev=False)
                assert (await b.next_event(timeout=HANG_S))["type"] == "turn.started"
                await wait_until(probe.waiting.is_set)

                live_seq_a, fa_live = await frame(a, "cyan")
                await progress(a, "vision", frame_seq=live_seq_a, samples=0)
                await a.cancel_turn("same")
                _assert_cancelled(await drain(a, "turn.cancelled"), revision=1)
                _assert_click(await drain(b), (77, 88), revision=1)
                assert probe.calls[-1][2:4] == (pcm_b, fb1)
                assert probe.calls[0][0] != probe.calls[-1][0]
                assert probe.prefetch_calls == [(probe.calls[0][0], fa_live)]

                # Waiting session cancelled while peer holds the decoder at revision=2, utterance=2.
                await a.media_control("goal.clear")
                await b.media_control("goal.clear")
                probe.reset_events()
                pcm_a2_full, pcm_b2_full = _pcm(9, 10), _pcm(11, 12)
                seq_a2, fa2 = await _bind_spoken_frame(a, pcm_a2_full, "green", capture_ms=200, utterance=2, wait_frame=True)
                seq_b2, fb2 = await _bind_spoken_frame(b, pcm_b2_full, "yellow", capture_ms=200, utterance=2, wait_frame=True)
                probe.replies[(fb2, pcm_b2_full)] = {"action": {"type": "click", "x": 55, "y": 66}}
                probe.replies[(fa2, pcm_a2_full)] = {"action": {"type": "click", "x": 33, "y": 44}}
                probe.hold_decode = {(fb2, pcm_b2_full)}

                await b.request_turn(obs_seq=seq_b2, step=1, turn_id="same-2", include_prev=False)
                await wait_until(probe.decode_entered.is_set)
                await a.request_turn(obs_seq=seq_a2, step=1, turn_id="same-2", include_prev=False)
                assert (await a.next_event(timeout=HANG_S))["type"] == "turn.started"
                await wait_until(probe.waiting.is_set)

                await a.cancel_turn("same-2")
                await wait_until(lambda: "same-2" in gw.sessions[a.session_id].adapter_session._cancelled_turns)
                probe.release_decode.set()
                _assert_click(await drain(b), (55, 66), revision=2)
                _assert_cancelled(await drain(a, "turn.cancelled"), revision=2)
                assert not any(c[2:4] == (pcm_a2_full, fa2) for c in probe.calls)

                # Recover cancelled session on a fresh goal and fresh utterance.
                await a.media_control("goal.clear")
                probe.hold_decode = set()
                pcm_a3 = _pcm(13, 14)
                seq_a3, fa3 = await _bind_spoken_frame(a, pcm_a3, "purple", capture_ms=300, utterance=3)
                probe.replies[(fa3, pcm_a3)] = {"action": {"type": "click", "x": 12, "y": 34}}
                await a.request_turn(obs_seq=seq_a3, step=1, turn_id="recovered", include_prev=False)
                _assert_click(await drain(a), (12, 34), revision=3)
                assert probe.calls[-1][2:4] == (pcm_a3, fa3)

                seen_by_state = {}
                for state_id, _, pcm in probe.prefill_calls:
                    seen_by_state.setdefault(state_id, set()).add(pcm)
                state_pcms = list(seen_by_state.values())
                assert len(state_pcms) == 2 and not ((state_pcms[0] & state_pcms[1]) - {b""})
            await wait_until(lambda: not gw.sessions and gw.active_sessions == 0)

    asyncio.run(run())


def test_disconnect_during_decode_and_prefill_preserves_surviving_native_session():
    async def run():
        async with deployment(max_sessions=2, runtime=_LiveContentionRuntime()) as (url, probe, gw):
            async with session(url) as a, session(url) as b:
                sid_a, sid_b = a.session_id, b.session_id
                await frame(a, "red")
                await frame(b, "blue")
                await progress(a, samples=0)
                await progress(b, samples=0)
                pcm_a, pcm_b = _pcm(21, 22), _pcm(31, 32)
                seq_a, fa = await _bind_spoken_frame(a, pcm_a, "orange", capture_ms=50, utterance=1, wait_frame=True)
                seq_b, fb = await _bind_spoken_frame(b, pcm_b, "teal", capture_ms=50, utterance=1, wait_frame=True)
                probe.replies[(fa, pcm_a)] = {"action": {"type": "click", "x": 19, "y": 28}}
                probe.replies[(fb, pcm_b)] = {"action": {"type": "click", "x": 64, "y": 73}}
                probe.hold_decode = {(fa, pcm_a)}

                await a.request_turn(obs_seq=seq_a, step=1, turn_id="same", include_prev=False)
                await wait_until(probe.decode_entered.is_set)
                await b.request_turn(obs_seq=seq_b, step=1, turn_id="same", include_prev=False)
                assert (await b.next_event(timeout=HANG_S))["type"] == "turn.started"
                await wait_until(probe.waiting.is_set)
                await _expect_rate_limited(url)

                await a._close_transport()
                await wait_until(lambda: sid_a not in gw.sessions)
                _assert_click(await drain(b), (64, 73), revision=1)
                assert probe.calls[-1][2:4] == (pcm_b, fb)
                assert list(gw.sessions) == [sid_b] and gw.active_sessions == 1

                # Re-admit fresh session c, then disconnect c while b holds prefill.
                async with session(url) as c:
                    sid_c = c.session_id
                    await frame(c, "black")
                    await progress(c, samples=0)
                    await b.media_control("goal.clear")
                    probe.reset_events()
                    probe.hold_decode = set()
                    pcm_b2, pcm_c = _pcm(41, 42), _pcm(51, 52)
                    await b.begin_speech(150)
                    probe.hold_prefill = {(fb, pcm_b2)}
                    await b.send_audio(pcm_b2)
                    await wait_until(probe.prefill_entered.is_set)

                    probe.waiting.clear()
                    ws_c = c._ws
                    await c.begin_speech(150)
                    await c.send_audio(pcm_c)
                    await wait_until(probe.waiting.is_set)
                    await c._close_transport()
                    await wait_until(lambda: ws_c.closed and sid_c in gw.sessions and gw.sessions[sid_c].closed)
                    await _expect_rate_limited(url)

                    probe.hold_prefill = set()
                    probe.release_prefill.set()
                    await progress(b, samples=8000, utterance=2)
                    await wait_until(lambda: sid_c not in gw.sessions and gw.active_sessions == 1)
                    assert not any(pcm == pcm_c for _, _, pcm in probe.prefill_calls)

                    await b.end_audio()
                    await b.set_goal("", spoken=True)
                    seq_b2, fb2 = await frame(b, "white")
                    probe.replies[(fb2, pcm_b2)] = {"action": {"type": "click", "x": 81, "y": 92}}
                    await b.request_turn(obs_seq=seq_b2, step=1, turn_id="survivor", include_prev=False)
                    _assert_click(await drain(b), (81, 92), revision=2)
                    assert probe.calls[-1][2:4] == (pcm_b2, fb2)
            await wait_until(lambda: not gw.sessions and gw.active_sessions == 0)

    asyncio.run(run())


def test_local_omni_live_forwards_stop_event_and_prioritizes_cancel(monkeypatch):
    from contextlib import nullcontext
    from openskydive.gateway import local_omni

    class _FakeCache:
        def get_seq_length(self):
            return 0

    class _FakeTensor:
        shape = (1, 1)

        def to(self, _device):
            return self

        def view(self, *_args):
            return self

        def expand(self, *_args):
            return self

        def __getitem__(self, _idx):
            return self

        def argmax(self, **_kwargs):
            return self

        def item(self):
            return 0

    class _FakeLive:
        def bind(self, jpeg, pcm, previous):
            return MediaPrefix(_FakeCache(), 4, 4)

        def between_tokens(self):
            pass

    monkeypatch.setattr(local_omni, "_clone_dynamic_cache", lambda cache: cache)
    runtime = _LocalOmniRuntime(adapter_id=None, kv_mode="prefix", compact=False, device="cpu", load_in_4bit=False)
    runtime.ensure_loaded = lambda: None
    runtime._torch = SimpleNamespace(
        long=int,
        no_grad=nullcontext,
        arange=lambda *_args, **_kwargs: _FakeTensor(),
        ones=lambda *_args, **_kwargs: _FakeTensor(),
    )
    runtime._processor = SimpleNamespace(tokenizer=lambda *_args, **_kwargs: {"input_ids": _FakeTensor()})
    runtime._stop_ids = set()
    on_model = None
    runtime._model = lambda **_kwargs: (on_model() if on_model else None) or SimpleNamespace(logits=_FakeTensor())
    state = local_omni._SessionKVState(live=_FakeLive())

    seen = []
    real_decode = runtime._decode_incremental

    def spy_decode(**kwargs):
        seen.append((kwargs["cancel_event"], kwargs["stop_event"]))
        return real_decode(**kwargs)

    runtime._decode_incremental = spy_decode
    cancel_ev, stop_ev = threading.Event(), threading.Event()
    stop_ev.set()
    text, in_tok, out_tok, _ = runtime.generate(
        task="click", screen_size=(320, 192), curr_jpeg=b"img", prev_jpeg=None,
        history_lines=[], user_messages=[], instructions="",
        session_state=state, cancel_event=cancel_ev, stop_event=stop_ev,
    )
    assert (text, in_tok, out_tok) == ("", 5, 0)
    assert seen == [(cancel_ev, stop_ev)] and seen[0][0] is not seen[0][1]

    cancel_race, stop_race = threading.Event(), threading.Event()
    stop_race.set()
    on_model = cancel_race.set
    seen.clear()
    with pytest.raises(TurnCancelledError):
        runtime.generate(
            task="click", screen_size=(320, 192), curr_jpeg=b"img", prev_jpeg=None,
            history_lines=[], user_messages=[], instructions="",
            session_state=state, cancel_event=cancel_race, stop_event=stop_race,
        )
    assert seen == [(cancel_race, stop_race)]
