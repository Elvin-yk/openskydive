"""Offline gateway tests with synthetic tasks, delayed events and no external providers."""

import asyncio
import threading
from collections import deque
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.client import GatewayClient
from openskydive.client import gateway_client
from openskydive.client.gateway_client import GatewayConnectionError
from openskydive.config import Settings
from openskydive.gateway import AdapterEvent, AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.server import GATEWAY_APP_KEY
from openskydive.gateway.stt import GatewaySTT

from controller_fixture import Script
from time_limits import HANG_S, HOLD_S


async def until(condition, seconds=HANG_S):
    async def poll():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), seconds)


@asynccontextmanager
async def peer(window=10):
    registry = AdapterRegistry()
    registry.register(StepProviderAdapter(route="fixture", provider_factory=Script))
    app = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"), resume_window_s=window)
    async with TestServer(app) as server:
        client = GatewayClient(str(server.make_url("/")))
        gateway = app[GATEWAY_APP_KEY]
        try:
            await client.connect()
            created = await client.create_session(task="First synthetic task")
            yield gateway, client, gateway.sessions[created["session_id"]]
        finally:
            await client.close()


def test_only_consumed_events_advance_the_cursor_across_a_transport_loss():
    async def scenario():
        async with peer() as (gateway, client, session):
            assert client.last_event_seq == 1
            for kind in ("turn.started", "action", "turn.cancelled"):
                await session.emit_event({"type": kind, "turn_id": "t"}, window_s=10)
            await until(lambda: client._events.qsize() == 3)
            assert (await client.next_event(timeout=HANG_S))["event_seq"] == 2
            assert client.last_event_seq == 2
            await client._close_transport()
            resume = await client.reconnect_and_resume()
            assert resume["replayed_events"] == 2 and client.session_id == session.session_id
            assert [(await client.next_event(timeout=HANG_S))["event_seq"] for _ in range(2)] == [3, 4]
            await client.ping()
            assert (await client.next_event(timeout=HANG_S))["type"] == "pong"
            assert client.last_event_seq == 4
            await client.close_session()
            await client.create_session(task="Second synthetic task")
            assert client.session_id != session.session_id and client.last_event_seq == 1
            assert client.session_id in gateway.sessions

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["truncated", "expired", "ahead", "audio"])
def test_incomplete_replay_requires_a_fresh_task(case):
    async def scenario():
        async with peer() as (gateway, client, session):
            session.event_buffer = deque(session.event_buffer, maxlen=2)
            for _ in range(3):
                await session.emit_event({"type": "action"}, window_s=10)
            await until(lambda: client._events.qsize() == 3)
            cursor = 1
            if case == "expired":
                cursor = 3
                session.event_buffer[-1] = (0.0, session.event_buffer[-1][1])
                session.event_buffer[0] = (0.0, session.event_buffer[0][1])
            elif case == "ahead":
                cursor = 5
            elif case == "audio":
                cursor = 4
                session.audio_active = True
            await client._close_transport()
            await until(lambda: session.closed or session.ws is None)
            if case == "audio":
                await until(lambda: session.session_id not in gateway.sessions, 2)  # Well before the 10 s resume window ends.
            result = await client.connect(resume_session_id=session.session_id, last_event_seq=cursor)
            assert result["type"] == "welcome" and result["session_expired"]
            assert client.session_id is None and client.route is None and not client.session_capabilities
            assert client.frame_seq == client.last_event_seq == 0
            await client.ping()
            assert (await client.next_event(timeout=HANG_S))["type"] == "pong"

    asyncio.run(scenario())


def test_socket_reader_stops_on_overflow_and_a_fresh_connection_recovers():
    async def scenario():
        async with peer() as (_, client, session):
            client._events = asyncio.Queue(maxsize=1)
            retired = []
            with client.guard_proposal(lambda: retired.append(True)):
                await session.emit_event({"type": "turn.cancelled"}, window_s=10)
                await session.emit_event({"type": "action"}, window_s=10)
                await asyncio.wait_for(client._reader_task, HANG_S)
            assert retired == [True] and not client.connected
            assert (await client.next_event(timeout=HANG_S))["error"]["code"] == "rate_limited"
            assert await client.next_event(timeout=HANG_S) is None
            await client.connect()
            await client.create_session(task="Fresh task")
            assert client.session_id != session.session_id and client.last_event_seq == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("final", ["thought", "action", "turn.completed", None])
def test_client_event_pressure_never_exposes_a_partial_batch(final):
    async def scenario():
        client = GatewayClient("http://127.0.0.1:1")
        client.session_id = "session"
        client.connected = True
        client._events = asyncio.Queue(maxsize=2)
        retired = []
        with client.guard_proposal(lambda: retired.append(True)):
            await client._push_event({"type": "turn.cancelled"})
            await client._push_event({"type": "action"})
            await client._push_event({"type": final} if final else None)
            await client._push_event({"type": "turn.completed"})
        assert retired == [True] and not client.connected
        event = await client.next_event(timeout=HANG_S)
        assert event["type"] == "error" and event["error"]["code"] == "rate_limited"
        assert event["error"]["retryable"] is False and await client.next_event() is None
        assert client.last_event_seq == 0
        with pytest.raises(GatewayConnectionError, match="incomplete"):
            await client.reconnect_and_resume()

    asyncio.run(scenario())


@pytest.mark.parametrize("limit", [1, 3])
def test_server_event_pressure_ends_only_the_affected_session(limit):
    async def scenario():
        async with peer() as (gateway, client, session):
            sibling = GatewayClient(client.gateway_url)
            try:
                await sibling.connect()
                await sibling.create_session(task="Separate client")
                await session.out_queue.join()
                # Hold the writer and shrink the queue to force saturation.
                session.writer_task.cancel()
                await asyncio.gather(session.writer_task, return_exceptions=True)
                session.out_queue = asyncio.Queue(maxsize=limit)
                retired = []
                with client.guard_proposal(lambda: retired.append(True)):
                    for _ in range(limit + 2):
                        await session.emit_event({"type": "action"}, window_s=10)
                    first = await client.next_event(timeout=HANG_S)
                    assert first["type"] == "error" and first["error"]["code"] == "rate_limited"
                await until(lambda: session.session_id not in gateway.sessions, 2)  # Well before the 10 s resume window ends.
                assert retired == [True] and not session.event_buffer
                assert session.adapter_session is None and session.writer_task.done()
                assert await session.emit_event({"type": "action"}, window_s=10) == {}
                await sibling.ping()
                assert (await sibling.next_event(timeout=HANG_S))["type"] == "pong"
                assert list(gateway.sessions) == [sibling.session_id]
                response = await client.reconnect_and_resume()
                assert response["type"] == "welcome" and response["session_expired"]
            finally:
                await sibling.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["start", "append", "end", "continuous"])
@pytest.mark.parametrize("transition", ["task", "socket"])
def test_queued_audio_cannot_join_or_finalize_a_different_stream(case, transition):
    async def scenario():
        client = GatewayClient("http://127.0.0.1:1")
        client.connected = True
        client.session_id = "original"
        client.session_capabilities = {"audio": True, "continuous": case == "continuous"}
        client._audio_started = case != "start"
        socket = client._ws = AsyncMock(closed=False)
        async with client._send_lock:
            queued = asyncio.create_task(client.end_audio() if case == "end" else client.send_audio(b"ab"))
            await asyncio.sleep(0)
            assert not queued.done()
            if transition == "task":
                client.session_id = "replacement"
            else:
                client._ws = AsyncMock(closed=False)
        with pytest.raises(GatewayConnectionError):
            await queued
        for ws in (socket, client._ws):
            ws.send_str.assert_not_called()
            ws.send_bytes.assert_not_called()
        assert client._samples == 0 and client._audio_started == (case != "start")

    asyncio.run(scenario())


def test_detached_session_expires_without_new_traffic_or_a_second_handshake():
    async def scenario():
        async with peer(0.1) as (gateway, client, session):
            session.history.append({"action": "fixture"})
            session.pending_messages.append("fixture")
            await client._close_transport()
            await until(lambda: session.ws is None)
            await until(lambda: session.session_id not in gateway.sessions)
            assert session.closed and session.adapter_session is None
            assert not session.event_buffer and not session.pending_messages and not session.history
            assert session.writer_task is None or session.writer_task.done()

    asyncio.run(scenario())


def test_previous_expiry_cannot_evict_a_resumed_peer():
    async def scenario():
        async with peer(0.3) as (gateway, client, session):
            await client._close_transport()
            await until(lambda: session.ws is None)
            assert (await client.reconnect_and_resume())["type"] == "welcome.resume"
            await asyncio.sleep(0.36)
            assert not session.closed and session.session_id in gateway.sessions
            await session.emit_event({"type": "turn.started"}, window_s=0.3)
            assert (await client.next_event(timeout=HANG_S))["event_seq"] == 2

    asyncio.run(scenario())


def test_reattachment_preserves_unrelated_sessions_on_the_same_transport():
    async def scenario():
        async with peer() as (gateway, first, original):
            created = await first.create_session(task="Independent task")
            sibling = gateway.sessions[created["session_id"]]
            second = GatewayClient(first.gateway_url)
            try:
                response = await second.connect(resume_session_id=original.session_id, last_event_seq=1)
                assert response["type"] == "welcome.resume"
                assert original.ws is not sibling.ws and second.session_id == original.session_id
                await first._send_json({"type": "session.close", "session_id": original.session_id})
                error = await first.next_event(timeout=HANG_S)
                assert error["error"]["code"] == "session_expired"
                await original.emit_event({"type": "turn.started"}, window_s=10)
                await sibling.emit_event({"type": "turn.cancelled"}, window_s=10)
                assert (await first.next_event(timeout=HANG_S))["session_id"] == sibling.session_id
                assert (await second.next_event(timeout=HANG_S))["session_id"] == original.session_id
                assert first.last_event_seq == second.last_event_seq == 2
                assert not sibling.closed and not original.closed
            finally:
                await second.close()

    asyncio.run(scenario())


def test_cancel_of_previous_turn_cannot_stop_the_next_one():
    async def scenario():
        async with peer() as (_, client, session):
            started, release = asyncio.Event(), asyncio.Event()

            async def delayed(req):
                started.set()
                await release.wait()
                yield AdapterEvent("turn_completed", {"finish_reason": "stop", "action_count": 0})

            session.adapter_session.infer = delayed
            seq, _, _ = await client.send_frame(Image.new("RGB", (100, 80)), screen_size=(100, 80))
            await client.request_turn(obs_seq=seq, step=2, turn_id="current")
            await asyncio.wait_for(started.wait(), HANG_S)
            assert (await client.next_event(timeout=HANG_S))["type"] == "turn.started"
            await client.cancel_turn("previous")
            await client.ping()
            assert (await client.next_event(timeout=HANG_S))["type"] == "pong"
            assert session.active_turn_id == "current" and not session.cancel_reasons
            release.set()
            result = await client.next_event(timeout=HANG_S)
            assert result["type"] == "turn.completed" and result["turn_id"] == "current"
            session.adapter_session.cancel = AsyncMock()
            await client.cancel_turn("current")
            await client.cancel_turn("current")
            await client.ping()
            assert (await client.next_event(timeout=HANG_S))["type"] == "pong"
            session.adapter_session.cancel.assert_awaited_once_with("current")

    asyncio.run(scenario())


def test_cancel_before_the_first_scheduler_tick_has_one_terminal_event():
    async def scenario():
        async with peer() as (gateway, client, session):
            seq, _, _ = await client.send_frame(Image.new("RGB", (100, 80)), screen_size=(100, 80))
            await until(lambda: seq in session.frames)
            await gateway._handle_turn_request(session, {"turn_id": "current", "obs_seq": seq})
            await gateway._handle_turn_cancel(session, {"turn_id": "current"})
            await gateway._handle_turn_cancel(session, {"turn_id": "current"})
            assert session.active_turn_task is session.active_turn_id is None and not session.cancel_reasons
            await session.emit_event({"type": "barrier"}, window_s=10)
            assert (await client.next_event(timeout=HANG_S))["type"] == "turn.cancelled"
            assert (await client.next_event(timeout=HANG_S))["type"] == "barrier"

    asyncio.run(scenario())


@pytest.mark.parametrize("transition", ["next_task", "resume"])
def test_encoding_a_frame_cannot_follow_a_replaced_session_or_socket(monkeypatch, transition):
    async def scenario():
        async with peer() as (_, client, original):
            encode = gateway_client.encode_frame_message
            blocked, release = threading.Event(), threading.Event()

            def delayed(*args, **kwargs):
                blocked.set()
                assert release.wait(HOLD_S)
                return encode(*args, **kwargs)

            monkeypatch.setattr(gateway_client, "encode_frame_message", delayed)
            old = asyncio.create_task(client.send_frame(Image.new("RGB", (100, 80)), screen_size=(100, 80)))
            try:
                await until(blocked.is_set)
                if transition == "resume":
                    assert (await client.reconnect_and_resume())["type"] == "welcome.resume"
                else:
                    await client.close_session()
                    await client.create_session(task="Replacement task")
            finally:
                release.set()
            with pytest.raises(GatewayConnectionError):
                await old
            assert client.frame_seq == 0 and not original.frames
            await client.ping()
            assert (await client.next_event(timeout=HANG_S))["type"] == "pong"

    asyncio.run(scenario())
