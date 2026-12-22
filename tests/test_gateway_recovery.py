"""Offline gateway tests with synthetic tasks, delayed events and no external providers."""

import asyncio
from collections import deque
from contextlib import asynccontextmanager

import pytest
from aiohttp.test_utils import TestServer

from openskydive.client import GatewayClient
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.server import GATEWAY_APP_KEY
from openskydive.gateway.stt import GatewaySTT

from controller_fixture import Script


async def until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), 2)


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
            assert (await client.next_event(timeout=2))["event_seq"] == 2
            assert client.last_event_seq == 2
            await client._close_transport()
            resume = await client.reconnect_and_resume()
            assert resume["replayed_events"] == 2 and client.session_id == session.session_id
            assert [(await client.next_event(timeout=2))["event_seq"] for _ in range(2)] == [3, 4]
            await client.ping()
            assert (await client.next_event(timeout=2))["type"] == "pong"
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
                await until(lambda: session.session_id not in gateway.sessions)
            result = await client.connect(resume_session_id=session.session_id, last_event_seq=cursor)
            assert result["type"] == "welcome" and result["session_expired"]
            assert client.session_id is None and client.route is None and not client.session_capabilities
            assert client.frame_seq == client.last_event_seq == 0
            await client.ping()
            assert (await client.next_event(timeout=2))["type"] == "pong"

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
            assert (await client.next_event(timeout=2))["event_seq"] == 2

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
                error = await first.next_event(timeout=2)
                assert error["error"]["code"] == "session_expired"
                await original.emit_event({"type": "turn.started"}, window_s=10)
                await sibling.emit_event({"type": "turn.cancelled"}, window_s=10)
                assert (await first.next_event(timeout=2))["session_id"] == sibling.session_id
                assert (await second.next_event(timeout=2))["session_id"] == original.session_id
                assert first.last_event_seq == second.last_event_seq == 2
                assert not sibling.closed and not original.closed
            finally:
                await second.close()

    asyncio.run(scenario())
