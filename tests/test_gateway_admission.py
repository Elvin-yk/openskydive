"""Exercise model and speech admission with real loopback sockets and delayed workers."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.cli import build_parser
from openskydive.client import GatewayClient
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, GatewayServer, StepProviderAdapter, create_gateway_app
from openskydive.gateway.server import GATEWAY_APP_KEY
from openskydive.gateway.stt import GatewaySTT
from openskydive.protocol import RATE_LIMITED, ProtocolError
from openskydive.store import Store

from controller_fixture import Script
from time_limits import HANG_S


@pytest.mark.parametrize("name", ["max_sessions", "max_audio_requests"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1"])
def test_gateway_rejects_invalid_limits(name, value):
    with pytest.raises(ValueError, match="positive"):
        GatewayServer(AdapterRegistry(), **{name: value})


def test_gateway_limits_are_independent_and_off_by_default():
    cli = build_parser()
    defaults = cli.parse_args(["gateway"])
    assert defaults.max_sessions is defaults.max_audio_requests is None
    limited = cli.parse_args(["gateway", "--max-sessions", "3", "--max-audio-requests", "2"])
    assert limited.max_sessions == 3 and limited.max_audio_requests == 2
    for option in ("--max-sessions", "--max-audio-requests"):
        with pytest.raises(SystemExit):
            cli.parse_args(["gateway", option, "0"])


@asynccontextmanager
async def limited():
    registry = AdapterRegistry()
    adapter = StepProviderAdapter(route="offline", provider_factory=Script)
    registry.register(adapter)
    speech = GatewaySTT(backend="off")
    speech.mode = "sensevoice"
    speech.create_stream_session = Mock(return_value=Mock())
    speech.transcribe = AsyncMock(return_value={"ok": True, "text": "fixture"})
    app = create_gateway_app(Settings(), registry=registry, stt=speech, auth_tokens={"local", "other"},
                             max_sessions=1, max_audio_requests=1)
    async with AsyncExitStack() as stack:
        server = await stack.enter_async_context(TestServer(app))
        peers = []
        for token in ("local", "other"):
            peer = GatewayClient(str(server.make_url("/")), token=token)
            stack.push_async_callback(peer.close)
            await peer.connect()
            peers.append(peer)
        yield server, app[GATEWAY_APP_KEY], adapter, peers[0], peers[1]


async def health(server):
    async with aiohttp.ClientSession() as http:
        async with http.get(server.make_url("/gateway/v1/health")) as response:
            return await response.json()


async def full(client):
    with pytest.raises(ProtocolError) as failure:
        await client.create_session(task="Independent client")
    assert failure.value.code == RATE_LIMITED and failure.value.retryable
    assert client.session_id is None


def test_opening_and_detached_adapters_count_once_and_resume_keeps_the_same_slot():
    async def scenario():
        async with limited() as (server, gateway, adapter, first, second):
            started, release = asyncio.Event(), asyncio.Event()
            original = adapter.open

            async def slow_open(config):
                started.set()
                await release.wait()
                return await original(config)

            adapter.open = AsyncMock(side_effect=slow_open)
            opening = asyncio.create_task(first.create_session(task="Original"))
            try:
                await asyncio.wait_for(started.wait(), HANG_S)
                assert (await health(server))["active_sessions"] == 1 and not gateway.sessions
                await full(second)
            finally:
                release.set()
                await asyncio.wait_for(opening, HANG_S)
            await first._close_transport()
            await full(second)
            assert (await first.reconnect_and_resume())["type"] == "welcome.resume"
            assert adapter.open.await_count == 1
            await first.close_session()
            await first.ping()
            while (await first.next_event(timeout=HANG_S))["type"] != "pong":
                pass
            assert (await health(server))["active_sessions"] == 0
            await second.create_session(task="Accepted after explicit close")
            assert second.session_id and adapter.open.await_count == 2

    asyncio.run(scenario())


def test_cancelled_or_failed_startup_does_not_hold_capacity():
    async def scenario():
        async with limited() as (_, gateway, adapter, first, second):
            original = adapter.open
            adapter.open = AsyncMock(side_effect=ProtocolError("model_unavailable", "fixture"))
            with pytest.raises(ProtocolError, match="fixture"):
                await first.create_session(task="Failed adapter")
            assert gateway.active_sessions == 0
            adapter.open = AsyncMock(side_effect=asyncio.CancelledError())
            with pytest.raises(asyncio.CancelledError):
                await gateway._handle_session_create(Mock(), "local", {"task": "Cancelled adapter"})
            assert gateway.active_sessions == 0
            adapter.open = original
            await second.create_session(task="Capacity restored")
            assert gateway.active_sessions == 1

    asyncio.run(scenario())


def test_busy_gateway_cannot_capture_a_screen_or_fall_back_to_another_action_source():
    async def scenario():
        async with limited() as (_, gateway, _, first, second):
            await first.create_session(task="Occupied")
            runtime, store = VirtualRuntime(), Store(":memory:")
            runtime.capture = AsyncMock(wraps=runtime.capture)
            runtime.execute = AsyncMock(wraps=runtime.execute)
            settings = Settings(local_fast_commands=False, monitor="off", memory_enabled=False)
            engine = AgentEngine(settings, runtime, store, gateway_client=second)
            try:
                result = await asyncio.wait_for(engine.run_task("Inspect the toolbar"), HANG_S)
                assert result["status"] == "error" and result["steps"] == 0
                assert [e["data"]["code"] for e in result["events"] if e["type"] == "error"] == [RATE_LIMITED]
                assert list(gateway.sessions) == [first.session_id]
                runtime.capture.assert_not_awaited()
                runtime.execute.assert_not_awaited()
            finally:
                await engine.close()
                runtime.close()
                store.close()

    asyncio.run(scenario())


def test_speech_pool_rejects_before_work_and_does_not_consume_policy_capacity():
    async def scenario():
        async with limited() as (server, gateway, _, first, _), aiohttp.ClientSession() as http:
            stream = server.make_url("/gateway/v1/audio/stream")
            upload = server.make_url("/gateway/v1/audio/transcriptions")
            headers = {"Authorization": "Bearer local"}
            async with http.ws_connect(stream, headers=headers) as ws:
                assert (await ws.receive_json(timeout=HANG_S))["type"] == "ready"
                await first.create_session(task="Different resource")
                status = await health(server)
                assert status["active_audio_requests"] == status["active_sessions"] == 1
                async with http.post(upload, data=b"fixture") as denied:
                    assert denied.status == 401
                async with http.post(upload, data=b"fixture", headers=headers) as busy:
                    assert busy.status == 429 and not (await busy.json())["ok"]
                with pytest.raises(aiohttp.WSServerHandshakeError) as failure:
                    await http.ws_connect(stream, headers=headers)
                assert failure.value.status == 429
                gateway.stt.transcribe.assert_not_called()
                gateway.stt.create_stream_session.assert_called_once()
            assert (await health(server))["active_audio_requests"] == 0
            async with http.post(upload, data=b"fixture", headers=headers) as accepted:
                assert accepted.status == 200 and (await accepted.json())["ok"]
            gateway.stt.transcribe.assert_awaited_once()
            assert (await health(server))["active_audio_requests"] == 0

    asyncio.run(scenario())


def test_request_cancellation_cannot_skip_cleanup_or_release_a_slot_prematurely():
    async def scenario():
        async with limited() as (_, gateway, _, first, second):
            await first.create_session(task="Retiring session")
            session = gateway.sessions[first.session_id]
            adapter = session.adapter_session
            original = adapter.close
            started, release = asyncio.Event(), asyncio.Event()

            async def slow_close():
                started.set()
                await release.wait()
                await original()

            adapter.close = AsyncMock(side_effect=slow_close)
            closing = asyncio.create_task(gateway._close_session(session, notify=False))
            try:
                await asyncio.wait_for(started.wait(), HANG_S)
                closing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await closing
                assert session.closed and gateway.active_sessions == 1
                await full(second)
            finally:
                release.set()
                await asyncio.wait_for(gateway._close_session(session, notify=False), HANG_S)
            adapter.close.assert_awaited_once()
            assert session.writer_task.done() and session.adapter_session is None
            assert not session.event_buffer and gateway.active_sessions == 0
            await second.create_session(task="Free capacity")
            assert list(gateway.sessions) == [second.session_id]

    asyncio.run(scenario())
