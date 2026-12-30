"""Focused client compatibility tests for gateway capability advertisement."""

from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from openskydive.actions import Action
from openskydive.client.gateway_client import GatewayClient, GatewayConnectionError
from openskydive.gateway import create_gateway_app
from openskydive.gateway.adapters import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterRegistry,
    AdapterSession,
    InferenceAdapter,
    StepProviderAdapter,
    model_action_to_wire,
)
from openskydive.gateway.deepseek_realtime import _extract_norm_plans
from openskydive.gateway.holo_visual import HoloVllmAdapter
from openskydive.gateway.qwen_stream import QwenStreamAdapter
from openskydive.gateway.sglang_realtime import SGLangRealtimeAdapter
from openskydive.gateway.tlive_omni import TLiveOmniAdapter
from openskydive.protocol import GATEWAY_SUBPROTOCOL, ProtocolError
from openskydive.protocol.actions_v3 import CANONICAL_ACTION_TYPES
from openskydive.protocol.gateway_v1 import build_hello, build_session_create, build_welcome
from openskydive.providers.mock import MockProvider

from time_limits import HANG_S


def test_gateway_builders_advertise_only_requested_canonical_actions():
    assert build_welcome("c")["capabilities"]["actions"] == list(CANONICAL_ACTION_TYPES)
    assert build_hello()["capabilities"]["actions"] == list(CANONICAL_ACTION_TYPES)

    welcome = build_welcome("c", actions=["ink", "click", "unknown"])["capabilities"]
    assert welcome["actions"] == ["click", "ink"]
    assert welcome["action_schema"] == "openskydive.actions.v3.1"

    hello = build_hello(actions=["type", "click", "unknown"])["capabilities"]
    assert hello["actions"] == ["click", "type"]


def test_adapter_capabilities_advertise_only_implemented_action_types():
    holo = HoloVllmAdapter("http://127.0.0.1:8000/v1", "holo")
    assert set(holo.capabilities().actions) == {"click", "type", "key", "annotate", "ask", "done"}

    qwen = QwenStreamAdapter("test", allowed_actions="left,Down,Click,Type")
    qwen_actions = set(qwen.capabilities().actions)
    assert qwen_actions == {"click", "type", "key", "wait", "done", "ask"}
    assert "ink" not in qwen_actions and "scroll" not in qwen_actions

    sglang = SGLangRealtimeAdapter(format="compact")
    assert sglang.capabilities().actions == CANONICAL_ACTION_TYPES
    assert "ink" in sglang.capabilities().actions

    tlive = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
    assert tlive.capabilities().actions == CANONICAL_ACTION_TYPES


def test_registry_supported_actions_is_the_union_of_adapter_subsets():
    registry = AdapterRegistry()
    registry.register(HoloVllmAdapter("http://127.0.0.1:8000/v1", "holo"))
    registry.register(QwenStreamAdapter("test", allowed_actions="Left,Click,Type"))
    assert registry.supported_actions() == [
        name for name in CANONICAL_ACTION_TYPES
        if name in {"click", "type", "key", "wait", "annotate", "ask", "done"}
    ]


def test_model_action_to_wire_canonicalizes_key_down_up_aliases():
    assert model_action_to_wire(Action(type="key_down", keys="win"), 1280, 800, normalized=True) == {
        "type": "key_down", "keys": "meta",
    }
    assert model_action_to_wire(Action(type="key_up", keys="return"), 1280, 800, normalized=True) == {
        "type": "key_up", "keys": "enter",
    }
    assert model_action_to_wire(Action(type="key_up"), 1280, 800, normalized=True) == {"type": "key_up"}


def test_deepseek_uses_v3_for_full_batches_and_rejects_old_envelopes():
    raw = {"actions": [{"type": "key_down", "keys": "win"}, {"type": "key_up", "keys": "return"}]}
    assert _extract_norm_plans(json.dumps(raw), (1280, 720)) == [
        ("", "", {"type": "key_down", "keys": "meta"}),
        ("", "", {"type": "key_up", "keys": "enter"}),
    ]
    with pytest.raises(ProtocolError):
        _extract_norm_plans(json.dumps({**raw, "schema": "openskydive.model_output.v1"}), (1280, 720))
    with pytest.raises(ProtocolError):
        _extract_norm_plans(json.dumps({"actions": [raw["actions"][0], None]}), (1280, 720))


class _LimitedAdapter(StepProviderAdapter):
    def capabilities(self):
        caps = super().capabilities()
        caps.actions = ("click", "done")
        return caps


@pytest.mark.parametrize("field, value", [
    ("action_schema", "openskydive.actions.v2"),
    ("action_schema", None),
    ("coordinate_space", "pixel"),
    ("coordinate_space", None),
])
def test_gateway_rejects_incompatible_hello_before_session(field, value):
    async def scenario():
        registry = AdapterRegistry()
        registry.register(_LimitedAdapter(route="limited", provider_factory=MockProvider))
        async with TestServer(create_gateway_app(registry=registry)) as server:
            async with aiohttp.ClientSession() as http:
                async with http.ws_connect(server.make_url("/gateway/v1/ws"), protocols=(GATEWAY_SUBPROTOCOL,)) as ws:
                    hello = build_hello()
                    if value is None:
                        del hello["capabilities"][field]
                    else:
                        hello["capabilities"][field] = value
                    await ws.send_json(hello)
                    message = await ws.receive_json(timeout=HANG_S)
                    assert message["type"] == "error"
                    assert message["error"]["code"] == "unsupported_capability"

    asyncio.run(scenario())


def test_client_rejects_downgraded_welcome(monkeypatch):
    from openskydive.gateway import server as gateway_server

    def old_welcome(connection_id, **kwargs):
        result = build_welcome(connection_id, **kwargs)
        result["capabilities"]["action_schema"] = "openskydive.actions.v2"
        return result

    monkeypatch.setattr(gateway_server, "build_welcome", old_welcome)

    async def scenario():
        registry = AdapterRegistry()
        registry.register(_LimitedAdapter(route="limited", provider_factory=MockProvider))
        async with TestServer(create_gateway_app(registry=registry)) as server:
            client = GatewayClient(str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://"))
            try:
                with pytest.raises(GatewayConnectionError) as failure:
                    await client.connect()
                assert failure.value.code == "unsupported_capability"
                assert not client.session_id
            finally:
                await client.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("field, protocol", [
    ("model_profile", "openskydive.model_output.v1"),
    ("client_capabilities", "openskydive.client_compat.v1"),
])
def test_gateway_rejects_old_profiles_on_fixed_routes(field, protocol):
    async def scenario():
        registry = AdapterRegistry()
        registry.register(_LimitedAdapter(route="limited", provider_factory=MockProvider))
        async with TestServer(create_gateway_app(registry=registry)) as server:
            client = GatewayClient(str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://"))
            try:
                await client.connect()
                with pytest.raises(ProtocolError) as failure:
                    await client.create_session(task="Draw", metadata={field: {"protocol": protocol}})
                assert failure.value.code == "unsupported_profile"
                assert not client.session_id
            finally:
                await client.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("client_limit,profile_limit,expected", [
    (8, 8, 8), (8, 3, 3), (1, 8, 1), (None, 8, 3), (8, None, 3),
    (True, 3, None), (9, 3, None), (0, 3, None),
])
def test_drawing_limits_intersect_model_and_peer_limits(client_limit, profile_limit, expected):
    from openskydive.protocol.client_v2 import build_profile

    async def scenario():
        registry = AdapterRegistry()
        registry.register(StepProviderAdapter(route="local", provider_factory=MockProvider))
        profile = build_profile(format="json", coord_space="norm1000")
        if profile_limit is None:
            profile.pop("max_actions", None)
        else:
            profile["max_actions"] = profile_limit
        async with TestServer(create_gateway_app(registry=registry)) as server, aiohttp.ClientSession() as http:
            url = server.make_url("/gateway/v1/ws")
            async with http.ws_connect(url, protocols=(GATEWAY_SUBPROTOCOL,)) as ws:
                hello = build_hello(max_actions=client_limit)
                if client_limit is None:
                    del hello["capabilities"]["max_actions"]
                await ws.send_json(hello)
                welcome = await ws.receive_json(timeout=HANG_S)
                if expected is None:
                    assert welcome["type"] == "error" and "max_actions" in welcome["error"]["message"]
                    return
                assert welcome["type"] == "welcome"
                await ws.send_json(build_session_create(request_id="r", task="Draw a diagram", profile="step",
                                                        metadata={"model_profile": profile}))
                created = await ws.receive_json(timeout=HANG_S)
                assert created["type"] == "session.created", created
                assert created["capabilities"]["max_actions"] == expected

    asyncio.run(scenario())


def test_gateway_negotiation_intersects_adapter_and_client_actions():
    async def scenario():
        registry = AdapterRegistry()
        registry.register(_LimitedAdapter(route="limited", provider_factory=MockProvider))
        app = create_gateway_app(registry=registry)
        async with TestServer(app) as server:
            ws_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            client = GatewayClient(ws_url, supported_action_types=["click", "type", "done", "ink"])
            welcome = await client.connect()
            assert welcome["capabilities"]["actions"] == ["click", "done"]
            created = await client.create_session(task="Click once")
            assert created["capabilities"]["actions"] == ["click", "done"]
            await client.close_session()
            await client.close()

            incompatible = GatewayClient(ws_url, supported_action_types=["ink"])
            await incompatible.connect()
            try:
                with pytest.raises(ProtocolError) as failure:
                    await incompatible.create_session(task="Draw")
                assert failure.value.code == "unsupported_capability"
            finally:
                await incompatible.close()

            async with aiohttp.ClientSession() as http:
                async with http.ws_connect(ws_url, protocols=(GATEWAY_SUBPROTOCOL,)) as ws:
                    await ws.send_str(json.dumps({
                        "type": "hello",
                        "v": 1,
                        "capabilities": {"actions": ["teleport"]},
                    }))
                    message = await ws.receive_json(timeout=HANG_S)
                    assert message["type"] == "error"
                    assert message["error"]["code"] == "unsupported_capability"

    asyncio.run(scenario())


class _OutOfScopeSession(AdapterSession):
    async def push_frame(self, frame):
        return None

    async def push_audio(self, pcm16):
        return None

    async def infer(self, req):
        yield AdapterEvent("action", {"action": {"type": "type", "text": "hidden"}})
        yield AdapterEvent("turn_completed", {"finish_reason": "actions", "action_count": 1})

    async def cancel(self, turn_id):
        return None

    async def close(self):
        return None


class _OutOfScopeAdapter(InferenceAdapter):
    route = "out-of-scope"
    profiles = ("auto",)

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(modes=("step",), actions=("click", "done"))

    async def open(self, cfg) -> AdapterSession:
        return _OutOfScopeSession()


def test_gateway_rejects_action_outside_negotiated_actions():
    from PIL import Image

    async def scenario():
        registry = AdapterRegistry()
        registry.register(_OutOfScopeAdapter())
        app = create_gateway_app(registry=registry)
        async with TestServer(app) as server:
            ws_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
            client = GatewayClient(ws_url, supported_action_types=["click"])
            welcome = await client.connect()
            assert welcome["capabilities"]["actions"] == ["click", "done"]
            created = await client.create_session(task="Click once")
            assert created["capabilities"]["actions"] == ["click"]
            try:
                image = Image.new("RGB", (320, 240))
                obs_seq, _, _ = await client.send_frame(
                    image, screen_size=image.size, capture_ts_ms=1,
                )
                await client.request_turn(obs_seq=obs_seq, step=1)
                events = []
                while True:
                    event = await client.next_event(timeout=HANG_S)
                    assert event is not None
                    events.append(event)
                    if event["type"] in {"turn.failed", "turn.completed"}:
                        break
                assert events[-1]["type"] == "turn.failed"
                assert events[-1]["error"]["code"] == "unsupported_action"
                assert not any(e["type"] == "action" for e in events)
            finally:
                await client.close()

    asyncio.run(scenario())
