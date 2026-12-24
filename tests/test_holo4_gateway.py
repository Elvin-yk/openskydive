"""Holo4-35B-A3B gateway adapter: prompts, formats, capabilities and selection.

All HTTP tests use a loopback fake OpenAI-compatible server. No model weights,
GPU, network or real credentials are touched.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.actions import Action
from openskydive.action_codec_v2 import confidence_tokens, encode_chunk_v2
from openskydive.cli import _run_gateway, build_parser
from openskydive.client.gateway_client import GatewayClient
from openskydive.config import DIRECT_PROVIDERS, Settings
from openskydive.gateway import AdapterRegistry, Holo4Adapter, build_default_registry, create_gateway_app
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.gateway.holo4 import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MAX_WIDTH,
    build_holo4_messages,
    build_holo4_system_prompt,
    build_holo4_user_text,
    estimate_visual_tokens,
    holo4_model_identity,
    prepare_holo4_image,
)
from openskydive.gateway.holo_visual import HoloVllmAdapter, HoloSGLangAdapter
from openskydive.gateway.local_omni import LocalOmniAdapter
from openskydive.gateway.qwen_stream import QwenStreamAdapter
from openskydive.gateway.sglang_realtime import SGLangRealtimeAdapter
from openskydive.gateway.tlive_omni import TLiveOmniAdapter
from openskydive.protocol import FramePacket, ProtocolError
from openskydive.protocol.actions_v3 import CANONICAL_ACTION_TYPES
from openskydive.protocol.client_v2 import build_profile, default_client_capabilities

MODEL = "holo4-35b-a3b"


def _completion(content, *, reason="stop", model=MODEL, image_tokens=900):
    details = {"multimodal_tokens": {"image": image_tokens}} if image_tokens is not None else {}
    usage = {
        "prompt_tokens": 1200,
        "completion_tokens": 12,
        "total_tokens": 1212,
        "prompt_tokens_details": details,
    }
    return web.json_response({
        "model": model,
        "choices": [{"message": {"content": content}, "finish_reason": reason}],
        "usage": usage,
    })


@asynccontextmanager
async def engine(*answers, model=MODEL, list_models=True, models_status=200, **adapter_kwargs):
    calls = []
    replies = iter(answers)

    async def models(request):
        if models_status != 200:
            return web.Response(status=models_status)
        return web.json_response({"data": [{"id": model if list_models else "other-model"}]})

    async def chat(request):
        calls.append(await request.json())
        item = next(replies)
        if callable(item):
            item = item()
            if hasattr(item, "__await__"):
                item = await item
        if isinstance(item, str):
            return _completion(item, model=model)
        return item

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat)
    async with TestServer(app) as server:
        base_url = str(server.make_url("/v1"))

        def make(**overrides):
            return Holo4Adapter(base_url, model, **{**adapter_kwargs, **overrides})

        yield make, calls, base_url


def _frame(seq=1, size=(1280, 720), screen=None, color=(240, 240, 240)):
    image = Image.new("RGB", size, color)
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    sw, sh = screen or size
    return FramePacket("s", seq, seq, "image/jpeg", size[0], size[1], sw, sh, buf.getvalue())


async def _turn(adapter, image, *, cfg=None, metadata=None, history=None, user_messages=None):
    cfg = cfg or SessionConfig("s", mode="step", task="Click the Notes icon")
    session = await adapter.open(cfg)
    try:
        req = TurnRequest(
            session_id="s", turn_id="t1", obs_seq=image.frame_seq, step=1, frame=image,
            metadata=metadata or {}, history=history or [], user_messages=user_messages or [],
        )
        return [event async for event in session.infer(req)]
    finally:
        await session.close()


# --------------------------------------------------------------------------- presets/caps
def test_holo4_preset_identity_capabilities_and_fail_closed_features():
    adapter = Holo4Adapter("http://127.0.0.1:8000/v1", MODEL)
    caps = adapter.capabilities()
    assert caps.vision and caps.live_vision
    assert not caps.audio and not caps.incremental_audio
    assert not caps.streaming_actions and caps.temporal_frames == 1
    assert caps.max_actions == 3
    assert caps.max_frame_width == DEFAULT_MAX_WIDTH == 1280
    assert caps.confidence is True and caps.mtp is False and caps.mtp_layers == 0
    assert caps.actions == CANONICAL_ACTION_TYPES

    identity = caps.model
    assert identity["id"] == "Holo4-35B-A3B"
    assert identity["repository"] == "Hcompany/Holo4-35B-A3B"
    assert identity["base_model"] == "Qwen/Qwen3.6-35B-A3B"
    assert identity["license"] == "Apache-2.0"
    arch = identity["architecture"]
    assert arch["layers"] == 40
    assert arch["linear_attention_layers"] == 30 and arch["full_attention_layers"] == 10
    assert arch["hidden_size"] == 2048 and arch["vision_depth"] == 27
    assert arch["context_length"] == 262144
    assert identity["visual_budget"]["max_pixels"] == DEFAULT_MAX_PIXELS == 921600
    assert identity["visual_budget"]["high_res_crop"] is False
    assert identity["output"]["max_actions"] == 3
    features = identity["features"]
    assert features["audio_crosslink"] is False
    assert features["mtp"] is False and features["mtp_layers"] == 0
    assert features["confidence_head"] is False
    assert features["high_res_crop"] is False
    assert estimate_visual_tokens(1280, 720) == 920

    status = adapter.runtime_status()
    assert status["model"]["id"] == "Holo4-35B-A3B"
    assert status["readiness"]["state"] == "unverified"
    assert status["readiness"]["checked"] is False
    assert status["capabilities"]["confidence"] is True
    assert status["capabilities"]["mtp"] is False


@pytest.mark.parametrize("url", [
    "https://example.com/v1",
    "http://localhost:8000/v1",
    "http://127.0.0.1:8000/v1?key=1",
    "http://127.0.0.1:70000/v1",
    "http://127.0.0.1:8000",
])
def test_holo4_requires_a_local_loopback_openai_endpoint(url):
    with pytest.raises(ValueError, match="127.0.0.1"):
        Holo4Adapter(url, MODEL)


def test_holo4_rejects_unimplemented_or_invalid_options():
    base = "http://127.0.0.1:8000/v1"
    with pytest.raises(ValueError, match="high-resolution crop"):
        Holo4Adapter(base, MODEL, high_res_crop=True)
    with pytest.raises(ValueError, match="output format"):
        Holo4Adapter(base, MODEL, output_format="xml")
    with pytest.raises(ValueError, match="max_actions"):
        Holo4Adapter(base, MODEL, max_actions=4)
    with pytest.raises(ValueError, match="max_pixels"):
        Holo4Adapter(base, MODEL, max_pixels=1024)
    with pytest.raises(ValueError, match="max_width"):
        Holo4Adapter(base, MODEL, max_width=100)
    with pytest.raises(ValueError, match="Holo4"):
        Holo4Adapter(base, "   ")


def test_holo4_provider_preset_selection_and_env_overrides(monkeypatch):
    for name in (
        "OPENSKYDIVE_HOLO4_FORMAT", "OPENSKYDIVE_HOLO4_MAX_ACTIONS",
        "OPENSKYDIVE_HOLO4_CONFIDENCE", "OPENSKYDIVE_HOLO4_MAX_PIXELS",
        "OPENSKYDIVE_HOLO4_MAX_WIDTH",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(provider="holo4")
    assert settings.effective_model == MODEL
    assert settings.effective_base_url == "http://127.0.0.1:8000/v1"
    registry = build_default_registry(settings)
    adapter, = registry.adapters
    assert isinstance(adapter, Holo4Adapter) and adapter.route == "holo4"
    assert registry.resolve(mode="step", profile="auto") == [adapter]
    assert registry.resolve(mode="step", profile="step") == [adapter]
    assert registry.resolve(mode="realtime", profile="continuous") == [adapter]
    assert registry.resolve(mode="realtime", profile="continuous", requirements={"audio": True}) == []
    assert registry.resolve(mode="step", profile="step", requirements={"audio": True}) == []
    assert "holo4" not in DIRECT_PROVIDERS

    monkeypatch.setenv("OPENSKYDIVE_HOLO4_FORMAT", "json")
    monkeypatch.setenv("OPENSKYDIVE_HOLO4_MAX_ACTIONS", "2")
    monkeypatch.setenv("OPENSKYDIVE_HOLO4_CONFIDENCE", "0")
    monkeypatch.setenv("OPENSKYDIVE_HOLO4_MAX_PIXELS", "262144")
    monkeypatch.setenv("OPENSKYDIVE_HOLO4_MAX_WIDTH", "1024")
    adapter, = build_default_registry(Settings(provider="holo4")).adapters
    assert adapter.output_format == "json" and adapter.max_actions == 2
    assert adapter.confidence is False
    assert adapter.max_pixels == 262144 and adapter.max_width == 1024
    caps = adapter.capabilities()
    assert caps.max_frame_width == 1024 and caps.max_actions == 2 and caps.confidence is False


# --------------------------------------------------------------------------- prompts/images
def test_holo4_image_budget_prompt_order_and_format_instructions():
    image = Image.new("RGB", (1920, 1080), "white")
    url, size = prepare_holo4_image(image)
    assert size == (1280, 720)
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as decoded:
        assert decoded.size == (1280, 720)
    # Small frames are never upscaled.
    _, small_size = prepare_holo4_image(Image.new("RGB", (640, 360), "white"))
    assert small_size == (640, 360)

    messages = build_holo4_messages(
        url,
        task="Select Budget 01.txt without opening it",
        screen_size=(1920, 1080),
        history=["key meta+r", "click 500 500 Save"],
        instructions="Never echo private preferences",
        corrections=["Use the second button"],
        os_platform="win32",
    )
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert user[0]["type"] == "image_url" and user[0]["image_url"]["url"] == url
    assert user[1]["type"] == "text"
    text = user[1]["text"]
    assert "Task: Select Budget 01.txt without opening it" in text
    assert "OS: Windows." in text
    assert "Screen size: 1920x1080 pixels." in text
    assert "Previous steps:" in text and "- key meta+r" in text
    assert "User preferences: Never echo private preferences" in text
    assert "Latest instructions:" in text and "- Use the second button" in text
    assert "1 to 3 compact_v2 command lines" in text
    assert "conf=NN.N" in text

    system = messages[0]["content"]
    assert "norm1000" in system and "0, 1000" in system
    assert "think:" in system and "thought:" in system
    assert "per-action" in system or "Never put confidence" in system
    # Generic protocol prompt: no rendering of task-specific keyword rules.
    for word in ("Field", "Checkbox", "Notepad", "Click:"):
        assert word not in system

    json_system = build_holo4_system_prompt("json", accept_confidence=True)
    assert '"actions"' in json_system and '"confidence"' in json_system
    assert 'confidences' in json_system and "0..1000" in json_system
    token_system = build_holo4_system_prompt("action_tokens", accept_confidence=False)
    assert "<|chunk_bos|>" in token_system and "<|chunk_eos|>" in token_system
    assert "Do not include confidence metadata" in token_system
    restricted = build_holo4_system_prompt(
        "compact", allowed_actions=("click", "done"), max_actions=2
    )
    assert "1 to 2 compact_v2" in restricted
    assert "Allowed action types for this session: click, done." in restricted
    user_no_conf = build_holo4_user_text(
        task="Click OK", screen_size=(1280, 720), fmt="compact", accept_confidence=False
    )
    assert "Confidence is optional" not in user_no_conf


def test_holo4_history_canonicalizes_key_aliases_without_task_keyword_rules():
    from openskydive.gateway.holo4 import _history_lines

    lines = _history_lines(
        [{"ok": True, "action": {"type": "key", "keys": "win+r"}},
         {"ok": False, "action": {"type": "key_down", "keys": "win"}},
         {"kind": "denied", "detail": "blocked"}],
        (1280, 720),
    )
    assert lines == ["key meta+r", "key_down meta", "[safety] blocked"]
    # Different task wordings receive the same format instruction, not bespoke rules.
    a = build_holo4_user_text(task="Select Day.txt", screen_size=(1280, 720))
    b = build_holo4_user_text(task="Click Day.txt", screen_size=(1280, 720))
    assert a.splitlines()[-2:] == b.splitlines()[-2:]


# --------------------------------------------------------------------------- parsing/events
def test_holo4_compact_chunk_thought_confidence_and_key_canonicalization():
    async def scenario():
        async with engine(
            "think: open notes\nclick 100 200 Notes\nclick 300 400 OK\nkey win+r conf=87.5",
            "thought: press run\nkey_down win",
        ) as (make, calls, _):
            adapter = make()
            events = await _turn(adapter, _frame(screen=(1920, 1080)))
            kinds = [event.kind for event in events]
            assert kinds == ["thought", "action", "action", "action", "usage", "turn_completed"]
            assert events[0].data["text"] == "open notes"
            actions = [event.data for event in events if event.kind == "action"]
            assert [item["action"] for item in actions] == [
                {"type": "click", "x": 100, "y": 200, "label": "Notes"},
                {"type": "click", "x": 300, "y": 400, "label": "OK"},
                {"type": "key", "keys": "meta+r"},
            ]
            assert all(item["response_action_count"] == 3 for item in actions)
            assert actions[0]["confidence"] == 87.5
            assert all("confidence" not in item for item in actions[1:])
            assert events[-1].data == {"finish_reason": "actions", "action_count": 3}
            usage = [event for event in events if event.kind == "usage"][0]
            assert usage.data == {"input_tokens": 1200, "output_tokens": 12, "total_tokens": 1212}

            payload = calls[0]
            assert payload["model"] == MODEL and payload["stream"] is False
            assert payload["temperature"] == 0.0
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}
            system, user = payload["messages"]
            assert system["role"] == "system" and "norm1000" in system["content"]
            assert user["role"] == "user"
            assert user["content"][0]["type"] == "image_url"
            assert user["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            user_text = user["content"][1]["text"]
            assert "Task: Click the Notes icon" in user_text
            assert "Screen size: 1920x1080 pixels." in user_text

            second = await _turn(adapter, _frame(2))
            assert [event.kind for event in second] == [
                "thought", "action", "usage", "turn_completed",
            ]
            assert second[0].data["text"] == "press run"
            assert second[1].data["action"] == {"type": "key_down", "keys": "meta"}
            assert second[1].data["thought"] == "press run"
            assert "confidence" not in second[1].data

    asyncio.run(scenario())


def test_holo4_terminal_action_stops_chunk_and_reports_finish_reason():
    async def scenario():
        async with engine("click 10 20 First\nclick 30 40 Second\ndone Finished", "noop") as (make, calls, _):
            adapter = make()
            events = await _turn(adapter, _frame())
            actions = [event.data["action"] for event in events if event.kind == "action"]
            assert len(actions) == 3 and actions[-1] == {"type": "done", "text": "Finished"}
            assert events[-1].data == {"finish_reason": "done", "action_count": 3}
            noop_events = await _turn(adapter, _frame(2))
            assert noop_events[-1].data == {"finish_reason": "noop", "action_count": 1}

    asyncio.run(scenario())


def test_holo4_rejects_too_many_actions_and_per_action_confidences():
    async def scenario():
        async with engine(
            "click 1 2 A\nclick 3 4 B\nclick 5 6 C\nclick 7 8 D",
            "click 1 2 A conf=80\nclick 3 4 B conf=90",
            "click 1 2 A conf=120",
        ) as (make, calls, _):
            adapter = make()
            events = await _turn(adapter, _frame())
            assert [event.kind for event in events] == ["error"]
            assert events[0].data["code"] == "too_many_actions"

            events = await _turn(adapter, _frame(2))
            assert [event.kind for event in events] == ["error"]
            assert events[0].data["code"] == "invalid_confidence"

            events = await _turn(adapter, _frame(3))
            assert [event.kind for event in events] == ["error"]
            assert events[0].data["code"] == "invalid_confidence"

    asyncio.run(scenario())


def test_holo4_json_profile_single_confidence_and_action_arrays():
    async def scenario():
        profile = build_profile(
            format="json", coord_space="norm1000", supported_action_types=CANONICAL_ACTION_TYPES,
            confidence=True, max_actions=3,
        )
        async with engine(
            json.dumps({
                "thought": "Open Notes",
                "message": "Opening",
                "actions": [
                    {"type": "click", "x": 100, "y": 200, "label": "Notes"},
                    {"type": "key", "keys": "return"},
                ],
                "confidence": 82.4,
            }),
            json.dumps({"actions": [{"type": "click", "x": 1, "y": 2}], "confidences": [80, 90]}),
            json.dumps({"action": {"type": "click", "x": 1, "y": 2}, "confidence": 101}),
        ) as (make, calls, _):
            adapter = make()
            cfg = SessionConfig("s", mode="step", task="Open Notes", metadata={"model_profile": profile})
            events = await _turn(adapter, _frame(), cfg=cfg)
            assert [event.kind for event in events] == [
                "thought", "message", "action", "action", "usage", "turn_completed",
            ]
            assert events[0].data["text"] == "Open Notes"
            assert events[1].data["text"] == "Opening"
            actions = [event.data for event in events if event.kind == "action"]
            assert actions[0]["action"] == {"type": "click", "x": 100, "y": 200, "label": "Notes"}
            assert actions[0]["confidence"] == 82.4
            assert actions[1]["action"] == {"type": "key", "keys": "enter"}
            assert "confidence" not in actions[1]
            assert "JSON object" in calls[0]["messages"][0]["content"]

            events = await _turn(adapter, _frame(2), cfg=cfg)
            assert [event.kind for event in events] == ["error"]
            assert events[0].data["code"] == "invalid_confidence"
            events = await _turn(adapter, _frame(3), cfg=cfg)
            assert [event.kind for event in events] == ["error"]
            assert events[0].data["code"] == "invalid_confidence"

    asyncio.run(scenario())


def test_holo4_action_tokens_chunk_and_single_confidence():
    async def scenario():
        actions = [
            Action(type="click", x=100, y=200, label="Notes"),
            Action(type="key", keys="meta+r"),
        ]
        tokens = encode_chunk_v2(actions, 1001, 1001) + confidence_tokens(70) + ["<|text_end|>"]
        response = " ".join(tokens)
        profile = build_profile(
            format="action_tokens", coord_space="norm1000",
            supported_action_types=CANONICAL_ACTION_TYPES, confidence=True, max_actions=3,
        )
        async with engine(response, " ".join(encode_chunk_v2(actions, 1001, 1001))) as (make, calls, _):
            adapter = make()
            cfg = SessionConfig("s", mode="step", task="Click Notes", metadata={"model_profile": profile})
            events = await _turn(adapter, _frame(), cfg=cfg)
            actions_out = [event.data for event in events if event.kind == "action"]
            assert [item["action"]["type"] for item in actions_out] == ["click", "key"]
            assert actions_out[0]["action"] == {"type": "click", "x": 100, "y": 200, "label": "Notes"}
            assert actions_out[0]["confidence"] == 70.0
            assert "confidence" not in actions_out[1]
            assert "<|chunk_bos|>" in calls[0]["messages"][0]["content"]

            plain = await _turn(adapter, _frame(2), cfg=cfg)
            assert plain[-1].data["finish_reason"] == "actions"
            assert all("confidence" not in event.data for event in plain if event.kind == "action")

    asyncio.run(scenario())


def test_holo4_profile_negotiation_fails_closed():
    async def scenario():
        pixel = build_profile(
            format="compact", coord_space="pixel", frame={"width": 1280, "height": 720},
            supported_action_types=["click"], confidence=True, max_actions=3,
        )
        limited = build_profile(
            format="compact", coord_space="norm1000", supported_action_types=["click"],
            confidence=True, max_actions=1,
        )
        no_conf = build_profile(
            format="compact", coord_space="norm1000", supported_action_types=["click"],
            confidence=False, max_actions=3,
        )
        async with engine(
            "click 1 2 A\nclick 3 4 B",
            "click 1 2 A conf=90",
            "click 1 2 A conf=90",
        ) as (make, calls, _):
            adapter = make()
            with pytest.raises(ProtocolError) as exc:
                await adapter.open(SessionConfig(
                    "s", mode="step", task="Click", metadata={"model_profile": pixel}
                ))
            assert exc.value.code == "unsupported_profile"

            cfg = SessionConfig("s", mode="step", task="Click", metadata={"model_profile": limited})
            events = await _turn(adapter, _frame(), cfg=cfg)
            assert [event.kind for event in events] == ["error"]
            assert events[0].data["code"] == "too_many_actions"

            cfg = SessionConfig("s", mode="step", task="Click", metadata={"model_profile": no_conf})
            events = await _turn(adapter, _frame(2), cfg=cfg)
            assert [event.kind for event in events] == ["error"]
            assert events[0].data["code"] == "malformed_output"

            # Confidence disabled at the preset level fails closed too.
            disabled = make(confidence=False)
            events = await _turn(disabled, _frame(3))
            assert [event.kind for event in events] == ["error"]
            assert events[0].data["code"] == "malformed_output"
            assert "Do not include confidence metadata" in calls[-1]["messages"][0]["content"]

    asyncio.run(scenario())


def test_holo4_transport_and_model_checks_fail_closed():
    async def scenario():
        async with engine(
            _completion("click 1 2 A", model="wrong-model"),
            _completion("click 1 2 A", reason="length"),
            _completion("click 1 2 A", image_tokens=0),
            _completion("not an action"),
        ) as (make, calls, _):
            adapter = make()
            for index, code in enumerate(("model_unavailable", "invalid_action", "model_unavailable", "malformed_output")):
                events = await _turn(adapter, _frame(index + 1))
                assert [event.kind for event in events] == ["error"], (index, events)
                assert events[0].data["code"] == code

        async with engine(list_models=False) as (make, calls, _):
            adapter = make()
            with pytest.raises(ProtocolError) as exc:
                await adapter.open(SessionConfig("s"))
            assert exc.value.code == "model_unavailable"
            assert adapter.runtime_status()["readiness"]["state"] == "unavailable"
            with pytest.raises(ValueError, match="Start the local Holo4"):
                await asyncio.to_thread(adapter.preload)

        async with engine(models_status=503) as (make, calls, _):
            adapter = make()
            with pytest.raises(ProtocolError) as exc:
                await adapter.open(SessionConfig("s"))
            assert exc.value.code == "model_unavailable"
            assert not calls

    asyncio.run(scenario())


def test_holo4_preload_and_readiness_success():
    async def scenario():
        async with engine(_completion("OK")) as (make, calls, _):
            adapter = make()
            assert await asyncio.to_thread(adapter.preload) is True
            assert len(calls) == 1 and calls[0]["max_tokens"] == 1
            assert adapter.runtime_status()["readiness"]["state"] == "ready"
            assert adapter.runtime_status()["readiness"]["checked"] is True

    asyncio.run(scenario())


# --------------------------------------------------------------------------- gateway integration
def test_holo4_gateway_negotiation_model_identity_and_health():
    async def scenario():
        async with engine("click 100 200 Notes conf=88") as (make, calls, base_url):
            adapter = make()
            registry = AdapterRegistry()
            registry.register(adapter)
            app = create_gateway_app(registry=registry)
            async with TestServer(app) as server:
                gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                async with aiohttp.ClientSession() as http:
                    async with http.get(server.make_url("/gateway/v1/health")) as response:
                        health = await response.json()
                status = health["adapters"][0]
                assert status["route"] == "holo4"
                assert status["model"]["id"] == "Holo4-35B-A3B"
                assert status["readiness"]["state"] == "unverified"

                client = GatewayClient(gw_url)
                welcome = await client.connect()
                assert welcome["capabilities"]["max_actions"] == 3
                assert welcome["capabilities"]["confidence"] is True
                assert welcome["capabilities"]["mtp"] is False
                created = await client.create_session(task="Click the Notes icon", mode="step")
                caps = created["capabilities"]
                assert caps["audio"] is False and caps["max_frame_width"] == 1280
                assert caps["actions"] == list(CANONICAL_ACTION_TYPES)
                assert caps["mtp"] is False and caps["mtp_layers"] == 0
                assert caps["confidence"] is True and caps["max_actions"] == 3
                assert created["model"]["id"] == "Holo4-35B-A3B"
                assert created["readiness"]["state"] == "ready"

                image = Image.new("RGB", (1920, 1080), "white")
                obs_seq, _, _ = await client.send_frame(image, screen_size=(1920, 1080))
                await client.request_turn(obs_seq=obs_seq, step=1)
                events = []
                while True:
                    event = await client.next_event(timeout=5)
                    assert event is not None
                    events.append(event)
                    if event["type"] in {"turn.completed", "turn.failed"}:
                        break
                action_events = [event for event in events if event["type"] == "action"]
                assert len(action_events) == 1
                assert action_events[0]["action"] == {
                    "type": "click", "x": 100, "y": 200, "label": "Notes",
                }
                assert action_events[0]["confidence"] == 88.0
                assert events[-1]["type"] == "turn.completed"
                await client.close()

                async with aiohttp.ClientSession() as http:
                    async with http.get(server.make_url("/gateway/v1/health")) as response:
                        health = await response.json()
                assert health["adapters"][0]["readiness"]["state"] == "ready"

    asyncio.run(scenario())


# --------------------------------------------------------------------------- legacy regressions
def test_legacy_gateway_adapters_still_select_and_advertise_only_their_features():
    vllm_group = build_default_registry(Settings(
        provider="vllm", model="holo-3.1-4b", base_url="http://127.0.0.1:8000/v1"
    ))
    vllm, = vllm_group.adapters
    assert isinstance(vllm, HoloVllmAdapter) and vllm.route == "vllm"
    assert set(vllm.capabilities().actions) == {"click", "type", "key", "annotate", "ask", "done"}
    assert vllm.capabilities().confidence is False
    assert vllm_group.resolve(mode="realtime", profile="continuous") == [vllm]
    assert vllm_group.resolve(mode="realtime", profile="continuous", requirements={"audio": True}) == []

    sglang_holo = build_default_registry(Settings(
        provider="sglang", model="holo-3.1-4b", base_url="http://127.0.0.1:30000/v1"
    ), sglang_format="holo")
    holo_sglang, = sglang_holo.adapters
    assert isinstance(holo_sglang, HoloSGLangAdapter) and holo_sglang.route == "sglang-holo"

    sglang = build_default_registry(Settings(
        provider="sglang", model="local-omni", base_url="http://127.0.0.1:30000/v1"
    ), sglang_format="compact")
    realtime, = sglang.adapters
    assert isinstance(realtime, SGLangRealtimeAdapter) and realtime.route == "sglang-realtime"
    assert realtime.capabilities().confidence is False

    qwen = build_default_registry(Settings(provider="qwen-stream", model="local")).adapters[0]
    assert isinstance(qwen, QwenStreamAdapter)
    assert set(qwen.capabilities().actions) == {
        "click", "type", "key", "wait", "scroll", "done", "ask",
    }
    assert qwen.capabilities().confidence is False

    tlive = build_default_registry(Settings(provider="tlive-omni")).adapters[0]
    assert isinstance(tlive, TLiveOmniAdapter)
    assert tlive.capabilities().actions == CANONICAL_ACTION_TYPES
    assert tlive.capabilities().confidence is True and tlive.capabilities().mtp is False

    local = build_default_registry(Settings(provider="local-omni")).adapters[0]
    assert isinstance(local, LocalOmniAdapter)
    assert local.capabilities().confidence is True and local.capabilities().mtp is False


def test_holo4_cli_is_gateway_only_and_keeps_legacy_holo_options(monkeypatch):
    parser = build_parser()
    assert parser.parse_args(["gateway", "--provider", "holo4"]).provider == "holo4"
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--provider", "holo4", "task"])
    monkeypatch.setattr("openskydive.cli.load_settings", lambda: pytest.fail("loaded dormant credentials"))
    args = parser.parse_args(["gateway", "--provider", "holo4", "--adapter", "unused"])
    assert asyncio.run(_run_gateway(args)) == 2
    args = parser.parse_args(["gateway", "--provider", "holo4", "--sglang-format", "holo"])
    assert asyncio.run(_run_gateway(args)) == 2
