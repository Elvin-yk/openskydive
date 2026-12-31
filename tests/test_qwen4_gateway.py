"""Qwen4-35B-A3B gateway adapter: prompts, formats, capabilities and selection.

All HTTP tests use a loopback fake OpenAI-compatible server. No model weights,
GPU, network or real credentials are touched.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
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
from openskydive.drawing import DRAWING_GUIDE, drawing_instructions
from openskydive.gateway import (
    AdapterRegistry,
    Qwen4Adapter,
    build_default_registry,
    create_gateway_app,
)
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.gateway.qwen4 import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MAX_WIDTH,
    FP8_WEIGHTS_GB,
    NATIVE_CONTEXT_LENGTH,
    VERIFIED_ENGINE,
    build_qwen4_messages,
    build_qwen4_system_prompt,
    build_qwen4_user_text,
    estimate_visual_tokens,
    qwen4_model_identity,
    prepare_qwen4_image,
)
from openskydive.gateway.holo_visual import HoloVllmAdapter, HoloSGLangAdapter
from openskydive.gateway.local_omni import LocalOmniAdapter
from openskydive.gateway.qwen_stream import QwenStreamAdapter
from openskydive.gateway.sglang_realtime import SGLangRealtimeAdapter
from openskydive.gateway.tlive_omni import TLiveOmniAdapter
from openskydive.protocol import COORDINATE_SPACE, FramePacket, ProtocolError
from openskydive.protocol.actions_v3 import CANONICAL_ACTION_TYPES
from openskydive.protocol.client_v2 import build_profile, default_client_capabilities, parse_response_v2

from time_limits import HANG_S

MODEL = "qwen4-35b-a3b"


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
            return Qwen4Adapter(base_url, model, **{**adapter_kwargs, **overrides})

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
def test_qwen4_preset_identity_capabilities_and_fail_closed_features():
    adapter = Qwen4Adapter("http://127.0.0.1:8000/v1", MODEL)
    caps = adapter.capabilities()
    assert caps.vision and caps.live_vision
    assert not caps.audio and not caps.incremental_audio
    assert not caps.streaming_actions and caps.temporal_frames == 1
    assert caps.max_actions == 3
    assert caps.max_frame_width == DEFAULT_MAX_WIDTH == 1280
    assert caps.confidence is True and caps.mtp is False and caps.mtp_layers == 0
    assert caps.actions == CANONICAL_ACTION_TYPES

    identity = caps.model
    assert identity["id"] == "Qwen4-35B-A3B"
    assert identity["repository"] == "Qwen/Qwen4-35B-A3B"
    assert identity["fp8_repository"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert identity["base_model"] == "Qwen/Qwen4-35B-A3B"
    assert identity["license"] == "Apache-2.0"
    arch = identity["architecture"]
    assert arch["model_type"] == "qwen4_moe"
    assert arch["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    assert arch["layers"] == 40
    assert arch["linear_attention_layers"] == 30 and arch["full_attention_layers"] == 10
    assert arch["linear_attention"] == "Gated DeltaNet"
    assert arch["full_attention"] == "Qwen Sparse Attention"
    assert arch["hidden_size"] == 2048 and arch["vision_depth"] == 27
    assert arch["context_length"] == NATIVE_CONTEXT_LENGTH == 1_048_576
    assert arch["fp8_weights_gb"] == FP8_WEIGHTS_GB == 60.2
    assert arch["tokenizer_trust_remote_code"] is True
    assert arch["processor_trust_remote_code"] is True
    assert arch["requires_trust_remote_code"] is True
    serving = identity["serving"]
    assert serving["verified_engine"] == VERIFIED_ENGINE == "SGLang 1.0.1"
    assert serving["reasoning_parser"] == "qwen4"
    assert serving["requires_trust_remote_code"] is True
    assert serving["fp8_weights_gb"] == 60.2
    assert "Qwen4VLProcessor" in serving["vllm_0_35_0"]
    request = identity["request"]
    assert request["chat_template_kwargs"] is True
    assert request["enable_thinking"] is False and request["reasoning_effort"] == "off"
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
    assert status["model"]["id"] == "Qwen4-35B-A3B"
    assert status["model"]["fp8_repository"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert status["readiness"]["state"] == "unverified"
    assert status["readiness"]["checked"] is False
    assert status["capabilities"]["confidence"] is True
    assert status["capabilities"]["mtp"] is False
    assert status["capabilities"]["enable_thinking"] is False
    assert status["capabilities"]["reasoning_effort"] == "off"


@pytest.mark.parametrize("url", [
    "https://example.com/v1",
    "http://localhost:8000/v1",
    "http://127.0.0.1:8000/v1?key=1",
    "http://127.0.0.1:70000/v1",
    "http://127.0.0.1:8000",
])
def test_qwen4_requires_a_local_loopback_openai_endpoint(url):
    with pytest.raises(ValueError, match="127.0.0.1"):
        Qwen4Adapter(url, MODEL)


def test_qwen4_rejects_unimplemented_or_invalid_options():
    base = "http://127.0.0.1:8000/v1"
    with pytest.raises(ValueError, match="high-resolution crop"):
        Qwen4Adapter(base, MODEL, high_res_crop=True)
    with pytest.raises(ValueError, match="output format"):
        Qwen4Adapter(base, MODEL, output_format="xml")
    with pytest.raises(ValueError, match="max_actions"):
        Qwen4Adapter(base, MODEL, max_actions=9)
    assert Qwen4Adapter(base, MODEL, max_actions=8).max_actions == 8
    with pytest.raises(ValueError, match="max_pixels"):
        Qwen4Adapter(base, MODEL, max_pixels=1024)
    with pytest.raises(ValueError, match="max_width"):
        Qwen4Adapter(base, MODEL, max_width=100)
    with pytest.raises(ValueError, match="reasoning_effort"):
        Qwen4Adapter(base, MODEL, reasoning_effort="extreme")
    with pytest.raises(ValueError, match="Qwen4"):
        Qwen4Adapter(base, "   ")
    configured = Qwen4Adapter(base, MODEL, enable_thinking=True, reasoning_effort="HIGH")
    assert configured.enable_thinking is True and configured.reasoning_effort == "high"


def test_qwen4_accepts_protocol_action_limit_for_multi_stroke_responses():
    """The protocol max_actions limit 8 accepts valid multi-stroke pen chunks."""
    base = "http://127.0.0.1:8000/v1"
    adapter = Qwen4Adapter(base, MODEL, max_actions=8)
    assert adapter.max_actions == 8
    profile = build_profile(
        format="compact", coord_space=COORDINATE_SPACE,
        supported_action_types=CANONICAL_ACTION_TYPES, confidence=True, max_actions=8,
    )
    lines = ["think: 用笔在画布上画一朵花。"]
    lines += ["pen color=#e91e63 width=3 500,470 530,440 560,470 530,500 500,470"] * 7
    text = chr(10).join(lines)
    parsed = parse_response_v2(text, profile, frame=(1280, 800))
    assert len(parsed.actions) == 7
    assert all(action["type"] == "ink" for action in parsed.actions)


def test_qwen4_provider_preset_selection_and_env_overrides(monkeypatch):
    for name in (
        "OPENSKYDIVE_QWEN4_FORMAT", "OPENSKYDIVE_QWEN4_MAX_ACTIONS",
        "OPENSKYDIVE_QWEN4_CONFIDENCE", "OPENSKYDIVE_QWEN4_MAX_PIXELS",
        "OPENSKYDIVE_QWEN4_MAX_WIDTH", "OPENSKYDIVE_QWEN4_MAX_TOKENS",
        "OPENSKYDIVE_QWEN4_TIMEOUT", "OPENSKYDIVE_QWEN4_IMAGE_QUALITY",
        "OPENSKYDIVE_QWEN4_HIGH_RES_CROP", "OPENSKYDIVE_QWEN4_CHAT_TEMPLATE_KWARGS",
        "OPENSKYDIVE_QWEN4_THINKING", "OPENSKYDIVE_QWEN4_REASONING_EFFORT",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(provider="qwen4")
    assert settings.effective_model == MODEL
    assert settings.effective_base_url == "http://127.0.0.1:8000/v1"
    registry = build_default_registry(settings)
    adapter, = registry.adapters
    assert isinstance(adapter, Qwen4Adapter) and adapter.route == "qwen4"
    assert adapter.chat_template_kwargs is True
    assert adapter.enable_thinking is False and adapter.reasoning_effort == "off"
    assert registry.resolve(mode="step", profile="auto") == [adapter]
    assert registry.resolve(mode="step", profile="step") == [adapter]
    assert registry.resolve(mode="step", profile="qwen4") == [adapter]
    assert registry.resolve(mode="realtime", profile="continuous") == [adapter]
    assert registry.resolve(mode="realtime", profile="continuous", requirements={"audio": True}) == []
    assert registry.resolve(mode="step", profile="step", requirements={"audio": True}) == []
    assert "qwen4" not in DIRECT_PROVIDERS

    monkeypatch.setenv("OPENSKYDIVE_QWEN4_FORMAT", "json")
    monkeypatch.setenv("OPENSKYDIVE_QWEN4_MAX_ACTIONS", "2")
    monkeypatch.setenv("OPENSKYDIVE_QWEN4_CONFIDENCE", "0")
    monkeypatch.setenv("OPENSKYDIVE_QWEN4_MAX_PIXELS", "262144")
    monkeypatch.setenv("OPENSKYDIVE_QWEN4_MAX_WIDTH", "1024")
    monkeypatch.setenv("OPENSKYDIVE_QWEN4_CHAT_TEMPLATE_KWARGS", "0")
    monkeypatch.setenv("OPENSKYDIVE_QWEN4_THINKING", "1")
    monkeypatch.setenv("OPENSKYDIVE_QWEN4_REASONING_EFFORT", "high")
    adapter, = build_default_registry(Settings(provider="qwen4")).adapters
    assert adapter.output_format == "json" and adapter.max_actions == 2
    assert adapter.confidence is False
    assert adapter.max_pixels == 262144 and adapter.max_width == 1024
    assert adapter.chat_template_kwargs is False
    assert adapter.enable_thinking is True and adapter.reasoning_effort == "high"
    caps = adapter.capabilities()
    assert caps.max_frame_width == 1024 and caps.max_actions == 2 and caps.confidence is False
    assert caps.model["request"] == {
        "chat_template_kwargs": False, "enable_thinking": True, "reasoning_effort": "high",
    }

    monkeypatch.setenv("OPENSKYDIVE_QWEN4_REASONING_EFFORT", "extreme")
    with pytest.raises(ValueError, match="reasoning_effort"):
        build_default_registry(Settings(provider="qwen4"))


# --------------------------------------------------------------------------- prompts/images
def test_qwen4_image_budget_prompt_order_and_format_instructions():
    image = Image.new("RGB", (1920, 1080), "white")
    url, size = prepare_qwen4_image(image)
    assert size == (1280, 720)
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as decoded:
        assert decoded.size == (1280, 720)
    # Small frames are never upscaled.
    _, small_size = prepare_qwen4_image(Image.new("RGB", (640, 360), "white"))
    assert small_size == (640, 360)

    messages = build_qwen4_messages(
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

    json_system = build_qwen4_system_prompt("json", accept_confidence=True)
    assert '"actions"' in json_system and '"confidence"' in json_system
    assert 'confidences' in json_system and "0..1000" in json_system
    token_system = build_qwen4_system_prompt("action_tokens", accept_confidence=False)
    assert "<|chunk_bos|>" in token_system and "<|chunk_eos|>" in token_system
    assert "Do not include confidence metadata" in token_system
    restricted = build_qwen4_system_prompt(
        "compact", allowed_actions=("click", "done"), max_actions=2
    )
    assert "1 to 2 compact_v2" in restricted
    assert "Allowed action types for this session: click, done." in restricted
    user_no_conf = build_qwen4_user_text(
        task="Click OK", screen_size=(1280, 720), fmt="compact", accept_confidence=False
    )
    assert "Confidence is optional" not in user_no_conf


@pytest.mark.parametrize("fmt", ["compact", "json"])
def test_qwen4_drawing_prompt_only_advertises_negotiated_overlay_input(fmt):
    mark = "circle 500 400 15"
    system, user = build_qwen4_messages(
        "data:image/jpeg;base64,AA==", task="Draw a sketch", screen_size=(1280, 720),
        instructions=drawing_instructions("", compact=fmt == "compact"), history=[mark, mark],
        allowed_actions=("click", "annotate", "ask", "done"), max_actions=3, fmt=fmt,
    )
    text = user["content"][-1]["text"]
    assert "Allowed action types for this session: annotate, ask, done." in system["content"]
    assert "norm1000" in system["content"] and "open_app" not in system["content"]
    assert text.count(DRAWING_GUIDE) == 1 and "1 to 3" in text
    assert f"Delivered overlay marks (Compact):\n{mark}\n{mark}\n" in text


def test_qwen4_history_canonicalizes_key_aliases_without_task_keyword_rules():
    from openskydive.gateway.qwen4 import _history_lines

    lines = _history_lines(
        [{"ok": True, "action": {"type": "key", "keys": "win+r"}},
         {"ok": False, "action": {"type": "key_down", "keys": "win"}},
         {"kind": "denied", "detail": "blocked"}],
        (1280, 720),
    )
    assert lines == ["key meta+r", "key_down meta", "[safety] blocked"]
    # Different task wordings receive the same format instruction, not bespoke rules.
    a = build_qwen4_user_text(task="Select Day.txt", screen_size=(1280, 720))
    b = build_qwen4_user_text(task="Click Day.txt", screen_size=(1280, 720))
    assert a.splitlines()[-2:] == b.splitlines()[-2:]


# --------------------------------------------------------------------------- parsing/events
def test_qwen4_drawing_retries_truncated_commands():
    from openskydive.providers.base import ActionEnvelopeError

    async def scenario():
        command = "pen 100,400 500,400"
        async with engine(lambda: _completion(command, reason="length"), command) as (make, calls, _):
            adapter = make(max_tokens=32)
            cfg = SessionConfig("s", mode="step", task="Draw a stroke")
            meta = {"drawing": True, "read_only": True}
            error, = await _turn(adapter, _frame(), cfg=cfg, metadata=meta)
            assert error.kind == "error"
            assert ActionEnvelopeError.from_message(error.data["message"]).reason == "truncated"
            events = await _turn(adapter, _frame(2), cfg=cfg,
                                 metadata={**meta, "retry_envelope": True, "retry_truncated": True})
            assert events[0].data["action"]["type"] == "ink"
            assert [call["max_tokens"] for call in calls] == [384, 768]
            assert "24 points" in str(calls[1]["messages"])

    asyncio.run(scenario())


def test_qwen4_compact_chunk_thought_confidence_and_key_canonicalization():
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
            assert payload["chat_template_kwargs"] == {
                "enable_thinking": False, "reasoning_effort": "off", "preserve_thinking": False,
            }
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


def test_qwen4_chat_template_kwargs_defaults_and_explicit_overrides():
    async def scenario():
        async with engine("click 1 2 A", "click 1 2 B") as (make, calls, _):
            await _turn(make(), _frame())
            assert calls[0]["chat_template_kwargs"] == {
                "enable_thinking": False, "reasoning_effort": "off", "preserve_thinking": False,
            }
            await _turn(make(enable_thinking=True, reasoning_effort="high"), _frame(2))
            assert calls[1]["chat_template_kwargs"] == {
                "enable_thinking": True, "reasoning_effort": "high", "preserve_thinking": True,
            }
        async with engine("click 1 2 A") as (make, calls, _):
            await _turn(make(chat_template_kwargs=False), _frame())
            assert "chat_template_kwargs" not in calls[0]

    asyncio.run(scenario())


def test_qwen4_terminal_action_stops_chunk_and_reports_finish_reason():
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


def test_qwen4_rejects_too_many_actions_and_per_action_confidences():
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


def test_qwen4_json_profile_single_confidence_and_action_arrays():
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


def test_qwen4_action_tokens_chunk_and_single_confidence():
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


def test_qwen4_profile_negotiation_fails_closed():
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


def test_qwen4_transport_and_model_checks_fail_closed():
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
            with pytest.raises(ValueError, match="Start the local Qwen4"):
                await asyncio.to_thread(adapter.preload)

        async with engine(models_status=503) as (make, calls, _):
            adapter = make()
            with pytest.raises(ProtocolError) as exc:
                await adapter.open(SessionConfig("s"))
            assert exc.value.code == "model_unavailable"
            assert not calls

    asyncio.run(scenario())


def test_qwen4_preload_and_readiness_success():
    async def scenario():
        async with engine(_completion("OK")) as (make, calls, _):
            adapter = make()
            assert await asyncio.to_thread(adapter.preload) is True
            assert len(calls) == 1 and calls[0]["max_tokens"] == 1
            assert adapter.runtime_status()["readiness"]["state"] == "ready"
            assert adapter.runtime_status()["readiness"]["checked"] is True

    asyncio.run(scenario())


# --------------------------------------------------------------------------- gateway integration
def test_qwen4_gateway_negotiation_model_identity_and_health():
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
                assert status["route"] == "qwen4"
                assert status["model"]["id"] == "Qwen4-35B-A3B"
                assert status["model"]["repository"] == "Qwen/Qwen4-35B-A3B"
                assert status["model"]["fp8_repository"] == "Qwen/Qwen4-35B-A3B-FP8"
                assert status["model"]["architecture"]["architectures"] == ["Qwen4MoeForConditionalGeneration"]
                assert status["model"]["serving"]["verified_engine"] == "SGLang 1.0.1"
                assert status["capabilities"]["enable_thinking"] is False
                assert status["capabilities"]["reasoning_effort"] == "off"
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
                assert created["model"]["id"] == "Qwen4-35B-A3B"
                assert created["model"]["fp8_repository"] == "Qwen/Qwen4-35B-A3B-FP8"
                assert created["model"]["request"]["enable_thinking"] is False
                assert created["model"]["request"]["reasoning_effort"] == "off"
                assert created["readiness"]["state"] == "ready"

                image = Image.new("RGB", (1920, 1080), "white")
                obs_seq, _, _ = await client.send_frame(image, screen_size=(1920, 1080))
                await client.request_turn(obs_seq=obs_seq, step=1)
                events = []
                while True:
                    event = await client.next_event(timeout=HANG_S)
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


def test_qwen4_cli_is_gateway_only_and_keeps_legacy_holo_options(monkeypatch):
    parser = build_parser()
    assert parser.parse_args(["gateway", "--provider", "qwen4"]).provider == "qwen4"
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--provider", "qwen4", "task"])
    monkeypatch.setattr("openskydive.cli.load_settings", lambda: pytest.fail("loaded dormant credentials"))
    for extra in (
        ["--adapter", "unused"],
        ["--sglang-format", "holo"],
        ["--demo"],
        ["--stt-backend", "sensevoice"],
        ["--kv-mode", "prefix"],
    ):
        args = parser.parse_args(["gateway", "--provider", "qwen4", *extra])
        assert asyncio.run(_run_gateway(args)) == 2, extra

    captured: dict[str, object] = {}

    def fake_registry(settings, **kwargs):
        captured["settings"] = settings
        captured["options"] = kwargs.get("options")
        captured["env"] = os.environ.get("OPENSKYDIVE_QWEN4_MAX_PIXELS")
        raise ValueError("stop after CLI preflight")

    monkeypatch.setattr("openskydive.gateway.build_default_registry", fake_registry)
    monkeypatch.delenv("OPENSKYDIVE_QWEN4_MAX_PIXELS", raising=False)
    try:
        args = parser.parse_args([
            "gateway", "--provider", "qwen4",
            "--base-url", "http://127.0.0.1:8123/v1",
            "--image-max-pixels", "262144",
        ])
        assert asyncio.run(_run_gateway(args)) == 2
        settings = captured["settings"]
        assert settings.provider == "qwen4"
        assert settings.model == MODEL
        assert settings.base_url == "http://127.0.0.1:8123/v1"
        # CLI options flow through GatewayAdapterOptions without mutating env.
        assert captured["options"].image_max_pixels == 262144
        assert captured["env"] is None
    finally:
        os.environ.pop("OPENSKYDIVE_QWEN4_MAX_PIXELS", None)


def test_qwen4_gateway_supports_eight_action_chunks():
    """Up to 8 valid pen strokes in one response; negotiated max_actions must match."""
    async def scenario():
        text = chr(10).join(
            ["think: 用笔在画布上画一朵花。"]
            + ["pen color=#e91e63 width=3 500,470 530,440 560,470 530,500 500,470"] * 7
        )
        async with engine(_completion(text), max_actions=8) as (make, calls, base_url):
            adapter = make()
            registry = AdapterRegistry()
            registry.register(adapter)
            app = create_gateway_app(registry=registry)
            async with TestServer(app) as server:
                gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                client = GatewayClient(gw_url)
                welcome = await client.connect()
                assert welcome["capabilities"]["max_actions"] == 8
                created = await client.create_session(task="在屏幕上画一朵花", mode="step")
                assert created["capabilities"]["max_actions"] == 8
                image = Image.new("RGB", (1280, 800), "white")
                obs_seq, _, _ = await client.send_frame(image, screen_size=(1280, 800))
                await client.request_turn(obs_seq=obs_seq, step=1)
                events = []
                while True:
                    event = await client.next_event(timeout=HANG_S)
                    assert event is not None
                    events.append(event)
                    if event["type"] in {"turn.completed", "turn.failed"}:
                        break
                actions = [event for event in events if event["type"] == "action"]
                assert len(actions) == 7
                assert [event["action"]["type"] for event in actions] == ["ink"] * 7
                assert events[-1]["type"] == "turn.completed"
                assert events[-1]["action_count"] == 7
                await client.close()

    asyncio.run(scenario())


def test_qwen4_step_audio_goal_is_frozen_across_turns_and_clear_goal_resets():
    """Microphone PCM during a task must not grow/replace the recorded goal clip."""

    class FakeCrosslink:
        def __init__(self):
            self.calls: list[bytes] = []

        def prepare(self, pcm: bytes) -> int:
            self.calls.append(pcm)
            return 3

        @staticmethod
        def marker_tokens(n: int) -> str:
            return "<|audio_pad|>" * n

    async def scenario():
        async with engine("click 1 2 A", "click 3 4 B", "click 5 6 C") as (make, calls, _):
            adapter = make()
            adapter.crosslink_audio = True
            adapter._crosslink = FakeCrosslink()
            cfg = SessionConfig("s", mode="step", task="Voice goal", requirements={"audio": True})
            session = await adapter.open(cfg)
            clip1 = b"\x01\x00" * 2000
            clip2 = b"\x02\x00" * 6000
            clip3 = b"\x03\x00" * 4000
            try:
                await session.push_audio(clip1)
                req1 = TurnRequest(session_id="s", turn_id="t1", obs_seq=1, step=1, frame=_frame(1))
                events1 = [event async for event in session.infer(req1)]
                assert any(event.kind == "action" for event in events1)
                assert adapter._crosslink.calls == [clip1]
                assert calls[0]["messages"][0]["content"][1]["text"].count("<|audio_pad|>") == 3

                # Extra microphone traffic during the task is ignored for the frozen goal.
                await session.push_audio(clip2)
                await session.push_audio(clip2)
                req2 = TurnRequest(session_id="s", turn_id="t2", obs_seq=2, step=2, frame=_frame(2))
                events2 = [event async for event in session.infer(req2)]
                assert any(event.kind == "action" for event in events2)
                assert adapter._crosslink.calls == [clip1, clip1]
                assert clip2 not in adapter._crosslink.calls
                assert calls[1]["messages"][0]["content"][1]["text"].count("<|audio_pad|>") == 3

                # A cleared goal accepts a new recording.
                await session.clear_goal()
                await session.push_audio(clip3)
                req3 = TurnRequest(session_id="s", turn_id="t3", obs_seq=3, step=1, frame=_frame(3))
                events3 = [event async for event in session.infer(req3)]
                assert any(event.kind == "action" for event in events3)
                assert adapter._crosslink.calls == [clip1, clip1, clip3]
            finally:
                await session.close()

    asyncio.run(scenario())

def test_qwen4_stream_drawing_actions_are_yielded_before_stream_finishes():
    """Drawing actions must be emitted line-by-line while the SSE stream is still open."""

    async def scenario():
        calls = []
        first_consumed = asyncio.Event()
        server_timed_out = {"v": False}
        nl = chr(10)

        async def models(request):
            return web.json_response({"data": [{"id": MODEL}]})

        async def sse_line(obj):
            return ("data: " + json.dumps(obj) + nl + nl).encode("utf-8")

        async def chat(request):
            body = await request.json()
            calls.append(body)
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            first = nl.join([
                "think: draw flower",
                "pen color=#e91e63 width=4 500,470 520,450 540,470 520,490 500,470",
                "",
            ])
            rest = nl.join([
                "pen color=#4caf50 width=4 500,500 520,500 540,500",
                "done Finished",
                "",
            ])
            await resp.write(await sse_line({
                "model": MODEL,
                "choices": [{"delta": {"content": first}}],
            }))
            try:
                await asyncio.wait_for(first_consumed.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                server_timed_out["v"] = True
            await resp.write(await sse_line({
                "model": MODEL,
                "choices": [{"delta": {"content": rest}, "finish_reason": "stop"}],
            }))
            await resp.write(await sse_line({
                "model": MODEL,
                "choices": [],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 40, "total_tokens": 1040},
            }))
            await resp.write(("data: [DONE]" + nl + nl).encode("utf-8"))
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", chat)
        async with TestServer(app) as server:
            base_url = str(server.make_url("/v1"))
            adapter = Qwen4Adapter(base_url, MODEL, stream_drawing=True)
            cfg = SessionConfig("s", mode="step", task="在屏幕上画一朵花")
            session = await adapter.open(cfg)
            try:
                req = TurnRequest(
                    session_id="s", turn_id="t1", obs_seq=1, step=1, frame=_frame(1),
                    metadata={"drawing": True, "read_only": True},
                )
                events = []
                async for event in session.infer(req):
                    events.append(event)
                    if event.kind == "action" and len([e for e in events if e.kind == "action"]) == 1:
                        first_consumed.set()
                assert not server_timed_out["v"], "first action waited for the full stream"
                kinds = [event.kind for event in events]
                assert kinds == ["thought", "action", "action", "action", "usage", "turn_completed"]
                assert events[0].data["text"] == "draw flower"
                actions = [event.data for event in events if event.kind == "action"]
                assert [item["action"]["type"] for item in actions] == ["ink", "ink", "done"]
                assert all(item.get("streaming") is True for item in actions)
                assert "response_action_count" not in actions[0]
                assert "response_action_count" not in actions[1]
                assert actions[2]["response_action_count"] == 3
                assert actions[0]["thought"] == "draw flower"
                assert events[-1].data["action_count"] == 3
                assert calls[0]["stream"] is True
                assert calls[0]["stream_options"] == {"include_usage": True}
                assert calls[0]["messages"][-1]["role"] == "user"
            finally:
                await session.close()

    asyncio.run(scenario())


def test_qwen4_stream_deferred_done_is_not_emitted_when_full_parse_fails():
    """A malformed later line must not let a streamed done complete the task."""

    async def scenario():
        nl = chr(10)

        async def models(request):
            return web.json_response({"data": [{"id": MODEL}]})

        async def sse_line(obj):
            return ("data: " + json.dumps(obj) + nl + nl).encode("utf-8")

        async def chat(request):
            await request.json()
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            first = nl.join([
                "pen color=#e91e63 width=4 500,470 520,450 500,470",
                "done Finished",
                "",
            ])
            rest = nl.join(["circle 500 500", ""])
            await resp.write(await sse_line({"model": MODEL, "choices": [{"delta": {"content": first}}]}))
            await resp.write(await sse_line({
                "model": MODEL,
                "choices": [{"delta": {"content": rest}, "finish_reason": "stop"}],
            }))
            await resp.write(await sse_line({
                "model": MODEL,
                "choices": [],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 20, "total_tokens": 1020},
            }))
            await resp.write(("data: [DONE]" + nl + nl).encode("utf-8"))
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", chat)
        async with TestServer(app) as server:
            adapter = Qwen4Adapter(str(server.make_url("/v1")), MODEL, stream_drawing=True)
            cfg = SessionConfig("s", mode="step", task="在屏幕上画一朵花")
            session = await adapter.open(cfg)
            try:
                req = TurnRequest(
                    session_id="s", turn_id="t1", obs_seq=1, step=1, frame=_frame(1),
                    metadata={"drawing": True, "read_only": True},
                )
                events = [event async for event in session.infer(req)]
                actions = [event.data["action"]["type"] for event in events if event.kind == "action"]
                assert actions == ["ink"]
                assert events[-1].kind == "error"
                assert not any(event.kind == "turn_completed" for event in events)
            finally:
                await session.close()

    asyncio.run(scenario())


def test_qwen4_stream_standalone_done_is_not_a_streaming_group():
    """A second-turn done with no marks must use the normal completion path."""

    async def scenario():
        nl = chr(10)

        async def models(request):
            return web.json_response({"data": [{"id": MODEL}]})

        async def sse_line(obj):
            return ("data: " + json.dumps(obj) + nl + nl).encode("utf-8")

        async def chat(request):
            await request.json()
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(await sse_line({
                "model": MODEL,
                "choices": [{"delta": {"content": "done " + nl}, "finish_reason": "stop"}],
            }))
            await resp.write(await sse_line({
                "model": MODEL,
                "choices": [],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 5, "total_tokens": 1005},
            }))
            await resp.write(("data: [DONE]" + nl + nl).encode("utf-8"))
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", chat)
        async with TestServer(app) as server:
            adapter = Qwen4Adapter(str(server.make_url("/v1")), MODEL, stream_drawing=True)
            cfg = SessionConfig("s", mode="step", task="在屏幕上画一朵花")
            session = await adapter.open(cfg)
            try:
                req = TurnRequest(
                    session_id="s", turn_id="t1", obs_seq=2, step=9, frame=_frame(1),
                    metadata={"drawing": True, "read_only": True},
                )
                events = [event async for event in session.infer(req)]
                actions = [event.data for event in events if event.kind == "action"]
                assert len(actions) == 1
                assert actions[0]["action"]["type"] == "done"
                assert actions[0]["streaming"] is False
                assert actions[0]["response_action_count"] == 1
                assert events[-1].kind == "turn_completed"
            finally:
                await session.close()

    asyncio.run(scenario())


def test_qwen4_fewshot_system_prompt_messages_match_training_format(tmp_path):
    from openskydive.gateway.qwen4 import build_qwen4_fewshot_user_text, load_qwen4_fewshot_system_prompt

    prompt_path = tmp_path / "sys.txt"
    prompt_path.write_text("SYSTEM EXAMPLES\n", encoding="utf-8")
    system_text = load_qwen4_fewshot_system_prompt(str(prompt_path))
    assert system_text == "SYSTEM EXAMPLES"
    assert load_qwen4_fewshot_system_prompt("") is None
    with pytest.raises(ValueError, match="could not be read"):
        load_qwen4_fewshot_system_prompt(str(tmp_path / "missing.txt"))

    text = build_qwen4_fewshot_user_text(
        task="Open the browser",
        screen_size=(1920, 1080),
        history=["click 500 500 Browser"],
        os_platform="win32",
        next_actions=1,
    )
    assert text == "\n".join([
        "Task: Open the browser",
        "OS: Windows.",
        "Screen size: 1920x1080 pixels.",
        "Previous steps:",
        "- click 500 500 Browser",
        "Next action.",
        "Reply with compact command lines: one action per line, newline-separated.",
        "You may start with one concise think: line for state reflection before the command line(s).",
        "Do not include conf=.",
    ])
    # Legacy few-shot system prompts without 0-1000 coordinate rules get FEWSHOT_COORD_LINE appended;
    # v6 prompts that already state 0-1000 coordinates match training verbatim without duplication.
    messages_legacy = build_qwen4_messages(
        "data:image/jpeg;base64,AA==",
        task="在屏幕上画一朵花",
        screen_size=(1920, 1080),
        os_platform="win32",
        fewshot_system_prompt=system_text,
        next_actions=4,
    )
    assert messages_legacy[0] == {"role": "system", "content": "SYSTEM EXAMPLES"}
    assert messages_legacy[1]["content"][0]["type"] == "image_url"
    assert "Next 4 action(s)." in messages_legacy[1]["content"][1]["text"]
    assert "Do not include conf=." in messages_legacy[1]["content"][1]["text"]
    assert "normalized 0-1000" in messages_legacy[1]["content"][1]["text"]
    assert "User preferences:" not in messages_legacy[1]["content"][1]["text"]

    v6_sys = "Coordinates in compact commands are normalized to 0-1000, not raw pixels."
    messages_v6 = build_qwen4_messages(
        "data:image/jpeg;base64,AA==",
        task="Click Save",
        screen_size=(1920, 1080),
        os_platform="win32",
        instructions="Prefer keyboard shortcuts.",
        corrections=["Actually click Cancel."],
        fewshot_system_prompt=v6_sys,
        next_actions=1,
    )
    v6_user_text = messages_v6[1]["content"][1]["text"]
    assert "normalized 0-1000" not in v6_user_text
    assert "User preferences: Prefer keyboard shortcuts." in v6_user_text
    assert "Latest instructions:\n- Actually click Cancel." in v6_user_text

    # Drawing mode with few-shot v6 prompt strips legacy DRAWING_GUIDE conflicts and preserves delivered marks.
    from openskydive.drawing import DRAWING_GUIDE
    messages_draw = build_qwen4_messages(
        "data:image/jpeg;base64,AA==",
        task="画一朵花",
        screen_size=(1920, 1080),
        history=["pen color=#ff0000 width=4 500,500 520,520"],
        instructions=f"{DRAWING_GUIDE}\nKeep marks centered.",
        fewshot_system_prompt=v6_sys,
        max_actions=8,
        drawing_note_text="Use up to 8 marks.",
    )
    draw_user_text = messages_draw[1]["content"][1]["text"]
    assert DRAWING_GUIDE not in draw_user_text
    assert "Delivered overlay marks (Compact):\npen color=#ff0000 width=4 500,500 520,520" in draw_user_text
    assert "Next 8 action(s)." in draw_user_text
    assert "Do not include conf=." in draw_user_text

    # Dual-frame temporal mode sends previous observation before current observation matching train_omni_v2.
    messages_dual = build_qwen4_messages(
        "data:image/jpeg;base64,CUR==",
        prev_image_url="data:image/jpeg;base64,PREV==",
        task="Click Apply",
        screen_size=(1280, 800),
        fewshot_system_prompt=v6_sys,
    )
    content = messages_dual[1]["content"]
    assert [b["type"] for b in content] == ["image_url", "image_url", "text"]
    assert content[0]["image_url"]["url"].endswith("PREV==")
    assert content[1]["image_url"]["url"].endswith("CUR==")
    assert content[2]["text"].startswith(
        "You see two screenshots in order: the previous observation, then the current observation.\nTask: Click Apply"
    )


def test_qwen4_gateway_action_error_feeds_back_repair_prompt_and_recovers():
    from unittest.mock import AsyncMock
    from openskydive.agent import AgentEngine
    from openskydive.backends.base import ActionResult
    from openskydive.backends.virtual import VirtualRuntime
    from openskydive.config import Settings
    from openskydive.store import Store

    async def scenario():
        async with engine(
            "click on the save button secret-raw-token",
            "click 500 500 Save",
            "done Saved",
        ) as (make, calls, _):
            adapter = make()
            registry = AdapterRegistry()
            registry.register(adapter)
            app = create_gateway_app(registry=registry)
            async with TestServer(app) as server:
                gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                cfg = Settings(
                    gateway_url=gw_url,
                    gateway_profile="qwen4",
                    policy="off",
                    vision_only=True,
                    local_fast_commands=False,
                    takeover_guard=False,
                    focus_guard=False,
                    loop_guard=False,
                    monitor="off",
                    max_steps=6,
                    step_delay_ms=0,
                    ui_settle=False,
                )
                runtime, store = VirtualRuntime(), Store(":memory:")
                runtime.execute = AsyncMock(return_value=ActionResult(True, "ok"))
                agent = AgentEngine(cfg, runtime, store)
                try:
                    result = await asyncio.wait_for(agent.run_task("Click Save"), HANG_S)
                finally:
                    await agent.close()
                    runtime.close()
                    store.close()

            assert result["status"] == "done"
            # Preload warmup + 3 model turns (1 malformed + 1 retry + 1 done).
            turn_calls = [c for c in calls if c.get("max_tokens", 0) > 1]
            assert len(turn_calls) == 3
            assert "Previous response could not be parsed." not in repr(turn_calls[0]["messages"])
            assert "Previous response could not be parsed." in repr(turn_calls[1]["messages"][-1])
            assert "secret-raw-token" not in repr(turn_calls[1]["messages"])
            assert "Previous response could not be parsed." not in repr(turn_calls[2]["messages"])
            runtime.execute.assert_awaited_once()
            assert runtime.execute.await_args.args[0].type == "click"

    asyncio.run(scenario())


def test_qwen4_gateway_action_error_stops_after_one_failed_retry():
    from openskydive.agent import AgentEngine
    from openskydive.backends.virtual import VirtualRuntime
    from openskydive.config import Settings
    from openskydive.store import Store

    async def scenario():
        async with engine("key up w", "key up w") as (make, calls, _):
            adapter = make()
            registry = AdapterRegistry()
            registry.register(adapter)
            app = create_gateway_app(registry=registry)
            async with TestServer(app) as server:
                gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                cfg = Settings(
                    gateway_url=gw_url,
                    gateway_profile="qwen4",
                    policy="off",
                    vision_only=True,
                    local_fast_commands=False,
                    takeover_guard=False,
                    focus_guard=False,
                    loop_guard=False,
                    monitor="off",
                    max_steps=6,
                    step_delay_ms=0,
                    ui_settle=False,
                )
                runtime, store = VirtualRuntime(), Store(":memory:")
                agent = AgentEngine(cfg, runtime, store)
                try:
                    result = await asyncio.wait_for(agent.run_task("Release W"), HANG_S)
                finally:
                    await agent.close()
                    runtime.close()
                    store.close()

            assert result["status"] == "error"
            turn_calls = [c for c in calls if c.get("max_tokens", 0) > 1]
            assert len(turn_calls) == 2
            assert "Previous response could not be parsed." in repr(turn_calls[1]["messages"][-1])
            error_msgs = [e["data"]["message"] for e in result["events"] if e["type"] == "error"]
            assert any("main key" in msg for msg in error_msgs)

    asyncio.run(scenario())


def test_qwen4_gateway_truncation_feeds_back_token_limit_repair():
    from openskydive.agent import AgentEngine
    from openskydive.backends.virtual import VirtualRuntime
    from openskydive.config import Settings
    from openskydive.store import Store

    async def scenario():
        async with engine(
            _completion("type very long story...", reason="length"),
            "done Short",
        ) as (make, calls, _):
            adapter = make()
            registry = AdapterRegistry()
            registry.register(adapter)
            app = create_gateway_app(registry=registry)
            async with TestServer(app) as server:
                gw_url = str(server.make_url("/gateway/v1/ws")).replace("http://", "ws://")
                cfg = Settings(
                    gateway_url=gw_url,
                    gateway_profile="qwen4",
                    policy="off",
                    vision_only=True,
                    local_fast_commands=False,
                    takeover_guard=False,
                    focus_guard=False,
                    loop_guard=False,
                    monitor="off",
                    max_steps=6,
                    step_delay_ms=0,
                    ui_settle=False,
                )
                runtime, store = VirtualRuntime(), Store(":memory:")
                agent = AgentEngine(cfg, runtime, store)
                try:
                    result = await asyncio.wait_for(agent.run_task("Write a story"), HANG_S)
                finally:
                    await agent.close()
                    runtime.close()
                    store.close()

            assert result["status"] == "done"
            turn_calls = [c for c in calls if c.get("max_tokens", 0) > 1]
            assert len(turn_calls) == 2
            assert "hit the token limit" in repr(turn_calls[1]["messages"][-1])

    asyncio.run(scenario())
