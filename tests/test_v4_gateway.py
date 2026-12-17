"""Exercise the exported V4 policy through the local gateway without a GPU."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from openskydive.config import Settings
from openskydive.gateway import LocalOmniAdapter, SessionConfig, TurnRequest, build_default_registry
from openskydive.gateway.local_omni import DEFAULT_OMNI_ADAPTER, V4_OMNI_ADAPTER, _load_peft_adapter
from openskydive.protocol import canonicalize_key_chord, encode_frame_message, validate_frame_message


@pytest.fixture
def merged(tmp_path):
    (tmp_path / "export_meta.json").write_text(json.dumps({"preset": "v4-1080"}), encoding="utf-8")
    return str(tmp_path)


def test_v4_registry_and_session(merged, monkeypatch):
    monkeypatch.delenv("OPENSKYDIVE_OMNI_ADAPTER", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_OMNI_KV_MODE", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_OMNI_MAX_PIXELS", raising=False)
    adapter = build_default_registry(Settings(provider="local-omni", model=merged)).adapters[0]
    runtime = adapter._runtime
    assert adapter.v4_export and runtime.compact and runtime.adapter_id is None
    assert runtime.image_max_pixels == 2_359_296
    assert runtime.kv_mode == "prefix" and adapter.capabilities().temporal_frames == 1
    assert adapter.capabilities().max_frame_width == 1920

    def infer(**kwargs):
        assert kwargs["prev_jpeg"] is None
        assert kwargs["curr_jpeg"] and kwargs["history_lines"]
        kwargs["on_line"]("key arrow_up")
        return "key arrow_up", 42, 3, 20.0

    monkeypatch.setattr(runtime, "generate", infer)

    async def run():
        session = await adapter.open(SessionConfig(session_id="v4", task="Move selection"))
        img = Image.new("RGB", (320, 240))
        frames = []
        for i in (1, 2):
            msg, _ = encode_frame_message(img, session_id="v4", frame_seq=i, screen_size=img.size)
            frames.append(validate_frame_message(msg, expected_session_id="v4"))
        req = TurnRequest(
            session_id="v4", turn_id="t", obs_seq=2, step=2, frame=frames[1], prev_frame=frames[0],
            history=[{"describe": "open", "ok": True}],
        )
        events = [ev async for ev in session.infer(req)]
        await session.close()
        assert [ev.data["action"] for ev in events if ev.kind == "action"] == [{"type": "key", "keys": "up"}]
        assert events[-1].kind == "turn_completed"

    asyncio.run(run())


def test_legacy_and_explicit_settings(merged):
    legacy = LocalOmniAdapter()
    assert legacy._runtime.adapter_id == DEFAULT_OMNI_ADAPTER and not legacy._runtime.compact
    assert legacy.capabilities().temporal_frames == 2
    assert LocalOmniAdapter(model_id=merged, kv_mode="stateless")._runtime.kv_mode == "stateless"
    with pytest.raises(ValueError, match="already includes"):
        LocalOmniAdapter(model_id=merged, adapter_id=V4_OMNI_ADAPTER)
    with pytest.raises(ValueError, match="compact-v2"):
        LocalOmniAdapter(adapter_id=V4_OMNI_ADAPTER)
    v4 = LocalOmniAdapter(model_id="my-merged-compact-v2", adapter_id=V4_OMNI_ADAPTER)
    assert v4._runtime.compact and v4._runtime.kv_mode == "prefix"


@pytest.mark.parametrize("direction", ["up", "right", "left", "down"])
def test_key_alias_with_modifiers(direction):
    assert canonicalize_key_chord(f"Shift+Arrow_{direction}") == f"shift+{direction}"


def test_strict_v4_lora_refuses_partial_weights(tmp_path, monkeypatch):
    (tmp_path / "adapter_model.safetensors").touch()
    peft = Mock()
    peft.get_peft_model_state_dict.return_value = {"a": 1, "b": 2}
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=lambda _: {"a": 1}))
    with pytest.raises(ValueError, match="1 missing"):
        _load_peft_adapter(object(), str(tmp_path), strict=True)
    peft.set_peft_model_state_dict.assert_not_called()
