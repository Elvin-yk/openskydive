"""TLive-Omni gateway adapter capability contracts (no model weights loaded)."""

from openskydive.gateway.adapters import AdapterRegistry
from openskydive.gateway.tlive_omni import TLiveOmniAdapter


def test_tlive_adapter_advertises_continuous_live_vision_without_raw_audio():
    adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
    caps = adapter.capabilities()
    assert caps.vision and caps.live_vision
    assert not caps.audio and not caps.incremental_audio
    assert caps.temporal_frames == 1
    assert "step" in caps.modes and "realtime" in caps.modes

    registry = AdapterRegistry()
    registry.register(adapter)
    assert registry.resolve(
        mode="realtime", profile="continuous", requirements={"vision": True, "audio": False}
    ) == [adapter]
    assert registry.resolve(
        mode="realtime", profile="continuous", requirements={"vision": True, "audio": True}
    ) == []


def test_tlive_adapter_canonicalizes_model_key_aliases():
    import asyncio
    from openskydive.gateway.adapters import SessionConfig, TurnRequest
    from openskydive.protocol import FramePacket

    class FakeRuntime:
        calibrator = None

        def generate(self, **kwargs):
            return {
                "text": "key win+r",
                "actions": [{"type": "key", "keys": "win+r"}],
                "parse_ok": True,
                "raw_confidence": 55.0,
                "token_ids": [1, 2, 3],
            }

    async def run():
        adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
        adapter._runtime = FakeRuntime()
        session = await adapter.open(
            SessionConfig(session_id="s_key", mode="realtime", task="Open the Run dialog")
        )
        frame = FramePacket(
            session_id="s_key", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=640, screen_height=360, data=b"jpeg",
        )
        events = [
            event async for event in session.infer(
                TurnRequest(session_id="s_key", turn_id="t_key", obs_seq=1, step=1, frame=frame)
            )
        ]
        actions = [event for event in events if event.kind == "action"]
        assert len(actions) == 1
        assert actions[0].data["action"] == {"type": "key", "keys": "meta+r"}
        assert any(event.kind == "turn_completed" for event in events)
        await session.close()

    asyncio.run(run())


def test_tlive_adapter_forwards_client_platform_and_prompt_os_line():
    import asyncio
    from openskydive.gateway.adapters import SessionConfig, TurnRequest
    from openskydive.protocol import FramePacket
    from training.train_omni_v2 import build_prompt_text, normalize_os_label

    assert normalize_os_label("win32") == "Windows"
    assert normalize_os_label("windows") == "Windows"
    assert normalize_os_label("darwin") == "macOS"
    assert normalize_os_label("Ubuntu") == "Linux"
    assert normalize_os_label(None) is None

    prompt_no_os = build_prompt_text({"task": "Click OK", "screen_size": [1920, 1080]}, output_format="compact")
    assert "\nOS:" not in prompt_no_os
    prompt_win = build_prompt_text({"task": "打开记事本", "os": "win32", "screen_size": [1920, 1080]}, output_format="compact")
    assert "\nOS: Windows.\n" in prompt_win
    prompt_mac = build_prompt_text({"task": "Open Notes", "os": "darwin", "screen_size": [1440, 900]}, output_format="compact")
    assert "\nOS: macOS.\n" in prompt_mac

    seen: dict[str, object] = {}

    class CapturingRuntime:
        calibrator = None

        def generate(self, **kwargs):
            seen.update(kwargs)
            return {
                "text": "key meta+space",
                "actions": [{"type": "key", "keys": "meta+space"}],
                "parse_ok": True,
                "raw_confidence": 80.0,
                "token_ids": [1, 2],
            }

    async def run():
        adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
        adapter._runtime = CapturingRuntime()
        session = await adapter.open(
            SessionConfig(
                session_id="s_os",
                mode="realtime",
                task="Open Notes",
                metadata={"client_platform": "darwin"},
            )
        )
        frame = FramePacket(
            session_id="s_os", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=1440, screen_height=900, data=b"jpeg",
        )
        _ = [
            event async for event in session.infer(
                TurnRequest(session_id="s_os", turn_id="t_os", obs_seq=1, step=1, frame=frame)
            )
        ]
        await session.close()

    asyncio.run(run())
    assert seen.get("os_platform") == "darwin"


def _run_tlive(result, metadata=None):
    import asyncio
    from openskydive.gateway.adapters import SessionConfig, TurnRequest
    from openskydive.protocol import FramePacket

    async def run():
        adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
        adapter._runtime = type("FakeRuntime", (), {"calibrator": None, "generate": lambda self, **kw: result})()
        session = await adapter.open(
            SessionConfig(session_id="s_tlive", mode="realtime", task="t", metadata=metadata or {})
        )
        frame = FramePacket(
            session_id="s_tlive", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=640, screen_height=360, data=b"jpeg",
        )
        try:
            return [
                event async for event in session.infer(
                    TurnRequest(session_id="s_tlive", turn_id="t1", obs_seq=1, step=1, frame=frame)
                )
            ]
        finally:
            await session.close()

    return asyncio.run(run())


def test_tlive_adapter_advertises_all_implemented_v3_actions():
    from openskydive.protocol.actions_v3 import CANONICAL_ACTION_TYPES

    adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
    assert adapter.capabilities().actions == CANONICAL_ACTION_TYPES


def test_tlive_adapter_enforces_profile_and_confidence_metadata():
    from openskydive.protocol.client_v2 import build_profile

    base = {
        "text": "key win+r",
        "actions": [{"type": "key", "keys": "win+r"}],
        "parse_ok": True,
        "raw_confidence": 55.0,
        "token_ids": [1],
    }
    events = _run_tlive({**base, "raw_confidence": float("nan")})
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == "invalid_confidence"

    restricted = build_profile(
        format="compact", coord_space="norm1000",
        supported_action_types=["click"], confidence=True, max_actions=3,
    )
    events = _run_tlive(base, metadata={"model_profile": restricted})
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == "unsupported_action"

    two_actions = {**base, "actions": [{"type": "key", "keys": "win+r"}, {"type": "done"}]}
    limit_one = build_profile(
        format="compact", coord_space="norm1000",
        supported_action_types=["key", "done"], confidence=True, max_actions=1,
    )
    events = _run_tlive(two_actions, metadata={"model_profile": limit_one})
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == "too_many_actions"

    no_conf = build_profile(
        format="compact", coord_space="norm1000",
        supported_action_types=["key"], confidence=False, max_actions=3,
    )
    events = _run_tlive({**base, "raw_confidence": 80.0}, metadata={"model_profile": no_conf})
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == "malformed_output"

    events = _run_tlive(
        {**base, "actions": [{"type": "key_down", "keys": "win"}], "text": "key_down win"},
        metadata={"model_profile": build_profile(
            format="compact", coord_space="norm1000",
            supported_action_types=["key_down"], confidence=True, max_actions=3,
        )},
    )
    actions = [e.data["action"] for e in events if e.kind == "action"]
    assert actions == [{"type": "key_down", "keys": "meta"}]

    events = _run_tlive(
        {**base, "actions": [{"type": "key", "keys": "win+r"}, {"type": "done"}]},
        metadata={"model_profile": build_profile(
            format="compact", coord_space="norm1000",
            supported_action_types=["key", "done"], confidence=True, max_actions=3,
        )},
    )
    action_events = [e for e in events if e.kind == "action"]
    assert [e.data["action"] for e in action_events] == [
        {"type": "key", "keys": "meta+r"},
    ]
    assert action_events[0].data["response_action_count"] == 2
    completed = [e for e in events if e.kind == "turn_completed"][0]
    assert completed.data["action_count"] == 1


def test_tlive_adapter_rejects_non_compact_profile_at_open():
    import pytest
    from openskydive.gateway.adapters import SessionConfig
    from openskydive.protocol import ProtocolError
    from openskydive.protocol.client_v2 import build_profile

    adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
    profile = build_profile(
        format="json", coord_space="norm1000",
        supported_action_types=["click"], confidence=True, max_actions=3,
    )
    with pytest.raises(ProtocolError) as failure:
        import asyncio
        asyncio.run(adapter.open(SessionConfig(
            session_id="s", mode="realtime", task="t", metadata={"model_profile": profile},
        )))
    assert failure.value.code == "unsupported_profile"
