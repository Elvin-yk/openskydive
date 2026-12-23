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
