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
