"""Device-independent unit tests for white-box Qwen3.5 HybridCache telemetry helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from openskydive.gateway.qwen_hybrid_kv import ACTION_VOCAB, HybridKVSession, _shannon_entropy_norm, measure_hybrid_cache_memory


def test_shannon_entropy_and_margin():
    uniform = torch.zeros(10)
    ent_u, p1_u, margin_u, idx_u = _shannon_entropy_norm(uniform)
    assert abs(ent_u - 1.0) < 1e-5
    assert abs(p1_u - 0.1) < 1e-5
    assert abs(margin_u) < 1e-5
    assert idx_u == 0

    peaked = torch.tensor([-10.0, 10.0, -10.0, -10.0])
    ent_p, p1_p, margin_p, idx_p = _shannon_entropy_norm(peaked)
    assert ent_p < 1e-3
    assert p1_p > 0.999
    assert margin_p > 0.999
    assert idx_p == 1


def test_measure_hybrid_cache_memory_separates_deltanet_and_full_attention():
    # Match transformers 5.x DynamicRecurrentLayer dict-valued conv_states / recurrent_states
    lin_layer = SimpleNamespace(
        conv_states={0: torch.zeros((1, 512, 4), dtype=torch.bfloat16)},
        recurrent_states={0: torch.ones((1, 8, 64, 64), dtype=torch.bfloat16)},
    )
    full_layer = SimpleNamespace(
        keys=torch.zeros((1, 4, 1024, 128), dtype=torch.bfloat16),
        values=torch.zeros((1, 4, 1024, 128), dtype=torch.bfloat16),
    )
    cache = SimpleNamespace(layers=[lin_layer, lin_layer, lin_layer, full_layer])
    delta_mb, full_mb, rec_norm = measure_hybrid_cache_memory(
        cache, ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    )
    expected_delta = 3 * (512 * 4 * 2 + 8 * 64 * 64 * 2) / (1024**2)
    expected_full = (2 * 4 * 1024 * 128 * 2) / (1024**2)
    assert abs(delta_mb - expected_delta) < 1e-5
    assert abs(full_mb - expected_full) < 1e-5
    assert rec_norm > 0.0
    assert "Click" in ACTION_VOCAB and "Wait" in ACTION_VOCAB and "Done" in ACTION_VOCAB
    s = HybridKVSession(task="demo")
    assert s.seq_len == 0 and s.frame_count == 0 and s.pending_commit_ids == []


def test_qwen_hybrid_adapter_registration():
    from openskydive.config import Settings
    from openskydive.gateway.adapters import build_default_registry
    from openskydive.gateway.qwen_hybrid_adapter import QwenHybridKVAdapter

    settings = Settings(provider="qwen-hybrid", model="/tmp/fake-qwen35")
    reg = build_default_registry(settings)
    assert len(reg.adapters) == 1
    assert isinstance(reg.adapters[0], QwenHybridKVAdapter)
    assert reg.adapters[0].route == "qwen-hybrid"
    caps = reg.adapters[0].capabilities()
    assert "realtime" in caps.modes and "step" in caps.modes
