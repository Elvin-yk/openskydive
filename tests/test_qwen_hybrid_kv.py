"""Device-independent unit tests for white-box Qwen3.5 HybridCache telemetry helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from openskydive.gateway.qwen_hybrid_kv import (
    ACTION_VOCAB,
    HybridKVSession,
    QwenHybridKVEngine,
    _shannon_entropy_norm,
    measure_hybrid_cache_memory,
    select_changed_visual_tokens,
)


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


def test_patch_delta_selection_static_sparse_dense():
    # 12x20 = 240 merged visual tokens (grid = [1, 24, 40], merge_size = 2)
    grid = torch.tensor([[1, 24, 40]], dtype=torch.long)
    base = torch.randn(240, 32)
    # 1. Identical -> static 4-corner anchor
    kept_static, mode_static = select_changed_visual_tokens(base, base.clone(), grid)
    assert mode_static == "static"
    assert kept_static is not None and len(kept_static) == 4

    # 2. Localized 2-patch change -> sparse (2 patches + 3x3 halo <= ~15 tokens, << 240)
    local_mod = base.clone()
    local_mod[5 * 20 + 8] = -base[5 * 20 + 8]
    local_mod[5 * 20 + 9] = -base[5 * 20 + 9]
    kept_sparse, mode_sparse = select_changed_visual_tokens(base, local_mod, grid, halo_radius=1)
    assert mode_sparse == "sparse"
    assert kept_sparse is not None and 8 <= len(kept_sparse) <= 20

    # 3. Full page change -> dense (kept=None)
    full_mod = -base
    kept_dense, mode_dense = select_changed_visual_tokens(base, full_mod, grid)
    assert mode_dense == "dense" and kept_dense is None


def test_hybrid_swa_compacts_full_attn_only_and_keeps_deltanet_untouched():
    eng = QwenHybridKVEngine.__new__(QwenHybridKVEngine)
    eng.layer_types = ["linear_attention", "linear_attention", "full_attention"]
    eng.swa_full_kv_tokens = 256
    eng.device = torch.device("cpu")

    delta_rec = torch.randn(1, 4, 8, 8)
    delta_conv = torch.randn(1, 32, 4)
    lin_l0 = SimpleNamespace(conv_states={0: delta_conv.clone()}, recurrent_states={0: delta_rec.clone()})
    lin_l1 = SimpleNamespace(conv_states={0: delta_conv.clone()}, recurrent_states={0: delta_rec.clone()})
    # Full-Attn KV with 400 tokens (sink=40 + 360 body)
    k_orig = torch.arange(400, dtype=torch.float32).view(1, 1, 400, 1).expand(1, 2, 400, 8).clone()
    v_orig = (k_orig * 2.0).clone()
    full_l2 = SimpleNamespace(keys=k_orig, values=v_orig)

    s = HybridKVSession(
        task="swa",
        cache=SimpleNamespace(layers=[lin_l0, lin_l1, full_l2]),
        pos_cursor=500,
        seq_len=400,
        total_tokens_seen=400,
        sink_len=40,
    )
    evicted = eng.compact_full_attn_kv(s, incoming_tokens=56)
    assert evicted == 200  # 400 -> 200 (256 - 56)
    assert s.seq_len == 200
    assert s.pos_cursor == 500  # monotonic!
    assert s.swa_compactions == 1
    assert full_l2.keys.shape[2] == 200
    # Verify Attention Sink [:40] and Sliding Tail [-160:] preserved verbatim!
    assert torch.equal(full_l2.keys[0, 0, :40, 0], torch.arange(0, 40, dtype=torch.float32))
    assert torch.equal(full_l2.keys[0, 0, 40:, 0], torch.arange(240, 400, dtype=torch.float32))
    # Verify DeltaNet layers were 100% untouched!
    assert torch.equal(lin_l0.recurrent_states[0], delta_rec)
    assert torch.equal(lin_l1.conv_states[0], delta_conv)


def test_transactional_snapshot_and_rollback_bit_exact():
    eng = QwenHybridKVEngine.__new__(QwenHybridKVEngine)
    eng.layer_types = ["linear_attention", "full_attention"]
    eng.device = torch.device("cpu")

    orig_conv = torch.randn(1, 16, 4)
    orig_rec = torch.randn(1, 2, 8, 8)
    orig_k = torch.randn(1, 2, 100, 16)
    orig_v = torch.randn(1, 2, 100, 16)

    lin_l0 = SimpleNamespace(conv_states={0: orig_conv.clone()}, recurrent_states={0: orig_rec.clone()})
    full_l1 = SimpleNamespace(keys=orig_k.clone(), values=orig_v.clone())
    s = HybridKVSession(
        task="rollback",
        cache=SimpleNamespace(layers=[lin_l0, full_l1]),
        pos_cursor=120,
        seq_len=100,
        total_tokens_seen=100,
        sink_len=20,
        frame_count=2,
        last_action_str="OPEN_BROWSER",
    )

    snap = eng.snapshot_session(s)
    # Simulate aborted turn mutating both DeltaNet in-place and appending 80 tokens to Full-Attn KV
    lin_l0.conv_states[0].fill_(99.0)
    lin_l0.recurrent_states[0].fill_(-42.0)
    full_l1.keys = torch.cat([full_l1.keys, torch.randn(1, 2, 80, 16)], dim=2)
    full_l1.values = torch.cat([full_l1.values, torch.randn(1, 2, 80, 16)], dim=2)
    s.seq_len = 180
    s.pos_cursor = 210
    s.frame_count = 3
    s.last_action_str = "OPEN_URL https://www.bilibili.com"

    eng.rollback_session(s, snap)
    assert s.seq_len == 100
    assert s.pos_cursor == 120
    assert s.frame_count == 2
    assert s.last_action_str == "OPEN_BROWSER"
    assert full_l1.keys.shape[2] == 100
    assert torch.equal(full_l1.keys, orig_k)
    assert torch.equal(full_l1.values, orig_v)
    assert torch.equal(lin_l0.conv_states[0], orig_conv)
    assert torch.equal(lin_l0.recurrent_states[0], orig_rec)


def test_qwen4_indexed_attention_memory_swa_skip_and_rollback():
    eng = QwenHybridKVEngine.__new__(QwenHybridKVEngine)
    eng.layer_types = ["linear_attention", "indexed_attention"]
    eng.swa_full_kv_tokens = 128
    eng.device = torch.device("cpu")

    orig_conv0 = torch.randn(1, 16, 4)
    orig_ple_hist = torch.tensor([[101, 202]], dtype=torch.long)
    orig_rec = torch.randn(1, 2, 8, 8)
    orig_cum = torch.tensor(100, dtype=torch.long)
    orig_k = torch.randn(1, 2, 100, 16)
    orig_v = torch.randn(1, 2, 100, 16)
    orig_comp = torch.randn(1, 25, 8)
    orig_tail = torch.randn(1, 4, 16)

    lin_l0 = SimpleNamespace(
        conv_states={0: orig_conv0.clone(), 2: orig_ple_hist.clone()},
        recurrent_states={0: orig_rec.clone()},
        cumulative_length_linear=orig_cum.clone(),
    )
    idx_l1 = SimpleNamespace(
        keys=orig_k.clone(),
        values=orig_v.clone(),
        compressed_states={"indexer": orig_comp.clone()},
        compression_tails={"indexer": orig_tail.clone()},
        compression_history={"indexer": ["dummy"]},
    )
    cache = SimpleNamespace(layers=[lin_l0, idx_l1])
    s = HybridKVSession(task="qwen4", cache=cache, pos_cursor=120, seq_len=100, sink_len=20, frame_count=2)

    # 1. Memory accounting includes indexed_attention KV + compressed states
    d_mb, f_mb, _ = measure_hybrid_cache_memory(cache, eng.layer_types)
    assert d_mb > 0 and f_mb > 0

    # 2. Hybrid SWA safely skips indexed_attention (leaves native QSA indexer intact)
    assert eng.compact_full_attn_kv(s, max_kv_tokens=64) == 0
    assert idx_l1.keys.shape[2] == 100

    # 3. Bit-exact rollback restores DeltaNet, PLE n-gram history, and compressed QSA states
    snap = eng.snapshot_session(s)
    lin_l0.conv_states[0].fill_(7.0)
    lin_l0.conv_states[2].fill_(999)
    lin_l0.cumulative_length_linear.fill_(180)
    idx_l1.keys = torch.cat([idx_l1.keys, torch.randn(1, 2, 80, 16)], dim=2)
    idx_l1.values = torch.cat([idx_l1.values, torch.randn(1, 2, 80, 16)], dim=2)
    idx_l1.compressed_states["indexer"] = torch.randn(1, 45, 8)
    idx_l1.compression_tails["indexer"].fill_(-3.0)
    s.seq_len = 180

    eng.rollback_session(s, snap)
    assert s.seq_len == 100
    assert torch.equal(lin_l0.conv_states[0], orig_conv0)
    assert torch.equal(lin_l0.conv_states[2], orig_ple_hist)
    assert int(lin_l0.cumulative_length_linear.item()) == 100
    assert idx_l1.keys.shape[2] == 100
    assert torch.equal(idx_l1.keys, orig_k)
    assert torch.equal(idx_l1.compressed_states["indexer"], orig_comp)
    assert torch.equal(idx_l1.compression_tails["indexer"], orig_tail)
    assert idx_l1.compression_history == {}
