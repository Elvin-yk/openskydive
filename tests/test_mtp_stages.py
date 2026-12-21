"""Tests for staged TLive-Omni-9B MTP layer construction."""

from __future__ import annotations

import pytest

from training.mtp_stages import (
    DEFAULT_MTP_LAYERS,
    MIMO_MTP_EARLY_WEIGHT,
    MIMO_MTP_LATE_WEIGHT,
    MIMO_MTP_SWITCH_TOKENS,
    audit_pretrained_mtp,
    mtp_loss_weight,
    scaled_switch_tokens,
    staged_mtp_schedule,
)


def test_staged_schedule_freezes_base_and_clones_sequentially():
    stages = staged_mtp_schedule(3)
    assert len(stages) == 3
    assert stages[0].action == "init_from_base"
    assert stages[0].source == "base.decoder.layers[-1]"
    assert stages[0].target == "mtp_layers.0"
    assert stages[0].frozen_before == ("base",)
    assert stages[0].trainable == ("mtp_layers.0",)

    assert stages[1].action == "clone_previous"
    assert stages[1].source == "mtp_layers.0"
    assert stages[1].target == "mtp_layers.1"
    assert stages[1].frozen_before == ("base", "mtp_layers.0")
    assert stages[1].trainable == ("mtp_layers.1",)

    assert stages[2].source == "mtp_layers.1"
    assert stages[2].target == "mtp_layers.2"
    assert stages[2].frozen_before == ("base", "mtp_layers.0", "mtp_layers.1")

    assert staged_mtp_schedule(2)[-1].target == "mtp_layers.1"
    with pytest.raises(ValueError):
        staged_mtp_schedule(1)
    with pytest.raises(TypeError):
        staged_mtp_schedule(True)


def test_tlive_declared_mtp_layer_without_weights_is_not_reusable():
    # Mirrors the official TLive-Omni-9B audit: config claims one MTP layer,
    # but the 1,285-key state dict has no MTP/nextn parameters.
    keys = [f"model.layers.{i}.self_attn.q_proj.weight" for i in range(40)]
    keys += [f"lm_head.weight", "model.embed_tokens.weight"]
    report = audit_pretrained_mtp({"mtp_num_hidden_layers": 1}, keys)
    assert report["declared_mtp_layers"] == 1
    assert report["matched_mtp_keys"] == []
    assert report["has_pretrained_mtp_weights"] is False
    assert report["reusable_pretrained_mtp"] is False
    assert "no_pretrained_mtp_weights" in report["policy"]

    named = audit_pretrained_mtp(
        {"mtp_num_hidden_layers": 1},
        keys + ["mtp.0.fc.weight", "model.nextn.0.norm.weight"],
    )
    assert named["has_pretrained_mtp_weights"] is True
    assert named["policy"] == "reuse_named_mtp_weights"


def test_mimo_mtp_loss_weight_and_budget_scaling():
    assert MIMO_MTP_SWITCH_TOKENS == 10_300_000_000_000
    assert MIMO_MTP_EARLY_WEIGHT == 0.3
    assert MIMO_MTP_LATE_WEIGHT == 0.1
    assert mtp_loss_weight(0) == 0.3
    assert mtp_loss_weight(MIMO_MTP_SWITCH_TOKENS - 1) == 0.3
    assert mtp_loss_weight(MIMO_MTP_SWITCH_TOKENS) == 0.1
    assert scaled_switch_tokens(2_000_000) == 1_000_000
    assert scaled_switch_tokens(MIMO_MTP_SWITCH_TOKENS + 10) == MIMO_MTP_SWITCH_TOKENS
    with pytest.raises(ValueError):
        mtp_loss_weight(-1)
    with pytest.raises(ValueError):
        mtp_loss_weight(1, early_weight=-1)


def test_torch_stage_runner_when_torch_available():
    torch = pytest.importorskip("torch")
    from training.mtp_stages import run_mtp_stage

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Module()
            self.base.decoder = torch.nn.Module()
            self.base.decoder.layers = torch.nn.ModuleList([Decoder(), Decoder()])
            self.mtp_layers = torch.nn.ModuleList([Decoder(), Decoder(), Decoder()])
            self.other = torch.nn.Linear(4, 4)

    model = Model()
    with torch.no_grad():
        for i, layer in enumerate(model.base.decoder.layers):
            layer.linear.weight.fill_(float(i + 1))
            layer.linear.bias.fill_(float(i + 1))
        for layer in model.mtp_layers:
            layer.linear.weight.zero_()
            layer.linear.bias.zero_()

    stages = staged_mtp_schedule(3)
    records = [run_mtp_stage(model, stage) for stage in stages]
    assert [r["index"] for r in records] == [1, 2, 3]
    # MTP1 copied from post-trained base final decoder layer.
    assert torch.equal(model.mtp_layers[0].linear.weight, model.base.decoder.layers[-1].linear.weight)
    # MTP2 copied from frozen MTP1; MTP3 from frozen MTP2.
    assert torch.equal(model.mtp_layers[1].linear.weight, model.mtp_layers[0].linear.weight)
    assert torch.equal(model.mtp_layers[2].linear.weight, model.mtp_layers[1].linear.weight)
    # Only the current layer is trainable at the end; base and earlier MTP layers frozen.
    assert all(not p.requires_grad for p in model.base.parameters())
    assert all(not p.requires_grad for p in model.mtp_layers[0].parameters())
    assert all(not p.requires_grad for p in model.mtp_layers[1].parameters())
    assert all(p.requires_grad for p in model.mtp_layers[2].parameters())
    assert not model.other.weight.requires_grad
    assert records[-1]["trainable_params"] == sum(p.numel() for p in model.mtp_layers[2].parameters())
