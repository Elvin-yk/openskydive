"""Tests for staged TLive-Omni-9B MTP layer construction."""

from __future__ import annotations

from types import SimpleNamespace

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
    keys += ["lm_head.weight", "model.embed_tokens.weight"]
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


# --------------------------------------------------------------------------
# Torch-backed mock Qwen3.5 / TLive model helpers


def _mock_model_parts(torch):
    """Create tiny torch modules resembling Qwen3.5 hybrid decoder layers."""
    nn = torch.nn
    F = torch.nn.functional

    class MockRMSNorm(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.eps = 1e-6

        def forward(self, hidden_states):
            dtype = hidden_states.dtype
            x = hidden_states.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return (x * self.weight.float()).to(dtype)

    class MockAttention(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.hidden_size = hidden_size
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            position_embeddings=None,
            past_key_values=None,
            use_cache=False,
            cache_position=None,
            **kwargs,
        ):
            return self.o_proj(torch.tanh(self.q_proj(hidden_states)))

    class MockLinearAttention(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.hidden_size = hidden_size
            self.in_proj_qkv = nn.Linear(hidden_size, hidden_size, bias=False)
            self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, hidden_states, attention_mask=None, position_ids=None, **kwargs):
            return self.out_proj(torch.tanh(self.in_proj_qkv(hidden_states)))

    class MockMLP(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
            self.down_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)

        def forward(self, hidden_states):
            return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))

    class MockDecoderLayer(nn.Module):
        def __init__(self, hidden_size, full_attention=True):
            super().__init__()
            self.hidden_size = hidden_size
            if full_attention:
                self.self_attn = MockAttention(hidden_size)
            else:
                self.linear_attn = MockLinearAttention(hidden_size)
            self.mlp = MockMLP(hidden_size)
            self.input_layernorm = MockRMSNorm(hidden_size)
            self.post_attention_layernorm = MockRMSNorm(hidden_size)
            self.block_type = "full_attention" if full_attention else "linear_attention"

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            position_embeddings=None,
            past_key_values=None,
            use_cache=False,
            cache_position=None,
            **kwargs,
        ):
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            if hasattr(self, "self_attn"):
                hidden_states = self.self_attn(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **kwargs,
                )
            else:
                hidden_states = self.linear_attn(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **kwargs,
                )
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = residual + self.mlp(hidden_states)
            return hidden_states

    class MockTextModel(nn.Module):
        def __init__(self, vocab_size, hidden_size, layer_types, *, with_config=True):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.layers = nn.ModuleList(
                [
                    MockDecoderLayer(hidden_size, full_attention=(layer_type != "linear_attention"))
                    for layer_type in layer_types
                ]
            )
            self.norm = MockRMSNorm(hidden_size)
            if with_config:
                self.config = SimpleNamespace(
                    hidden_size=hidden_size,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=hidden_size // 4,
                    rms_norm_eps=1e-6,
                    layer_types=list(layer_types),
                )

        def forward(
            self,
            input_ids,
            attention_mask=None,
            position_ids=None,
            position_embeddings=None,
            use_cache=False,
            **kwargs,
        ):
            hidden_states = self.embed_tokens(input_ids)
            for layer in self.layers:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    use_cache=use_cache,
                )
            return self.norm(hidden_states)

    class MockThinker(nn.Module):
        def __init__(self, vocab_size, hidden_size, layer_types, *, with_config=True):
            super().__init__()
            self.model = MockTextModel(
                vocab_size, hidden_size, layer_types, with_config=with_config
            )

    class MockTLiveModel(nn.Module):
        def __init__(
            self,
            vocab_size=32,
            hidden_size=8,
            layer_types=None,
            *,
            with_config=True,
        ):
            super().__init__()
            self.layer_types = list(
                layer_types
                or [
                    "full_attention",
                    "linear_attention",
                    "full_attention",
                    "linear_attention",
                ]
            )
            self.thinker = MockThinker(
                vocab_size, hidden_size, self.layer_types, with_config=with_config
            )
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            if with_config:
                self.config = SimpleNamespace(text_config=self.thinker.model.config)

        def forward(
            self,
            input_ids,
            attention_mask=None,
            position_ids=None,
            position_embeddings=None,
            use_cache=False,
            **kwargs,
        ):
            hidden_states = self.thinker.model(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=use_cache,
            )
            return self.lm_head(hidden_states)

    return MockRMSNorm, MockDecoderLayer, MockTextModel, MockTLiveModel


def _make_mock_tlive(torch, *, vocab_size=32, hidden_size=8, layer_types=None, with_config=True):
    _, _, _, MockTLiveModel = _mock_model_parts(torch)
    return MockTLiveModel(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        layer_types=layer_types,
        with_config=with_config,
    )


def test_architecture_discovery_selects_last_full_attention_layer():
    torch = pytest.importorskip("torch")
    from training import mtp_stages as mtp

    # Last physical layer is linear attention; the last full-attention layer is index 2.
    layer_types = [
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
    ]
    model = _make_mock_tlive(torch, layer_types=layer_types)
    layers = mtp.find_decoder_layers(model)
    assert layers is model.thinker.model.layers
    assert len(layers) == 5
    assert mtp.find_last_full_attention_layer(model) is layers[3]
    assert mtp.find_embed_tokens(model) is model.thinker.model.embed_tokens
    assert mtp.find_lm_head(model) is model.lm_head
    assert mtp.find_final_norm(model) is model.thinker.model.norm

    # Without config, fall back to module attributes and still skip linear-only layers.
    no_cfg_model = _make_mock_tlive(torch, layer_types=layer_types, with_config=False)
    no_cfg_layers = mtp.find_decoder_layers(no_cfg_model)
    assert mtp.find_last_full_attention_layer(no_cfg_model) is no_cfg_layers[3]

    # Fallback ModuleList scan for nests not in the explicit candidate list.
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            _, MockDecoderLayer, _, _ = _mock_model_parts(torch)
            self.inner = torch.nn.Module()
            self.inner.blocks = torch.nn.ModuleList(
                [MockDecoderLayer(8, full_attention=True), MockDecoderLayer(8, full_attention=False)]
            )

    wrapper = Wrapper()
    assert list(mtp.find_decoder_layers(wrapper)) == list(wrapper.inner.blocks)
    assert mtp.find_last_full_attention_layer(wrapper) is wrapper.inner.blocks[0]

    # Clear errors when architecture pieces are absent.
    with pytest.raises(ValueError, match="decoder layers"):
        mtp.find_decoder_layers(torch.nn.Linear(4, 4))
    linear_only = _make_mock_tlive(torch, layer_types=["linear_attention", "linear_attention"])
    with pytest.raises(ValueError, match="full-attention"):
        mtp.find_last_full_attention_layer(linear_only)


def test_mtp_stack_does_not_duplicate_shared_base_parameters():
    torch = pytest.importorskip("torch")
    from training import mtp_stages as mtp

    model = _make_mock_tlive(torch)
    stack = mtp.MTPStack.from_base(model, num_layers=3)
    assert len(stack.mtp_layers) == 3
    assert stack.embed_tokens is model.thinker.model.embed_tokens
    assert stack.lm_head is model.lm_head
    assert stack.hidden_size == 8
    assert stack.num_heads == 4
    assert stack.head_dim == 2
    assert stack.base_model is model
    assert stack.base_decoder_layer_index == 2

    state_keys = list(stack.state_dict())
    assert state_keys
    assert all(key.startswith("mtp_layers.") for key in state_keys)
    assert not any("embed_tokens" in key for key in state_keys)
    assert not any("lm_head" in key for key in state_keys)
    assert not any("thinker" in key or "base." in key for key in state_keys)
    owned = sum(p.numel() for layer in stack.mtp_layers for p in layer.parameters())
    assert sum(p.numel() for p in stack.parameters()) == owned
    assert sum(p.numel() for _, p in stack.named_parameters()) == owned
    assert stack.trainable_parameter_count() == owned
    assert stack.trainable_parameter_count(0) == sum(p.numel() for p in stack.mtp_layers[0].parameters())

    # A layer's shared embed/lm_head refs are also not owned/registered there.
    layer0 = stack.mtp_layers[0]
    assert "embed_tokens" not in layer0._modules
    assert "lm_head" not in layer0._modules
    assert "decoder" in layer0._modules
    assert layer0.decoder_layer is layer0.decoder
    assert layer0.final_norm is layer0.norm


def test_base_hidden_capture_is_pre_final_norm():
    torch = pytest.importorskip("torch")
    from training import mtp_stages as mtp

    torch.manual_seed(0)
    model = _make_mock_tlive(torch)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]])
    with torch.no_grad():
        hidden = model.thinker.model.embed_tokens(input_ids)
        for layer in model.thinker.model.layers:
            hidden = layer(hidden)
        expected_pre_norm = hidden
        expected_post_norm = model.thinker.model.norm(hidden)

    context = mtp.extract_base_mtp_context(model, input_ids, detach=True)
    assert torch.allclose(context.hidden_states, expected_pre_norm)
    assert not torch.allclose(context.hidden_states, expected_post_norm)
    assert context.embed_tokens is model.thinker.model.embed_tokens
    assert context.lm_head is model.lm_head
    assert context.final_norm is model.thinker.model.norm
    assert context.decoder_layer_index == 2
    assert context.decoder_layers_path == "thinker.model.layers[2]"
    assert torch.allclose(mtp.extract_base_hidden_states(model, input_ids), expected_pre_norm)


def test_mtp_embedding_fusion_influences_logits_and_shapes():
    torch = pytest.importorskip("torch")
    from training import mtp_stages as mtp

    torch.manual_seed(1)
    model = _make_mock_tlive(torch)
    stack = mtp.MTPStack.from_base(model, num_layers=1)
    layer = stack.mtp_layers[0]
    layer.eval()

    batch, seq, hidden, vocab = 2, 5, 8, 32
    prev_hidden = torch.randn(batch, seq, hidden)
    ids_a = torch.randint(0, vocab, (batch, seq))
    ids_b = ids_a.clone()
    ids_b[0, 2] = (ids_a[0, 2] + 1) % vocab

    with torch.no_grad():
        out_a = stack.forward_layer(0, prev_hidden, ids_a)
        out_b = stack.forward_layer(0, prev_hidden, ids_b)
    assert out_a.logits.shape == (batch, seq, vocab)
    assert out_a.hidden_states.shape == (batch, seq, hidden)
    assert out_a.normalized_hidden_states.shape == (batch, seq, hidden)
    assert torch.isfinite(out_a.logits).all()
    # Changing only the shifted next-token embedding must change the prediction.
    assert not torch.allclose(out_a.logits, out_b.logits)
    # Passing already-computed embeddings matches passing token ids.
    embeddings = stack.embed_tokens(ids_a)
    with torch.no_grad():
        out_emb = stack.forward_layer(0, prev_hidden, embeddings)
    assert torch.allclose(out_a.logits, out_emb.logits)
    # lm_head is optional; hidden states are still produced.
    with torch.no_grad():
        no_head = layer(
            prev_hidden,
            ids_a,
            embed_tokens=stack.embed_tokens,
            lm_head=None,
        )
    assert no_head.logits is None
    assert no_head.hidden_states.shape == (batch, seq, hidden)


def test_mtp_decoder_signature_filtering_and_position_embeddings():
    torch = pytest.importorskip("torch")
    from training import mtp_stages as mtp

    class StrictDecoder(torch.nn.Module):
        def __init__(self, hidden_size=8):
            super().__init__()
            self.hidden_size = hidden_size
            self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
            self.last_pe = None
            self.last_position_ids = None
            self.last_use_cache = None

        def forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            use_cache=False,
            cache_position=None,
        ):
            self.last_pe = position_embeddings
            self.last_position_ids = position_ids
            self.last_use_cache = use_cache
            out = hidden_states + self.proj(hidden_states)
            return out, None  # tuple output is supported

    torch.manual_seed(2)
    embed = torch.nn.Embedding(16, 8)
    head = torch.nn.Linear(8, 16, bias=False)
    module = mtp.StagedMTPModule(StrictDecoder(8), hidden_size=8)
    prev = torch.randn(2, 4, 8)
    ids = torch.randint(0, 16, (2, 4))
    with pytest.raises(ValueError, match="position_embeddings"):
        module(prev, ids, embed_tokens=embed, lm_head=head)

    pe = (torch.ones(2, 4, 2), torch.zeros(2, 4, 2))
    out = module(
        prev,
        ids,
        embed_tokens=embed,
        lm_head=head,
        position_embeddings=pe,
        position_ids=torch.arange(4).expand(2, 4),
        past_key_values={"dummy": True},
        use_cache=False,
        cache_position=torch.arange(4),
        unknown_extra_kwarg="filtered",
    )
    assert out.logits.shape == (2, 4, 16)
    assert module.decoder.last_pe is pe
    assert module.decoder.last_use_cache is False
    # Rotary helper computes position embeddings when caller provides only ids.
    out_rotary = module(
        prev,
        ids,
        embed_tokens=embed,
        lm_head=head,
        position_ids=torch.arange(4).expand(2, 4),
        rotary_emb=lambda hidden, position_ids: (
            torch.ones(hidden.shape[0], hidden.shape[1], 2),
            torch.zeros(hidden.shape[0], hidden.shape[1], 2),
        ),
    )
    assert out_rotary.logits.shape == (2, 4, 16)


def test_staged_training_copies_freezes_and_backprops_only_active_layer():
    torch = pytest.importorskip("torch")
    from training import mtp_stages as mtp

    torch.manual_seed(3)
    model = _make_mock_tlive(torch, layer_types=[
        "full_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
    ])
    layers = list(mtp.find_decoder_layers(model))
    last_full = mtp.find_last_full_attention_layer(model)
    assert last_full is layers[2]
    stack = mtp.MTPStack.from_base(model, num_layers=3)

    # Simulate post-training updates to the base AFTER the stack was constructed,
    # so stage-1 copy must actively read the base weights.
    with torch.no_grad():
        for layer in layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.q_proj.weight.fill_(0.25)
        last_full.self_attn.q_proj.weight.fill_(0.75)
        last_full.mlp.down_proj.weight.fill_(-0.5)
        model.thinker.model.norm.weight.fill_(1.75)
        layers[-1].linear_attn.in_proj_qkv.weight.fill_(9.0)

    stages = mtp.staged_mtp_schedule(3)
    records = [mtp.run_mtp_stage(stack, stage) for stage in [stages[0]]]
    mtp1 = stack.mtp_layers[0]
    assert torch.equal(mtp1.decoder.self_attn.q_proj.weight, last_full.self_attn.q_proj.weight)
    assert torch.equal(mtp1.decoder.mlp.down_proj.weight, last_full.mlp.down_proj.weight)
    assert torch.equal(mtp1.norm.weight, model.thinker.model.norm.weight)
    assert not torch.equal(mtp1.decoder.self_attn.q_proj.weight, layers[-1].linear_attn.in_proj_qkv.weight)
    assert records[0]["trainable_params"] == sum(p.numel() for p in mtp1.parameters())
    assert all(not p.requires_grad for p in model.parameters())
    assert stack.lm_head.weight.requires_grad is False
    assert stack.embed_tokens.weight.requires_grad is False
    assert all(p.requires_grad for p in mtp1.parameters())
    assert all(not p.requires_grad for p in stack.mtp_layers[1].parameters())
    assert all(not p.requires_grad for p in stack.mtp_layers[2].parameters())
    assert stack.trainable_parameter_count() == records[0]["trainable_params"]

    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]])
    context = mtp.extract_base_mtp_context(model, input_ids, detach=True)
    loss_result = mtp.mtp_chunk_loss(stack, context.hidden_states, input_ids, labels=input_ids)
    assert torch.isfinite(loss_result.loss)
    assert len(loss_result.per_layer) == 3
    assert all(torch.isfinite(layer_loss) for layer_loss in loss_result.per_layer)
    loss_result.per_layer[0].backward()
    assert all(p.grad is None for p in model.parameters())
    assert stack.lm_head.weight.grad is None
    assert stack.embed_tokens.weight.grad is None
    assert mtp1.eh_proj.weight.grad is not None
    assert mtp1.hnorm.weight.grad is not None
    assert mtp1.enorm.weight.grad is not None
    assert mtp1.decoder.self_attn.q_proj.weight.grad is not None
    assert mtp1.norm.weight.grad is not None
    assert all(p.grad is None for p in stack.mtp_layers[1].parameters())
    assert all(p.grad is None for p in stack.mtp_layers[2].parameters())

    # Stage 2: freeze MTP1 + base, clone MTP1 -> MTP2, only MTP2 trainable.
    records.append(mtp.run_mtp_stage(stack, stages[1]))
    mtp2 = stack.mtp_layers[1]
    for key, tensor in mtp2.state_dict().items():
        assert torch.equal(tensor, mtp1.state_dict()[key]), key
    assert all(not p.requires_grad for p in model.parameters())
    assert all(not p.requires_grad for p in mtp1.parameters())
    assert all(p.requires_grad for p in mtp2.parameters())
    assert all(not p.requires_grad for p in stack.mtp_layers[2].parameters())
    assert records[1]["trainable_params"] == sum(p.numel() for p in mtp2.parameters())
    assert stack.trainable_parameter_count() == records[1]["trainable_params"]

    model.zero_grad(set_to_none=True)
    stack.zero_grad(set_to_none=True)
    loss_result2 = mtp.mtp_chunk_loss(stack, context.hidden_states, input_ids, labels=input_ids)
    loss_result2.per_layer[1].backward()
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in mtp1.parameters())
    assert all(p.grad is None for p in stack.mtp_layers[2].parameters())
    assert mtp2.eh_proj.weight.grad is not None
    assert mtp2.decoder.self_attn.q_proj.weight.grad is not None
    assert mtp2.norm.weight.grad is not None

    # Stage 3: freeze MTP2, clone MTP2 -> MTP3, only MTP3 trainable.
    records.append(mtp.run_mtp_stage(stack, stages[2]))
    mtp3 = stack.mtp_layers[2]
    for key, tensor in mtp3.state_dict().items():
        assert torch.equal(tensor, mtp2.state_dict()[key]), key
    assert all(not p.requires_grad for p in mtp1.parameters())
    assert all(not p.requires_grad for p in mtp2.parameters())
    assert all(p.requires_grad for p in mtp3.parameters())
    assert mtp3.layer_index == 3
    assert records[2]["trainable_params"] == sum(p.numel() for p in mtp3.parameters())
    assert mtp3.eh_proj.weight.grad is None


def test_stage1_overfits_tiny_chunk_and_reduces_loss():
    torch = pytest.importorskip("torch")
    from training import mtp_stages as mtp

    torch.manual_seed(0)
    model = _make_mock_tlive(torch)
    stack = mtp.MTPStack.from_base(model, num_layers=2)
    stages = mtp.staged_mtp_schedule(2)
    mtp.run_mtp_stage(stack, stages[0])

    input_ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]]
    )
    with torch.no_grad():
        context = mtp.extract_base_mtp_context(model, input_ids, detach=True)
    hidden = context.hidden_states.detach()
    params = [p for p in stack.mtp_layers[0].parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=0.05)
    losses = []
    for _ in range(50):
        optimizer.zero_grad()
        result = mtp.mtp_chunk_loss(stack, hidden, input_ids, labels=input_ids)
        loss = result.per_layer[0]
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0] * 0.75
    assert losses[-1] < 1.0


def test_mtp_chunk_loss_three_action_chunk_ignore_and_truncation():
    torch = pytest.importorskip("torch")
    from training import mtp_stages as mtp

    torch.manual_seed(4)
    model = _make_mock_tlive(torch, vocab_size=32, hidden_size=8)
    stack = mtp.MTPStack.from_base(model, num_layers=3)
    stages = mtp.staged_mtp_schedule(3)
    mtp.run_mtp_stage(stack, stages[0])

    # Prompt tokens followed by a framed 3-action chunk:
    # <prompt> <|chunk_bos|> a1 <|act_sep|> a2 <|act_sep|> a3 <|chunk_eos|>
    input_ids = torch.tensor(
        [
            [4, 5, 6, 1, 10, 2, 11, 2, 12, 3],
            [4, 5, 6, 1, 13, 2, 14, 2, 15, 3],
        ]
    )
    labels = input_ids.clone()
    labels[:, :4] = -100  # prompt + chunk_bos are not targets
    labels[:, 7] = -100  # ignored separator position
    with torch.no_grad():
        base_hidden = mtp.extract_base_hidden_states(model, input_ids, detach=True)

    result = mtp.mtp_chunk_loss(stack, base_hidden, input_ids, labels=labels)
    sequence_length = input_ids.shape[1]
    assert len(result.per_layer) == 3
    assert len(result.valid_counts) == 3
    for depth in (1, 2, 3):
        valid_len = sequence_length - depth - 1
        targets = labels[:, depth + 1 : depth + 1 + valid_len]
        assert result.valid_counts[depth - 1] == int((targets != -100).sum())
    assert torch.isfinite(result.loss)
    assert all(torch.isfinite(layer_loss) for layer_loss in result.per_layer)
    unpacked_loss, unpacked_layers = result
    assert unpacked_loss is result.loss
    assert unpacked_layers is result.per_layer
    assert result.mean is result.loss

    # Depth 1 manual comparison against explicitly aligned shifted inputs.
    valid_len = sequence_length - 2
    layer0 = stack.mtp_layers[0]
    prev = base_hidden[:, :valid_len]
    next_ids = input_ids[:, 1 : 1 + valid_len]
    with torch.no_grad():
        out = layer0(
            prev,
            next_ids,
            embed_tokens=stack.embed_tokens,
            lm_head=stack.lm_head,
        )
        targets = labels[:, 2 : 2 + valid_len]
        mask = targets != -100
        manual = torch.nn.functional.cross_entropy(out.logits[mask], targets[mask])
    assert torch.allclose(result.per_layer[0], manual)
    # Default labels are input_ids (next-token alignment).
    default_result = mtp.mtp_chunk_loss(stack, base_hidden, input_ids)
    explicit_result = mtp.mtp_chunk_loss(stack, base_hidden, input_ids, labels=input_ids)
    assert torch.allclose(default_result.loss, explicit_result.loss)

    # Truncated targets near sequence end are skipped; a short sequence yields
    # finite losses with zero valid positions for too-deep layers.
    short_ids = input_ids[:, :4]
    short_labels = short_ids.clone()
    short_labels[:, :1] = -100
    with torch.no_grad():
        short_hidden = mtp.extract_base_hidden_states(model, short_ids, detach=True)
    short_result = mtp.mtp_chunk_loss(stack, short_hidden, short_ids, labels=short_labels)
    assert len(short_result.per_layer) == 3
    assert short_result.valid_counts == [4, 2, 0]
    assert torch.isfinite(short_result.loss)
    assert float(short_result.per_layer[2].detach()) == 0.0

    # All ignored labels produce a finite (differentiable) zero.
    all_ignored = torch.full_like(input_ids, -100)
    ignored_result = mtp.mtp_chunk_loss(stack, base_hidden, input_ids, labels=all_ignored)
    assert ignored_result.valid_counts == [0, 0, 0]
    assert torch.isfinite(ignored_result.loss)
    assert float(ignored_result.loss.detach()) == 0.0
    assert ignored_result.loss.requires_grad
    assert torch.isfinite(ignored_result.per_layer[0])
    assert float(ignored_result.per_layer[0].detach()) == 0.0


def test_tiny_qwen3_5_real_integration():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    except ImportError:
        pytest.skip("installed transformers has no Qwen3_5 model")

    from training import mtp_stages as mtp

    torch.manual_seed(5)
    config = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        layer_types=[
            "full_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
        ],
    )
    model = Qwen3_5ForCausalLM(config)
    layers = mtp.find_decoder_layers(model)
    assert len(layers) == 4
    # Last physical Qwen3_5 layer is Gated DeltaNet; last full attention is index 2.
    assert mtp.find_last_full_attention_layer(model) is layers[2]
    assert mtp.find_embed_tokens(model) is model.model.embed_tokens
    assert mtp.find_lm_head(model) is model.lm_head
    assert mtp.find_final_norm(model) is model.model.norm
    assert mtp.find_rotary_emb(model) is model.model.rotary_emb

    input_ids = torch.randint(0, 64, (2, 8))
    context = mtp.extract_base_mtp_context(model, input_ids, detach=True)
    assert context.hidden_states.shape == (2, 8, 32)
    assert context.position_embeddings is not None
    assert context.rope_position_ids is not None
    assert context.decoder_layer_index == 2

    stack = mtp.MTPStack.from_base(model, num_layers=2)
    assert stack.hidden_size == 32
    assert stack.num_heads == 4
    assert stack.head_dim == 8
    assert stack.base_decoder_layer_index == 2
    stages = mtp.staged_mtp_schedule(2)
    mtp.run_mtp_stage(stack, stages[0])

    model.zero_grad(set_to_none=True)
    stack.zero_grad(set_to_none=True)
    result = mtp.mtp_chunk_loss(
        stack,
        context.hidden_states,
        input_ids,
        labels=input_ids,
        position_ids=context.position_ids,
        position_embeddings=context.position_embeddings,
    )
    assert torch.isfinite(result.loss)
    assert len(result.per_layer) == 2
    result.per_layer[0].backward()
    assert all(p.grad is None for p in model.parameters())
    assert stack.mtp_layers[0].eh_proj.weight.grad is not None
    assert stack.mtp_layers[0].decoder.self_attn.q_proj.weight.grad is not None
    assert all(p.grad is None for p in stack.mtp_layers[1].parameters())

    # Rotary-computed path matches slicing the captured position embeddings.
    result_rope = mtp.mtp_chunk_loss(
        stack,
        context.hidden_states,
        input_ids,
        labels=input_ids,
        position_ids=context.position_ids,
        rotary_emb=context.rotary_emb,
        rope_position_ids=context.rope_position_ids,
    )
    assert torch.allclose(result.loss.detach(), result_rope.loss.detach(), atol=1e-5)

    step = mtp.run_mtp_step_from_base(model, stack, input_ids, layer_index=0)
    assert step.logits.shape == (2, 6, 64)
    assert step.hidden_states.shape == (2, 6, 32)

    mtp.run_mtp_stage(stack, stages[1])
    for key, tensor in stack.mtp_layers[1].state_dict().items():
        assert torch.equal(tensor, stack.mtp_layers[0].state_dict()[key]), key
    assert all(p.requires_grad for p in stack.mtp_layers[1].parameters())
    assert all(not p.requires_grad for p in stack.mtp_layers[0].parameters())
