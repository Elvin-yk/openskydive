"""CPU-only tests for Qwen4-35B-A3B training architecture adaptation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from training import train_omni_v2 as trainer
from training.qwen4_arch import (
    QWEN4_FACTS,
    QWEN4_LANGUAGE_LORA_PATTERN,
    is_qwen4_config,
    qwen4_chat_template_kwargs,
    qwen4_expected_lora_counts,
    qwen4_expert_lora_options,
    qwen4_full_gdn_lora_targets,
    qwen4_layer_types,
    qwen4_lora_coverage,
    qwen4_lora_parameter_count,
    qwen4_lora_targets,
    qwen4_model_metadata,
    qwen4_mtp_audit_from_dir,
    qwen4_mtp_layer_count,
    qwen4_mtp_weight_audit,
    qwen4_ple_layer_indices,
    qwen4_sparse_attention_layer_indices,
    validate_qwen4_lora_coverage,
)


def _tiny_qwen4_config(num_layers: int = 8):
    transformers = pytest.importorskip("transformers")
    Qwen4MoeConfig = getattr(transformers, "Qwen4MoeConfig", None)
    if Qwen4MoeConfig is None:
        pytest.skip("Installed transformers does not provide Qwen4MoeConfig")

    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * (
        num_layers // 4
    )
    return Qwen4MoeConfig(
        text_config=dict(
            vocab_size=1024,
            hidden_size=32,
            num_hidden_layers=len(layer_types),
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=4,
            num_experts_per_tok=2,
            hc_count=2,
            hc_lowrank=8,
            ple_layer_ids=[1],
            ngram_size=2,
            ngram_vocab_size_base=64,
            make_ngram_vocab_size_divisible_by=8,
            split_ngram_parts=4,
            indexer_n_heads=1,
            indexer_kv_heads=1,
            indexer_head_dim=32,
            indexer_budget=8,
            indexer_compress_ratio=2,
            max_position_embeddings=128,
            layer_types=layer_types,
            output_gate_type="sigmoid",
            eos_token_id=10,
            bos_token_id=10,
            num_mtp_layers=1,
            mtp_layer_types=["indexed_attention"],
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            patch_size=16,
            spatial_merge_size=2,
            out_hidden_size=32,
        ),
        image_token_id=500,
        video_token_id=501,
        vision_start_token_id=502,
        vision_end_token_id=503,
    )


def _tiny_qwen4_model():
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    Qwen4MoeForConditionalGeneration = getattr(transformers, "Qwen4MoeForConditionalGeneration", None)
    if Qwen4MoeForConditionalGeneration is None:
        pytest.skip("Installed transformers does not provide Qwen4MoeForConditionalGeneration")

    cfg = _tiny_qwen4_config()
    return cfg, Qwen4MoeForConditionalGeneration(cfg)


def test_family_detection_resolution_and_metadata():
    cfg = _tiny_qwen4_config()
    assert is_qwen4_config(cfg)
    assert is_qwen4_config({"model_type": "qwen4_moe"})
    assert is_qwen4_config({"model_type": "unknown", "text_config": {"model_type": "qwen4_moe_text"}})
    assert not is_qwen4_config({"model_type": "qwen3_5_moe"})
    assert trainer.detect_model_family(cfg) == "qwen4"
    model_cls, processor_cls, processor_name = trainer.resolve_model_classes("qwen4")
    assert model_cls is not None and processor_name == "AutoProcessor"
    assert processor_cls is not None

    assert sum(t in {"full_attention", "indexed_attention"} for t in qwen4_layer_types(cfg)) == 2
    assert qwen4_sparse_attention_layer_indices(cfg) == [3, 7]
    assert qwen4_mtp_layer_count(cfg) == 1
    meta = qwen4_model_metadata(cfg)
    assert meta["architecture"] == "Qwen4MoeForConditionalGeneration"
    assert meta["sparse_attention_layer_indices"] == [3, 7]
    assert meta["requires_trust_remote_code"] is True
    assert qwen4_ple_layer_indices(cfg) == [0]  # test config uses one-indexed [1]
    assert qwen4_ple_layer_indices({"text_config": {"ple_layer_ids": [2]}}) == [1]
    kwargs = qwen4_chat_template_kwargs()
    assert kwargs["reasoning_effort"] == "off"
    assert kwargs["preserve_thinking"] is False
    assert kwargs["enable_thinking"] is False


def test_lora_targets_cover_qwen4_projections_and_exclude_frozen_modules():
    import re

    cfg, model = _tiny_qwen4_model()
    targets = qwen4_lora_targets()
    pattern = targets["target_modules"]
    assert pattern == QWEN4_LANGUAGE_LORA_PATTERN

    names = [name for name, _ in model.named_modules()]
    matched = [name for name in names if re.fullmatch(pattern, name)]
    assert len(matched) == 50  # 6 linear x3 + 2 sparse x4 + 8 shared x3
    for name in matched:
        assert any(
            k in name
            for k in (
                "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
            )
        )
    for frozen in (
        "self_attn.indexer.index_qk_proj",
        "mlp.gate.weight",
        "mlp.shared_expert_gate",
        "attn_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.block_inject_weight",
        "ple.key_proj",
        "ple.ple_embedding.ngram_embedding.shard_0",
        "visual.blocks.0.attn.qkv",
        "visual.blocks.0.mlp.linear_fc1",
        "lm_head",
    ):
        assert not any(frozen in name and re.fullmatch(pattern, name) for name in names), frozen

    with pytest.raises(ValueError, match="vision"):
        qwen4_lora_targets("vision")
    # Opt-in Stage-2c helpers: full-GDN adds in_proj_a/b; experts target fused params.
    import re as _re

    full = qwen4_full_gdn_lora_targets()["target_modules"]
    assert _re.fullmatch(full, "model.language_model.layers.0.linear_attn.in_proj_a")
    assert _re.fullmatch(full, "model.language_model.layers.0.linear_attn.in_proj_b")
    assert not _re.fullmatch(full, "model.language_model.layers.3.self_attn.indexer.index_qk_proj")
    assert qwen4_expert_lora_options() == {"target_parameters": ["gate_up_proj", "down_proj"]}


def test_lora_coverage_validation_and_parameter_count():
    cfg, model = _tiny_qwen4_model()
    coverage = validate_qwen4_lora_coverage(model, cfg)
    expected = qwen4_expected_lora_counts(cfg)
    assert coverage["complete"] is True
    assert coverage["counts"] == {
        "delta_net": 18, "sparse_attention": 8, "shared_expert": 24, "total": 50
    }
    assert coverage["counts"]["total"] == expected["total"]
    assert coverage["layers"]["sparse_attention"] == ["3", "7"]
    assert coverage["projections"]["sparse_attention"] == ["k_proj", "o_proj", "q_proj", "v_proj"]

    estimate = qwen4_lora_parameter_count(model, 4)
    assert estimate > 0
    # Break one target: validation must fail closed.
    import torch

    model.model.language_model.layers[0].linear_attn.in_proj_qkv = torch.nn.Identity()
    broken = qwen4_lora_coverage(model, cfg)
    assert broken["complete"] is False
    with pytest.raises(RuntimeError, match="coverage incomplete"):
        validate_qwen4_lora_coverage(model, cfg)


def test_peft_wraps_only_qwen4_language_targets_and_trains():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    cfg, base = _tiny_qwen4_model()
    expected = qwen4_lora_parameter_count(base, 4)
    targets = qwen4_lora_targets()
    wrapped = peft.get_peft_model(
        base,
        peft.LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            **targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = [(n, p) for n, p in wrapped.named_parameters() if p.requires_grad]
    assert sum(p.numel() for _, p in trainable) == expected
    allowed = (
        ".linear_attn.in_proj_qkv.", ".linear_attn.in_proj_z.", ".linear_attn.out_proj.",
        ".self_attn.q_proj.", ".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.o_proj.",
        ".mlp.shared_expert.gate_proj.", ".mlp.shared_expert.up_proj.", ".mlp.shared_expert.down_proj.",
    )
    assert all(any(marker in n for marker in allowed) for n, _ in trainable)
    assert not any("indexer" in n or "experts" in n or "ple" in n or "visual" in n for n, _ in trainable)

    ids = torch.randint(0, 1000, (1, 12))
    out = wrapped(input_ids=ids, labels=ids)
    assert out.logits.shape == (1, 12, 1024)
    out.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in trainable)


def test_model_bundle_encode_uses_qwen4_off_thinking_template_kwargs(tmp_path):
    torch = pytest.importorskip("torch")
    from PIL import Image

    image_path = tmp_path / "screen.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(image_path)

    captured: dict = {}

    class FakeProcessor:
        def apply_chat_template(self, messages, **kwargs):
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return {
                "input_ids": torch.tensor([[11, 12, 13]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                "pixel_values": torch.ones((1, 3)),
            }

    tokenizer = trainer.MockTokenizer()
    bundle = trainer.ModelBundle(
        model=torch.nn.Identity(),
        processor=FakeProcessor(),
        tokenizer=tokenizer,
        output_format="compact",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config=_tiny_qwen4_config(),
        hidden_size=32,
        is_mock=False,
        model_family="qwen4",
    )
    record = {
        "id": "qwen4-encode",
        "task": "Click OK",
        "image": "screen.png",
        "screen_size": [1280, 800],
        "history": [],
        "target": {"action": {"type": "click", "x": 500, "y": 500}, "compact": "click 500 500"},
        "target_kind": "single",
        "chunk_len": 1,
        "compact_v2": "click 500 500",
        "coord_space": "norm1000",
    }
    enc = bundle.encode_record(
        record, image_root=tmp_path, add_generation_prompt=True, include_target=True
    )
    assert captured["kwargs"]["reasoning_effort"] == "off"
    assert captured["kwargs"]["preserve_thinking"] is False
    assert captured["kwargs"]["enable_thinking"] is False
    assert captured["kwargs"]["add_generation_prompt"] is True
    user_content = captured["messages"][0]["content"]
    assert user_content[0]["type"] == "image" and user_content[0]["image"].endswith("screen.png")
    assert user_content[1]["type"] == "text"
    assert enc["input_ids"].shape[0] == 1
    assert enc["labels"].shape == enc["input_ids"].shape
    assert int((enc["labels"] != -100).sum()) > 0


def test_qwen4_confidence_hidden_capture_finds_lm_head_and_norm():
    torch = pytest.importorskip("torch")
    cfg, model = _tiny_qwen4_model()
    from training.mtp_stages import find_final_norm, find_lm_head

    assert find_final_norm(model) is not None
    assert find_lm_head(model) is not None
    bundle = trainer.ModelBundle(
        model=model,
        processor=SimpleNamespace(),
        tokenizer=trainer.MockTokenizer(),
        output_format="compact",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config=cfg,
        hidden_size=32,
        is_mock=False,
        model_family="qwen4",
    )
    captured: list = []
    handles = bundle._register_hidden_capture(captured)
    model.eval()
    with torch.no_grad():
        model(input_ids=torch.randint(0, 1000, (1, 10)))
    for handle in handles:
        handle.remove()
    assert captured and captured[-1].shape[-1] == 32


def test_qwen4_mtp_weight_audit_and_index_reader(tmp_path):
    keys = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.mlp.experts.0.gate_proj.weight",
    ]
    cfg = _tiny_qwen4_config()
    audit = qwen4_mtp_weight_audit(keys, cfg)
    assert audit["has_pretrained_mtp_weights"] is True
    assert audit["mtp_layers_detected"] == 1
    assert audit["mtp_key_count"] == 7
    assert audit["declared_mtp_layers"] == 1
    assert audit["hf_loader_ignores_mtp"] is True
    assert audit["sglang_speculative_supported"] is True
    assert audit["policy"].startswith("reuse_pretrained_qwen4_mtp1")
    assert audit["mtp_prefix_counts"]["mtp.layers"] == 2

    index = {"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in keys}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    audit2 = qwen4_mtp_audit_from_dir(tmp_path, cfg)
    assert audit2["mtp_key_count"] == 7
    assert QWEN4_FACTS["architecture"] == "Qwen4MoeForConditionalGeneration"
