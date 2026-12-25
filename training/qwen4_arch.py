"""Qwen4-35B-A3B architecture and LoRA-target helpers for OpenSkydive training.

The training stack was originally built around Qwen2.5-Omni / TLive-Omni /
Qwen3.5 checkpoints.  Qwen4-35B-A3B adds three properties that need explicit
handling:

* ``model_type=qwen4_moe`` with 30 Gated DeltaNet layers and 10 Qwen Sparse
  Attention layers (``linear_attn.*`` / ``self_attn.*`` + ``indexer.*``).
* A 20B n-gram PLE embedding at a middle layer (``*.ple.*``), plus Gated
  Residual modules (``*.attn_hyper_connection`` / ``*.mlp_hyper_connection``).
* A pre-trained single-layer MTP head in the checkpoint (``mtp.*``), which the
  Hugging Face ``Qwen4MoeForConditionalGeneration`` loader intentionally
  ignores (``_keys_to_ignore_on_load_unexpected = [r"^mtp\\."]``).

This module keeps those decisions in one place so the trainer, tests, and
future MTP/CrossLink adapters agree on the exact module names and defaults.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

QWEN4_FAMILY = "qwen4"
QWEN4_MODEL_TYPE = "qwen4_moe"
QWEN4_TEXT_MODEL_TYPE = "qwen4_moe_text"
QWEN4_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"

# Default Qwen4-35B-A3B dimensions (used for planning / docs / fallbacks).
QWEN4_FACTS = {
    "repository": "Qwen/Qwen4-35B-A3B",
    "fp8_repository": "Qwen/Qwen4-35B-A3B-FP8",
    "architecture": QWEN4_ARCHITECTURE,
    "model_type": QWEN4_MODEL_TYPE,
    "text_layers": 40,
    "linear_attention_layers": 30,
    "sparse_attention_layers": 10,
    "hidden_size": 2048,
    "experts": 256,
    "experts_per_token": 8,
    "shared_experts": 1,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ngram_vocab_size_base": 10_000_000,
    "mtp_layers_pretrained": 1,
    "native_context": 1_048_576,
    "vision_layers": 27,
    "fp8_weight_gb": 60.16,
    "processor": "Qwen4VLProcessor",
    "tokenizer": "Qwen4Tokenizer",
    "requires_trust_remote_code": True,
    "serving_stack": "SGLang 1.0.1 (vLLM 0.35.0 fallback fails on Qwen4VLProcessor)",
}

#: LoRA targets for the default "Skill LoRA" (frozen strong spine):
#: 30 Gated DeltaNet layers (3 projections), 10 Qwen Sparse Attention layers
#: (4 projections), and the shared expert MLP of all 40 layers (3 projections).
#: Routed experts are fused 3-D parameters in Qwen4 and stay frozen by default;
#: indexer, router/gate, Gated Residual, PLE/ngram, embeddings and lm_head are
#: intentionally excluded.
QWEN4_LANGUAGE_LORA_PATTERN = (
    r"(?:^|.*\.)language_model\.layers\.\d+\.(?:"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)"
    r")$"
)

QWEN4_LORA_EXCLUDE_PATTERN = (
    r"(?:.*\.)?(?:visual|vision|vision_model|audio_tower|model\.visual)\..*"
)

#: Opt-in Stage-2c upgrade: include the two small Gated DeltaNet gate
#: projections (``in_proj_a`` / ``in_proj_b``).  Community recipes split on
#: this: Unsloth/TuFT default excludes them, Axolotl includes them; enabling it
#: changes adapter checkpoint geometry, so use a separate tag and A/B.
QWEN4_FULL_GDN_LORA_PATTERN = (
    r"(?:^|.*\.)language_model\.layers\.\d+\.(?:"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)"
    r")$"
)

#: Opt-in Stage-2c upgrade: Qwen4 routed experts are fused 3-D parameters
#: (``mlp.experts.gate_up_proj`` / ``down_proj``), not per-expert Linear
#: modules, so PEFT must target them via ``target_parameters``.  Keep them out
#: of the default recipe (community: frozen in attention-only recipes;
#: NeMo/Relax enable them only with more memory and careful merge validation).
QWEN4_EXPERT_LORA_TARGET_PARAMETERS = ("gate_up_proj", "down_proj")

_QWEN4_MARKERS = ("qwen4_moe", "qwen4moe", "qwen4-exp", "qwen4_exp")
_QWEN4_DELTA_SUBS = ("in_proj_qkv", "in_proj_z", "out_proj")
_QWEN4_SPARSE_SUBS = ("q_proj", "k_proj", "v_proj", "o_proj")
_QWEN4_SHARED_SUBS = ("gate_proj", "up_proj", "down_proj")


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def qwen4_text_config(config: Any) -> Any:
    """Return the nested text config (or the config itself for text-only objects)."""
    text = _cfg_get(config, "text_config", None)
    return text if text is not None else config


def is_qwen4_config(config: Any) -> bool:
    """Return True for Qwen4/Qwen4-MoE configs, config dicts, or family strings."""
    if config is None:
        return False
    if isinstance(config, str):
        return "qwen4" in config.strip().lower()
    model_type = str(_cfg_get(config, "model_type", "") or "").lower()
    archs = _cfg_get(config, "architectures", None) or []
    if isinstance(archs, str):
        archs = [archs]
    joined = " ".join([model_type, *[str(a) for a in archs]]).lower()
    if any(marker in joined for marker in _QWEN4_MARKERS) or "qwen4" in joined:
        return True
    text = _cfg_get(config, "text_config", None)
    if text is not None:
        t_type = str(_cfg_get(text, "model_type", "") or "").lower()
        if t_type in {QWEN4_TEXT_MODEL_TYPE, "qwen4_moe_text", "qwen4_exp_text"} or "qwen4" in t_type:
            return True
    return False


def qwen4_layer_types(config: Any) -> list[str]:
    """Return the 40-layer attention-type list (default: 3 linear + 1 full x10)."""
    text = qwen4_text_config(config)
    raw = _cfg_get(text, "layer_types", None)
    if isinstance(raw, (list, tuple)) and raw:
        return [str(x).lower() for x in raw]
    n = int(_cfg_get(text, "num_hidden_layers", 40) or 40)
    return [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(n)
    ]


def qwen4_sparse_attention_layer_indices(config: Any) -> list[int]:
    """0-based indices of Qwen Sparse Attention / full-attention layers."""
    return [
        i for i, layer_type in enumerate(qwen4_layer_types(config))
        if layer_type in {"full_attention", "indexed_attention", "sparse_attention"}
    ]


def qwen4_linear_attention_layer_indices(config: Any) -> list[int]:
    """0-based indices of Gated DeltaNet / linear-attention layers."""
    return [
        i for i, layer_type in enumerate(qwen4_layer_types(config))
        if layer_type in {"linear_attention", "linear", "gated_deltanet"}
    ]


def qwen4_ple_layer_indices(config: Any) -> list[int]:
    """0-based indices of layers carrying the PLE/Engram block.

    Qwen4 config stores 1-indexed ``ple_layer_ids`` (e.g. ``[2]``), while the
    weight keys are ``model.language_model.layers.<index>.ple.*`` (layer 1
    for the public 35B-A3B checkpoint).
    """
    text = qwen4_text_config(config)
    raw = _cfg_get(text, "ple_layer_ids", None) or []
    out: list[int] = []
    for value in raw:
        try:
            idx = int(value) - 1
        except (TypeError, ValueError):
            continue
        if idx >= 0:
            out.append(idx)
    return out


def qwen4_mtp_layer_count(config: Any) -> int:
    """Declared MTP layer count from Qwen4's top-level or text config."""
    text = qwen4_text_config(config)
    for source in (config, text):
        for key in ("num_mtp_layers", "mtp_num_hidden_layers"):
            value = _cfg_get(source, key, None)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
        mtp = _cfg_get(source, "mtp", None)
        if isinstance(mtp, Mapping):
            value = mtp.get("num_hidden_layers")
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
    return 0


def qwen4_chat_template_kwargs(
    *,
    reasoning_effort: str = "off",
    preserve_thinking: bool = False,
) -> dict[str, Any]:
    """Default processor/gateway template kwargs: non-thinking fast action mode.

    The official Qwen4 tokenizer/processor accepts ``reasoning_effort`` and
    ``preserve_thinking`` (and treats ``enable_thinking=false`` equivalently to
    ``reasoning_effort=off``).  Production OpenSkydive keeps hidden thinking off
    and trains the explicit ``think:`` compact prefix instead.
    """
    effort = str(reasoning_effort or "off").strip().lower()
    if effort not in {"off", "low", "high", "xhigh"}:
        raise ValueError(f"unsupported Qwen4 reasoning_effort {reasoning_effort!r}")
    kwargs: dict[str, Any] = {"reasoning_effort": effort, "preserve_thinking": bool(preserve_thinking)}
    if effort == "off":
        kwargs["enable_thinking"] = False
    return kwargs


def qwen4_lora_targets(mode: str = "none") -> dict[str, Any]:
    """Return PEFT LoRA options for Qwen4 Skill LoRA.

    Only ``mode="none"`` (language/action spine) is supported in v1: Qwen4's
    vision tower stays frozen.  Requesting vision tower LoRA fails closed so a
    stale ``--vision-lora`` flag cannot silently expand scope.
    """
    if mode != "none":
        raise ValueError(
            "Qwen4 Skill LoRA keeps the vision tower frozen; "
            f"tower LoRA mode {mode!r} is not supported for Qwen4"
        )
    return {
        "target_modules": QWEN4_LANGUAGE_LORA_PATTERN,
        "exclude_modules": QWEN4_LORA_EXCLUDE_PATTERN,
    }


def qwen4_full_gdn_lora_targets() -> dict[str, Any]:
    """Opt-in Stage-2c target set that also adapts ``in_proj_a/in_proj_b``."""
    return {
        "target_modules": QWEN4_FULL_GDN_LORA_PATTERN,
        "exclude_modules": QWEN4_LORA_EXCLUDE_PATTERN,
    }


def qwen4_expert_lora_options() -> dict[str, Any]:
    """Opt-in Stage-2c PEFT target_parameters for fused routed experts."""
    return {"target_parameters": list(QWEN4_EXPERT_LORA_TARGET_PARAMETERS)}


def qwen4_expected_lora_counts(config: Any) -> dict[str, int]:
    """Expected number of LoRA-target Linear modules for a Qwen4 config."""
    layer_types = qwen4_layer_types(config)
    n_linear = sum(1 for t in layer_types if t in {"linear_attention", "linear", "gated_deltanet"})
    n_sparse = sum(1 for t in layer_types if t in {"full_attention", "indexed_attention", "sparse_attention"})
    return {
        "delta_net": n_linear * len(_QWEN4_DELTA_SUBS),
        "sparse_attention": n_sparse * len(_QWEN4_SPARSE_SUBS),
        "shared_expert": len(layer_types) * len(_QWEN4_SHARED_SUBS),
        "total": n_linear * len(_QWEN4_DELTA_SUBS)
        + n_sparse * len(_QWEN4_SPARSE_SUBS)
        + len(layer_types) * len(_QWEN4_SHARED_SUBS),
        "delta_layers": n_linear,
        "sparse_layers": n_sparse,
        "total_layers": len(layer_types),
    }


def _categorize_qwen4_module(name: str) -> tuple[str, str] | None:
    """Return (category, projection) for a Qwen4 LoRA-target module name."""
    if re.fullmatch(QWEN4_LANGUAGE_LORA_PATTERN, name) is None:
        return None
    if ".linear_attn." in name:
        return "delta_net", name.rsplit(".", 1)[-1]
    if ".self_attn." in name:
        return "sparse_attention", name.rsplit(".", 1)[-1]
    if ".mlp.shared_expert." in name:
        return "shared_expert", name.rsplit(".", 1)[-1]
    return None


def qwen4_lora_coverage(model: Any, config: Any = None) -> dict[str, Any]:
    """Check that every expected Qwen4 projection was matched by the LoRA pattern.

    Works on plain ``nn.Module`` models (tiny unit-test models and the real
    ``Qwen4MoeForConditionalGeneration``) without importing torch/torch-PEFT.
    """
    cfg = config if config is not None else _cfg_get(model, "config", None)
    expected = qwen4_expected_lora_counts(cfg) if cfg is not None else {}
    matched: list[str] = []
    categories: Counter[str] = Counter()
    layers_by_cat: dict[str, set[str]] = {"delta_net": set(), "sparse_attention": set(), "shared_expert": set()}
    subs_by_cat: dict[str, set[str]] = {"delta_net": set(), "sparse_attention": set(), "shared_expert": set()}
    unexpected: list[str] = []
    modules = model.named_modules() if hasattr(model, "named_modules") else []
    for name, module in modules:
        if not name:
            continue
        cat = _categorize_qwen4_module(name)
        if cat is None:
            continue
        # Only Linear-like projections are LoRA targets (the regex already
        # restricts leaf names, this guards weird custom modules).
        if not (hasattr(module, "in_features") and hasattr(module, "out_features")):
            unexpected.append(name)
            continue
        category, projection = cat
        matched.append(name)
        categories[category] += 1
        subs_by_cat[category].add(projection)
        m = re.search(r"layers\.(\d+)\.", name)
        if m:
            layers_by_cat[category].add(m.group(1))
    counts = {k: int(categories.get(k, 0)) for k in ("delta_net", "sparse_attention", "shared_expert")}
    counts["total"] = len(matched)
    complete = False
    if expected:
        complete = (
            counts["delta_net"] == expected["delta_net"]
            and counts["sparse_attention"] == expected["sparse_attention"]
            and counts["shared_expert"] == expected["shared_expert"]
            and len(layers_by_cat["delta_net"]) == expected["delta_layers"]
            and len(layers_by_cat["sparse_attention"]) == expected["sparse_layers"]
            and subs_by_cat["delta_net"] == set(_QWEN4_DELTA_SUBS)
            and subs_by_cat["sparse_attention"] == set(_QWEN4_SPARSE_SUBS)
            and subs_by_cat["shared_expert"] == set(_QWEN4_SHARED_SUBS)
            and not unexpected
        )
    return {
        "complete": bool(complete),
        "counts": counts,
        "expected": expected,
        "matched_modules": sorted(matched),
        "unexpected": sorted(unexpected),
        "layers": {k: sorted(v, key=int) for k, v in layers_by_cat.items()},
        "projections": {k: sorted(v) for k, v in subs_by_cat.items()},
    }


def validate_qwen4_lora_coverage(model: Any, config: Any = None) -> dict[str, Any]:
    """Raise a fail-closed error unless Qwen4 LoRA coverage is complete."""
    report = qwen4_lora_coverage(model, config=config)
    if not report["complete"]:
        expected = report.get("expected") or {}
        raise RuntimeError(
            "Qwen4 LoRA target coverage incomplete: "
            f"counts={report['counts']} expected={expected} "
            f"unexpected={report['unexpected'][:6]}"
        )
    return report


def qwen4_lora_parameter_count(model: Any, r: int) -> int:
    """Exact number of LoRA parameters (A+B, no bias) for the default targets."""
    if isinstance(r, bool) or not isinstance(r, int) or r <= 0:
        raise ValueError("LoRA rank r must be a positive integer")
    total = 0
    for name, module in model.named_modules():
        if not name or _categorize_qwen4_module(name) is None:
            continue
        if not (hasattr(module, "in_features") and hasattr(module, "out_features")):
            continue
        total += int(r) * (int(module.in_features) + int(module.out_features))
    return total


def qwen4_model_metadata(config: Any = None) -> dict[str, Any]:
    """Serializable model metadata for checkpoints, health, and model cards."""
    meta = dict(QWEN4_FACTS)
    if config is not None:
        text = qwen4_text_config(config)
        meta.update(
            {
                "text_layers": int(_cfg_get(text, "num_hidden_layers", meta["text_layers"]) or meta["text_layers"]),
                "hidden_size": int(_cfg_get(text, "hidden_size", meta["hidden_size"]) or meta["hidden_size"]),
                "experts": int(_cfg_get(text, "num_experts", meta["experts"]) or meta["experts"]),
                "experts_per_token": int(_cfg_get(text, "num_experts_per_tok", meta["experts_per_token"]) or meta["experts_per_token"]),
                "hc_count": int(_cfg_get(text, "hc_count", meta["hc_count"]) or meta["hc_count"]),
                "hc_lowrank": int(_cfg_get(text, "hc_lowrank", meta["hc_lowrank"]) or meta["hc_lowrank"]),
                "native_context": int(_cfg_get(text, "max_position_embeddings", meta["native_context"]) or meta["native_context"]),
                "mtp_layers_pretrained": qwen4_mtp_layer_count(config),
                "sparse_attention_layer_indices": qwen4_sparse_attention_layer_indices(config),
                "linear_attention_layers": len(qwen4_linear_attention_layer_indices(config)),
                "sparse_attention_layers": len(qwen4_sparse_attention_layer_indices(config)),
            }
        )
    return meta


def qwen4_mtp_weight_audit(
    weight_keys: Iterable[str],
    config: Any = None,
    *,
    explicit_mtp_layers: int | None = None,
) -> dict[str, Any]:
    """Audit Qwen4's ``mtp.*`` checkpoint weights and HF-loader implications.

    Hugging Face ``Qwen4MoeForConditionalGeneration`` ignores ``^mtp\\.`` keys
    by design; SGLang can execute the single pre-trained MTP layer with
    ``--speculative-algorithm NEXTN``.  Training code must not assume the HF
    model's ``forward`` exposes those weights automatically.
    """
    keys = [str(k) for k in weight_keys]
    mtp_keys = [k for k in keys if k.startswith("mtp.") or ".mtp." in k]
    prefix_counts = Counter()
    for key in mtp_keys:
        parts = key.split(".")
        prefix_counts[".".join(parts[:2])] += 1
    layer_indices: set[int] = set()
    for key in mtp_keys:
        m = re.search(r"(?:^|\.)mtp\.layers\.(\d+)\.", key)
        if m:
            layer_indices.add(int(m.group(1)))
    declared = qwen4_mtp_layer_count(config) if config is not None else None
    if explicit_mtp_layers is not None:
        layers_detected = int(explicit_mtp_layers)
    else:
        layers_detected = len(layer_indices) if layer_indices else (1 if mtp_keys else 0)
    return {
        "schema": "openskydive.qwen4_mtp_audit.v1",
        "declared_mtp_layers": declared,
        "weight_key_count": len(keys),
        "mtp_key_count": len(mtp_keys),
        "mtp_layer_indices": sorted(layer_indices),
        "mtp_layers_detected": int(layers_detected),
        "mtp_prefix_counts": dict(sorted(prefix_counts.items())),
        "has_pretrained_mtp_weights": bool(mtp_keys),
        "hf_loader_ignores_mtp": True,
        "sglang_speculative_supported": bool(mtp_keys),
        "training_requirement": "custom_qwen4_mtp_adapter_or_sglang_draft",
        "policy": (
            "reuse_pretrained_qwen4_mtp1_via_custom_adapter_or_sglang"
            if mtp_keys
            else "no_pretrained_mtp_copy_last_sparse_layer_fallback"
        ),
    }


def load_weight_index_keys(model_dir: str | Path) -> list[str]:
    """Read safetensors weight-map keys from a local Hugging Face model dir."""
    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        single = root / "model.safetensors"
        if not single.exists():
            return []
        try:  # optional dependency; tests may pass keys directly
            from safetensors import safe_open  # type: ignore

            with safe_open(str(single), framework="pt") as fh:
                return list(fh.keys())
        except Exception:
            return []
    data = json.loads(index.read_text(encoding="utf-8"))
    weight_map = data.get("weight_map")
    return list(weight_map.keys()) if isinstance(weight_map, Mapping) else []


def qwen4_mtp_audit_from_dir(model_dir: str | Path, config: Any = None) -> dict[str, Any]:
    """Convenience wrapper around :func:`qwen4_mtp_weight_audit`."""
    return qwen4_mtp_weight_audit(load_weight_index_keys(model_dir), config=config)
