"""Staged MTP layer construction for TLive-Omni-9B post-training.

Facts about the base model (2026-12-22 audit):

* ``TLive-Omni-9B`` declares ``mtp_num_hidden_layers = 1`` in ``config.json``.
* Its 1,285 weight-index keys contain no ``mtp`` or ``nextn`` parameters.

There is therefore no reusable pretrained MTP layer to copy from the base
checkpoint.  After post-training the main model, build MTP layers with a
freeze -> copy -> fine-tune sequence:

1. Freeze all base parameters.
2. Copy/initialize MTP layer 1 from the post-trained base's final decoder
   layer (plus shared embedding/output head and MTP projection/norm) and
   fine-tune only MTP layer 1 on 3-action chunk targets.
3. Freeze MTP layer 1, clone it to create MTP layer 2, and fine-tune only
   MTP layer 2.
4. Repeat once more for a 3-layer MTP stack (MiMo parity); stop after layer 2
   if a 2-layer stack is configured.

This module keeps the schedule, pretrained-weight audit, and loss-weight
schedule testable without importing torch; torch helpers are imported lazily.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import re
from typing import Any

MIMO_MTP_SWITCH_TOKENS = 10_300_000_000_000  # 10.3T tokens
MIMO_MTP_EARLY_WEIGHT = 0.3
MIMO_MTP_LATE_WEIGHT = 0.1
DEFAULT_MTP_LAYERS = 3
MAX_MTP_LAYERS = 8

_MTP_WEIGHT_RE = re.compile(r"(?:^|[._-])(mtp|nextn|next_n|multi_token_prediction)(?:[._-]|$)", re.I)


@dataclass(frozen=True)
class MTPStage:
    """One freeze/copy/fine-tune stage in the staged MTP recipe."""

    index: int  # 1-based MTP layer being built
    name: str
    action: str  # "init_from_base" | "clone_previous" | "train"
    source: str
    target: str
    frozen_before: tuple[str, ...]
    trainable: tuple[str, ...]


def staged_mtp_schedule(total_layers: int = DEFAULT_MTP_LAYERS) -> list[MTPStage]:
    """Return the ordered freeze -> copy -> fine-tune stages.

    ``total_layers`` is the final number of MTP layers (2..8).  The first MTP
    layer is initialized from the post-trained base model's final decoder
    layer; each subsequent layer is cloned from the previous, newly frozen
    MTP layer.  At every stage only the current MTP layer is trainable.
    """
    if isinstance(total_layers, bool) or not isinstance(total_layers, int):
        raise TypeError("total_layers must be an integer")
    if not 2 <= total_layers <= MAX_MTP_LAYERS:
        raise ValueError(f"total_layers must be in 2..{MAX_MTP_LAYERS}")
    stages: list[MTPStage] = []
    for layer in range(1, total_layers + 1):
        frozen = ("base",) + tuple(f"mtp_layers.{i}" for i in range(layer - 1))
        target = f"mtp_layers.{layer - 1}"
        if layer == 1:
            stages.append(
                MTPStage(
                    index=layer,
                    name="mtp_freeze_base_init_1_finetune",
                    action="init_from_base",
                    source="base.decoder.layers[-1]",
                    target=target,
                    frozen_before=("base",),
                    trainable=(target,),
                )
            )
        else:
            stages.append(
                MTPStage(
                    index=layer,
                    name=f"mtp_freeze_clone_{layer}_finetune",
                    action="clone_previous",
                    source=f"mtp_layers.{layer - 2}",
                    target=target,
                    frozen_before=frozen,
                    trainable=(target,),
                )
            )
    return stages


def audit_pretrained_mtp(config: Mapping[str, Any] | None, weight_keys: Iterable[str]) -> dict[str, Any]:
    """Audit whether a checkpoint actually contains reusable pretrained MTP weights.

    A config declaration alone (for example ``mtp_num_hidden_layers = 1``) is
    not evidence that weights exist.  Only parameter keys matching MTP/nextn
    naming count as reusable pretrained MTP parameters.
    """
    cfg = dict(config or {})
    keys = [str(k) for k in weight_keys]
    declared: Any = None
    for name in (
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
        "num_mtp_layers",
        "mtp_layers",
    ):
        if name in cfg:
            declared = cfg[name]
            break
    matched = sorted(k for k in keys if _MTP_WEIGHT_RE.search(k))
    return {
        "declared_mtp_layers": declared,
        "weight_key_count": len(keys),
        "matched_mtp_keys": matched,
        "matched_mtp_key_count": len(matched),
        "has_pretrained_mtp_weights": bool(matched),
        "reusable_pretrained_mtp": bool(matched),
        "policy": (
            "reuse_named_mtp_weights"
            if matched
            else "no_pretrained_mtp_weights_freeze_base_copy_init_stage1_then_clone_finetune"
        ),
    }


def mtp_loss_weight(
    tokens_seen: int,
    *,
    switch_tokens: int = MIMO_MTP_SWITCH_TOKENS,
    early_weight: float = MIMO_MTP_EARLY_WEIGHT,
    late_weight: float = MIMO_MTP_LATE_WEIGHT,
) -> float:
    """MiMo-style MTP loss weight schedule (0.3 early, 0.1 after switch)."""
    if isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int) or tokens_seen < 0:
        raise ValueError("tokens_seen must be a non-negative integer")
    if isinstance(switch_tokens, bool) or not isinstance(switch_tokens, int) or switch_tokens < 0:
        raise ValueError("switch_tokens must be a non-negative integer")
    if early_weight < 0 or late_weight < 0:
        raise ValueError("MTP loss weights must be non-negative")
    return float(early_weight if tokens_seen < switch_tokens else late_weight)


def scaled_switch_tokens(total_tokens: int) -> int:
    """Scale MiMo's 10.3T switch point to our smaller post-training token budget.

    The switch occurs at half of the training budget when the budget is below
    10.3T tokens; larger budgets keep the original 10.3T switch point.
    """
    if isinstance(total_tokens, bool) or not isinstance(total_tokens, int) or total_tokens < 0:
        raise ValueError("total_tokens must be a non-negative integer")
    if total_tokens <= MIMO_MTP_SWITCH_TOKENS:
        return total_tokens // 2
    return MIMO_MTP_SWITCH_TOKENS


# --------------------------------------------------------------------- torch


def freeze_parameters(model: Any) -> int:
    """Freeze all parameters; returns the number of frozen parameters."""
    count = 0
    for param in model.parameters():
        param.requires_grad_(False)
        count += 1
    return count


def set_stage_trainable(model: Any, stage: MTPStage) -> int:
    """Freeze everything and enable gradients only for ``stage.trainable``.

    MTP layers must be registered in the model under names ``mtp_layers.0``,
    ``mtp_layers.1``, ... (for example a ``torch.nn.ModuleList`` attribute).
    Returns the number of trainable parameters.
    """
    if stage.action not in {"init_from_base", "clone_previous", "train"}:
        raise ValueError(f"unknown MTP stage action {stage.action!r}")
    freeze_parameters(model)
    trainable = 0
    prefixes = tuple(p + "." for p in stage.trainable)
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) or name == prefix[:-1] for prefix in prefixes):
            param.requires_grad_(True)
            trainable += param.numel()
    if trainable == 0:
        raise ValueError(f"MTP stage {stage.name!r} found no trainable parameters for {stage.trainable}")
    return trainable


def _resolve_module(model: Any, path: str) -> Any:
    modules = dict(model.named_modules())
    if path in modules:
        return modules[path]
    m = re.fullmatch(r"(.+)\[(-?\d+)\]", path)
    if m:
        parent = modules.get(m.group(1))
        if parent is not None:
            idx = int(m.group(2))
            try:
                n = len(parent)
            except TypeError:
                n = None
            if idx < 0 and n is not None:
                idx += n
            try:
                return parent[idx]
            except (IndexError, KeyError, TypeError):
                pass
    raise ValueError(f"MTP stage module {path!r} not found on model")


def clone_mtp_layers(model: Any, stage: MTPStage) -> None:
    """Copy the source layer weights into the target layer for a stage."""
    if stage.action not in {"init_from_base", "clone_previous"}:
        return
    import copy

    source = _resolve_module(model, stage.source)
    target = _resolve_module(model, stage.target)
    target.load_state_dict({k: v.detach().clone() for k, v in source.state_dict().items()})
    # Preserve any module-level scalar/structural attributes not part of state.
    for attr in ("hidden_size", "config", "num_heads", "head_dim"):
        if hasattr(source, attr) and not hasattr(target, attr):
            try:
                setattr(target, attr, copy.deepcopy(getattr(source, attr)))
            except Exception:  # noqa: BLE001
                pass


def run_mtp_stage(model: Any, stage: MTPStage) -> dict[str, Any]:
    """Apply one staged copy/freeze policy and return a telemetry record."""
    freeze_parameters(model)
    if stage.action == "init_from_base":
        clone_mtp_layers(model, stage)
    elif stage.action == "clone_previous":
        clone_mtp_layers(model, stage)
    trainable = set_stage_trainable(model, stage)
    return {
        "stage": stage.name,
        "index": stage.index,
        "action": stage.action,
        "source": stage.source,
        "target": stage.target,
        "trainable_params": trainable,
        "frozen_before": list(stage.frozen_before),
    }


__all__ = [
    "DEFAULT_MTP_LAYERS",
    "MAX_MTP_LAYERS",
    "MIMO_MTP_EARLY_WEIGHT",
    "MIMO_MTP_LATE_WEIGHT",
    "MIMO_MTP_SWITCH_TOKENS",
    "MTPStage",
    "audit_pretrained_mtp",
    "clone_mtp_layers",
    "freeze_parameters",
    "mtp_loss_weight",
    "run_mtp_stage",
    "scaled_switch_tokens",
    "set_stage_trainable",
    "staged_mtp_schedule",
]
