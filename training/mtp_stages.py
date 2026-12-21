"""Staged MTP layer construction for TLive-Omni-9B post-training.

Facts about the base model (2026-12-22 audit):

* ``TLive-Omni-9B`` declares ``mtp_num_hidden_layers = 1`` in ``config.json``.
* Its 1,285 weight-index keys contain no ``mtp`` or ``nextn`` parameters.

There is therefore no reusable pretrained MTP layer to copy from the base
checkpoint.  After post-training the main model, build MTP layers with a
freeze -> copy -> fine-tune sequence:

1. Freeze all base parameters.
2. Copy/initialize MTP layer 1 from the post-trained base's final
   FULL-ATTENTION decoder layer (a layer with ``self_attn``, not a
   Gated-DeltaNet/``linear_attn`` layer) plus the MTP projection/norms and
   shared embedding/output head, then fine-tune only MTP layer 1 on 3-action
   chunk targets.
3. Freeze MTP layer 1, clone it to create MTP layer 2, and fine-tune only MTP
   layer 2.
4. Repeat once more for a 3-layer MTP stack (MiMo parity); stop after layer 2
   if a 2-layer stack is configured.

Indexing convention (MiMo / DeepSeek / Qwen3.5 MTP style)
---------------------------------------------------------
Let the token sequence be ``x_0 .. x_{T-1}`` and let ``h_t^(0)`` be the base
decoder hidden state at position ``t`` *before* the base final norm.  MTP
layer ``k`` (1-based) consumes the previous hidden state ``h_t^(k-1)`` and the
embedding of token ``x_{t+k}`` and predicts token ``x_{t+1+k}``::

    k=1: h_t^(0) + emb(x_{t+1}) -> decoder -> final norm -> lm_head -> x_{t+2}
    k=2: h_t^(1) + emb(x_{t+2}) -> decoder -> final norm -> lm_head -> x_{t+3}
    k=3: h_t^(2) + emb(x_{t+3}) -> decoder -> final norm -> lm_head -> x_{t+4}

Inside a layer the fusion is::

    [RMSNorm_h(h), RMSNorm_e(emb(x))] -> eh_proj(2d -> d) -> cloned decoder
    block -> final norm -> shared lm_head

``StagedMTPModule.forward`` expects *already aligned* shifted inputs: callers
pass ``prev_hidden`` and ``next_token_ids_or_embeddings`` of the same sequence
length.  ``mtp_chunk_loss`` performs the per-depth slicing for full sequences,
evaluating MTP depth ``k`` on ``T - k - 1`` positions with a target
(``t = 0 .. T - k - 2``), with layer 1 consuming ``input_ids[:, 1:-1]`` and
scoring against labels at ``input_ids[:, 2:]``.

The module is importable without PyTorch: the schedule, audit, and weight
helpers are pure Python, and torch-backed classes/functions raise a clear
ImportError only when PyTorch is unavailable.
"""

from __future__ import annotations

import copy
import inspect
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

try:  # Torch is optional so pure-Python helpers stay importable everywhere.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover - depends on the interpreter environment
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

MIMO_MTP_SWITCH_TOKENS = 10_300_000_000_000  # 10.3T tokens
MIMO_MTP_EARLY_WEIGHT = 0.3
MIMO_MTP_LATE_WEIGHT = 0.1
DEFAULT_MTP_LAYERS = 3
MAX_MTP_LAYERS = 8

_MTP_WEIGHT_RE = re.compile(r"(?:^|[._-])(mtp|nextn|next_n|multi_token_prediction)(?:[._-]|$)", re.I)
_MTP_LAYER_INDEX_RE = re.compile(r"mtp_layers\[?\.?(\d+)\]?")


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
    layer is initialized from the post-trained base model's last full-attention
    decoder layer; each subsequent layer is cloned from the previous, newly
    frozen MTP layer.  At every stage only the current MTP layer is trainable.

    ``source`` keeps the historical descriptor for compatibility; when applied
    to an ``MTPStack``, ``init_from_base`` resolves the actual source through
    :func:`find_last_full_attention_layer`.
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


def _require_torch() -> Any:
    if torch is None or nn is None:
        raise ImportError("training.mtp_stages PyTorch helpers require PyTorch")
    return torch


@dataclass
class MTPOutput:
    """Result of one aligned MTP layer forward pass.

    ``hidden_states`` is the decoder-block output before the MTP final norm.
    It is the recurrent state passed to the next MTP depth (mirroring the
    base model's pre-final-norm hidden state).  ``normalized_hidden_states``
    is the final-norm output fed to the shared ``lm_head`` to produce
    ``logits``.  Unpacking yields ``(logits, hidden_states)``.
    """

    logits: Any
    hidden_states: Any
    normalized_hidden_states: Any
    layer_index: int = 1

    def __iter__(self):
        yield self.logits
        yield self.hidden_states

    def __getitem__(self, index: int) -> Any:
        return (self.logits, self.hidden_states)[index]


@dataclass
class MTPChunkLoss:
    """Teacher-forced chunk loss returned by :func:`mtp_chunk_loss`.

    ``loss`` is the mean of per-layer losses that have at least one valid
    target (or a differentiable zero when every target is ignored/truncated).
    ``per_layer`` has one scalar loss per MTP depth (length == stack depth).
    Iterating/unpacking yields ``(loss, per_layer)`` for convenience.
    """

    loss: Any
    per_layer: list[Any]
    valid_counts: list[int] = field(default_factory=list)

    @property
    def mean(self) -> Any:
        return self.loss

    @property
    def layer_losses(self) -> list[Any]:
        return self.per_layer

    @property
    def per_layer_losses(self) -> list[Any]:
        return self.per_layer

    def __iter__(self):
        yield self.loss
        yield self.per_layer

    def __getitem__(self, index: int) -> Any:
        return (self.loss, self.per_layer)[index]


@dataclass
class BaseMTPContext:
    """Pre-final-norm base hidden states and shared references for MTP."""

    hidden_states: Any
    embed_tokens: Any = None
    lm_head: Any = None
    final_norm: Any = None
    config: Any = None
    position_embeddings: Any = None
    position_ids: Any = None
    rope_position_ids: Any = None
    rotary_emb: Any = None
    attention_mask: Any = None
    decoder_layers_path: str | None = None
    decoder_layer_index: int | None = None


if torch is not None and nn is not None:

    class MTPRMSNorm(nn.Module):
        """Learnable RMSNorm used for MTP embedding/hidden fusion."""

        def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.eps = float(eps)
            self.variance_epsilon = self.eps  # compatibility with Qwen-style norms
            self.weight = nn.Parameter(torch.ones(self.hidden_size))

        def forward(self, hidden_states: Any) -> Any:
            dtype = hidden_states.dtype
            x = hidden_states.float()
            normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            out = normed * self.weight.float()
            return out.to(dtype)

        def extra_repr(self) -> str:
            return f"{self.hidden_size}, eps={self.eps}"

    class StagedMTPModule(nn.Module):
        """One MTP depth: fusion projection + cloned decoder block + final norm.

        Parameters are owned by this module.  The shared token embedding and
        ``lm_head`` are intentionally *not* registered as submodules here;
        callers pass them to :meth:`forward` (or use :class:`MTPStack`, which
        holds non-registered references to them).
        """

        def __init__(
            self,
            decoder_layer: Any,
            hidden_size: int | None = None,
            *,
            final_norm: Any = None,
            config: Any = None,
            eps: float | None = None,
            layer_index: int = 1,
        ) -> None:
            super().__init__()
            if decoder_layer is None:
                raise ValueError("decoder_layer is required")
            cfg = config if config is not None else getattr(decoder_layer, "config", None)
            hidden_size = _infer_hidden_size_from_layer(decoder_layer, hidden_size=hidden_size, config=cfg)
            if eps is None:
                eps = _extract_rms_norm_eps(cfg, default=1e-6)
            self.hidden_size = int(hidden_size)
            self.eps = float(eps)
            self.layer_index = int(layer_index)
            if cfg is not None:
                object.__setattr__(self, "config", cfg)
            num_heads, head_dim = _extract_attention_dims(cfg)
            if num_heads is not None:
                self.num_heads = int(num_heads)
            if head_dim is not None:
                self.head_dim = int(head_dim)

            self.hnorm = MTPRMSNorm(hidden_size, eps=eps)
            self.enorm = MTPRMSNorm(hidden_size, eps=eps)
            self.eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            self.decoder = copy.deepcopy(decoder_layer)
            if final_norm is not None:
                self.norm = copy.deepcopy(final_norm)
            else:
                self.norm = MTPRMSNorm(hidden_size, eps=eps)

            ref = next((p for p in self.decoder.parameters() if p.is_floating_point()), None)
            if ref is not None:
                self.hnorm.to(device=ref.device, dtype=ref.dtype)
                self.enorm.to(device=ref.device, dtype=ref.dtype)
                self.eh_proj.to(device=ref.device, dtype=ref.dtype)
                self.norm.to(device=ref.device, dtype=ref.dtype)

        @property
        def decoder_layer(self) -> Any:
            """Alias for the cloned decoder block (``self.decoder``)."""
            return self.decoder

        @property
        def final_norm(self) -> Any:
            """Alias for the final norm (``self.norm``)."""
            return self.norm

        def forward(
            self,
            prev_hidden: Any,
            next_token_ids_or_embeddings: Any,
            *,
            embed_tokens: Any = None,
            lm_head: Any = None,
            position_ids: Any = None,
            attention_mask: Any = None,
            **kwargs: Any,
        ) -> MTPOutput:
            """Run one MTP depth on aligned inputs.

            ``prev_hidden`` has shape ``(B, L, D)`` and
            ``next_token_ids_or_embeddings`` holds either integer token ids of
            shape ``(B, L)`` (embedded through ``embed_tokens``) or float
            embeddings of shape ``(B, L, D)``.  For depth ``k`` these represent
            ``h_t^(k-1)`` and ``x_{t+k}`` respectively; logits at position
            ``t`` predict ``x_{t+1+k}``.
            """
            _require_torch()
            if not torch.is_tensor(prev_hidden) or prev_hidden.ndim != 3:
                raise ValueError("prev_hidden must be a tensor with shape (batch, seq, hidden)")
            if not torch.is_tensor(next_token_ids_or_embeddings):
                raise ValueError("next_token_ids_or_embeddings must be a tensor")
            batch, seq, hidden = prev_hidden.shape
            if hidden != self.hidden_size:
                raise ValueError(
                    f"prev_hidden hidden size {hidden} does not match MTP hidden size {self.hidden_size}"
                )
            shifted = next_token_ids_or_embeddings
            if torch.is_floating_point(shifted):
                if shifted.ndim != 3 or shifted.shape != prev_hidden.shape:
                    raise ValueError(
                        "embedding input must have shape (batch, seq, hidden) matching prev_hidden"
                    )
                token_embeddings = shifted
            else:
                if shifted.ndim != 2 or tuple(shifted.shape) != (batch, seq):
                    raise ValueError(
                        "token id input must have shape (batch, seq) matching prev_hidden"
                    )
                if embed_tokens is None:
                    raise ValueError("embed_tokens is required when passing integer token ids")
                token_embeddings = embed_tokens(shifted)
                if token_embeddings.ndim != 3 or token_embeddings.shape[-1] != self.hidden_size:
                    raise ValueError(
                        "embed_tokens output must have shape (batch, seq, hidden_size)"
                    )

            h_normed = self.hnorm(prev_hidden)
            e_normed = self.enorm(token_embeddings)
            fused = self.eh_proj(torch.cat([h_normed, e_normed], dim=-1))

            rotary_emb = kwargs.pop("rotary_emb", None)
            decoder_kwargs: dict[str, Any] = {}
            if position_ids is not None:
                decoder_kwargs["position_ids"] = position_ids
            if attention_mask is not None:
                decoder_kwargs["attention_mask"] = attention_mask
            for name in (
                "position_embeddings",
                "past_key_values",
                "cache",
                "use_cache",
                "cache_position",
            ):
                if name in kwargs:
                    value = kwargs.pop(name)
                    if value is not None:
                        decoder_kwargs[name] = value
            if "position_embeddings" not in decoder_kwargs and position_ids is not None and rotary_emb is not None:
                decoder_kwargs["position_embeddings"] = _compute_position_embeddings(
                    rotary_emb, fused, position_ids
                )
            for name, value in kwargs.items():
                if value is not None:
                    decoder_kwargs[name] = value

            decoder_forward = getattr(self.decoder, "forward", self.decoder)
            sig = _accepted_signature(decoder_forward)
            if sig is not None:
                params = sig.parameters
                if (
                    "past_key_values" in decoder_kwargs
                    and "cache" in params
                    and "past_key_values" not in params
                ):
                    decoder_kwargs["cache"] = decoder_kwargs.pop("past_key_values")
                if (
                    "cache" in decoder_kwargs
                    and "past_key_values" in params
                    and "cache" not in params
                ):
                    decoder_kwargs["past_key_values"] = decoder_kwargs.pop("cache")
                positional = [
                    p
                    for p in params.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                first_param = positional[0].name if positional else None
                missing = [
                    name
                    for name, param in params.items()
                    if name != first_param
                    and param.default is inspect.Parameter.empty
                    and param.kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                    and name not in decoder_kwargs
                ]
                if missing:
                    raise ValueError(
                        f"decoder layer {type(self.decoder).__name__} requires {missing}; "
                        "pass them via forward kwargs (for Qwen3.5 this includes "
                        "'position_embeddings', which can be computed from rotary_emb + position_ids)"
                    )
            filtered_kwargs = _filter_forward_kwargs(decoder_forward, decoder_kwargs)
            decoder_result = self.decoder(fused, **filtered_kwargs)
            decoder_hidden = _unwrap_decoder_output(decoder_result)
            if decoder_hidden.shape != fused.shape:
                raise ValueError(
                    f"decoder output shape {tuple(decoder_hidden.shape)} does not match "
                    f"input shape {tuple(fused.shape)}"
                )
            normalized = self.norm(decoder_hidden)
            logits = lm_head(normalized) if lm_head is not None else None
            return MTPOutput(
                logits=logits,
                hidden_states=decoder_hidden,
                normalized_hidden_states=normalized,
                layer_index=self.layer_index,
            )

        def copy_from(self, other: "StagedMTPModule") -> None:
            """Copy all learnable weights/buffers from another MTP layer."""
            _require_torch()
            if not isinstance(other, StagedMTPModule):
                raise TypeError("other must be a StagedMTPModule")
            _copy_state_dict_checked(self, other, description="MTP layer clone")
            _copy_structural_attrs(other.decoder, self.decoder, _DECODER_STRUCTURAL_ATTRS)
            _copy_structural_attrs(
                other,
                self,
                ("hidden_size", "eps", "config", "num_heads", "head_dim"),
            )
            # Keep this layer's 1-based depth index rather than copying source's.

    class MTPStack(nn.Module):
        """Container for staged MTP layers with shared (non-registered) refs.

        The owned parameters live only under ``mtp_layers``.  Shared base
        embedding, ``lm_head``, base model, and rotary module are held as
        non-registered references so ``state_dict()`` and ``named_parameters()``
        never duplicate base parameters.
        """

        def __init__(
            self,
            base_layer: Any,
            num_layers: int = DEFAULT_MTP_LAYERS,
            *,
            embed_tokens: Any = None,
            lm_head: Any = None,
            final_norm: Any = None,
            hidden_size: int | None = None,
            config: Any = None,
            base_model: Any = None,
            eps: float | None = None,
            rotary_emb: Any = None,
        ) -> None:
            super().__init__()
            _require_torch()
            if isinstance(num_layers, bool) or not isinstance(num_layers, int):
                raise TypeError("num_layers must be an integer")
            if not 1 <= num_layers <= MAX_MTP_LAYERS:
                raise ValueError(f"num_layers must be in 1..{MAX_MTP_LAYERS}")
            if base_layer is None:
                raise ValueError("base_layer is required")
            cfg = config if config is not None else getattr(base_layer, "config", None)
            hidden_size = _infer_hidden_size_from_layer(base_layer, hidden_size=hidden_size, config=cfg)
            if eps is None:
                eps = _extract_rms_norm_eps(cfg, default=1e-6)
            self.hidden_size = int(hidden_size)
            self.num_layers = int(num_layers)
            self.eps = float(eps)
            if cfg is not None:
                object.__setattr__(self, "config", cfg)
            num_heads, head_dim = _extract_attention_dims(cfg)
            if num_heads is not None:
                self.num_heads = int(num_heads)
            if head_dim is not None:
                self.head_dim = int(head_dim)
            self.mtp_layers = nn.ModuleList(
                [
                    StagedMTPModule(
                        base_layer,
                        hidden_size=hidden_size,
                        final_norm=final_norm,
                        config=cfg,
                        eps=eps,
                        layer_index=i + 1,
                    )
                    for i in range(num_layers)
                ]
            )
            object.__setattr__(self, "_embed_tokens_ref", embed_tokens)
            object.__setattr__(self, "_lm_head_ref", lm_head)
            object.__setattr__(self, "_base_model_ref", base_model)
            object.__setattr__(self, "_rotary_emb_ref", rotary_emb)
            object.__setattr__(self, "base_decoder_layer_index", None)
            object.__setattr__(self, "base_decoder_layers_path", None)

        @property
        def embed_tokens(self) -> Any:
            return getattr(self, "_embed_tokens_ref", None)

        @property
        def lm_head(self) -> Any:
            return getattr(self, "_lm_head_ref", None)

        @property
        def base_model(self) -> Any:
            return getattr(self, "_base_model_ref", None)

        @property
        def rotary_emb(self) -> Any:
            return getattr(self, "_rotary_emb_ref", None)

        @classmethod
        def from_base(
            cls,
            base_model: Any,
            num_layers: int = DEFAULT_MTP_LAYERS,
            *,
            embed_tokens: Any = None,
            lm_head: Any = None,
            final_norm: Any = None,
        ) -> "MTPStack":
            """Build an MTP stack around the base model's last full-attn layer."""
            base_layers, path = _find_decoder_layers(base_model)
            layer_types = _find_layer_types(base_model, path, len(base_layers))
            layer_index, base_layer = _select_last_full_attention_layer(base_layers, layer_types)
            base_norm = final_norm if final_norm is not None else find_final_norm(base_model)
            found_embed = embed_tokens if embed_tokens is not None else find_embed_tokens(base_model)
            found_head = lm_head if lm_head is not None else find_lm_head(base_model)
            cfg = _extract_config(base_model)
            rotary = find_rotary_emb(base_model)
            hidden_size = _infer_hidden_size_from_layer(base_layer, config=cfg)
            eps = _extract_rms_norm_eps(cfg, default=1e-6)
            stack = cls(
                base_layer,
                num_layers,
                embed_tokens=found_embed,
                lm_head=found_head,
                final_norm=base_norm,
                hidden_size=hidden_size,
                config=cfg,
                base_model=base_model,
                eps=eps,
                rotary_emb=rotary,
            )
            object.__setattr__(stack, "base_decoder_layer_index", int(layer_index))
            object.__setattr__(stack, "base_decoder_layers_path", f"{path}[{layer_index}]")
            return stack

        def init_from_base(self, base_model: Any = None) -> dict[str, Any]:
            """Copy base last full-attention decoder layer + final norm into MTP1.

            Fusion norms and ``eh_proj`` are newly initialized trainable MTP
            parameters; the decoder block weights and final norm come from the
            post-trained base.
            """
            _require_torch()
            base = base_model if base_model is not None else self.base_model
            if base is None:
                raise ValueError("base_model is required to initialize MTP1 from base")
            base_layers, path = _find_decoder_layers(base)
            layer_types = _find_layer_types(base, path, len(base_layers))
            layer_index, source_layer = _select_last_full_attention_layer(base_layers, layer_types)
            target = self.mtp_layers[0]
            decoder_copied = _copy_state_dict_checked(
                target.decoder,
                source_layer,
                description="MTP1 decoder initialization from base",
            )
            _copy_structural_attrs(source_layer, target.decoder, _DECODER_STRUCTURAL_ATTRS)
            base_norm = find_final_norm(base)
            norm_copied = False
            if base_norm is not None:
                if type(target.norm) is not type(base_norm):
                    replacement = copy.deepcopy(base_norm)
                    ref = next((p for p in target.decoder.parameters() if p.is_floating_point()), None)
                    if ref is not None:
                        replacement.to(device=ref.device, dtype=ref.dtype)
                    target.norm = replacement
                    norm_copied = True
                else:
                    _copy_state_dict_checked(
                        target.norm,
                        base_norm,
                        description="MTP1 final norm initialization from base",
                    )
                    _copy_structural_attrs(
                        base_norm,
                        target.norm,
                        ("eps", "variance_epsilon", "hidden_size"),
                    )
                    norm_copied = True
            if base_model is not None:
                object.__setattr__(self, "_base_model_ref", base)
            object.__setattr__(self, "base_decoder_layer_index", int(layer_index))
            object.__setattr__(self, "base_decoder_layers_path", f"{path}[{layer_index}]")
            return {
                "source_layer_index": int(layer_index),
                "source_path": f"{path}[{layer_index}]",
                "decoder_copied": decoder_copied,
                "final_norm_copied": norm_copied,
            }

        def clone_mtp(self, source_index: int, target_index: int) -> dict[str, int]:
            """Clone MTP layer ``source_index`` (0-based) into ``target_index``."""
            _require_torch()
            src = _validate_layer_index(self, source_index)
            dst = _validate_layer_index(self, target_index)
            if src == dst:
                raise ValueError("source_index and target_index must differ")
            source = self.mtp_layers[src]
            target = self.mtp_layers[dst]
            target.copy_from(source)
            target.layer_index = dst + 1
            return {"source_index": src, "target_index": dst}

        def clone_previous(self, target_index: int) -> dict[str, int]:
            """Clone the preceding MTP layer into ``target_index`` (0-based)."""
            if target_index < 1:
                raise ValueError("target_index must be >= 1 to clone a previous MTP layer")
            return self.clone_mtp(target_index - 1, target_index)

        def freeze_base(self) -> int:
            """Freeze base model, embedding, lm_head, and rotary parameters."""
            _require_torch()
            seen: set[int] = set()
            count = 0
            for source in (
                self.base_model,
                self.embed_tokens,
                self.lm_head,
                self.rotary_emb,
            ):
                if source is None or not hasattr(source, "parameters"):
                    continue
                for param in source.parameters():
                    if id(param) in seen:
                        continue
                    seen.add(id(param))
                    param.requires_grad_(False)
                    count += 1
            return count

        def freeze_mtp_layers(self) -> int:
            """Freeze every MTP layer; returns the number of parameter tensors."""
            _require_torch()
            return freeze_parameters(self.mtp_layers)

        def freeze_all(self) -> int:
            """Freeze base and all MTP layers."""
            return self.freeze_base() + self.freeze_mtp_layers()

        def trainable_parameter_count(self, layer_index: int | None = None) -> int:
            """Return trainable parameter elements for one layer or the stack."""
            _require_torch()
            if layer_index is None:
                params = self.mtp_layers.parameters()
            else:
                params = self.mtp_layers[_validate_layer_index(self, layer_index)].parameters()
            return sum(int(p.numel()) for p in params if p.requires_grad)

        def forward_layer(
            self,
            layer_index: int,
            prev_hidden: Any,
            next_token_ids_or_embeddings: Any,
            *,
            embed_tokens: Any = None,
            lm_head: Any = None,
            **kwargs: Any,
        ) -> MTPOutput:
            """Run one MTP depth (0-based) on already aligned inputs."""
            idx = _validate_layer_index(self, layer_index)
            emb = embed_tokens if embed_tokens is not None else self.embed_tokens
            head = lm_head if lm_head is not None else self.lm_head
            if "rotary_emb" not in kwargs and self.rotary_emb is not None:
                kwargs["rotary_emb"] = self.rotary_emb
            return self.mtp_layers[idx](
                prev_hidden,
                next_token_ids_or_embeddings,
                embed_tokens=emb,
                lm_head=head,
                **kwargs,
            )

        def forward_layers(
            self,
            base_hidden: Any,
            input_ids: Any,
            *,
            embed_tokens: Any = None,
            lm_head: Any = None,
            position_ids: Any = None,
            attention_mask: Any = None,
            position_embeddings: Any = None,
            rotary_emb: Any = None,
            rope_position_ids: Any = None,
            **kwargs: Any,
        ) -> list[MTPOutput]:
            """Run all depths with standard per-depth chunk alignment."""
            outputs = _run_aligned_mtp_layers(
                self,
                base_hidden,
                input_ids,
                embed_tokens=embed_tokens,
                lm_head=lm_head,
                position_ids=position_ids,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                rotary_emb=rotary_emb,
                rope_position_ids=rope_position_ids,
                **kwargs,
            )
            return [out for out in outputs if out is not None]

        def forward(
            self,
            base_hidden: Any,
            input_ids: Any,
            *,
            embed_tokens: Any = None,
            lm_head: Any = None,
            **kwargs: Any,
        ) -> list[MTPOutput]:
            """Stack forward: chunk-aligned outputs for every MTP depth."""
            return self.forward_layers(
                base_hidden,
                input_ids,
                embed_tokens=embed_tokens,
                lm_head=lm_head,
                **kwargs,
            )

else:

    class _TorchUnavailable:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("training.mtp_stages PyTorch helpers require PyTorch")

    class MTPRMSNorm(_TorchUnavailable):
        pass

    class StagedMTPModule(_TorchUnavailable):
        pass

    class MTPStack(_TorchUnavailable):
        pass


_DECODER_STRUCTURAL_ATTRS = (
    "hidden_size",
    "config",
    "num_heads",
    "head_dim",
    "layer_idx",
    "block_type",
    "layer_types",
    "max_position_embeddings",
    "rope_theta",
    "rope_parameters",
)

_CANDIDATE_LAYER_PATHS = (
    "thinker.model.layers",
    "thinker.language_model.layers",
    "thinker.language_model.model.layers",
    "thinker.model.language_model.layers",
    "model.language_model.layers",
    "model.language_model.model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.thinker.model.layers",
    "model.model.language_model.layers",
    "base.model.language_model.layers",
    "base.language_model.model.layers",
    "base.language_model.layers",
    "base.decoder.layers",
    "decoder.layers",
    "model.decoder.layers",
    "thinker.model.decoder.layers",
    "model.layers",
    "base.model.layers",
    "transformer.layers",
    "transformer.h",
    "llm.layers",
    "llm.model.layers",
    "layers",
)

_EMBED_CANDIDATE_PATHS = (
    "embed_tokens",
    "model.embed_tokens",
    "model.language_model.embed_tokens",
    "language_model.embed_tokens",
    "language_model.model.embed_tokens",
    "thinker.model.embed_tokens",
    "thinker.language_model.embed_tokens",
    "thinker.model.language_model.embed_tokens",
    "thinker.embed_tokens",
    "model.model.language_model.embed_tokens",
    "base.embed_tokens",
    "base.model.embed_tokens",
    "base.model.language_model.embed_tokens",
)

_LM_HEAD_CANDIDATE_PATHS = (
    "lm_head",
    "model.lm_head",
    "language_model.lm_head",
    "model.language_model.lm_head",
    "thinker.lm_head",
    "thinker.model.lm_head",
    "thinker.model.language_model.lm_head",
    "base.lm_head",
    "output_layer",
    "model.output_layer",
)

_NORM_CANDIDATE_PATHS = (
    "norm",
    "model.norm",
    "model.language_model.norm",
    "language_model.norm",
    "language_model.model.norm",
    "thinker.model.norm",
    "thinker.language_model.norm",
    "thinker.model.language_model.norm",
    "thinker.norm",
    "base.norm",
    "base.model.norm",
    "base.decoder.norm",
    "transformer.norm",
    "decoder.norm",
)

_ROTARY_CANDIDATE_PATHS = (
    "rotary_emb",
    "model.rotary_emb",
    "model.language_model.rotary_emb",
    "language_model.rotary_emb",
    "language_model.model.rotary_emb",
    "thinker.model.rotary_emb",
    "thinker.language_model.rotary_emb",
    "thinker.model.language_model.rotary_emb",
    "base.rotary_emb",
    "base.model.rotary_emb",
    "base.decoder.rotary_emb",
)


def _accepted_signature(callable_obj: Any) -> inspect.Signature | None:
    try:
        return inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return None


def _filter_forward_kwargs(callable_obj: Any, candidates: Mapping[str, Any]) -> dict[str, Any]:
    sig = _accepted_signature(callable_obj)
    if sig is None:
        return {k: v for k, v in candidates.items() if v is not None}
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    accepted: dict[str, Any] = {}
    for name, value in candidates.items():
        if name in params:
            accepted[name] = value
        elif has_var_kw and value is not None:
            accepted[name] = value
    return accepted


def _compute_position_embeddings(rotary_emb: Any, hidden_states: Any, position_ids: Any) -> Any:
    try:
        return rotary_emb(hidden_states, position_ids)
    except Exception:
        if torch is not None and torch.is_tensor(position_ids) and position_ids.ndim == 2:
            pos3 = position_ids.unsqueeze(0).expand(3, *position_ids.shape)
            return rotary_emb(hidden_states, pos3)
        raise


def _unwrap_decoder_output(result: Any) -> Any:
    if torch is not None and torch.is_tensor(result):
        return result
    if isinstance(result, (tuple, list)):
        if not result:
            raise ValueError("decoder layer returned an empty tuple")
        return _unwrap_decoder_output(result[0])
    for attr in ("last_hidden_state", "hidden_states"):
        value = getattr(result, attr, None)
        if torch is not None and torch.is_tensor(value):
            return value
    raise TypeError(f"unsupported decoder layer output type: {type(result)!r}")


def _resolve_attr_path(root: Any, path: str) -> Any:
    current = root
    for part in path.split("."):
        current = getattr(current, part)
    return current


def _is_layer_sequence(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bytes, Mapping)):
        return False
    if not hasattr(obj, "__len__") or not hasattr(obj, "__getitem__"):
        return False
    try:
        length = len(obj)
    except TypeError:
        return False
    if length <= 0:
        return False
    sample = min(length, 3)
    for i in range(sample):
        try:
            item = obj[i]
        except (IndexError, KeyError, TypeError):
            return False
        if nn is not None and isinstance(item, nn.Module):
            return True
        if hasattr(item, "forward"):
            return True
    return False


def _looks_like_decoder_layer(layer: Any) -> bool:
    attrs = (
        "self_attn",
        "linear_attn",
        "linear_attention",
        "mlp",
        "feed_forward",
        "input_layernorm",
        "post_attention_layernorm",
    )
    if any(getattr(layer, attr, None) is not None for attr in attrs):
        return True
    cls_name = type(layer).__name__.lower()
    return "decoder" in cls_name or ("block" in cls_name and "vision" not in cls_name)


def _find_decoder_layers(model: Any) -> tuple[Sequence[Any], str]:
    """Return ``(layers, attribute_path)`` for the model's decoder layers."""
    _require_torch()
    for path in _CANDIDATE_LAYER_PATHS:
        try:
            candidate = _resolve_attr_path(model, path)
        except AttributeError:
            continue
        if _is_layer_sequence(candidate):
            return candidate, path

    scanned: list[tuple[int, int, str, Any]] = []
    if hasattr(model, "named_modules"):
        try:
            named_modules = list(model.named_modules())
        except Exception:
            named_modules = []
        for name, module in named_modules:
            if not name:
                continue
            if not isinstance(module, (nn.ModuleList, nn.Sequential)):
                continue
            if not _is_layer_sequence(module):
                continue
            lower = name.lower()
            if any(
                token in lower
                for token in (
                    "visual",
                    "vision",
                    "audio",
                    "speech",
                    "whisper",
                    "encoder",
                    "patch",
                    "projector",
                )
            ):
                continue
            if not _looks_like_decoder_layer(module[0]):
                continue
            score = 0
            if "language_model" in lower:
                score += 6
            if lower.endswith("layers"):
                score += 3
            if "thinker" in lower:
                score += 2
            if "decoder" in lower:
                score += 2
            if "model" in lower:
                score += 1
            score -= lower.count(".")
            scanned.append((score, len(name), name, module))
    if scanned:
        scanned.sort(key=lambda item: (-item[0], item[1], item[2]))
        _, _, path, layers = scanned[0]
        return layers, path

    raise ValueError(
        "Could not find decoder layers on model; tried explicit paths "
        f"{list(_CANDIDATE_LAYER_PATHS)} and a ModuleList scan under named_modules()."
    )


def find_decoder_layers(model: Any) -> Sequence[Any]:
    """Find the language decoder layer sequence on a Qwen/TLive-style model.

    Checks common nesting paths (``thinker.model.layers``,
    ``model.language_model.layers``, ``language_model.model.layers``,
    ``model.layers``, ``decoder.layers``, ``base.decoder.layers``, ...) and
    falls back to scanning ``ModuleList`` attributes.  Raises ``ValueError``
    with the searched options when no decoder layer list exists.
    """
    layers, _ = _find_decoder_layers(model)
    return layers


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _config_candidates(root: Any) -> list[Any]:
    if root is None:
        return []
    seen: set[int] = set()
    queue: list[Any] = [root]
    out: list[Any] = []
    while queue:
        current = queue.pop(0)
        if current is None or isinstance(current, (str, bytes, int, float, bool)):
            continue
        if id(current) in seen:
            continue
        seen.add(id(current))
        out.append(current)
        for key in (
            "text_config",
            "thinker_config",
            "language_config",
            "llm_config",
            "config",
        ):
            if isinstance(current, Mapping):
                if key in current:
                    queue.append(current[key])
            else:
                value = getattr(current, key, None)
                if value is not None and value is not current:
                    queue.append(value)
        if len(out) > 32:
            break
    return out


def _model_config_roots(model: Any) -> list[Any]:
    roots: list[Any] = []
    for path in (
        "config",
        "model.config",
        "thinker.config",
        "base.config",
        "model.language_model.config",
        "thinker.model.config",
    ):
        try:
            value = _resolve_attr_path(model, path)
        except AttributeError:
            continue
        if value is not None:
            roots.append(value)
    return roots


def _extract_config(model_or_config: Any) -> Any:
    if model_or_config is None:
        return None
    candidates: list[Any] = []
    for root in _model_config_roots(model_or_config) or [model_or_config]:
        candidates.extend(_config_candidates(root))
    for candidate in candidates:
        if (
            _config_get(candidate, "layer_types") is not None
            or _config_get(candidate, "hidden_size") is not None
        ):
            return candidate
    return candidates[0] if candidates else None


def _find_layer_types(model: Any, layers_path: str, num_layers: int) -> list[str] | None:
    roots: list[Any] = []
    parent_path = layers_path.rsplit(".", 1)[0] if "." in layers_path else ""
    if parent_path:
        try:
            parent = _resolve_attr_path(model, parent_path)
        except AttributeError:
            parent = None
        if parent is not None:
            parent_config = getattr(parent, "config", None)
            if parent_config is not None:
                roots.append(parent_config)
    roots.extend(_model_config_roots(model))
    candidates: list[list[str]] = []
    for root in roots:
        for config in _config_candidates(root):
            value = _config_get(config, "layer_types")
            if isinstance(value, (list, tuple)):
                candidates.append(list(value))
    for value in candidates:
        if len(value) == num_layers:
            return [str(v) for v in value]
    return [str(v) for v in candidates[0]] if candidates else None


def _is_full_attention_type(layer_type: str | None) -> bool:
    if layer_type is None:
        return False
    normalized = str(layer_type).strip().lower().replace("-", "_")
    if not normalized:
        return False
    if any(token in normalized for token in ("linear", "recurrent", "mamba", "delta", "conv")):
        return False
    return (
        "full" in normalized
        or normalized in {"attention", "self_attention", "global_attention", "sliding_attention"}
    )


def _select_last_full_attention_layer(
    layers: Sequence[Any],
    layer_types: Sequence[str] | None = None,
) -> tuple[int, Any]:
    num_layers = len(layers)
    self_attn_indices = [
        i for i in range(num_layers) if getattr(layers[i], "self_attn", None) is not None
    ]
    linear_only_indices = [
        i
        for i in range(num_layers)
        if getattr(layers[i], "self_attn", None) is None
        and (
            getattr(layers[i], "linear_attn", None) is not None
            or getattr(layers[i], "linear_attention", None) is not None
        )
    ]
    full_by_type = [
        i
        for i in range(num_layers)
        if layer_types is not None
        and i < len(layer_types)
        and _is_full_attention_type(layer_types[i])
    ]
    if self_attn_indices:
        if full_by_type:
            preferred = [i for i in self_attn_indices if i in set(full_by_type)]
            index = preferred[-1] if preferred else self_attn_indices[-1]
        else:
            index = self_attn_indices[-1]
        return index, layers[index]
    raise ValueError(
        "No full-attention decoder layer with a 'self_attn' module was found "
        f"(layers={num_layers}, linear_only_layers={linear_only_indices}, "
        f"layer_types={list(layer_types) if layer_types is not None else None}). "
        "Hybrid Gated-DeltaNet/linear-attention layers cannot be copied as MTP layers."
    )


def find_last_full_attention_layer(model: Any) -> Any:
    """Return the last decoder layer that uses full attention (``self_attn``).

    Uses ``config.layer_types`` when available and ignores linear-attention /
    Gated-DeltaNet layers (``linear_attn`` only).  Raises ``ValueError`` if no
    decoder layer list or no full-attention layer exists.
    """
    layers, path = _find_decoder_layers(model)
    layer_types = _find_layer_types(model, path, len(layers))
    _, layer = _select_last_full_attention_layer(layers, layer_types)
    return layer


def _scan_named_modules(model: Any) -> list[tuple[str, Any]]:
    if not hasattr(model, "named_modules"):
        return []
    try:
        return list(model.named_modules())
    except Exception:
        return []


def find_embed_tokens(model: Any) -> Any:
    """Find the token embedding module, or return ``None`` if absent."""
    for path in _EMBED_CANDIDATE_PATHS:
        try:
            candidate = _resolve_attr_path(model, path)
        except AttributeError:
            continue
        if candidate is not None and (hasattr(candidate, "weight") or hasattr(candidate, "forward")):
            return candidate
    if nn is not None:
        best: tuple[int, str, Any] | None = None
        for name, module in _scan_named_modules(model):
            if not isinstance(module, nn.Embedding):
                continue
            lower = name.lower()
            score = 0
            if "embed_tokens" in lower:
                score += 5
            if any(token in lower for token in ("visual", "vision", "audio", "speech", "whisper")):
                score -= 4
            if "thinker" in lower or "language_model" in lower:
                score += 2
            score -= lower.count(".")
            if best is None or score > best[0]:
                best = (score, name, module)
        if best is not None:
            return best[2]
    return None


def find_lm_head(model: Any) -> Any:
    """Find the shared language-model output head, or return ``None``."""
    for path in _LM_HEAD_CANDIDATE_PATHS:
        try:
            candidate = _resolve_attr_path(model, path)
        except AttributeError:
            continue
        if candidate is not None and (
            hasattr(candidate, "weight") or hasattr(candidate, "forward")
        ):
            return candidate
    if nn is not None:
        best: tuple[int, str, Any] | None = None
        for name, module in _scan_named_modules(model):
            lower = name.lower()
            if not ("lm_head" in lower or lower.endswith("output_layer")):
                continue
            if not isinstance(module, (nn.Linear, nn.Embedding)):
                continue
            score = 4 - lower.count(".")
            if best is None or score > best[0]:
                best = (score, name, module)
        if best is not None:
            return best[2]
    return None


def find_final_norm(model: Any) -> Any:
    """Find the model's final decoder norm module, or return ``None``."""
    for path in _NORM_CANDIDATE_PATHS:
        try:
            candidate = _resolve_attr_path(model, path)
        except AttributeError:
            continue
        if candidate is not None and (
            hasattr(candidate, "weight") or hasattr(candidate, "forward")
        ):
            return candidate
    if nn is not None:
        best: tuple[int, str, Any] | None = None
        for name, module in _scan_named_modules(model):
            lower = name.lower()
            if not lower.endswith("norm") and not lower.endswith("ln_f"):
                continue
            if any(
                token in lower
                for token in (
                    "layernorm",
                    "input_layernorm",
                    "post_attention",
                    "visual",
                    "vision",
                    "audio",
                    "q_norm",
                    "k_norm",
                )
            ):
                continue
            score = 3 - lower.count(".")
            if "thinker" in lower or "language_model" in lower:
                score += 1
            if best is None or score > best[0]:
                best = (score, name, module)
        if best is not None:
            return best[2]
    return None


def find_rotary_emb(model: Any) -> Any:
    """Find the text rotary embedding module, or return ``None``."""
    for path in _ROTARY_CANDIDATE_PATHS:
        try:
            candidate = _resolve_attr_path(model, path)
        except AttributeError:
            continue
        if candidate is not None and hasattr(candidate, "forward"):
            return candidate
    for name, module in _scan_named_modules(model):
        lower = name.lower()
        if any(token in lower for token in ("visual", "vision", "audio", "speech")):
            continue
        if "rotary_emb" in lower and hasattr(module, "forward"):
            return module
    return None


def _extract_rms_norm_eps(config: Any, default: float = 1e-6) -> float:
    for candidate in _config_candidates(config):
        value = _config_get(candidate, "rms_norm_eps")
        if value is not None:
            return float(value)
    return float(default)


def _extract_attention_dims(config: Any) -> tuple[int | None, int | None]:
    num_heads = None
    head_dim = None
    for candidate in _config_candidates(config):
        if num_heads is None:
            value = _config_get(candidate, "num_attention_heads", _config_get(candidate, "num_heads"))
            if value is not None:
                num_heads = int(value)
        if head_dim is None:
            value = _config_get(candidate, "head_dim")
            if value is not None:
                head_dim = int(value)
        if num_heads is not None and head_dim is not None:
            break
    return num_heads, head_dim


def _infer_hidden_size_from_layer(
    layer: Any,
    *,
    hidden_size: int | None = None,
    config: Any = None,
    embed_tokens: Any = None,
    lm_head: Any = None,
) -> int:
    if hidden_size is not None:
        return int(hidden_size)
    if layer is not None:
        value = getattr(layer, "hidden_size", None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        for name in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, name, None)
            weight = getattr(norm, "weight", None)
            if weight is not None and hasattr(weight, "shape") and len(weight.shape) == 1:
                return int(weight.shape[0])
        for attn_name in ("self_attn", "linear_attn"):
            attn = getattr(layer, attn_name, None)
            if attn is None:
                continue
            value = getattr(attn, "hidden_size", None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            for proj_name in ("o_proj", "out_proj", "q_proj", "in_proj_qkv"):
                proj = getattr(attn, proj_name, None)
                weight = getattr(proj, "weight", None)
                if weight is not None and hasattr(weight, "shape") and len(weight.shape) == 2:
                    if proj_name in ("o_proj", "out_proj"):
                        return int(weight.shape[1])
                    if proj_name == "q_proj":
                        return int(weight.shape[1])
    for candidate in _config_candidates(config):
        value = _config_get(candidate, "hidden_size", _config_get(candidate, "d_model"))
        if value is not None:
            return int(value)
    emb = embed_tokens if embed_tokens is not None else (
        getattr(layer, "embed_tokens", None) if layer is not None else None
    )
    if emb is not None:
        value = getattr(emb, "embedding_dim", None)
        if value is None:
            weight = getattr(emb, "weight", None)
            if weight is not None and hasattr(weight, "shape") and len(weight.shape) == 2:
                value = weight.shape[1]
        if value is not None:
            return int(value)
    if lm_head is not None:
        value = getattr(lm_head, "in_features", None)
        if value is None:
            weight = getattr(lm_head, "weight", None)
            if weight is not None and hasattr(weight, "shape") and len(weight.shape) == 2:
                value = weight.shape[1]
        if value is not None:
            return int(value)
    if layer is not None and hasattr(layer, "parameters") and nn is not None:
        for param in layer.parameters():
            if param.ndim == 2 and param.shape[0] == param.shape[1]:
                return int(param.shape[0])
    raise ValueError("Unable to infer hidden size for MTP module; pass hidden_size explicitly")


def _copy_structural_attrs(source: Any, target: Any, attrs: Iterable[str]) -> None:
    for attr in attrs:
        if not hasattr(source, attr):
            continue
        try:
            value = copy.deepcopy(getattr(source, attr))
        except Exception:
            value = getattr(source, attr)
        try:
            setattr(target, attr, value)
        except Exception:
            try:
                object.__setattr__(target, attr, value)
            except Exception:
                pass


def _copy_state_dict_checked(target_module: Any, source_module: Any, *, description: str) -> int:
    _require_torch()
    if not hasattr(target_module, "state_dict") or not hasattr(target_module, "load_state_dict"):
        raise TypeError(f"{description}: target does not support state_dict loading")
    source_state = source_module.state_dict()
    target_state = target_module.state_dict()
    missing = sorted(k for k in source_state if k not in target_state)
    unexpected = sorted(k for k in target_state if k not in source_state)
    if missing or unexpected:
        raise ValueError(
            f"{description}: state_dict key mismatch (missing={missing[:8]}, "
            f"unexpected={unexpected[:8]})"
        )
    shape_mismatches = [
        (k, tuple(source_state[k].shape), tuple(target_state[k].shape))
        for k in source_state
        if tuple(source_state[k].shape) != tuple(target_state[k].shape)
    ]
    if shape_mismatches:
        raise ValueError(
            f"{description}: state_dict shape mismatch (first={shape_mismatches[0]})"
        )
    with torch.no_grad():
        target_module.load_state_dict(source_state, strict=True)
    return len(source_state)


def _validate_layer_index(stack: "MTPStack", index: int) -> int:
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("layer index must be an integer")
    count = len(stack.mtp_layers)
    if not 0 <= index < count:
        raise IndexError(f"MTP layer index {index} out of range for {count} layers")
    return index


def _resolve_mtp_layers(stack_or_layer: Any) -> list[Any]:
    if hasattr(stack_or_layer, "mtp_layers"):
        return list(stack_or_layer.mtp_layers)
    if isinstance(stack_or_layer, (list, tuple)):
        return list(stack_or_layer)
    if nn is not None and isinstance(stack_or_layer, nn.ModuleList):
        return list(stack_or_layer)
    if hasattr(stack_or_layer, "forward"):
        return [stack_or_layer]
    raise TypeError("expected an MTPStack, MTP layer, ModuleList, or sequence of MTP layers")


def _slice_position_ids(position_ids: Any, seq_len: int, full_len: int) -> Any:
    if position_ids is None or torch is None or not torch.is_tensor(position_ids):
        return position_ids
    if position_ids.ndim >= 1 and position_ids.shape[-1] == full_len:
        return position_ids.narrow(position_ids.ndim - 1, 0, seq_len)
    if position_ids.ndim >= 2 and position_ids.shape[1] == full_len:
        return position_ids.narrow(1, 0, seq_len)
    if position_ids.ndim >= 2 and position_ids.shape[-2] == full_len:
        return position_ids.narrow(position_ids.ndim - 2, 0, seq_len)
    return position_ids


def _slice_rope_tensor(tensor: Any, seq_len: int, full_len: int) -> Any:
    if torch is None or not torch.is_tensor(tensor):
        return tensor
    if tensor.ndim >= 2 and tensor.shape[1] == full_len:
        return tensor.narrow(1, 0, seq_len)
    if tensor.ndim >= 2 and tensor.shape[-2] == full_len:
        return tensor.narrow(tensor.ndim - 2, 0, seq_len)
    if tensor.ndim >= 1 and tensor.shape[-1] == full_len:
        return tensor.narrow(tensor.ndim - 1, 0, seq_len)
    if tensor.ndim >= 1 and tensor.shape[0] == full_len:
        return tensor.narrow(0, 0, seq_len)
    return tensor


def _slice_position_embeddings(position_embeddings: Any, seq_len: int, full_len: int) -> Any:
    if position_embeddings is None:
        return None
    if isinstance(position_embeddings, tuple):
        return tuple(_slice_rope_tensor(item, seq_len, full_len) for item in position_embeddings)
    if isinstance(position_embeddings, list):
        return [_slice_rope_tensor(item, seq_len, full_len) for item in position_embeddings]
    if torch is not None and torch.is_tensor(position_embeddings):
        return _slice_rope_tensor(position_embeddings, seq_len, full_len)
    return position_embeddings


def _position_embeddings_for_depth(
    *,
    rotary_emb: Any,
    rope_position_ids: Any,
    position_embeddings: Any,
    position_ids: Any,
    hidden_states: Any,
    seq_len: int,
    full_len: int,
) -> Any:
    if rotary_emb is not None and rope_position_ids is not None:
        pos = _slice_position_ids(rope_position_ids, seq_len, full_len)
        try:
            return rotary_emb(hidden_states, pos)
        except Exception:
            if position_embeddings is None:
                raise
    if position_embeddings is not None:
        return _slice_position_embeddings(position_embeddings, seq_len, full_len)
    if rotary_emb is not None and position_ids is not None:
        pos = _slice_position_ids(position_ids, seq_len, full_len)
        return _compute_position_embeddings(rotary_emb, hidden_states, pos)
    return None


def _make_causal_attention_mask(
    attention_mask: Any,
    *,
    seq_len: int,
    full_len: int,
    dtype: Any,
    device: Any,
) -> Any:
    if attention_mask is None or torch is None or not torch.is_tensor(attention_mask):
        return attention_mask
    if attention_mask.ndim == 4:
        mask = attention_mask
        if mask.shape[-2] >= seq_len and mask.shape[-1] >= seq_len:
            mask = mask[..., :seq_len, :seq_len]
        return mask.to(device=device)
    if attention_mask.ndim == 2:
        padding = attention_mask[:, :seq_len] if attention_mask.shape[1] >= seq_len else attention_mask
        padding = padding.to(device=device).bool()
        batch = padding.shape[0]
        causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).tril()
        allowed = causal.unsqueeze(0) & padding.unsqueeze(1)
        min_value = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
        mask = torch.zeros((batch, 1, seq_len, seq_len), dtype=dtype, device=device)
        return mask.masked_fill(~allowed.unsqueeze(1), min_value)
    return attention_mask


def _run_aligned_mtp_layers(
    stack_or_layers: Any,
    base_hidden: Any,
    input_ids: Any,
    *,
    embed_tokens: Any = None,
    lm_head: Any = None,
    position_ids: Any = None,
    attention_mask: Any = None,
    position_embeddings: Any = None,
    rotary_emb: Any = None,
    rope_position_ids: Any = None,
    **kwargs: Any,
) -> list[MTPOutput | None]:
    _require_torch()
    if not torch.is_tensor(base_hidden) or base_hidden.ndim != 3:
        raise ValueError("base_hidden must be a tensor with shape (batch, seq, hidden)")
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
        raise ValueError("input_ids must be a tensor with shape (batch, seq)")
    if base_hidden.shape[:2] != input_ids.shape:
        raise ValueError(
            f"base_hidden shape {tuple(base_hidden.shape[:2])} does not match "
            f"input_ids shape {tuple(input_ids.shape)}"
        )
    layers = _resolve_mtp_layers(stack_or_layers)
    if hasattr(stack_or_layers, "embed_tokens"):
        if embed_tokens is None:
            embed_tokens = stack_or_layers.embed_tokens
    if hasattr(stack_or_layers, "lm_head"):
        if lm_head is None:
            lm_head = stack_or_layers.lm_head
    if rotary_emb is None and hasattr(stack_or_layers, "rotary_emb"):
        rotary_emb = stack_or_layers.rotary_emb

    batch, seq_len_total, _ = base_hidden.shape
    outputs: list[MTPOutput | None] = []
    prev = base_hidden
    for layer_position, layer in enumerate(layers):
        depth = layer_position + 1
        valid_len = seq_len_total - depth - 1
        if valid_len <= 0:
            outputs.extend([None] * (len(layers) - layer_position))
            break
        prev_aligned = prev[:, :valid_len]
        next_ids = input_ids[:, depth : depth + valid_len]
        pos_ids = _slice_position_ids(position_ids, valid_len, seq_len_total)
        pe = _position_embeddings_for_depth(
            rotary_emb=rotary_emb,
            rope_position_ids=rope_position_ids,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            hidden_states=prev_aligned,
            seq_len=valid_len,
            full_len=seq_len_total,
        )
        mask = (
            _make_causal_attention_mask(
                attention_mask,
                seq_len=valid_len,
                full_len=seq_len_total,
                dtype=prev_aligned.dtype,
                device=prev_aligned.device,
            )
            if attention_mask is not None
            else None
        )
        extra_kwargs = dict(kwargs)
        if rotary_emb is not None and "rotary_emb" not in extra_kwargs:
            extra_kwargs["rotary_emb"] = rotary_emb
        output = layer(
            prev_aligned,
            next_ids,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            position_ids=pos_ids,
            attention_mask=mask,
            position_embeddings=pe,
            **extra_kwargs,
        )
        outputs.append(output)
        prev = output.hidden_states
    return outputs


def extract_base_mtp_context(
    base_model: Any,
    input_ids: Any = None,
    *,
    inputs_embeds: Any = None,
    attention_mask: Any = None,
    position_ids: Any = None,
    detach: bool = False,
    **kwargs: Any,
) -> BaseMTPContext:
    """Run the base model and capture pre-final-norm hidden states + refs.

    Hooks the base final norm's input (or the last decoder layer output as a
    fallback), the last full-attention layer's ``position_embeddings`` and
    ``position_ids``, and the rotary module's position ids.  The model's own
    forward is used so Qwen3.5 M-RoPE/attention-mask preparation is preserved;
    only the pre-final-norm hidden states are returned for MTP consumption.
    """
    _require_torch()
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Pass exactly one of input_ids or inputs_embeds")
    layers, path = _find_decoder_layers(base_model)
    layer_types = _find_layer_types(base_model, path, len(layers))
    layer_index, last_full = _select_last_full_attention_layer(layers, layer_types)
    final_norm = find_final_norm(base_model)
    embed_tokens = find_embed_tokens(base_model)
    lm_head = find_lm_head(base_model)
    rotary_emb = find_rotary_emb(base_model)
    config = _extract_config(base_model)

    captured: dict[str, Any] = {
        "hidden": None,
        "norm_hooked": False,
        "layer_out": None,
        "position_embeddings": None,
        "layer_position_ids": None,
        "rope_position_ids": None,
    }
    handles: list[Any] = []

    if final_norm is not None and hasattr(final_norm, "register_forward_pre_hook"):

        def _norm_pre(module: Any, args: Any, kw: Any = None) -> None:
            value = args[0] if args else None
            if value is None and isinstance(kw, Mapping):
                value = kw.get("hidden_states")
            if value is not None:
                captured["hidden"] = value
                captured["norm_hooked"] = True

        try:
            handles.append(final_norm.register_forward_pre_hook(_norm_pre, with_kwargs=True))
        except TypeError:
            handles.append(
                final_norm.register_forward_pre_hook(
                    lambda module, args: _norm_pre(module, args, None)
                )
            )

    if hasattr(last_full, "register_forward_pre_hook"):

        def _last_layer_pre(module: Any, args: Any, kw: Any = None) -> None:
            kw = kw if isinstance(kw, Mapping) else {}
            pe = kw.get("position_embeddings")
            if pe is None and len(args) >= 2:
                pe = args[1]
            if pe is not None:
                captured["position_embeddings"] = pe
            pids = kw.get("position_ids")
            if pids is not None:
                captured["layer_position_ids"] = pids

        try:
            handles.append(last_full.register_forward_pre_hook(_last_layer_pre, with_kwargs=True))
        except TypeError:
            handles.append(
                last_full.register_forward_pre_hook(
                    lambda module, args: _last_layer_pre(module, args, None)
                )
            )

    physical_last = layers[-1]
    if hasattr(physical_last, "register_forward_hook"):

        def _last_out(module: Any, args: Any, output: Any) -> None:
            try:
                tensor = _unwrap_decoder_output(output)
            except Exception:
                return
            captured["layer_out"] = tensor

        handles.append(physical_last.register_forward_hook(_last_out))

    if rotary_emb is not None and hasattr(rotary_emb, "register_forward_pre_hook"):

        def _rotary_pre(module: Any, args: Any, kw: Any = None) -> None:
            kw = kw if isinstance(kw, Mapping) else {}
            pids = args[1] if len(args) >= 2 else kw.get("position_ids")
            if pids is not None:
                captured["rope_position_ids"] = pids

        try:
            handles.append(rotary_emb.register_forward_pre_hook(_rotary_pre, with_kwargs=True))
        except TypeError:
            handles.append(
                rotary_emb.register_forward_pre_hook(
                    lambda module, args: _rotary_pre(module, args, None)
                )
            )

    call_kwargs: dict[str, Any] = {"use_cache": False}
    if input_ids is not None:
        call_kwargs["input_ids"] = input_ids
    if inputs_embeds is not None:
        call_kwargs["inputs_embeds"] = inputs_embeds
    if attention_mask is not None:
        call_kwargs["attention_mask"] = attention_mask
    if position_ids is not None:
        call_kwargs["position_ids"] = position_ids
    call_kwargs.update(kwargs)
    model_forward = getattr(base_model, "forward", base_model)
    filtered = _filter_forward_kwargs(model_forward, call_kwargs)
    try:
        base_model(**filtered)
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass

    hidden = captured["hidden"] if captured["norm_hooked"] else captured["layer_out"]
    if hidden is None:
        raise RuntimeError(
            "Could not capture pre-final-norm hidden states from base_model.forward(); "
            "expected its final norm or last decoder layer to run during the text forward pass."
        )
    if detach:
        hidden = hidden.detach()
    context_position_ids = (
        captured["layer_position_ids"] if captured["layer_position_ids"] is not None else position_ids
    )
    return BaseMTPContext(
        hidden_states=hidden,
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        final_norm=final_norm,
        config=config,
        position_embeddings=captured["position_embeddings"],
        position_ids=context_position_ids,
        rope_position_ids=captured["rope_position_ids"],
        rotary_emb=rotary_emb,
        attention_mask=attention_mask,
        decoder_layers_path=f"{path}[{layer_index}]",
        decoder_layer_index=layer_index,
    )


def extract_base_hidden_states(
    base_model: Any,
    input_ids: Any = None,
    *,
    inputs_embeds: Any = None,
    attention_mask: Any = None,
    position_ids: Any = None,
    detach: bool = False,
    **kwargs: Any,
) -> Any:
    """Convenience wrapper returning base pre-final-norm hidden states."""
    context = extract_base_mtp_context(
        base_model,
        input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        detach=detach,
        **kwargs,
    )
    return context.hidden_states


def mtp_chunk_loss(
    stack: Any,
    base_hidden: Any,
    input_ids: Any,
    labels: Any = None,
    embed_tokens: Any = None,
    lm_head: Any = None,
    ignore_index: int = -100,
    *,
    position_ids: Any = None,
    attention_mask: Any = None,
    position_embeddings: Any = None,
    rotary_emb: Any = None,
    rope_position_ids: Any = None,
    **kwargs: Any,
) -> MTPChunkLoss:
    """Teacher-forced multi-depth chunk cross-entropy loss.

    ``labels`` uses standard next-token alignment with ``input_ids`` (shape
    ``(B, T)``, ignored positions set to ``ignore_index``); if omitted it
    defaults to ``input_ids``.  For MTP depth ``k`` (1-based), position ``t``
    consumes ``base_hidden[:, :, t]`` (or the previous depth's decoder hidden)
    and shifted token embedding ``input_ids[:, t+k]`` and is scored against
    ``labels[:, t+k+1]``.  Only positions where ``t+k+1 < T`` and the label is
    not ``ignore_index`` contribute; truncated depths/positions are skipped
    without producing NaN.  Returns an :class:`MTPChunkLoss` with the mean
    scalar loss (also unpackable as ``loss, per_layer``) and per-depth losses.
    """
    _require_torch()
    if not torch.is_tensor(base_hidden) or base_hidden.ndim != 3:
        raise ValueError("base_hidden must be a tensor with shape (batch, seq, hidden)")
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
        raise ValueError("input_ids must be a tensor with shape (batch, seq)")
    if base_hidden.shape[:2] != input_ids.shape:
        raise ValueError(
            f"base_hidden shape {tuple(base_hidden.shape[:2])} does not match "
            f"input_ids shape {tuple(input_ids.shape)}"
        )
    if labels is None:
        labels = input_ids
    if not torch.is_tensor(labels) or labels.shape != input_ids.shape:
        raise ValueError("labels must be a tensor with the same shape as input_ids")
    layers = _resolve_mtp_layers(stack)
    num_layers = len(layers)
    outputs = _run_aligned_mtp_layers(
        stack,
        base_hidden,
        input_ids,
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        position_ids=position_ids,
        attention_mask=attention_mask,
        position_embeddings=position_embeddings,
        rotary_emb=rotary_emb,
        rope_position_ids=rope_position_ids,
        **kwargs,
    )
    if len(outputs) < num_layers:
        outputs = outputs + [None] * (num_layers - len(outputs))

    sequence_length = input_ids.shape[1]
    computed_logits = [out.logits for out in outputs if out is not None and out.logits is not None]
    if computed_logits:
        zero_anchor = sum(logits.sum() * 0.0 for logits in computed_logits)
    else:
        zero_anchor = base_hidden.sum() * 0.0

    per_layer: list[Any] = []
    valid_counts: list[int] = []
    weighted_losses: list[Any] = []
    for layer_position in range(num_layers):
        depth = layer_position + 1
        valid_len = sequence_length - depth - 1
        output = outputs[layer_position]
        if output is None or valid_len <= 0 or output.logits is None:
            if output is not None and output.logits is None:
                raise ValueError(
                    "lm_head is required to compute mtp_chunk_loss logits; pass lm_head or "
                    "construct MTPStack.from_base so the shared head is available"
                )
            per_layer.append(zero_anchor)
            valid_counts.append(0)
            continue
        logits = output.logits
        if logits.ndim != 3 or logits.shape[:2] != (input_ids.shape[0], valid_len):
            raise ValueError(
                f"MTP depth {depth} logits shape {tuple(logits.shape)} does not match "
                f"expected {(input_ids.shape[0], valid_len, 'V')}"
            )
        targets = labels[:, depth + 1 : depth + 1 + valid_len]
        mask = targets != ignore_index
        count = int(mask.sum().item())
        if count > 0:
            loss = F.cross_entropy(logits[mask], targets[mask], reduction="mean")
            weighted_losses.append(loss)
        else:
            loss = logits.sum() * 0.0
        per_layer.append(loss)
        valid_counts.append(count)

    if weighted_losses:
        total = sum(weighted_losses) / len(weighted_losses)
    else:
        total = zero_anchor
    return MTPChunkLoss(loss=total, per_layer=per_layer, valid_counts=valid_counts)


def run_mtp_step_from_base(
    base_model: Any,
    stack_or_layer: Any,
    input_ids: Any,
    *,
    layer_index: int = 0,
    attention_mask: Any = None,
    position_ids: Any = None,
    embed_tokens: Any = None,
    lm_head: Any = None,
    detach: bool = True,
    **kwargs: Any,
) -> MTPOutput:
    """Extract base hidden states and run one chunk-aligned MTP step.

    ``layer_index`` is 0-based.  Earlier MTP depths are evaluated (frozen or
    not) to produce the recurrent hidden state required by the requested
    depth; the returned output has logits of shape ``(B, T-k-1, V)`` for
    ``k = layer_index + 1``, matching :func:`mtp_chunk_loss` targets.
    """
    _require_torch()
    context = extract_base_mtp_context(
        base_model,
        input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        detach=detach,
        **kwargs,
    )
    is_stack = hasattr(stack_or_layer, "mtp_layers")
    if is_stack:
        layers = list(stack_or_layer.mtp_layers)
        if isinstance(layer_index, bool) or not isinstance(layer_index, int):
            raise TypeError("layer_index must be an integer")
        if not 0 <= layer_index < len(layers):
            raise IndexError(
                f"layer_index {layer_index} out of range for {len(layers)} MTP layers"
            )
        selected_layers = layers[: layer_index + 1]
    else:
        if layer_index not in (0, None):
            raise ValueError("layer_index > 0 requires an MTPStack with previous layers")
        selected_layers = [stack_or_layer]
        layer_index = 0

    resolved_embed = embed_tokens
    if resolved_embed is None and hasattr(stack_or_layer, "embed_tokens"):
        resolved_embed = stack_or_layer.embed_tokens
    if resolved_embed is None:
        resolved_embed = context.embed_tokens
    resolved_head = lm_head
    if resolved_head is None and hasattr(stack_or_layer, "lm_head"):
        resolved_head = stack_or_layer.lm_head
    if resolved_head is None:
        resolved_head = context.lm_head
    resolved_rotary = context.rotary_emb
    if resolved_rotary is None and hasattr(stack_or_layer, "rotary_emb"):
        resolved_rotary = stack_or_layer.rotary_emb

    outputs = _run_aligned_mtp_layers(
        selected_layers,
        context.hidden_states,
        input_ids,
        embed_tokens=resolved_embed,
        lm_head=resolved_head,
        position_ids=context.position_ids,
        attention_mask=context.attention_mask,
        position_embeddings=context.position_embeddings,
        rotary_emb=resolved_rotary,
        rope_position_ids=context.rope_position_ids,
    )
    output = outputs[layer_index] if layer_index < len(outputs) else None
    if output is None:
        raise ValueError(
            f"input sequence length {input_ids.shape[1]} is too short for MTP depth "
            f"{layer_index + 1} (needs at least {layer_index + 3} tokens)"
        )
    return output


# --------------------------------------------------------------------- stages


def freeze_parameters(model: Any) -> int:
    """Freeze all parameters; returns the number of frozen parameter tensors."""
    count = 0
    for param in model.parameters():
        param.requires_grad_(False)
        count += 1
    return count


def _is_mtp_stack_like(model: Any) -> bool:
    return hasattr(model, "mtp_layers") and any(
        callable(getattr(model, name, None))
        for name in ("init_from_base", "clone_mtp", "freeze_base")
    )


def _parse_mtp_layer_index(path: str) -> int | None:
    match = _MTP_LAYER_INDEX_RE.search(str(path))
    if not match:
        return None
    return int(match.group(1))


def set_stage_trainable(model: Any, stage: MTPStage) -> int:
    """Freeze everything and enable gradients only for ``stage.trainable``.

    For an :class:`MTPStack` the non-registered base model/embedding/lm_head
    are frozen through :meth:`MTPStack.freeze_base` as well.  MTP layers must
    be registered under names ``mtp_layers.0``, ``mtp_layers.1``, ... (for
    example a ``torch.nn.ModuleList`` attribute).  Returns the number of
    trainable parameter elements.
    """
    if stage.action not in {"init_from_base", "clone_previous", "train"}:
        raise ValueError(f"unknown MTP stage action {stage.action!r}")
    freeze_base = getattr(model, "freeze_base", None)
    if callable(freeze_base):
        freeze_base()
    freeze_parameters(model)
    trainable = 0
    prefixes = tuple(p + "." for p in stage.trainable)
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) or name == prefix[:-1] for prefix in prefixes):
            param.requires_grad_(True)
            trainable += int(param.numel())
    if trainable == 0:
        raise ValueError(
            f"MTP stage {stage.name!r} found no trainable parameters for {stage.trainable}"
        )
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


def clone_mtp_layers(model: Any, stage: MTPStage) -> Any:
    """Copy the source layer weights into the target layer for a stage.

    For an :class:`MTPStack`, ``init_from_base`` copies the base model's last
    full-attention decoder layer and final norm into ``mtp_layers.0`` and
    ``clone_previous`` clones MTP layer ``i-1`` into layer ``i``.  Plain
    legacy models with a registered ``mtp_layers`` ModuleList still receive the
    original module-level ``load_state_dict`` copy.
    """
    if stage.action not in {"init_from_base", "clone_previous"}:
        return None
    if _is_mtp_stack_like(model):
        if stage.action == "init_from_base":
            if callable(getattr(model, "init_from_base", None)):
                return model.init_from_base()
            raise ValueError("MTPStack-like model has no init_from_base method")
        source_index = _parse_mtp_layer_index(stage.source)
        target_index = _parse_mtp_layer_index(stage.target)
        if target_index is None:
            target_index = stage.index - 1
        if source_index is None:
            source_index = target_index - 1
        clone_mtp = getattr(model, "clone_mtp", None)
        if callable(clone_mtp):
            return clone_mtp(source_index, target_index)
        clone_previous = getattr(model, "clone_previous", None)
        if callable(clone_previous):
            return clone_previous(target_index)
        raise ValueError("MTPStack-like model has no clone_mtp/clone_previous method")

    import copy as _copy

    source = _resolve_module(model, stage.source)
    target = _resolve_module(model, stage.target)
    target.load_state_dict({k: v.detach().clone() for k, v in source.state_dict().items()})
    for attr in ("hidden_size", "config", "num_heads", "head_dim"):
        if hasattr(source, attr) and not hasattr(target, attr):
            try:
                setattr(target, attr, _copy.deepcopy(getattr(source, attr)))
            except Exception:  # noqa: BLE001
                pass
    return None


def run_mtp_stage(model: Any, stage: MTPStage) -> dict[str, Any]:
    """Apply one staged copy/freeze policy and return a telemetry record.

    Works with :class:`MTPStack` (preferred) and keeps the legacy behavior for
    plain models exposing a registered ``mtp_layers`` ModuleList.
    """
    if stage.action not in {"init_from_base", "clone_previous", "train"}:
        raise ValueError(f"unknown MTP stage action {stage.action!r}")
    if _is_mtp_stack_like(model):
        freeze_base = getattr(model, "freeze_base", None)
        if callable(freeze_base):
            freeze_base()
        freeze_parameters(model)
        clone_mtp_layers(model, stage)
        trainable = set_stage_trainable(model, stage)
    else:
        freeze_parameters(model)
        if stage.action in {"init_from_base", "clone_previous"}:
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
    "BaseMTPContext",
    "DEFAULT_MTP_LAYERS",
    "MAX_MTP_LAYERS",
    "MIMO_MTP_EARLY_WEIGHT",
    "MIMO_MTP_LATE_WEIGHT",
    "MIMO_MTP_SWITCH_TOKENS",
    "MTPChunkLoss",
    "MTPOutput",
    "MTPRMSNorm",
    "MTPStack",
    "MTPStage",
    "StagedMTPModule",
    "audit_pretrained_mtp",
    "clone_mtp_layers",
    "extract_base_hidden_states",
    "extract_base_mtp_context",
    "find_decoder_layers",
    "find_embed_tokens",
    "find_final_norm",
    "find_last_full_attention_layer",
    "find_lm_head",
    "find_rotary_emb",
    "freeze_parameters",
    "mtp_chunk_loss",
    "mtp_loss_weight",
    "run_mtp_stage",
    "run_mtp_step_from_base",
    "scaled_switch_tokens",
    "set_stage_trainable",
    "staged_mtp_schedule",
]
