"""White-box Cross-Frame Append-Only HybridCache & Activation-Gated Visual Policy for Qwen3.5.

Directly manipulates Qwen3.5's 3:1 hybrid attention architecture in PyTorch:
  - 75% Gated DeltaNet linear-attention layers: O(1) in-place conv_states + recurrent_states
  - 25% Full-Attention layers: append-only KV cache (DynamicLayer)
  - Cross-frame monotonic 3D M-RoPE position_ids stacked as 4-row [text_1d; T; H; W]
  - Zero copy.deepcopy per turn, zero history re-prefill, unified single-pass action + coordinate decode
  - White-box internal activation telemetry:
      * Pre-LLM ViT patch cosine/L2 drift (frame-to-frame visual change + max-patch localization)
      * Last-layer hidden state norm & cosine stability across long streams
      * DeltaNet recurrent state norm & exact GPU tensor memory breakdown (DeltaNet vs Full-Attn KV)
      * Action logit entropy & Wait-margin for 0-token <SILENT>/Wait early exit (with canonical [NOOP] commit)
      * Coordinate-digit entropy & no-effect visual feedback for dynamic dual-budget inspect (262K -> 1M px)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from ..holo_grounding import _CoordinateTokens, location_prompt
from ..omni_images import configure_image_pixels
from .qwen_stream_graphs import ImageGraph


ACTION_VOCAB: tuple[str, ...] = (
    "Click", "Wait", "Done", "Type", "Enter", "Tab", "Escape", "Space", "Left", "Right", "Up", "Down", "Scroll",
)


@dataclass
class ActivationTelemetry:
    """White-box internal signals captured directly from PyTorch forward tensors."""

    frame_idx: int
    seq_len: int
    pos_cursor: int
    visual_tokens: int
    pixel_budget: int
    full_visual_tokens: int = 0
    total_tokens_seen: int = 0
    patch_delta_mode: str = "dense"
    swa_compacted: bool = False
    speculative_vit_hit: bool = False
    # Pre-LLM ViT signals
    vis_cos_sim: float | None = None
    vis_max_patch_l2: float | None = None
    # Post-LLM hidden & cache signals
    hidden_l2_norm: float = 0.0
    hidden_cos_prev: float | None = None
    hidden_cos_first: float | None = None
    deltanet_state_norm: float = 0.0
    deltanet_mem_mb: float = 0.0
    full_attn_kv_mb: float = 0.0
    # Action distribution signals
    top_action: str = ""
    top_action_prob: float = 0.0
    top2_margin: float = 0.0
    action_entropy_norm: float = 0.0
    wait_prob: float = 0.0
    wait_margin: float = 0.0
    # Coordinate uncertainty signals (when Click is decoded)
    coord_entropy_x: float | None = None
    coord_entropy_y: float | None = None
    coord_min_prob: float | None = None
    # Dynamic gating outcomes
    early_exit_silent: bool = False
    triggered_inspect: bool = False
    inspect_reason: str = ""
    # Breakdown latencies (ms)
    vit_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    commit_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class HybridKVSnapshot:
    """Microsecond transactional checkpoint of a live HybridKVSession (DeltaNet clone + Full/Indexed-Attn KV lengths)."""

    deltanet_states: dict[int, dict[str, Any]]
    full_attn_kv_lens: dict[int, int]
    pos_cursor: int
    seq_len: int
    total_tokens_seen: int
    frame_count: int
    sink_len: int
    swa_compactions: int
    last_action_str: str
    last_click_norm1000: tuple[int, int] | None
    consecutive_no_effect: int
    pending_commit_ids: list[int]
    prev_vis_features: torch.Tensor | None
    prev_grid: torch.Tensor | None
    prev_pixel_budget: int
    prev_rgb_tiles: torch.Tensor | None
    prev_hidden: torch.Tensor | None
    first_hidden: torch.Tensor | None
    telemetry_len: int
    indexed_attn_states: dict[int, dict[str, Any]] = field(default_factory=dict)


@dataclass
class HybridKVSession:
    """Mutable per-session Append-Only live HybridCache state with optional O(1) Hybrid SWA."""

    task: str
    cache: Any = None
    pos_cursor: int = 0
    seq_len: int = 0
    total_tokens_seen: int = 0
    sink_len: int = 0
    swa_compactions: int = 0
    frame_count: int = 0
    prev_vis_features: torch.Tensor | None = None
    prev_grid: torch.Tensor | None = None
    prev_pixel_budget: int = 0
    prev_rgb_tiles: torch.Tensor | None = None
    prev_hidden: torch.Tensor | None = None
    first_hidden: torch.Tensor | None = None
    last_action_str: str = "NONE"
    last_click_norm1000: tuple[int, int] | None = None
    consecutive_no_effect: int = 0
    pending_commit_ids: list[int] = field(default_factory=list)
    telemetry: list[ActivationTelemetry] = field(default_factory=list)


def _clone_state_container(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [(v.detach().clone() if torch.is_tensor(v) else v) for v in obj]
    if isinstance(obj, tuple):
        return tuple((v.detach().clone() if torch.is_tensor(v) else v) for v in obj)
    return obj


def _restore_state_container(layer: Any, attr: str, saved: Any) -> None:
    cur = getattr(layer, attr, None)
    if torch.is_tensor(saved):
        if torch.is_tensor(cur) and cur.shape == saved.shape:
            cur.copy_(saved)
        else:
            setattr(layer, attr, saved.clone())
    elif isinstance(saved, dict):
        if isinstance(cur, dict):
            # Remove any keys added during aborted turn and restore saved tensors in-place
            for extra_k in list(cur.keys()):
                if extra_k not in saved:
                    del cur[extra_k]
            for k, v in saved.items():
                if torch.is_tensor(v):
                    if k in cur and torch.is_tensor(cur[k]) and cur[k].shape == v.shape:
                        cur[k].copy_(v)
                    else:
                        cur[k] = v.clone()
                else:
                    cur[k] = v
        else:
            setattr(layer, attr, _clone_state_container(saved))
    elif isinstance(saved, list):
        setattr(layer, attr, _clone_state_container(saved))
    elif isinstance(saved, tuple):
        setattr(layer, attr, _clone_state_container(saved))
    else:
        setattr(layer, attr, saved)


def _image_to_rgb_tiles(image: Image.Image, h_m: int, w_m: int, sub: int = 4) -> torch.Tensor:
    """Downsample RGB frame cleanly into (h_m, w_m, sub*sub*3) uint8 spatial tiles aligned 1:1 with ViT merged tokens."""
    small = image.convert("RGB").resize((w_m * sub, h_m * sub), Image.Resampling.BILINEAR)
    raw = torch.frombuffer(bytearray(small.tobytes()), dtype=torch.uint8).view(h_m, sub, w_m, sub, 3)
    return raw.permute(0, 2, 1, 3, 4).reshape(h_m, w_m, sub * sub * 3).contiguous()


def select_changed_visual_tokens(
    prev_vis: torch.Tensor | None,
    curr_vis: torch.Tensor,
    grid: torch.Tensor,
    *,
    merge_size: int = 2,
    cos_diff_thresh: float = 0.04,
    halo_radius: int = 1,
    max_keep_ratio: float = 0.65,
    prev_rgb_tiles: torch.Tensor | None = None,
    curr_rgb_tiles: torch.Tensor | None = None,
    rgb_pixel_thresh: int = 12,
) -> tuple[list[int] | None, str]:
    """Identify changed 2x2 merged visual patches on the exact 2D ViT grid.

    Prefers exact RGB spatial tile diffs (``prev_rgb_tiles`` vs ``curr_rgb_tiles``) when supplied,
    completely avoiding ViT global-attention feature bleed onto static background regions!
    Falls back to per-token ViT cosine distance when RGB tiles are unavailable.

    Returns ``(kept_indices, mode)`` where:
      - ``mode == "dense"`` and ``kept_indices is None``: full frame should be injected
      - ``mode == "sparse"``: only changed patches (+ spatial halo) should be injected with exact 3D M-RoPE
      - ``mode == "static"``: screen is unchanged; inject only 4 corner anchors (4 tokens vs ~220)
    """
    if prev_vis is None or prev_vis.shape != curr_vis.shape:
        return None, "dense"
    g = [int(x) for x in grid.reshape(-1).tolist()]
    if len(g) != 3 or g[0] != 1:
        return None, "dense"
    h_m = g[1] // merge_size
    w_m = g[2] // merge_size
    n_tokens = int(curr_vis.shape[0])
    if h_m <= 0 or w_m <= 0 or h_m * w_m != n_tokens:
        return None, "dense"

    corner_anchors = sorted({0, max(0, w_m - 1), max(0, (h_m - 1) * w_m), max(0, n_tokens - 1)})

    if (
        prev_rgb_tiles is not None
        and curr_rgb_tiles is not None
        and prev_rgb_tiles.shape == curr_rgb_tiles.shape
        and prev_rgb_tiles.shape[:2] == (h_m, w_m)
    ):
        tile_diff = (prev_rgb_tiles.to(torch.int16) - curr_rgb_tiles.to(torch.int16)).abs().max(dim=-1).values
        max_px = int(tile_diff.max().item())
        if max_px == 0:
            return corner_anchors, "static"
        changed = (tile_diff > int(rgb_pixel_thresh)).float().view(1, 1, h_m, w_m)
        if int(changed.sum().item()) == 0:
            return corner_anchors, "static"
    else:
        diff = 1.0 - F.cosine_similarity(prev_vis.float(), curr_vis.float(), dim=-1)
        max_diff = float(diff.max().item())
        if max_diff < 1e-4:
            return corner_anchors, "static"
        changed = (diff > float(cos_diff_thresh)).float().view(1, 1, h_m, w_m)
        if int(changed.sum().item()) == 0:
            top_k = diff.topk(min(2, n_tokens)).indices.tolist()
            return sorted(set(corner_anchors) | set(int(i) for i in top_k)), "static"

    if halo_radius > 0:
        k = 2 * int(halo_radius) + 1
        changed = F.max_pool2d(changed, kernel_size=k, stride=1, padding=int(halo_radius))

    kept = changed.flatten().nonzero(as_tuple=False).squeeze(-1).tolist()
    if len(kept) <= int(n_tokens * float(max_keep_ratio)):
        return [int(i) for i in kept], "sparse"
    return None, "dense"


def enable_fla_triton_conv1d_kernels() -> dict[str, bool]:
    """Bridge transformers Qwen3.5 causal_conv1d_fn/update to fla pure-Triton kernels with exactness guard.

    Returns dict of active kernel flags: ``{"fla_gated_delta": bool, "triton_conv1d_fn": bool, "triton_conv1d_update": bool}``.
    """
    status = {"fla_gated_delta": False, "triton_conv1d_fn": False, "triton_conv1d_update": False}
    try:
        import fla  # noqa: F401
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule  # noqa: F401
        status["fla_gated_delta"] = True
    except Exception:
        return status

    if not torch.cuda.is_available():
        return status

    try:
        from fla.modules.causal_conv1d import (
            causal_conv1d as fla_conv1d_fn,
            causal_conv1d_update as fla_conv1d_update,
        )
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m35
    except Exception:
        return status

    # NOTE: We intentionally keep PyTorch's native cuDNN F.conv1d for multi-token prefill
    # (`causal_conv1d_fn`), because fla's Triton conv1d requires (B,D,L)<->(B,L,D) transposes
    # across 24 layers (+3-5 ms slower than cuDNN on 256-token chunks), while bridging
    # `causal_conv1d_update` (1-token cached decode) directly to fla's in-place Triton kernel!
    orig_upd = getattr(m35, "_orig_causal_conv1d_update", m35.causal_conv1d_update)
    if not hasattr(m35, "_orig_causal_conv1d_update"):
        m35._orig_causal_conv1d_update = orig_upd

    def _triton_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
        x_b1d = hidden_states.transpose(1, 2).contiguous()
        res = fla_conv1d_update(
            x=x_b1d,
            cache=conv_state,
            weight=weight,
            bias=bias,
            activation=activation,
        )
        y_b1d = res[0] if isinstance(res, tuple) else res
        return y_b1d.transpose(1, 2).to(hidden_states.dtype)

    try:
        with torch.inference_mode():
            x_u = torch.randn(1, 64, 1, device="cuda", dtype=torch.bfloat16)
            s_ref = torch.randn(1, 64, 4, device="cuda", dtype=torch.bfloat16)
            s_got = s_ref.clone()
            w_u = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16)
            b_u = torch.randn(64, device="cuda", dtype=torch.bfloat16)
            ref_u = orig_upd(x_u, s_ref, w_u, b_u, activation="silu")
            got_u = _triton_conv1d_update(x_u, s_got, w_u, b_u, activation="silu")
            out_err = float((ref_u.float() - got_u.float()).abs().max().item())
            st_err = float((s_ref.float() - s_got.float()).abs().max().item())
            if out_err < 5e-2 and st_err < 1e-3:
                m35.causal_conv1d_update = _triton_conv1d_update
                status["triton_conv1d_update"] = True
    except Exception:
        pass

    return status


def _iter_state_tensors(obj: Any) -> list[torch.Tensor]:
    if torch.is_tensor(obj):
        return [obj]
    if isinstance(obj, dict):
        return [t for t in obj.values() if torch.is_tensor(t)]
    if isinstance(obj, (list, tuple)):
        return [t for t in obj if torch.is_tensor(t)]
    return []


def measure_hybrid_cache_memory(cache: Any, layer_types: list[str]) -> tuple[float, float, float]:
    """Inspect actual GPU tensor memory of DeltaNet vs Full-Attention layers + DeltaNet state norm.

    Supports transformers 5.x DynamicRecurrentLayer (dict-valued conv_states/recurrent_states)
    as well as list/tuple/tensor layouts.
    Returns (deltanet_mem_mb, full_attn_kv_mb, mean_deltanet_recurrent_norm).
    """
    if cache is None or not hasattr(cache, "layers"):
        return 0.0, 0.0, 0.0
    delta_bytes = 0
    full_bytes = 0
    rec_norms: list[float] = []

    for kind, layer in zip(layer_types, cache.layers):
        if kind == "linear_attention":
            for attr in ("conv_states", "conv_state"):
                for t in _iter_state_tensors(getattr(layer, attr, None)):
                    delta_bytes += t.numel() * t.element_size()
            for attr in ("recurrent_states", "recurrent_state"):
                for t in _iter_state_tensors(getattr(layer, attr, None)):
                    delta_bytes += t.numel() * t.element_size()
                    rec_norms.append(float(t.float().norm().item()))
        elif kind in ("full_attention", "indexed_attention"):
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if torch.is_tensor(k):
                full_bytes += k.numel() * k.element_size()
            if torch.is_tensor(v):
                full_bytes += v.numel() * v.element_size()
            for attr in ("compressed_states", "compression_tails"):
                for t in _iter_state_tensors(getattr(layer, attr, None)):
                    full_bytes += t.numel() * t.element_size()

    mean_norm = sum(rec_norms) / len(rec_norms) if rec_norms else 0.0
    return delta_bytes / (1024**2), full_bytes / (1024**2), mean_norm


def _shannon_entropy_norm(logits: torch.Tensor) -> tuple[float, float, float, int]:
    """Return (normalized_entropy, top1_prob, top1_top2_margin, argmax_idx)."""
    probs = F.softmax(logits.float(), dim=-1)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    ent = float(-(probs * log_probs).sum().item())
    max_ent = math.log(max(2, int(logits.numel())))
    top2 = torch.topk(probs, k=min(2, int(logits.numel())))
    p1 = float(top2.values[0].item())
    p2 = float(top2.values[1].item()) if top2.values.numel() > 1 else 0.0
    idx = int(logits.argmax().item())
    return ent / max_ent, p1, p1 - p2, idx


def _build_qwen4_single_gpu_device_map(model_dir: Path, gpu_idx: int = 0) -> dict[str, int | str]:
    """Build a non-overlapping device_map placing Qwen4's giant 20B n-gram table on CPU and all compute layers on one GPU."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    with init_empty_weights():
        empty = Qwen4MoeForConditionalGeneration(cfg)
    dmap: dict[str, int | str] = {}

    def _walk(mod: Any, prefix: str) -> None:
        if prefix.endswith("ngram_embedding"):
            dmap[prefix] = "cpu"
            return
        has_ngram = any("ngram_embedding" in n for n, _ in mod.named_modules())
        if not has_ngram:
            if prefix:
                dmap[prefix] = gpu_idx
            return
        for name, child in mod.named_children():
            _walk(child, f"{prefix}.{name}" if prefix else name)
        for name, _ in mod.named_parameters(recurse=False):
            dmap[f"{prefix}.{name}" if prefix else name] = gpu_idx
        for name, _ in mod.named_buffers(recurse=False):
            dmap[f"{prefix}.{name}" if prefix else name] = gpu_idx

    _walk(empty, "")
    return dmap


def _pin_qwen4_ngram_on_cpu(model: Any) -> list[str]:
    """Detach accelerate offload hooks so Qwen4 ngram_embedding stays permanently on CPU (0 GPU transfer, ~1 ms lookup)."""
    from accelerate.hooks import remove_hook_from_module

    pinned: list[str] = []
    for name, mod in model.named_modules():
        if name.endswith("ngram_embedding") and hasattr(mod, "_hf_hook"):
            hook = mod._hf_hook
            wmap = getattr(hook, "weights_map", None)
            w = wmap["weight"] if (wmap is not None and "weight" in wmap) else None
            remove_hook_from_module(mod, recurse=True)
            if w is not None:
                mod.weight = torch.nn.Parameter(w.to("cpu"), requires_grad=False)
            pinned.append(name)
    remove_hook_from_module(model, recurse=True)
    return pinned


class QwenHybridKVEngine:
    """White-box Qwen3.5 / Qwen4-MoE engine with true cross-frame Append-Only HybridCache and activation gating."""

    def __init__(
        self,
        model_dir: str,
        *,
        cruise_pixels: int = 262144,
        inspect_pixels: int = 1048576,
        dtype: torch.dtype = torch.bfloat16,
        use_vision_graph: bool = True,
        swa_full_kv_tokens: int = 0,
        enable_patch_delta: bool = False,
        patch_delta_thresh: float = 0.04,
        patch_delta_halo: int = 1,
        patch_delta_max_keep: float = 0.65,
        enable_triton_conv1d: bool = True,
        device: str = "cuda",
    ) -> None:
        path = Path(model_dir).expanduser()
        cfg_file = path / "config.json"
        if not path.is_dir() or not cfg_file.is_file():
            raise ValueError(f"Expected local Qwen3.5 / Qwen4-MoE checkpoint directory: {model_dir}")

        raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.model_type = str(raw_cfg.get("model_type") or "")
        self.is_qwen4_moe = self.model_type == "qwen4_moe"
        self.model_name = path.name

        self.model_dir = str(path)
        self.cruise_pixels = int(cruise_pixels)
        self.inspect_pixels = int(inspect_pixels)
        self.dtype = dtype
        self.device = torch.device(device)
        self.use_vision_graph = bool(use_vision_graph and dtype == torch.bfloat16 and not self.is_qwen4_moe)
        self.swa_full_kv_tokens = max(0, int(swa_full_kv_tokens))
        self.enable_patch_delta = bool(enable_patch_delta)
        self.patch_delta_thresh = float(patch_delta_thresh)
        self.patch_delta_halo = max(0, int(patch_delta_halo))
        self.patch_delta_max_keep = float(patch_delta_max_keep)

        from transformers import AutoProcessor

        if self.is_qwen4_moe:
            from transformers import Qwen4MoeForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=True)
            configure_image_pixels(self.processor, self.cruise_pixels)
            self.tokenizer = self.processor.tokenizer

            gpu_idx = int(self.device.index or 0) if self.device.type == "cuda" else 0
            dmap = _build_qwen4_single_gpu_device_map(path, gpu_idx=gpu_idx)
            hub_kernels_ok = False
            try:
                model = Qwen4MoeForConditionalGeneration.from_pretrained(
                    path,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype=dtype,
                    device_map=dmap,
                    attn_implementation="sdpa",
                    use_kernels=True,
                ).eval().requires_grad_(False)
                hub_kernels_ok = True
            except Exception:
                model = Qwen4MoeForConditionalGeneration.from_pretrained(
                    path,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype=dtype,
                    device_map=dmap,
                    attn_implementation="sdpa",
                    use_kernels=False,
                ).eval().requires_grad_(False)
            pinned = _pin_qwen4_ngram_on_cpu(model)
            self.kernels_active = {
                "fla_gated_delta": hub_kernels_ok,
                "hf_hub_kernels": hub_kernels_ok,
                "qwen4_cpu_ngram": bool(pinned),
            }
        else:
            self.kernels_active = (
                enable_fla_triton_conv1d_kernels()
                if (enable_triton_conv1d and device.startswith("cuda"))
                else {"fla_gated_delta": False, "triton_conv1d_fn": False, "triton_conv1d_update": False}
            )
            from transformers import Qwen3_5ForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            configure_image_pixels(self.processor, self.cruise_pixels)
            self.tokenizer = self.processor.tokenizer

            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=dtype,
                attn_implementation="sdpa",
            ).eval().requires_grad_(False)
            model.to(self.device)

        self.model = model
        self.core = model.model
        self.lang = self.core.language_model
        self.lm_head = model.lm_head
        self.embed_tokens = self.core.get_input_embeddings()
        self.image_id = int(model.config.image_token_id)
        self.layer_types = list(model.config.text_config.layer_types)
        self.num_linear_layers = self.layer_types.count("linear_attention")
        self.num_full_layers = sum(1 for k in self.layer_types if k in ("full_attention", "indexed_attention"))
        self.has_indexed_attention = "indexed_attention" in self.layer_types
        self._pass_ple_input_ids = bool(getattr(model.config.text_config, "ple_layer_ids", None))
        self.cache_arg = "cache" if "cache" in inspect.signature(self.lang.forward).parameters else "past_key_values"

        # Precompute compact action projection and coordinate digit projection on GPU
        self.action_words = ACTION_VOCAB
        word_ids = [self.tokenizer.encode(w, add_special_tokens=False) for w in self.action_words]
        if any(len(ids) != 1 for ids in word_ids):
            raise ValueError(f"Non-single-token action word in {self.action_words}")
        self.action_token_ids = [ids[0] for ids in word_ids]
        self.action_proj = self.lm_head.weight[self.action_token_ids].detach().float()

        self.coordinate = _CoordinateTokens(self.tokenizer)
        self.coord_proj = self.lm_head.weight[self.coordinate.vocab].detach().float()
        self.coord_prefix_ids = self.coordinate.parts[0]  # tokens for '{"x":'

        # Cache of special framing token IDs matching Qwen3.5 chat template exactly
        self._tok_im_start = self._encode_exact("<|im_start|>")
        self._tok_im_end = self._encode_exact("<|im_end|>")
        self._tok_vis_start = self._encode_exact("<|vision_start|>")
        self._tok_vis_end = self._encode_exact("<|vision_end|>")
        self._tok_nl = self.tokenizer.encode("\n", add_special_tokens=False)
        self._tok_user_hdr = self.tokenizer.encode("<|im_start|>user\n<|vision_start|>", add_special_tokens=False)
        self._tok_vis_end_nl = self.tokenizer.encode("<|vision_end|>", add_special_tokens=False)
        self._tok_asst_hdr = self.tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
        )
        # Verify exact chat template assistant header from tokenizer itself
        sample_chat = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "PING"}]}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        # Extract exact delimiter strings around image and assistant generation prompt
        before_ping, after_ping = sample_chat.split("PING", 1)
        self._asst_open_str = after_ping
        self._tok_asst_open = self.tokenizer.encode(self._asst_open_str, add_special_tokens=False)
        self._tok_turn_close = self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)

        # Optional CUDA Graph for fixed-geometry cruise ViT encoding
        self._vision_graphs: dict[tuple[int, int, int], ImageGraph] = {}

    def _encode_exact(self, token_str: str) -> int:
        tid = self.tokenizer.convert_tokens_to_ids(token_str)
        if not isinstance(tid, int) or tid < 0:
            ids = self.tokenizer.encode(token_str, add_special_tokens=False)
            return ids[0]
        return tid

    def encode_image(self, image: Image.Image, *, pixel_budget: int | None = None) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Encode one RGB frame through Qwen3.5 ViT (uses CUDA Graph at cruise geometry when enabled)."""
        budget = int(pixel_budget or self.cruise_pixels)
        configure_image_pixels(self.processor, budget)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            inputs = self.processor.image_processor(images=[image.convert("RGB")], return_tensors="pt")
            grid = inputs["image_grid_thw"]  # CPU (1, 3)
            pixels = inputs["pixel_values"].to(self.device, dtype=self.dtype)
            key = tuple(int(x) for x in grid.reshape(-1).tolist())

            features: torch.Tensor | None = None
            if self.use_vision_graph and budget == self.cruise_pixels and len(key) == 3 and key[0] == 1:
                if key not in self._vision_graphs and len(self._vision_graphs) < 2:
                    try:
                        g = ImageGraph(self.core.visual, pixels, grid)
                        self._vision_graphs[key] = g
                    except Exception:
                        self.use_vision_graph = False
                if key in self._vision_graphs:
                    features = self._vision_graphs[key].run(pixels)

            if features is None:
                features = self.core.get_image_features(
                    pixels, grid.to(self.device), return_dict=True
                ).pooler_output[0]

        torch.cuda.synchronize()
        vit_ms = (time.perf_counter() - t0) * 1000.0
        return grid, features, vit_ms

    def _build_4d_positions(
        self,
        ids: torch.Tensor,
        grid: torch.Tensor | None,
        seq_offset: int,
        pos_cursor: int,
    ) -> tuple[torch.Tensor, int]:
        """Construct exact 4-row position_ids [text_1d; T; H; W] for Qwen3_5TextModel.forward.

        Guarantees exact additive equivalence with full-sequence get_rope_index.
        """
        seq_len = int(ids.shape[1])
        text_pos = (torch.arange(seq_len, device=self.device, dtype=torch.long) + seq_offset).view(1, 1, -1)
        if grid is None:
            mrope = (torch.arange(seq_len, device=self.device, dtype=torch.long) + pos_cursor).view(1, 1, -1).expand(3, 1, -1)
            next_cursor = pos_cursor + seq_len
        else:
            types = ids.eq(self.image_id).to(dtype=torch.long)
            rel_pos, _ = self.core.get_rope_index(ids, types, image_grid_thw=grid)
            mrope = rel_pos.to(self.device) + pos_cursor
            # Exact next cursor matches get_rope_index's current_pos tracking:
            # if sequence ends with text token (always true here), max(mrope) + 1 == exact current_pos
            next_cursor = int(mrope.max().item()) + 1
        pos4 = torch.cat([text_pos, mrope], dim=0)  # (4, 1, seq_len)
        return pos4, next_cursor

    def _forward_chunk(
        self,
        ids: torch.Tensor,
        *,
        vis_features: torch.Tensor | None,
        grid: torch.Tensor | None,
        cache: Any,
        seq_offset: int,
        pos_cursor: int,
        precomputed_pos4: torch.Tensor | None = None,
        precomputed_next_cursor: int | None = None,
    ) -> tuple[torch.Tensor, Any, int, int]:
        """Run one incremental forward chunk into ``cache`` without recomputing prior tokens."""
        ids_gpu = ids.to(self.device)
        embeds = self.embed_tokens(ids_gpu)
        if vis_features is not None:
            mask = ids_gpu[0].eq(self.image_id)
            if int(mask.sum().item()) != int(vis_features.shape[0]):
                raise ValueError(
                    f"Image token count mismatch: placeholders={int(mask.sum().item())} vs features={int(vis_features.shape[0])}"
                )
            embeds = embeds.clone()
            embeds[0, mask] = vis_features.to(device=embeds.device, dtype=embeds.dtype)

        if precomputed_pos4 is not None and precomputed_next_cursor is not None:
            pos4 = precomputed_pos4
            next_cursor = int(precomputed_next_cursor)
        else:
            pos4, next_cursor = self._build_4d_positions(ids, grid, seq_offset, pos_cursor)
        fwd_kwargs: dict[str, Any] = {
            "inputs_embeds": embeds,
            "position_ids": pos4,
            "use_cache": True,
            "return_dict": True,
            self.cache_arg: cache,
        }
        if self._pass_ple_input_ids:
            fwd_kwargs["ple_input_ids"] = ids_gpu
        out = self.lang(**fwd_kwargs)
        new_seq_len = seq_offset + int(ids.shape[1])
        return out.last_hidden_state, getattr(out, self.cache_arg), new_seq_len, next_cursor

    def compact_full_attn_kv(
        self,
        session: HybridKVSession,
        *,
        max_kv_tokens: int | None = None,
        incoming_tokens: int = 0,
    ) -> int:
        """Enforce O(1) bounded Hybrid SWA on the 8 Full-Attention layers while leaving all 24 DeltaNet layers untouched!

        Keeps the pinned Attention Sink ``[:session.sink_len]`` plus the most recent sliding tail
        ``[-(target - sink_len):]`` with baked RoPE positions intact. ``session.pos_cursor`` continues
        advancing monotonically; ``session.seq_len`` tracks the exact cached KV length for causal masking.
        Returns the number of evicted KV tokens (0 if no compaction was needed).
        """
        limit = int(self.swa_full_kv_tokens if max_kv_tokens is None else max_kv_tokens)
        if limit <= 0 or session.cache is None or not hasattr(session.cache, "layers"):
            return 0
        target = max(session.sink_len + 64, limit - max(0, int(incoming_tokens)))
        if session.seq_len <= target:
            return 0
        keep_tail = max(1, target - session.sink_len)
        new_len = session.sink_len + keep_tail
        evicted = 0
        for kind, layer in zip(self.layer_types, session.cache.layers):
            if kind != "full_attention":
                continue
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if torch.is_tensor(k) and torch.is_tensor(v) and k.shape[2] > new_len:
                evicted = max(evicted, int(k.shape[2]) - new_len)
                layer.keys = torch.cat(
                    [k[:, :, : session.sink_len, :], k[:, :, -keep_tail:, :]], dim=2
                ).contiguous()
                layer.values = torch.cat(
                    [v[:, :, : session.sink_len, :], v[:, :, -keep_tail:, :]], dim=2
                ).contiguous()
        if evicted > 0:
            session.seq_len = new_len
            session.swa_compactions += 1
        return evicted

    def snapshot_session(self, session: HybridKVSession) -> HybridKVSnapshot:
        """Take a microsecond transactional snapshot of DeltaNet states (clone) + Full/Indexed-Attn KV lengths."""
        delta_snap: dict[int, dict[str, Any]] = {}
        full_lens: dict[int, int] = {}
        indexed_snap: dict[int, dict[str, Any]] = {}
        with torch.inference_mode():
            if session.cache is not None and hasattr(session.cache, "layers"):
                for idx, (kind, layer) in enumerate(zip(self.layer_types, session.cache.layers)):
                    if kind == "linear_attention":
                        layer_d: dict[str, Any] = {}
                        for attr in (
                            "conv_states",
                            "conv_state",
                            "recurrent_states",
                            "recurrent_state",
                            "cumulative_length_linear",
                            "is_conv_states_initialized",
                            "is_recurrent_states_initialized",
                            "has_previous_state",
                        ):
                            if hasattr(layer, attr):
                                val = getattr(layer, attr)
                                if val is not None:
                                    layer_d[attr] = _clone_state_container(val)
                        delta_snap[idx] = layer_d
                    elif kind in ("full_attention", "indexed_attention"):
                        k = getattr(layer, "keys", None)
                        full_lens[idx] = int(k.shape[2]) if torch.is_tensor(k) else 0
                        if kind == "indexed_attention":
                            idx_d: dict[str, Any] = {}
                            for attr in ("compressed_states", "compression_tails"):
                                if hasattr(layer, attr):
                                    val = getattr(layer, attr)
                                    if val is not None:
                                        idx_d[attr] = _clone_state_container(val)
                            indexed_snap[idx] = idx_d
        return HybridKVSnapshot(
            deltanet_states=delta_snap,
            full_attn_kv_lens=full_lens,
            pos_cursor=session.pos_cursor,
            seq_len=session.seq_len,
            total_tokens_seen=session.total_tokens_seen,
            frame_count=session.frame_count,
            sink_len=session.sink_len,
            swa_compactions=session.swa_compactions,
            last_action_str=session.last_action_str,
            last_click_norm1000=session.last_click_norm1000,
            consecutive_no_effect=session.consecutive_no_effect,
            pending_commit_ids=list(session.pending_commit_ids),
            prev_vis_features=session.prev_vis_features,
            prev_grid=session.prev_grid,
            prev_pixel_budget=session.prev_pixel_budget,
            prev_rgb_tiles=session.prev_rgb_tiles,
            prev_hidden=session.prev_hidden,
            first_hidden=session.first_hidden,
            telemetry_len=len(session.telemetry),
            indexed_attn_states=indexed_snap,
        )

    def rollback_session(self, session: HybridKVSession, snapshot: HybridKVSnapshot) -> float:
        """Atomically roll back DeltaNet states and Full/Indexed-Attn KV caches to ``snapshot`` (returns elapsed ms)."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            if session.cache is not None and hasattr(session.cache, "layers"):
                for idx, (kind, layer) in enumerate(zip(self.layer_types, session.cache.layers)):
                    if kind == "linear_attention" and idx in snapshot.deltanet_states:
                        for attr, saved_val in snapshot.deltanet_states[idx].items():
                            _restore_state_container(layer, attr, saved_val)
                    elif kind in ("full_attention", "indexed_attention") and idx in snapshot.full_attn_kv_lens:
                        snap_len = snapshot.full_attn_kv_lens[idx]
                        k = getattr(layer, "keys", None)
                        v = getattr(layer, "values", None)
                        if torch.is_tensor(k) and torch.is_tensor(v) and k.shape[2] > snap_len:
                            layer.keys = k[:, :, :snap_len, :].contiguous() if snap_len > 0 else None
                            layer.values = v[:, :, :snap_len, :].contiguous() if snap_len > 0 else None
                        if kind == "indexed_attention" and idx in snapshot.indexed_attn_states:
                            for attr, saved_val in snapshot.indexed_attn_states[idx].items():
                                _restore_state_container(layer, attr, saved_val)
                            hist = getattr(layer, "compression_history", None)
                            if isinstance(hist, dict):
                                hist.clear()
                            elif isinstance(hist, list):
                                hist.clear()
        session.pos_cursor = snapshot.pos_cursor
        session.seq_len = snapshot.seq_len
        session.total_tokens_seen = snapshot.total_tokens_seen
        session.frame_count = snapshot.frame_count
        session.sink_len = snapshot.sink_len
        session.swa_compactions = snapshot.swa_compactions
        session.last_action_str = snapshot.last_action_str
        session.last_click_norm1000 = snapshot.last_click_norm1000
        session.consecutive_no_effect = snapshot.consecutive_no_effect
        session.pending_commit_ids = list(snapshot.pending_commit_ids)
        session.prev_vis_features = snapshot.prev_vis_features
        session.prev_grid = snapshot.prev_grid
        session.prev_pixel_budget = snapshot.prev_pixel_budget
        session.prev_rgb_tiles = snapshot.prev_rgb_tiles
        session.prev_hidden = snapshot.prev_hidden
        session.first_hidden = snapshot.first_hidden
        del session.telemetry[snapshot.telemetry_len :]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def build_system_prefix_ids(self, system_prompt: str) -> torch.Tensor:
        if getattr(self, "is_qwen4_moe", False) and "Reasoning effort" not in system_prompt:
            system_prompt = f"Reasoning effort is set to off.\n{system_prompt}"
        text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([ids], dtype=torch.long)

    def build_frame_turn_ids(self, num_vis_tokens: int, user_text: str) -> torch.Tensor:
        clean_text = user_text.replace("<|", "< |")
        text_ids = self.tokenizer.encode(clean_text, add_special_tokens=False)
        seq = (
            self._tok_user_hdr
            + [self.image_id] * num_vis_tokens
            + self._tok_vis_end_nl
            + text_ids
            + self._tok_asst_open
        )
        return torch.tensor([seq], dtype=torch.long)

    def build_assistant_commit_ids(self, action_text: str) -> torch.Tensor:
        ids = self.tokenizer.encode(action_text, add_special_tokens=False) + self._tok_turn_close
        return torch.tensor([ids], dtype=torch.long)

    def init_session(self, task: str, *, system_prompt: str | None = None) -> HybridKVSession:
        """Create a live Append-Only HybridCache session and prefill the immutable system+task prefix once."""
        from transformers import DynamicCache

        sys_text = system_prompt or (
            "You are a high-frequency pixel-only GUI control agent observing a continuous video stream.\n"
            f"Goal: {task}\n"
            "Rules:\n"
            "- On each new frame, pick ONE action word from: "
            + ", ".join(self.action_words)
            + ".\n"
            "- If the page is still loading or no action is needed yet, choose Wait.\n"
            "- If the goal is already visibly completed on screen, choose Done.\n"
            "- If Click, reply: Click: <short visual description of the clickable UI element> (never output coordinates).\n"
            "- Never repeat an action that already completed a prior step; always advance to the next step."
        )
        sys_ids = self.build_system_prefix_ids(sys_text)
        cache = DynamicCache(config=self.lang.config)
        with torch.inference_mode():
            _, cache, seq_len, pos_cursor = self._forward_chunk(
                sys_ids,
                vis_features=None,
                grid=None,
                cache=cache,
                seq_offset=0,
                pos_cursor=0,
            )
        return HybridKVSession(
            task=task,
            cache=cache,
            pos_cursor=pos_cursor,
            seq_len=seq_len,
            total_tokens_seen=seq_len,
            sink_len=seq_len,
        )

    def append_frame_step(
        self,
        session: HybridKVSession,
        image: Image.Image,
        step_text: str,
        *,
        pixel_budget: int | None = None,
        precomputed_vis: tuple[torch.Tensor, torch.Tensor, float] | None = None,
        use_patch_delta: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, float], ActivationTelemetry, torch.Tensor, torch.Tensor]:
        """Incrementally inject one frame into the live HybridCache and inspect internal activations.

        Supports:
          - Background pre-encoded ViT features via ``precomputed_vis=(grid, vis_features, vit_ms)``
          - Exact 3D M-RoPE Patch-Delta sparse visual token injection (``use_patch_delta``)
          - Bounded O(1) Hybrid SWA compaction on the 8 Full-Attention layers (24 DeltaNet layers untouched)
        Returns (last_hidden, action_scores_dict, telemetry, grid, full_vis_features).
        """
        budget = int(pixel_budget or self.cruise_pixels)
        t_all0 = time.perf_counter()
        do_sparse = self.enable_patch_delta if use_patch_delta is None else bool(use_patch_delta)
        merge_size = int(getattr(self.processor.image_processor, "merge_size", 2))

        # Fast exact RGB-tile check BEFORE ViT: whenever the screen is 100% pixel-identical at the
        # same budget, reuse prev_vis_features directly (0 ms ViT!) with zero numerical loss —
        # works cleanly in BOTH dense mode (full cached features) and sparse patch-delta mode.
        curr_rgb_tiles: torch.Tensor | None = None
        reused_static_vit = False
        if (
            precomputed_vis is None
            and session.prev_vis_features is not None
            and session.prev_grid is not None
            and session.prev_rgb_tiles is not None
            and session.prev_pixel_budget == budget
        ):
            g_prev = [int(x) for x in session.prev_grid.reshape(-1).tolist()]
            if len(g_prev) == 3 and g_prev[0] == 1:
                h_m, w_m = g_prev[1] // merge_size, g_prev[2] // merge_size
                if h_m > 0 and w_m > 0:
                    curr_rgb_tiles = _image_to_rgb_tiles(image, h_m, w_m)
                    if curr_rgb_tiles.shape == session.prev_rgb_tiles.shape and torch.equal(
                        curr_rgb_tiles, session.prev_rgb_tiles
                    ):
                        grid, vis_features, vit_ms = session.prev_grid, session.prev_vis_features, 0.0
                        reused_static_vit = True

        speculative_hit = (precomputed_vis is not None) or reused_static_vit
        if not reused_static_vit:
            if precomputed_vis is not None:
                grid, vis_features, vit_ms = precomputed_vis
            else:
                grid, vis_features, vit_ms = self.encode_image(image, pixel_budget=budget)
            g_cur = [int(x) for x in grid.reshape(-1).tolist()]
            if len(g_cur) == 3 and g_cur[0] == 1:
                h_m, w_m = g_cur[1] // merge_size, g_cur[2] // merge_size
                if h_m > 0 and w_m > 0 and (curr_rgb_tiles is None or curr_rgb_tiles.shape[:2] != (h_m, w_m)):
                    curr_rgb_tiles = _image_to_rgb_tiles(image, h_m, w_m)

        full_vis_count = int(vis_features.shape[0])

        # Pre-LLM ViT patch cosine similarity & localized max-patch drift
        vis_cos: float | None = None
        vis_max_l2: float | None = None
        if session.prev_vis_features is not None and session.prev_vis_features.shape == vis_features.shape:
            if reused_static_vit:
                vis_cos = 1.0
                vis_max_l2 = 0.0
            else:
                a = session.prev_vis_features.float()
                b = vis_features.float()
                vis_cos = float(F.cosine_similarity(a, b, dim=-1).mean().item())
                vis_max_l2 = float((a - b).norm(dim=-1).max().item())

        # Optional Patch-Delta sparse token selection preserving exact 3D M-RoPE coordinates
        kept_indices: list[int] | None = None
        patch_mode = "dense"
        if do_sparse and session.frame_count >= 1:
            kept_indices, patch_mode = select_changed_visual_tokens(
                session.prev_vis_features,
                vis_features,
                grid,
                merge_size=merge_size,
                cos_diff_thresh=self.patch_delta_thresh,
                halo_radius=self.patch_delta_halo,
                max_keep_ratio=self.patch_delta_max_keep,
                prev_rgb_tiles=session.prev_rgb_tiles,
                curr_rgb_tiles=curr_rgb_tiles,
            )

        pending_prefix = list(session.pending_commit_ids)
        session.pending_commit_ids.clear()

        full_turn_ids = self.build_frame_turn_ids(full_vis_count, step_text)
        if pending_prefix:
            full_turn_ids = torch.cat([torch.tensor([pending_prefix], dtype=torch.long), full_turn_ids], dim=1)

        if kept_indices is not None:
            # Slice visual placeholders & exact 3D M-RoPE coordinates from full_turn_ids
            injected_vis = vis_features[kept_indices]
            img_positions = full_turn_ids[0].eq(self.image_id).nonzero(as_tuple=False).squeeze(-1).tolist()
            first_img_pos = img_positions[0]
            last_img_pos = img_positions[-1]
            keep_seq_idx = (
                list(range(0, first_img_pos))
                + [first_img_pos + idx for idx in kept_indices]
                + list(range(last_img_pos + 1, int(full_turn_ids.shape[1])))
            )
            turn_ids = full_turn_ids[:, keep_seq_idx]

            # Compact Full-Attn KV BEFORE building text_pos so text_pos aligns 1:1 with cache.get_seq_length()
            evicted = self.compact_full_attn_kv(session, incoming_tokens=int(turn_ids.shape[1]))

            full_types = full_turn_ids.eq(self.image_id).to(dtype=torch.long)
            full_rel_pos, _ = self.core.get_rope_index(full_turn_ids, full_types, image_grid_thw=grid)
            sparse_mrope = full_rel_pos[:, :, keep_seq_idx].to(self.device) + session.pos_cursor
            next_cursor = int(full_rel_pos.max().item()) + session.pos_cursor + 1
            text_pos = (
                torch.arange(int(turn_ids.shape[1]), device=self.device, dtype=torch.long) + session.seq_len
            ).view(1, 1, -1)
            precomputed_pos4 = torch.cat([text_pos, sparse_mrope], dim=0)
            precomputed_next_cursor: int | None = next_cursor
        else:
            injected_vis = vis_features
            turn_ids = full_turn_ids
            evicted = self.compact_full_attn_kv(session, incoming_tokens=int(turn_ids.shape[1]))
            precomputed_pos4 = None
            precomputed_next_cursor = None

        torch.cuda.synchronize()
        t_pf0 = time.perf_counter()
        with torch.inference_mode():
            hidden_seq, session.cache, session.seq_len, session.pos_cursor = self._forward_chunk(
                turn_ids,
                vis_features=injected_vis,
                grid=grid,
                cache=session.cache,
                seq_offset=session.seq_len,
                pos_cursor=session.pos_cursor,
                precomputed_pos4=precomputed_pos4,
                precomputed_next_cursor=precomputed_next_cursor,
            )
            last_hidden = hidden_seq[:, -1, :]  # (1, D)
            action_logits = F.linear(last_hidden.float(), self.action_proj)[0]
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
        session.total_tokens_seen += int(turn_ids.shape[1])

        # White-box internal activation & uncertainty signals
        ent_norm, p1, margin12, top_idx = _shannon_entropy_norm(action_logits)
        top_word = self.action_words[top_idx]
        scores_list = action_logits.tolist()
        scores_dict = dict(zip(self.action_words, scores_list))

        wait_idx = self.action_words.index("Wait")
        probs = F.softmax(action_logits, dim=-1)
        wait_prob = float(probs[wait_idx].item())
        other_max = max(scores_list[i] for i in range(len(scores_list)) if i != wait_idx)
        wait_margin = scores_list[wait_idx] - other_max

        h_vec = last_hidden[0].float()
        h_norm = float(h_vec.norm().item())
        h_cos_prev = (
            float(F.cosine_similarity(h_vec, session.prev_hidden, dim=0).item())
            if session.prev_hidden is not None
            else None
        )
        if session.first_hidden is None:
            session.first_hidden = h_vec.clone()
        h_cos_first = float(F.cosine_similarity(h_vec, session.first_hidden, dim=0).item())

        delta_mb, full_mb, delta_norm = measure_hybrid_cache_memory(session.cache, self.layer_types)

        session.frame_count += 1
        session.prev_vis_features = vis_features.detach()
        session.prev_grid = grid
        session.prev_pixel_budget = budget
        session.prev_rgb_tiles = curr_rgb_tiles
        session.prev_hidden = h_vec.detach()

        tel = ActivationTelemetry(
            frame_idx=session.frame_count,
            seq_len=session.seq_len,
            pos_cursor=session.pos_cursor,
            visual_tokens=int(injected_vis.shape[0]),
            pixel_budget=budget,
            full_visual_tokens=full_vis_count,
            total_tokens_seen=session.total_tokens_seen,
            patch_delta_mode=patch_mode,
            swa_compacted=(evicted > 0),
            speculative_vit_hit=speculative_hit,
            vis_cos_sim=round(vis_cos, 5) if vis_cos is not None else None,
            vis_max_patch_l2=round(vis_max_l2, 4) if vis_max_l2 is not None else None,
            hidden_l2_norm=round(h_norm, 3),
            hidden_cos_prev=round(h_cos_prev, 5) if h_cos_prev is not None else None,
            hidden_cos_first=round(h_cos_first, 5),
            deltanet_state_norm=round(delta_norm, 3),
            deltanet_mem_mb=round(delta_mb, 3),
            full_attn_kv_mb=round(full_mb, 3),
            top_action=top_word,
            top_action_prob=round(p1, 4),
            top2_margin=round(margin12, 4),
            action_entropy_norm=round(ent_norm, 4),
            wait_prob=round(wait_prob, 4),
            wait_margin=round(wait_margin, 4),
            vit_ms=round(vit_ms, 2),
            prefill_ms=round(prefill_ms, 2),
            total_ms=round((time.perf_counter() - t_all0) * 1000.0, 2),
        )
        return last_hidden, scores_dict, tel, grid, vis_features

    def queue_action_commit(self, session: HybridKVSession, action_text: str, *, last_action_label: str | None = None) -> float:
        """Defer canonical assistant turn close so it fuses into the NEXT frame's single forward pass (0 ms)."""
        ids = (self.tokenizer.encode(action_text, add_special_tokens=False) if action_text else []) + self._tok_turn_close
        session.pending_commit_ids.extend(ids)
        session.last_action_str = last_action_label if last_action_label is not None else (action_text or session.last_action_str)
        return 0.0

    def commit_action(self, session: HybridKVSession, action_text: str) -> float:
        """Commit canonical assistant action + <|im_end|>\\n immediately into live HybridCache."""
        commit_ids = self.build_assistant_commit_ids(action_text)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            _, session.cache, session.seq_len, session.pos_cursor = self._forward_chunk(
                commit_ids,
                vis_features=None,
                grid=None,
                cache=session.cache,
                seq_offset=session.seq_len,
                pos_cursor=session.pos_cursor,
            )
        torch.cuda.synchronize()
        session.last_action_str = action_text
        return (time.perf_counter() - t0) * 1000.0

    def decode_point_from_live_cache(
        self,
        session: HybridKVSession,
        target_hint: str | None = None,
    ) -> tuple[tuple[int, int] | None, dict[str, float], float]:
        """Decode constrained norm1000 JSON coordinate DIRECTLY off the live HybridCache!

        Avoids a second full image re-prefill AND retains full cross-frame visual memory.
        Returns (point_norm1000, uncertainty_metrics, decode_ms).
        """
        prefix_str = f'Click {target_hint}: ' if target_hint else 'Click '
        prefix_ids = self.tokenizer.encode(prefix_str, add_special_tokens=False) + self.coord_prefix_ids
        pref_tensor = torch.tensor([prefix_ids], dtype=torch.long)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        digit_entropies: list[float] = []
        digit_probs: list[float] = []
        generated_tokens: list[int] = list(prefix_ids)

        with torch.inference_mode():
            hidden_seq, session.cache, session.seq_len, session.pos_cursor = self._forward_chunk(
                pref_tensor,
                vis_features=None,
                grid=None,
                cache=session.cache,
                seq_offset=session.seq_len,
                pos_cursor=session.pos_cursor,
            )
            first_logits = F.linear(hidden_seq[:, -1, :].float(), self.coord_proj)[0]
            e0, p0, _, _ = _shannon_entropy_norm(first_logits)
            digit_entropies.append(e0)
            digit_probs.append(p0)

            def _step(tok_id: int) -> torch.Tensor:
                generated_tokens.append(tok_id)
                t_in = torch.tensor([[tok_id]], dtype=torch.long)
                h_step, session.cache, session.seq_len, session.pos_cursor = self._forward_chunk(
                    t_in,
                    vis_features=None,
                    grid=None,
                    cache=session.cache,
                    seq_offset=session.seq_len,
                    pos_cursor=session.pos_cursor,
                )
                logits = F.linear(h_step[:, -1, :].float(), self.coord_proj)[0]
                ent, prob, _, _ = _shannon_entropy_norm(logits)
                digit_entropies.append(ent)
                digit_probs.append(prob)
                return logits

            point = self.coordinate.decode(_step, after_prefix=first_logits)
            # Close turn cleanly with '}' + '<|im_end|>\n'
            close_ids = self.coordinate.parts[2] + self._tok_turn_close
            _, session.cache, session.seq_len, session.pos_cursor = self._forward_chunk(
                torch.tensor([close_ids], dtype=torch.long),
                vis_features=None,
                grid=None,
                cache=session.cache,
                seq_offset=session.seq_len,
                pos_cursor=session.pos_cursor,
            )
        torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t0) * 1000.0

        mid = max(1, len(digit_entropies) // 2)
        unc = {
            "coord_entropy_x": round(sum(digit_entropies[:mid]) / mid, 4),
            "coord_entropy_y": round(sum(digit_entropies[mid:]) / max(1, len(digit_entropies) - mid), 4),
            "coord_min_prob": round(min(digit_probs), 4) if digit_probs else 0.0,
            "decode_steps": len(generated_tokens) - len(prefix_ids),
        }
        return point, unc, decode_ms

    def localize_with_uncertainty(
        self,
        image: Image.Image,
        target: str,
        *,
        pixel_budget: int | None = None,
        vis_features_and_grid: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[tuple[int, int] | None, dict[str, float], float]:
        """Dedicated single-frame grounded locator with white-box digit-entropy measurement.

        Used when inspecting at high-res (1M px) or when comparing against single-frame grounding.
        """
        from transformers import DynamicCache

        budget = int(pixel_budget or self.cruise_pixels)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if vis_features_and_grid is not None:
            grid, vis_features = vis_features_and_grid
        else:
            grid, vis_features, _ = self.encode_image(image, pixel_budget=budget)

        loc_prompt = location_prompt(target)
        turn_ids = self.build_frame_turn_ids(int(vis_features.shape[0]), loc_prompt)
        full_ids = torch.cat([turn_ids, torch.tensor([self.coord_prefix_ids], dtype=torch.long)], dim=1)

        cache = DynamicCache(config=self.lang.config)
        digit_entropies: list[float] = []
        digit_probs: list[float] = []

        with torch.inference_mode():
            hidden_seq, cache, seq_len, pos_cursor = self._forward_chunk(
                full_ids,
                vis_features=vis_features,
                grid=grid,
                cache=cache,
                seq_offset=0,
                pos_cursor=0,
            )
            first_logits = F.linear(hidden_seq[:, -1, :].float(), self.coord_proj)[0]
            e0, p0, _, _ = _shannon_entropy_norm(first_logits)
            digit_entropies.append(e0)
            digit_probs.append(p0)

            def _step(tok_id: int) -> torch.Tensor:
                nonlocal cache, seq_len, pos_cursor
                t_in = torch.tensor([[tok_id]], dtype=torch.long)
                h_step, cache, seq_len, pos_cursor = self._forward_chunk(
                    t_in,
                    vis_features=None,
                    grid=None,
                    cache=cache,
                    seq_offset=seq_len,
                    pos_cursor=pos_cursor,
                )
                logits = F.linear(h_step[:, -1, :].float(), self.coord_proj)[0]
                ent, prob, _, _ = _shannon_entropy_norm(logits)
                digit_entropies.append(ent)
                digit_probs.append(prob)
                return logits

            point = self.coordinate.decode(_step, after_prefix=first_logits)

        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        mid = max(1, len(digit_entropies) // 2)
        unc = {
            "coord_entropy_x": round(sum(digit_entropies[:mid]) / mid, 4),
            "coord_entropy_y": round(sum(digit_entropies[mid:]) / max(1, len(digit_entropies) - mid), 4),
            "coord_min_prob": round(min(digit_probs), 4) if digit_probs else 0.0,
        }
        return point, unc, ms

    def decide_from_context_text(
        self,
        session: HybridKVSession,
        image: Image.Image,
        step_text: str,
        *,
        max_new_tokens: int = 24,
    ) -> tuple[str, float]:
        """Generate a short free-form subgoal / target phrase directly from the live HybridCache!

        Because the live HybridCache holds all prior frames and actions, the model can resolve
        multi-step workflows (e.g., modal opened -> now target 'Confirm Save' instead of 'Open Settings').
        """
        stop_ids = {self._tok_im_end}
        if isinstance(self.tokenizer.eos_token_id, int):
            stop_ids.add(self.tokenizer.eos_token_id)

        last_hidden, _, _, _, _ = self.append_frame_step(session, image, step_text)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids: list[int] = []
        with torch.inference_mode():
            logits = self.lm_head(last_hidden)[0]
            next_id = int(logits.argmax(dim=-1).item())
            for _ in range(max_new_tokens):
                if next_id in stop_ids:
                    break
                gen_ids.append(next_id)
                t_in = torch.tensor([[next_id]], dtype=torch.long)
                h_step, session.cache, session.seq_len, session.pos_cursor = self._forward_chunk(
                    t_in,
                    vis_features=None,
                    grid=None,
                    cache=session.cache,
                    seq_offset=session.seq_len,
                    pos_cursor=session.pos_cursor,
                )
                if self.tokenizer.decode(gen_ids, skip_special_tokens=True).endswith("\n"):
                    break
                logits = self.lm_head(h_step[:, -1, :])[0]
                next_id = int(logits.argmax(dim=-1).item())

            # Commit turn end cleanly
            _, session.cache, session.seq_len, session.pos_cursor = self._forward_chunk(
                torch.tensor([self._tok_turn_close], dtype=torch.long),
                vis_features=None,
                grid=None,
                cache=session.cache,
                seq_offset=session.seq_len,
                pos_cursor=session.pos_cursor,
            )
        torch.cuda.synchronize()
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, (time.perf_counter() - t0) * 1000.0
