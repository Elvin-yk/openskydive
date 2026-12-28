"""Unified protocol-v2 omni VLA trainer (LoRA/QLoRA, confidence head, RLCD, staged MTP).

Trains canonical ``openskydive.actions.v3`` (norm1000) targets produced by the
v2 data mixer in ``action_tokens`` or ``compact`` output formats:

* SFT: LoRA/QLoRA language adapters (optionally visual tower adapters), a
  trainable new-token slice for the fixed 2,052-token v2 action vocabulary, a
  single response-level confidence head, and an offline RLCD-lite contrastive
  loss over negative candidates.
* MTP: staged freeze/copy/fine-tune construction of a 3-layer MTP stack (see
  :mod:`training.mtp_stages`) initialized from the post-SFT checkpoint.

Every optimizer step is flushed as one JSON line to stdout,
``<output>/train_steps.jsonl`` and ``<output>/train.log``.

The module is importable without side effects.  ``mock-tiny`` provides a tiny
deterministic Qwen3.5-like model/tokenizer for CPU-only smoke tests and
protocol evaluation; real Qwen3.5 / TLive-Omni / Qwen2.5-Omni / Qwen3-VL
checkpoints are auto-detected when ``--model`` points at a real model.
"""

from __future__ import annotations

import argparse
import hashlib
import copy
import importlib.util
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

# Mandatory unbuffered logging for remote/CPU runs.
os.environ["PYTHONUNBUFFERED"] = "1"
if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_TORCH_IMPORT_ERROR: str | None = None
try:  # Torch is required for model/training helpers but keep --help usable.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover - depends on environment
    _TORCH_IMPORT_ERROR = str(exc)
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from openskydive.action_codec_v2 import (  # noqa: E402
    coordinate_tokens,
    COORD_BINS,
    decode_action_v2,
    decode_chunk_v2,
    encode_chunk_v2,
    special_tokens_v2,
)
from openskydive.actions import ActionError, normalize_action  # noqa: E402
from openskydive.compact_v2 import (  # noqa: E402
    encode_plan_compact_v2,
    parse_compact_plans_v2,
)
from openskydive.drawing import compact_drawing_prompt, drawing_note  # noqa: E402
from openskydive.omni_images import configure_image_pixels  # noqa: E402
from openskydive.protocol.actions_v3 import (  # noqa: E402
    CANONICAL_ACTION_SET,
    CANONICAL_ACTION_TYPES,
    validate_v3_action,
)
from openskydive.protocol.client_v2 import (  # noqa: E402
    build_profile,
    canonicalize_model_action_keys,
    parse_response_v2,
)
from training.mtp_stages import (  # noqa: E402
    MTPStack,
    extract_base_mtp_context,
    find_decoder_layers,
    find_embed_tokens,
    find_final_norm,
    find_last_full_attention_layer,
    find_lm_head,
    freeze_parameters,
    mtp_chunk_loss,
    mtp_loss_weight,
    run_mtp_stage,
    scaled_switch_tokens,
    staged_mtp_schedule,
)
from training.omni_lora import lora_targets  # noqa: E402
from training.qwen4_arch import (  # noqa: E402
    QWEN4_FAMILY,
    is_qwen4_config,
    qwen4_chat_template_kwargs,
    qwen4_lora_coverage,
    qwen4_lora_parameter_count,
    qwen4_lora_targets,
    qwen4_model_metadata,
    qwen4_mtp_audit_from_dir,
    validate_qwen4_lora_coverage,
)
from training.v2_labels import OUTCOME_KEYS, has_review_blocker, usable_confidence_score  # noqa: E402

MOCK_MODEL_NAME = "mock-tiny"
MOCK_BASE_VOCAB_SIZE = 256
ACTION_TOKEN_COUNT = 2052
REQUIRED_STEP_FIELDS = (
    "timestamp",
    "stage",
    "step",
    "epoch",
    "total_loss",
    "action_loss",
    "mtp_loss",
    "conf_loss",
    "rlcd_loss",
    "mtp_weight",
    "lr",
    "grad_norm",
    "tokens_per_sec",
    "peak_vram_gb",
)
_NUMERIC_PIECE_RE = re.compile(r"^(?:[+-]?\d+(?:\.\d+)?|[+-])$")
_CONF_SUFFIX_RE = re.compile(r"(?:^|\s)conf=([^\s]+)\s*$")
_CONF_TOKEN_RE = re.compile(r"(?:^|\s)conf=[^\s]+")
_MTP_STAGE_RE = re.compile(r"^mtp_layers\.(\d+)\.")
REPLAY_QA_SCHEMA_VIEW = "openskydive.replay_qa.v1"
GENERAL_QA_RECORD_TYPE = "general_qa"
GENERAL_QA_FORBIDDEN_KEYS = (
    "target",
    "actions",
    "action",
    "compact_v2",
    "action_tokens",
    "target_actions",
    "target_structured",
)


def is_general_qa(record: Mapping[str, Any]) -> bool:
    """Return True for replay general-QA records (never action targets)."""
    if not isinstance(record, Mapping):
        return False
    return (
        str(record.get("record_type") or "").strip().lower()
        == GENERAL_QA_RECORD_TYPE
        and str(record.get("schema_view") or "").strip() == REPLAY_QA_SCHEMA_VIEW
    )


def _reject_general_qa_action_keys(record: Mapping[str, Any]) -> None:
    containers: list[Mapping[str, Any]] = [record]
    meta = record.get("meta")
    if isinstance(meta, Mapping):
        containers.append(meta)
    for container in containers:
        for key in GENERAL_QA_FORBIDDEN_KEYS:
            if key in container and container[key] not in (None, [], "", {}):
                raise ValueError(
                    f"general_qa record {record.get('id')!r} must not carry action-format "
                    f"key {key!r}"
                )


def _general_qa_prompt_text(record: Mapping[str, Any]) -> str:
    """Return the raw replay prompt without any action/format instructions."""
    _reject_general_qa_action_keys(record)
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    task = record.get("task")
    if isinstance(task, str) and task.strip():
        return task
    raise ValueError(f"general_qa record {record.get('id')!r} has an empty prompt")


def _general_qa_answer_text(record: Mapping[str, Any]) -> str:
    """Return the replay free-text answer used for plain LM supervision."""
    _reject_general_qa_action_keys(record)
    answer = record.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"general_qa record {record.get('id')!r} has an empty answer")
    return answer.strip()


def _require_torch() -> Any:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for train_omni_v2 training/evaluation helpers"
            + (f": {_TORCH_IMPORT_ERROR}" if _TORCH_IMPORT_ERROR else "")
        )
    return torch


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(val):
        return float(default)
    return val


def _torch_load(path: str | Path) -> Any:
    _require_torch()
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # pragma: no cover - older torch
        return torch.load(str(path), map_location="cpu")


# ---------------------------------------------------------------------------
# Device / dtype / model family detection


def resolve_device(device: str | None) -> Any:
    _require_torch()
    name = str(device or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unsupported device {device!r}")


def resolve_dtype(dtype: str, device: Any = None) -> Any:
    _require_torch()
    name = str(dtype or "bf16").lower()
    if name not in {"bf16", "fp16", "fp32"}:
        raise ValueError(f"unsupported dtype {dtype!r}")
    dev_type = getattr(device, "type", None)
    if dev_type == "cpu":
        # CPU training runs in fp32 regardless of the requested low-precision
        # dtype; this keeps small mock models deterministic and avoids slow
        # bf16 CPU matmuls.
        return torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def resolve_dtype_name(dtype: str, device: Any = None) -> str:
    _require_torch()
    dev_type = getattr(device, "type", None)
    if dev_type == "cpu":
        return "fp32"
    name = str(dtype or "bf16").lower()
    if name not in {"bf16", "fp16", "fp32"}:
        raise ValueError(f"unsupported dtype {dtype!r}")
    return name


def _mapping_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _auto_map_text(auto_map: Any) -> str:
    if isinstance(auto_map, Mapping):
        parts: list[str] = []
        for value in auto_map.values():
            if isinstance(value, (list, tuple)):
                parts.extend(str(item) for item in value)
            elif value is not None:
                parts.append(str(value))
        return " ".join(parts)
    if isinstance(auto_map, (list, tuple)):
        return " ".join(str(item) for item in auto_map)
    return str(auto_map or "")


def _architecture_text(architectures: Any) -> str:
    if isinstance(architectures, (list, tuple)):
        return " ".join(str(item) for item in architectures)
    return str(architectures or "")


def detect_model_family(config: Any) -> str:
    """Detect a supported multimodal model family from a config/object/model_type.

    TLive-Omni is an independent family with its own ``TLiveOmniForConditionalGeneration``
    class loaded through ``AutoModelForCausalLM`` and its own ``AutoProcessor``.
    It must be detected before Qwen3.5 even when its config embeds a Qwen3.5
    text config or uses a qwen3_5-like nested config.
    """
    if config is None:
        return "unknown"
    if isinstance(config, str):
        model_type = config.lower()
        architectures: list[str] = []
        auto_map = None
        raw = None
    else:
        model_type = str(_mapping_get(config, "model_type", "") or "").lower()
        archs = _mapping_get(config, "architectures", None) or []
        architectures = [str(a) for a in archs]
        auto_map = _mapping_get(config, "auto_map", None)
        raw = config
    joined = (
        f"{model_type} {_architecture_text(architectures)} {_auto_map_text(auto_map)}"
    ).lower()
    if (
        "tlive" in joined
        or "live_omni" in joined
        or "liveomni" in joined
    ):
        return "tlive_omni"
    if is_qwen4_config(raw if raw is not None else config) or "qwen4" in joined:
        return "qwen4"
    if "qwen3_5" in joined or "qwen35" in joined:
        return "qwen3_5"
    if "qwen3_vl" in joined or "qwen3vl" in joined:
        return "qwen3_vl"
    if (
        "qwen2_5_omni" in joined
        or "qwen2.5-omni" in joined
        or "qwen25omni" in joined
        or ("qwen2" in joined and "omni" in joined)
    ):
        return "qwen2_5_omni"
    if raw is not None:
        thinker = _mapping_get(raw, "thinker_config", None)
        vision = _mapping_get(raw, "vision_config", None)
        audio = _mapping_get(raw, "audio_config", None)
        text = _mapping_get(raw, "text_config", None)
        if thinker is not None and audio is not None:
            return "qwen2_5_omni"
        if thinker is not None or ("omni" in model_type and text is not None):
            return "qwen2_5_omni"
        if vision is not None and text is not None:
            return "qwen3_vl"
    return "unknown"


def resolve_model_classes(family: str) -> tuple[Any, Any, str]:
    """Resolve (model_class, processor_class, processor_name) for a model family."""
    try:
        import transformers  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(f"transformers is required for real model loading: {exc}") from exc
    tf = transformers
    auto_model = getattr(tf, "AutoModelForImageTextToText", None) or getattr(
        tf, "AutoModelForCausalLM", None
    )
    auto_processor = getattr(tf, "AutoProcessor", None)
    if family == "tlive_omni":
        # The official TLive-Omni config maps AutoModelForCausalLM to
        # TLiveOmniForConditionalGeneration and ships its own AutoProcessor.
        # Never route a TLive checkpoint to the Qwen3.5 class.
        cls = getattr(tf, "AutoModelForCausalLM", None)
        proc = getattr(tf, "AutoProcessor", None)
        if cls is None or proc is None:
            raise RuntimeError(
                "TLive-Omni requires transformers.AutoModelForCausalLM and "
                "transformers.AutoProcessor; refusing to substitute a different family class"
            )
        return cls, proc, "AutoProcessor"
    if family == "qwen4":
        cls = getattr(tf, "Qwen4MoeForConditionalGeneration", None) or auto_model
        return cls, auto_processor, "AutoProcessor"
    if family == "qwen3_5":
        cls = getattr(tf, "Qwen3_5ForConditionalGeneration", None) or auto_model
        return cls, auto_processor, "AutoProcessor"
    if family == "qwen2_5_omni":
        cls = getattr(tf, "Qwen2_5OmniThinkerForConditionalGeneration", None) or auto_model
        proc = getattr(tf, "Qwen2_5OmniProcessor", None) or auto_processor
        return cls, proc, "Qwen2_5OmniProcessor"
    if family == "qwen3_vl":
        cls = getattr(tf, "Qwen3VLForConditionalGeneration", None) or auto_model
        return cls, auto_processor, "AutoProcessor"
    return auto_model, auto_processor, "AutoProcessor"


def _hidden_size_from_config(config: Any, model: Any = None) -> int:
    seen: set[int] = set()

    def search(obj: Any, depth: int = 0) -> int | None:
        if obj is None or depth > 6 or id(obj) in seen:
            return None
        seen.add(id(obj))
        if isinstance(obj, (str, bytes, int, float, bool)):
            return None
        value = _mapping_get(obj, "hidden_size", None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return int(value)
        for key in ("text_config", "thinker_config", "language_config", "llm_config", "config"):
            child = _mapping_get(obj, key, None)
            found = search(child, depth + 1)
            if found is not None:
                return found
        return None

    found = search(config)
    if found is not None:
        return found
    if model is not None:
        embed = find_embed_tokens(model)
        weight = getattr(embed, "weight", None)
        if weight is not None and len(getattr(weight, "shape", ())) == 2:
            return int(weight.shape[1])
    raise ValueError("Unable to determine model hidden size from config or embeddings")


# ---------------------------------------------------------------------------
# Mock tokenizer / processor for CPU-only tests


class MockTokenizer:
    """Byte-level tokenizer with deterministic appended special tokens."""

    def __init__(self, base_vocab_size: int = MOCK_BASE_VOCAB_SIZE) -> None:
        self.base_vocab_size = int(base_vocab_size)
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        self._special_re: re.Pattern[str] | None = None
        self.eos_token_id = 0
        self.pad_token_id = 0
        self.bos_token_id = None
        self.unk_token_id = None

    @property
    def vocab_size(self) -> int:
        return len(self)

    def __len__(self) -> int:
        return self.base_vocab_size + len(self._token_to_id)

    def _rebuild_regex(self) -> None:
        if not self._token_to_id:
            self._special_re = None
            return
        alternatives = "|".join(
            re.escape(tok) for tok in sorted(self._token_to_id, key=len, reverse=True)
        )
        self._special_re = re.compile(f"({alternatives})")

    def add_tokens(self, tokens: Iterable[str], special_tokens: bool = False) -> int:
        added = 0
        for tok in tokens:
            tok = str(tok)
            if tok in self._token_to_id:
                continue
            idx = self.base_vocab_size + len(self._token_to_id)
            self._token_to_id[tok] = idx
            self._id_to_token[idx] = tok
            added += 1
        if added:
            self._rebuild_regex()
        return added

    def add_special_tokens(self, tokens: Any) -> int:
        if isinstance(tokens, Mapping):
            values: list[str] = []
            for key in ("additional_special_tokens", "special_tokens"):
                items = tokens.get(key)
                if items:
                    values.extend(str(t) for t in (items if isinstance(items, (list, tuple)) else [items]))
            return self.add_tokens(values, special_tokens=True)
        if isinstance(tokens, str):
            tokens = [tokens]
        return self.add_tokens(tokens, special_tokens=True)

    def convert_tokens_to_ids(self, tokens: Any) -> Any:
        if isinstance(tokens, str):
            if tokens in self._token_to_id:
                return self._token_to_id[tokens]
            return self.unk_token_id
        if isinstance(tokens, (list, tuple)):
            return [self.convert_tokens_to_ids(t) for t in tokens]
        return None

    def convert_ids_to_tokens(self, ids: Any) -> Any:
        if isinstance(ids, int):
            if ids in self._id_to_token:
                return self._id_to_token[ids]
            if 0 <= ids < self.base_vocab_size:
                return bytes([ids]).decode("latin-1")
            return None
        return [self.convert_ids_to_tokens(int(i)) for i in ids]

    def get_vocab(self) -> dict[str, int]:
        vocab = {bytes([i]).decode("latin-1"): i for i in range(self.base_vocab_size)}
        vocab.update(self._token_to_id)
        return vocab

    def encode(self, text: str, add_special_tokens: bool = False, **kwargs: Any) -> list[int]:
        text = str(text)
        ids: list[int] = []
        parts = self._special_re.split(text) if self._special_re is not None else [text]
        for part in parts:
            if not part:
                continue
            tok_id = self._token_to_id.get(part)
            if tok_id is not None:
                ids.append(tok_id)
            else:
                ids.extend(part.encode("utf-8"))
        return ids

    def decode(self, ids: Any, skip_special_tokens: bool = False, **kwargs: Any) -> str:
        if isinstance(ids, int):
            ids = [ids]
        pieces: list[str] = []
        byte_buf = bytearray()

        def flush() -> None:
            if byte_buf:
                pieces.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw in ids:
            idx = int(raw)
            if idx == self.eos_token_id:
                flush()
                continue
            if idx in self._id_to_token:
                flush()
                if not skip_special_tokens:
                    pieces.append(self._id_to_token[idx])
            elif 0 <= idx < self.base_vocab_size:
                byte_buf.append(idx)
            else:
                flush()
        flush()
        return "".join(pieces)


class MockConfig(dict):
    """Dict-backed config with attribute access (compatible with PEFT/transformers)."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self[name] = value

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


class MockProcessor:
    """Minimal processor facade carrying the mock tokenizer."""

    def __init__(self, tokenizer: MockTokenizer) -> None:
        self.tokenizer = tokenizer

    def save_pretrained(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover - parity
        return None

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = True,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> Any:
        text_parts: list[str] = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, Mapping) and item.get("type") == "text":
                        text_parts.append(str(item.get("text", "")))
        text = "\n".join(p for p in text_parts if p)
        if add_generation_prompt:
            text += "\nAssistant:"
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not return_dict:
            return ids
        if torch is not None:
            tensor = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}
        return {"input_ids": [ids], "attention_mask": [[1] * len(ids)]}


if torch is not None:

    class MockRMSNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.eps = float(eps)
            self.variance_epsilon = self.eps

        def forward(self, hidden_states: Any) -> Any:
            dtype = hidden_states.dtype
            x = hidden_states.float()
            normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return (normed * self.weight.float()).to(dtype)

    class MockAttention(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(
            self,
            hidden_states: Any,
            attention_mask: Any = None,
            position_ids: Any = None,
            position_embeddings: Any = None,
            past_key_values: Any = None,
            use_cache: bool = False,
            cache_position: Any = None,
            **kwargs: Any,
        ) -> Any:
            mixed = (
                torch.tanh(self.q_proj(hidden_states))
                + 0.5 * torch.tanh(self.k_proj(hidden_states))
                + 0.25 * torch.tanh(self.v_proj(hidden_states))
            )
            return self.o_proj(mixed)

    class MockLinearAttention(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.in_proj_qkv = nn.Linear(hidden_size, hidden_size, bias=False)
            self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(
            self,
            hidden_states: Any,
            attention_mask: Any = None,
            position_ids: Any = None,
            position_embeddings: Any = None,
            **kwargs: Any,
        ) -> Any:
            return self.out_proj(torch.tanh(self.in_proj_qkv(hidden_states)))

    class MockMLP(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
            self.down_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)

        def forward(self, hidden_states: Any) -> Any:
            return self.down_proj(
                F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
            )

    class MockDecoderLayer(nn.Module):
        def __init__(self, hidden_size: int, full_attention: bool = True) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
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
            hidden_states: Any,
            attention_mask: Any = None,
            position_ids: Any = None,
            position_embeddings: Any = None,
            past_key_values: Any = None,
            use_cache: bool = False,
            cache_position: Any = None,
            **kwargs: Any,
        ) -> Any:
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
            return residual + self.mlp(hidden_states)

    class MockTextModel(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            hidden_size: int,
            layer_types: Sequence[str],
            rms_norm_eps: float = 1e-6,
        ) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.layers = nn.ModuleList(
                [
                    MockDecoderLayer(hidden_size, full_attention=(lt != "linear_attention"))
                    for lt in layer_types
                ]
            )
            self.norm = MockRMSNorm(hidden_size, eps=rms_norm_eps)

        def forward(
            self,
            input_ids: Any = None,
            attention_mask: Any = None,
            position_ids: Any = None,
            position_embeddings: Any = None,
            inputs_embeds: Any = None,
            use_cache: bool = False,
            **kwargs: Any,
        ) -> Any:
            if input_ids is not None:
                hidden_states = self.embed_tokens(input_ids)
            elif inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                raise ValueError("input_ids or inputs_embeds is required")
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
        def __init__(
            self,
            vocab_size: int,
            hidden_size: int,
            layer_types: Sequence[str],
            text_config: Any,
            rms_norm_eps: float = 1e-6,
        ) -> None:
            super().__init__()
            self.model = MockTextModel(
                vocab_size, hidden_size, layer_types, rms_norm_eps=rms_norm_eps
            )
            self.model.config = text_config
            self.config = MockConfig(text_config=text_config)

    class MockVisualTower(nn.Module):
        """Tiny visual projection tower so --vision-lora has matching targets."""

        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, hidden_states: Any) -> Any:
            return self.o_proj(torch.tanh(self.q_proj(hidden_states)))

    @dataclass
    class MockCausalLMOutput:
        logits: Any
        hidden_states: Any = None
        loss: Any = None

    class MockTinyVLM(nn.Module):
        """Deterministic tiny Qwen3.5-like multimodal model for CPU smoke tests."""

        def __init__(
            self,
            vocab_size: int = MOCK_BASE_VOCAB_SIZE,
            hidden_size: int = 32,
            num_layers: int = 2,
            seed: int = 42,
            layer_types: Sequence[str] | None = None,
        ) -> None:
            super().__init__()
            rng_state = torch.get_rng_state()
            try:
                torch.manual_seed(int(seed))
                self.hidden_size = int(hidden_size)
                self.num_layers = int(num_layers)
                self.initial_vocab_size = int(vocab_size)
                self.layer_types = list(
                    layer_types
                    or [
                        "full_attention" if i % 2 == 0 else "linear_attention"
                        for i in range(self.num_layers)
                    ]
                )
                if len(self.layer_types) != self.num_layers:
                    raise ValueError("layer_types length must match num_layers")
                num_heads = max(1, min(4, self.hidden_size // 8))
                head_dim = max(1, self.hidden_size // num_heads)
                self._base_text_config = MockConfig(
                    hidden_size=self.hidden_size,
                    num_attention_heads=num_heads,
                    num_key_value_heads=max(1, num_heads // 2),
                    head_dim=head_dim,
                    rms_norm_eps=1e-6,
                    layer_types=list(self.layer_types),
                    num_hidden_layers=self.num_layers,
                    vocab_size=int(vocab_size),
                    model_type="mock_tiny",
                    max_position_embeddings=4096,
                    intermediate_size=self.hidden_size * 2,
                    rope_theta=10000.0,
                )
                self.thinker = MockThinker(
                    int(vocab_size),
                    self.hidden_size,
                    self.layer_types,
                    self._base_text_config,
                    rms_norm_eps=1e-6,
                )
                self.lm_head = nn.Linear(self.hidden_size, int(vocab_size), bias=False)
                self.visual = MockVisualTower(self.hidden_size)
                self.config = MockConfig(
                    model_type="mock_tiny",
                    architectures=["MockTinyVLM"],
                    text_config=self._base_text_config,
                    hidden_size=self.hidden_size,
                    num_hidden_layers=self.num_layers,
                    layer_types=list(self.layer_types),
                    vocab_size=int(vocab_size),
                    rms_norm_eps=1e-6,
                    tie_word_embeddings=False,
                    _name_or_path=MOCK_MODEL_NAME,
                )
                self.thinker.config = MockConfig(
                    text_config=self._base_text_config,
                    model_type="mock_tiny",
                )
            finally:
                torch.set_rng_state(rng_state)

        def get_input_embeddings(self) -> Any:
            return self.thinker.model.embed_tokens

        def get_output_embeddings(self) -> Any:
            return self.lm_head

        def tie_weights(self) -> None:
            return None

        def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
            self.gradient_checkpointing_enabled = True

        def activation_checkpointing_enable(self, **kwargs: Any) -> None:
            self.gradient_checkpointing_enabled = True

        def enable_input_require_grads(self) -> None:
            self.input_require_grads_enabled = True

        def prepare_inputs_for_generation(
            self, input_ids: Any, **kwargs: Any
        ) -> dict[str, Any]:
            out = {"input_ids": input_ids, **kwargs}
            out.pop("labels", None)
            return out

        def forward(
            self,
            input_ids: Any = None,
            attention_mask: Any = None,
            position_ids: Any = None,
            position_embeddings: Any = None,
            pixel_values: Any = None,
            image_grid_thw: Any = None,
            inputs_embeds: Any = None,
            labels: Any = None,
            output_hidden_states: bool = False,
            use_cache: bool = False,
            **kwargs: Any,
        ) -> MockCausalLMOutput:
            hidden = self.thinker.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
            )
            logits = self.lm_head(hidden)
            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].float()
                shift_labels = labels[:, 1:]
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                )
            return MockCausalLMOutput(
                logits=logits,
                hidden_states=(hidden,) if output_hidden_states else None,
                loss=loss,
            )

else:  # pragma: no cover - torch-less import path

    class MockTokenizer:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("MockTokenizer requires PyTorch")

    class MockProcessor:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("MockProcessor requires PyTorch")

    class MockTinyVLM:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("MockTinyVLM requires PyTorch")


def make_mock_model_and_tokenizer(
    *,
    hidden_size: int = 32,
    num_layers: int = 2,
    seed: int = 42,
    vocab_size: int = MOCK_BASE_VOCAB_SIZE,
    layer_types: Sequence[str] | None = None,
) -> tuple[Any, MockTokenizer, MockProcessor]:
    _require_torch()
    model = MockTinyVLM(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        seed=seed,
        layer_types=layer_types,
    )
    tokenizer = MockTokenizer(base_vocab_size=vocab_size)
    processor = MockProcessor(tokenizer)
    return model, tokenizer, processor


# ---------------------------------------------------------------------------
# Confidence head


if torch is not None:

    class ResponseConfidenceHead(nn.Module):
        """One response-level scalar confidence head: sigmoid(logit) * 100."""

        def __init__(self, hidden_size: int, intermediate_size: int | None = None) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            hidden = max(1, self.hidden_size // 4)
            self.intermediate_size = int(intermediate_size) if intermediate_size else hidden
            self.fc1 = nn.Linear(self.hidden_size, self.intermediate_size)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(self.intermediate_size, 1)

        def _pool(self, hidden: Any) -> Any:
            if not torch.is_tensor(hidden):
                hidden = torch.as_tensor(hidden)
            if hidden.ndim == 1:
                hidden = hidden.unsqueeze(0)
            elif hidden.ndim == 3:
                hidden = hidden[:, -1, :]
            elif hidden.ndim != 2:
                raise ValueError(f"unsupported hidden shape {tuple(hidden.shape)}")
            return hidden

        def forward_logits(self, hidden: Any) -> Any:
            target = self.fc1.weight
            pooled = self._pool(hidden).to(device=target.device, dtype=target.dtype)
            return self.fc2(self.act(self.fc1(pooled))).squeeze(-1)

        def forward(self, hidden: Any) -> Any:
            return torch.sigmoid(self.forward_logits(hidden)) * 100.0

        def predict(self, hidden: Any) -> Any:
            return self.forward(hidden)

else:  # pragma: no cover - torch-less import path

    class ResponseConfidenceHead:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("ResponseConfidenceHead requires PyTorch")


def save_confidence_head(
    head: Any,
    path: str | Path,
    *,
    hidden_size: int,
    format: str,
    meta: dict[str, Any] | None = None,
) -> None:
    _require_torch()
    target = Path(path)
    if target.suffix.lower() != ".pt":
        target = target / "confidence_head.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    meta_dict = dict(meta or {})
    stage = meta_dict.get("stage")
    intermediate = int(getattr(head, "intermediate_size", max(1, int(hidden_size) // 4)))
    payload = {
        "version": 1,
        "state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "hidden_size": int(hidden_size),
        "intermediate_size": intermediate,
        "format": str(format),
        "stage": stage,
        "meta": meta_dict,
    }
    torch.save(payload, str(target))


def load_confidence_head(
    path_or_dir: str | Path | None,
    hidden_size: int,
    *,
    device: str | Path | Any = "cpu",
) -> Any:
    if path_or_dir is None:
        return None
    _require_torch()
    path = Path(path_or_dir)
    if path.is_dir():
        path = path / "confidence_head.pt"
    if not path.is_file():
        return None
    payload = _torch_load(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"invalid confidence head checkpoint at {path}")
    saved_hidden_raw = payload.get("hidden_size")
    saved_hidden = int(saved_hidden_raw) if saved_hidden_raw is not None else 0
    requested_hidden = int(hidden_size) if hidden_size else 0
    if saved_hidden and requested_hidden and saved_hidden != requested_hidden:
        raise ValueError(
            f"confidence head hidden_size mismatch at {path}: checkpoint={saved_hidden}, "
            f"model={requested_hidden}"
        )
    hidden = requested_hidden or saved_hidden
    if hidden <= 0:
        raise ValueError(f"cannot determine confidence head hidden size for {path}")
    intermediate = int(payload.get("intermediate_size", max(1, hidden // 4)))
    head = ResponseConfidenceHead(hidden, intermediate_size=intermediate)
    state = payload.get("state_dict", {})
    if not isinstance(state, Mapping):
        raise ValueError(f"invalid confidence head state_dict at {path}")
    head.load_state_dict(dict(state), strict=True)
    head.to(device=device)
    head.eval()
    for param in head.parameters():
        param.requires_grad_(False)
    return head


def confidence_target(record: Mapping[str, Any]) -> float | None:
    """Return the response label, or None to train the action alone."""
    if is_general_qa(record):
        # Replay general-QA rows never supervise the confidence head.
        return None
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    target = _target_mapping(record)
    for key in OUTCOME_KEYS:
        for part in (record, target, meta):
            value = part.get(key)
            if isinstance(value, bool):
                return 1.0 if value else 0.0
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                val = float(value)
                if math.isfinite(val):
                    return max(0.0, min(1.0, val))
    if not usable_confidence_score(record):
        return None
    conf = record.get("confidence")
    if conf is None:
        conf = target.get("confidence")
    if conf is not None:
        try:
            val = float(conf) / 100.0
        except (TypeError, ValueError):
            val = None
        if val is not None and math.isfinite(val):
            return max(0.0, min(1.0, val))
    # Mixer defaults are sampling weights, not response outcomes.
    if meta.get("source_type") or "confidence" in record or "confidence" in target:
        return None
    quality = record.get("quality")
    if quality is not None:
        try:
            val = float(quality)
        except (TypeError, ValueError):
            val = None
        if val is not None and math.isfinite(val):
            return max(0.0, min(1.0, val))
    reward = record.get("reward")
    if reward is not None:
        try:
            val = float(reward)
        except (TypeError, ValueError):
            val = None
        if val is not None and math.isfinite(val):
            return max(0.0, min(1.0, val))
    if record.get("is_positive") is not None:
        return 1.0 if bool(record["is_positive"]) else 0.0
    return None


# ---------------------------------------------------------------------------
# Record / action / prompt helpers


def _format_conf_value(value: Any) -> str:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"non-finite confidence {value!r}")
    val = max(0.0, min(100.0, val))
    text = f"{val:.1f}".rstrip("0").rstrip(".")
    return text or "0"


def _strip_compact_confidence(text: str) -> str:
    lines = str(text).splitlines()
    cleaned = []
    for line in lines:
        low = line.strip().lower()
        # Comment / thought lines are free text: never strip ``conf=`` inside them.
        if low.startswith(("think:", "thought:", "#", "//")):
            cleaned.append(line.rstrip())
        else:
            cleaned.append(_CONF_TOKEN_RE.sub("", line).rstrip())
    return "\n".join(cleaned).strip()


def _one_line_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _compact_thought_from_record(
    record: Mapping[str, Any], target: Mapping[str, Any]
) -> str:
    """Return explicit record- or target-level thought text (never inferred from prompts)."""
    for source in (record.get("thought"), target.get("thought")):
        if isinstance(source, str) and source.strip():
            return _one_line_text(source)
    return ""


def _compact_has_thought_line(text: str) -> bool:
    for line in str(text).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if low.startswith(("#", "//")):
            continue
        return low.startswith(("think:", "thought:"))
    return False


def _strip_compact_thought(text: str) -> str:
    lines = [
        line
        for line in str(text).splitlines()
        if not line.strip().lower().startswith(("think:", "thought:"))
    ]
    return "\n".join(lines).strip()


def _append_compact_confidence(text: str, value: Any) -> str:
    stripped = str(text).strip()
    if _CONF_SUFFIX_RE.search(stripped):
        return stripped
    suffix = f" conf={_format_conf_value(value)}"
    return stripped + suffix


def _target_mapping(record: Mapping[str, Any]) -> Mapping[str, Any]:
    target = record.get("target")
    return target if isinstance(target, Mapping) else {}


def target_actions(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return validated canonical v3 target actions (never converts coordinates)."""
    target = _target_mapping(record)
    actions: Any = None
    if isinstance(target.get("actions"), list) and target["actions"]:
        actions = target["actions"]
    elif isinstance(target.get("action"), Mapping):
        actions = [target["action"]]
    elif isinstance(record.get("actions"), list) and record["actions"]:
        actions = record["actions"]
    elif isinstance(record.get("action"), Mapping):
        actions = [record["action"]]
    if not isinstance(actions, list) or not actions:
        raise ValueError(f"record {record.get('id')!r} has no target action(s)")
    return [validate_v3_action(action) for action in actions]


def _actions_from_mapping(mapping: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    for key in ("actions", "neg_actions", "raw_actions"):
        value = mapping.get(key)
        if isinstance(value, list) and value:
            return [validate_v3_action(a) for a in value]
    for key in ("action", "neg_action", "raw_action"):
        value = mapping.get(key)
        if isinstance(value, Mapping):
            return [validate_v3_action(value)]
    return None


def _actions_to_token_strings(actions: Sequence[Mapping[str, Any]]) -> list[str]:
    encoded_actions = [normalize_action(dict(a), COORD_BINS, COORD_BINS) for a in actions]
    return encode_chunk_v2(encoded_actions, COORD_BINS, COORD_BINS)


def target_action_tokens(
    record: Mapping[str, Any], *, include_confidence_text: bool = False
) -> list[str]:
    """Return action-token strings for a record, deriving canonical chunk framing if absent."""
    # Validate canonical actions even when explicit tokens are supplied.
    actions = target_actions(record)
    tokens: list[str] | None = None
    raw_tokens = record.get("action_tokens")
    if isinstance(raw_tokens, list) and raw_tokens:
        tokens = [str(t) for t in raw_tokens]
    if not tokens:
        tokens = _actions_to_token_strings(actions)
    if not include_confidence_text or not usable_confidence_score(record):
        if "<|conf|>" in tokens:
            tokens = tokens[: tokens.index("<|conf|>")]
    else:
        if "<|conf|>" not in tokens:
            conf = record.get("confidence")
            if conf is None:
                conf = _target_mapping(record).get("confidence")
            if conf is not None:
                tokens = list(tokens) + ["<|conf|>", _format_conf_value(conf), "<|text_end|>"]
    return tokens


def target_compact_text(
    record: Mapping[str, Any],
    *,
    include_confidence_text: bool = False,
    include_thought_text: bool | None = None,
) -> str:
    """Return compact v2 target text without ``conf=`` unless requested.

    A leading ``think:`` / ``thought:`` line in ``compact_v2`` (or ``target.compact``)
    is kept verbatim and therefore participates in the supervised target tokens.
    Explicit ``record['thought']`` / ``target['thought']`` text is also prepended
    by default when no thought line is present; pass ``include_thought_text=False``
    to force an action-only target.
    """
    actions = target_actions(record)
    target = _target_mapping(record)
    raw_text = record.get("compact_v2")
    if not isinstance(raw_text, str) or not raw_text.strip():
        maybe = target.get("compact")
        if isinstance(maybe, str) and maybe.strip():
            raw_text = maybe
    conf = record.get("confidence")
    if conf is None:
        conf = target.get("confidence")
    explicit_thought = _compact_thought_from_record(record, target)
    include_thought = include_thought_text is not False and bool(explicit_thought)

    def _finalize(text: str) -> str:
        text = text.strip()
        if include_thought_text is False:
            return _strip_compact_thought(text)
        if include_thought and not _compact_has_thought_line(text):
            thought = _one_line_text(explicit_thought)
            return f"think: {thought}\n{text}" if text else f"think: {thought}"
        return text

    if include_confidence_text and usable_confidence_score(record):
        if raw_text and str(raw_text).strip():
            text = _strip_compact_confidence(str(raw_text))
            if conf is not None:
                text = _append_compact_confidence(text, conf)
            return _finalize(text)
        target_copy = {k: v for k, v in target.items() if k != "thought"}
        if conf is not None and "confidence" not in target_copy:
            target_copy["confidence"] = conf
        if "actions" not in target_copy and "action" not in target_copy:
            target_copy["actions"] = actions
        return _finalize(encode_plan_compact_v2(target_copy, include_thought=False))
    if raw_text and str(raw_text).strip():
        return _finalize(_strip_compact_confidence(str(raw_text)))
    target_no_conf = {
        k: v for k, v in target.items() if k not in {"confidence", "thought"}
    }
    if "actions" not in target_no_conf and "action" not in target_no_conf:
        target_no_conf["actions"] = actions
    return _finalize(encode_plan_compact_v2(target_no_conf, include_thought=False))


def negative_target_tokens(neg: Mapping[str, Any]) -> list[str] | None:
    """Return valid action-token strings for a negative candidate, or None to skip."""
    raw = neg.get("action_tokens")
    if not isinstance(raw, list) or not raw:
        return None
    tokens = [str(t) for t in raw]
    if tokens[0] == "<|chunk_bos|>" or tokens[-1] == "<|chunk_eos|>":
        if tokens[0] != "<|chunk_bos|>" or tokens[-1] != "<|chunk_eos|>":
            return None
        try:
            actions = decode_chunk_v2(tokens, COORD_BINS, COORD_BINS)
        except (ActionError, ValueError, TypeError):
            return None
        if not actions:
            return None
    else:
        try:
            decode_action_v2(tokens, COORD_BINS, COORD_BINS)
        except (ActionError, ValueError, TypeError):
            return None
    return tokens


def negative_compact_text(neg: Mapping[str, Any]) -> str | None:
    """Return valid compact v2 text for a negative candidate, or None to skip."""
    raw = neg.get("compact_v2")
    if not isinstance(raw, str) or not raw.strip():
        target = neg.get("target")
        if isinstance(target, Mapping) and isinstance(target.get("compact"), str):
            raw = target["compact"]
        else:
            return None
    text = _strip_compact_confidence(raw)
    if not text:
        return None
    try:
        plans = parse_compact_plans_v2(text, COORD_BINS, COORD_BINS)
    except (ActionError, ValueError, TypeError):
        return None
    if not plans:
        return None
    return text


def _resolve_image_path(path: str | Path, image_root: str | Path | None) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    base = Path(image_root) if image_root is not None else Path.cwd()
    return str((base / p).resolve())


def _record_image_paths(
    record: Mapping[str, Any], image_root: str | Path | None = None
) -> list[str]:
    paths: list[str] = []
    prev = record.get("prev_image")
    if prev:
        paths.append(_resolve_image_path(prev, image_root))
    image = record.get("image")
    if image:
        paths.append(_resolve_image_path(image, image_root))
    return paths


def normalize_os_label(raw: Any) -> str | None:
    """Normalize an OS / platform hint into a canonical prompt label."""
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip().lower()
    if not val:
        return None
    if val.startswith("win") or "windows" in val:
        return "Windows"
    if val in {"darwin", "mac", "macos", "osx", "os x"} or "macos" in val or "darwin" in val:
        return "macOS"
    if val in {"linux", "ubuntu", "debian", "fedora", "arch", "posix"} or "linux" in val or "ubuntu" in val:
        return "Linux"
    return None


def build_prompt_text(
    record: Mapping[str, Any],
    *,
    output_format: str = "action_tokens",
    include_confidence_text: bool = False,
) -> str:
    """Build the shared text prompt used by training and evaluation."""
    if is_general_qa(record):
        return _general_qa_prompt_text(record)
    task = record.get("task")
    if task is None:
        task = record.get("instruction", "")
    size = record.get("screen_size") or [1280, 800]
    try:
        width, height = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        width, height = 1280, 800
    drawing = record.get("drawing_context")
    if output_format == "compact" and isinstance(drawing, Mapping):
        return compact_drawing_prompt(
            str(task), (width, height), list(record.get("history") or []), list(drawing.get("corrections") or []),
            observation=drawing_note(dict(drawing)),
        )
    lines: list[str] = []
    if record.get("prev_image"):
        lines.append(
            "You see two screenshots in order: the previous observation, then the current observation."
        )
    lines.append(f"Task: {task}")
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    os_label = normalize_os_label(
        record.get("os") or record.get("os_platform") or meta.get("os")
    )
    if os_label:
        lines.append(f"OS: {os_label}.")
    lines.append(f"Screen size: {width}x{height} pixels.")
    history = record.get("history") or []
    if history:
        lines.append("Previous steps:")
        lines.extend(f"- {item}" for item in list(history)[-10:])
    target_kind = str(record.get("target_kind") or "")
    raw_chunk_len = record.get("chunk_len")
    if not target_kind or raw_chunk_len is None:
        inferred = None
        try:
            inferred = len(target_actions(record))
        except Exception:
            inferred = None
        if not target_kind:
            target_kind = "chunk" if inferred and inferred > 1 else "single"
        if raw_chunk_len is None:
            raw_chunk_len = inferred if inferred is not None else (1 if target_kind == "single" else 3)
    try:
        chunk_len = int(raw_chunk_len or (1 if target_kind == "single" else 3))
    except (TypeError, ValueError):
        chunk_len = 1
    if target_kind == "chunk" or chunk_len > 1:
        lines.append(f"Next {chunk_len} action(s).")
        if record.get("chunk_kind") == "low_level_ink":
            lines.append("Express one pen stroke as ink_down, append, then ink_up.")
    else:
        lines.append("Next action.")
    if output_format == "action_tokens":
        lines.append(
            "Reply with action tokens in chunk framing: "
            "<|chunk_bos|> <action_1> <|act_sep|> ... <|chunk_eos|>."
        )
        if include_confidence_text:
            lines.append("You may end with <|conf|> <value> <|text_end|>.")
    else:
        lines.append(
            "Reply with compact command lines: one action per line, newline-separated."
        )
        lines.append(
            "You may start with one concise think: line for state reflection before the command line(s)."
        )
        if include_confidence_text:
            lines.append("You may end the final line with conf=<value>.")
        else:
            lines.append("Do not include conf=.")
    return "\n".join(lines)


def build_prompt_messages(
    record: Mapping[str, Any],
    image_root: str | Path | None,
    *,
    output_format: str = "action_tokens",
    include_confidence_text: bool = False,
    image_field: str = "image",
) -> list[dict[str, Any]]:
    if image_field not in {"image", "path"}:
        raise ValueError(f"unsupported image content field {image_field!r}")
    content: list[dict[str, Any]] = []
    for path in _record_image_paths(record, image_root):
        content.append({"type": "image", image_field: path})
    content.append(
        {
            "type": "text",
            "text": build_prompt_text(
                record,
                output_format=output_format,
                include_confidence_text=include_confidence_text,
            ),
        }
    )
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------
# Tokenizer / embedding extension and action-token conversion


def _tokenizer_len(tokenizer: Any) -> int:
    try:
        return len(tokenizer)
    except TypeError:
        return int(getattr(tokenizer, "vocab_size", 0))


def _convert_token_id(tokenizer: Any, token: str) -> int | None:
    try:
        token_id = tokenizer.convert_tokens_to_ids(token)
    except Exception:
        return None
    if token_id is None:
        return None
    if isinstance(token_id, (list, tuple)):
        if len(token_id) != 1:
            return None
        token_id = token_id[0]
    if not isinstance(token_id, int) or isinstance(token_id, bool):
        return None
    unk = getattr(tokenizer, "unk_token_id", None)
    if unk is not None and token_id == unk:
        return None
    return token_id


def _add_tokenizer_special_tokens(tokenizer: Any, tokens: Sequence[str]) -> int:
    if not tokens:
        return 0
    before = _tokenizer_len(tokenizer)
    if hasattr(tokenizer, "add_tokens"):
        try:
            tokenizer.add_tokens(list(tokens), special_tokens=True)
            return _tokenizer_len(tokenizer) - before
        except Exception:
            pass
    if hasattr(tokenizer, "add_special_tokens"):
        tokenizer.add_special_tokens({"additional_special_tokens": list(tokens)})
        return _tokenizer_len(tokenizer) - before
    raise ValueError("tokenizer does not support adding special tokens")


def _set_config_vocab(config: Any, vocab_size: int, seen: set[int] | None = None) -> None:
    if config is None:
        return
    if seen is None:
        seen = set()
    if id(config) in seen:
        return
    seen.add(id(config))
    if isinstance(config, dict):
        if "vocab_size" in config:
            config["vocab_size"] = int(vocab_size)
        for key in ("text_config", "thinker_config", "language_config", "llm_config"):
            _set_config_vocab(config.get(key), vocab_size, seen)
        return
    if hasattr(config, "vocab_size"):
        try:
            setattr(config, "vocab_size", int(vocab_size))
        except Exception:
            pass
    for key in ("text_config", "thinker_config", "language_config", "llm_config"):
        _set_config_vocab(getattr(config, key, None), vocab_size, seen)


def ensure_action_tokens(
    tokenizer: Any,
    model: Any = None,
    *,
    seed: int = 42,
    init_std: float = 0.02,
) -> dict[str, int]:
    """Extend tokenizer + model embeddings with the fixed 2,052 v2 special tokens."""
    _require_torch()
    specs = special_tokens_v2()
    if len(specs) != ACTION_TOKEN_COUNT or len(set(specs)) != ACTION_TOKEN_COUNT:
        raise ValueError(f"expected {ACTION_TOKEN_COUNT} unique v2 special tokens")
    missing = [tok for tok in specs if _convert_token_id(tokenizer, tok) is None]
    old_tokenizer_len = _tokenizer_len(tokenizer)
    added = _add_tokenizer_special_tokens(tokenizer, missing)
    _invalidate_special_token_id_map(tokenizer)
    for tok in specs:
        if _convert_token_id(tokenizer, tok) is None:
            raise RuntimeError(f"tokenizer failed to add v2 special token {tok}")
    new_tokenizer_len = _tokenizer_len(tokenizer)
    old_vocab_size = 0
    new_vocab_size = new_tokenizer_len
    if model is not None:
        embed = find_embed_tokens(model)
        head = find_lm_head(model)
        if embed is None or getattr(embed, "weight", None) is None:
            raise ValueError("could not find token embedding module for vocabulary resize")
        if head is None or getattr(head, "weight", None) is None:
            raise ValueError("could not find lm_head module for vocabulary resize")
        old_vocab_size = int(embed.weight.shape[0])
        target = max(new_tokenizer_len, int(embed.weight.shape[0]), int(head.weight.shape[0]))
        if target > old_vocab_size or target > int(head.weight.shape[0]):
            _resize_token_embeddings(model, target, seed=seed, init_std=init_std)
        new_vocab_size = target
    else:
        old_vocab_size = old_tokenizer_len
    return {
        "old_vocab_size": int(old_vocab_size),
        "vocab_size": int(new_vocab_size),
        "old_tokenizer_len": int(old_tokenizer_len),
        "new_tokenizer_len": int(new_tokenizer_len),
        "special_tokens_added": int(added),
        "action_token_count": ACTION_TOKEN_COUNT,
    }


def _resize_token_embeddings(
    model: Any, new_vocab_size: int, *, seed: int = 42, init_std: float = 0.02
) -> None:
    _require_torch()
    embed = find_embed_tokens(model)
    head = find_lm_head(model)
    if embed is None or getattr(embed, "weight", None) is None:
        raise ValueError("could not find token embedding module")
    if head is None or getattr(head, "weight", None) is None:
        raise ValueError("could not find lm_head module")
    target = int(new_vocab_size)
    old_embed_weight = embed.weight
    old_head_weight = head.weight
    old_embed_n = int(old_embed_weight.shape[0])
    old_head_n = int(old_head_weight.shape[0])
    if target == old_embed_n == old_head_n:
        _set_config_vocab(getattr(model, "config", None), target)
        return
    gen = torch.Generator().manual_seed(int(seed) + 7919)

    def make_weight(old_weight: Any, old_n: int) -> Any:
        with torch.no_grad():
            chunks = [old_weight.detach().clone()]
            if target > old_n:
                extra = torch.randn(
                    target - old_n,
                    old_weight.shape[1],
                    generator=gen,
                    dtype=old_weight.dtype,
                ) * float(init_std)
                chunks.append(extra.to(old_weight.device))
            data = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        if data.shape[0] < target:
            pad = torch.zeros(
                target - data.shape[0], data.shape[1], dtype=data.dtype, device=data.device
            )
            data = torch.cat([data, pad], dim=0)
        return nn.Parameter(data, requires_grad=True)

    tied = old_head_weight is old_embed_weight or (
        old_head_weight.data_ptr() == old_embed_weight.data_ptr()
    )
    if tied:
        new_weight = make_weight(old_embed_weight, old_embed_n)
        embed.weight = new_weight
        head.weight = new_weight
    else:
        embed.weight = make_weight(old_embed_weight, old_embed_n)
        head.weight = make_weight(old_head_weight, old_head_n)
    _set_config_vocab(getattr(model, "config", None), target)


_SPECIAL_ID_MAP_ATTR = "_openskydive_v2_special_id_map"


def _special_token_id_map(tokenizer: Any) -> dict[str, int]:
    cached = getattr(tokenizer, _SPECIAL_ID_MAP_ATTR, None)
    if isinstance(cached, dict):
        return cached
    mapping: dict[str, int] = {}
    for tok in special_tokens_v2():
        tid = _convert_token_id(tokenizer, tok)
        if tid is not None:
            mapping[tok] = int(tid)
    try:
        setattr(tokenizer, _SPECIAL_ID_MAP_ATTR, mapping)
    except Exception:
        pass
    return mapping


def _invalidate_special_token_id_map(tokenizer: Any) -> None:
    try:
        delattr(tokenizer, _SPECIAL_ID_MAP_ATTR)
    except Exception:
        pass


def action_tokens_to_ids(tokens: Sequence[str], tokenizer: Any) -> list[int]:
    """Encode an action-token string list to model ids (special tokens map 1:1)."""
    special_map = _special_token_id_map(tokenizer)
    ids: list[int] = []
    previous_plain = False
    for raw in tokens:
        token = str(raw)
        special_id = special_map.get(token)
        if special_id is not None:
            ids.append(int(special_id))
            previous_plain = False
            continue
        piece = (" " + token) if previous_plain else token
        encoded = tokenizer.encode(piece, add_special_tokens=False)
        ids.extend(int(i) for i in encoded)
        previous_plain = True
    return ids


def ids_to_action_tokens(ids: Sequence[int], tokenizer: Any) -> list[str]:
    """Reconstruct action-token strings from generated ids (specials stay atomic)."""
    special_map = {
        int(tid): tok for tok, tid in _special_token_id_map(tokenizer).items()
    }
    out: list[str] = []
    plain: list[int] = []

    def flush() -> None:
        if not plain:
            return
        if hasattr(tokenizer, "decode"):
            piece = tokenizer.decode(plain, skip_special_tokens=True)
            out.extend(piece.split())
        plain.clear()

    eos = _eos_token_id(tokenizer)
    for raw in ids:
        idx = int(raw)
        if eos is not None and idx == eos:
            continue
        token = special_map.get(idx)
        if token is not None:
            flush()
            out.append(token)
        else:
            plain.append(idx)
    flush()
    return out


def _eos_token_id(tokenizer: Any) -> int | None:
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        if not eos:
            return None
        eos = eos[0]
    if isinstance(eos, int) and not isinstance(eos, bool):
        return int(eos)
    return None


def _target_ids_for_record(
    record: Mapping[str, Any],
    tokenizer: Any,
    output_format: str,
    *,
    include_confidence_text: bool = False,
    has_action_tokens: bool = True,
) -> list[int]:
    if is_general_qa(record):
        # Plain LM target: tokenizer vocabulary ids for the answer plus EOS.
        # Never route replay rows through action token or compact encoders.
        text = _general_qa_answer_text(record)
        ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
        if not ids:
            raise ValueError(
                f"empty general_qa answer encoding for record {record.get('id')!r}"
            )
        eos = _eos_token_id(tokenizer)
        if eos is not None:
            ids = ids + [int(eos)]
        return ids
    if output_format == "action_tokens":
        if not has_action_tokens:
            raise ValueError("action_tokens target requires an extended tokenizer")
        tokens = target_action_tokens(
            record, include_confidence_text=include_confidence_text
        )
        ids = action_tokens_to_ids(tokens, tokenizer)
    elif output_format == "compact":
        text = target_compact_text(record, include_confidence_text=include_confidence_text)
        ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
    else:
        raise ValueError(f"unknown output format {output_format!r}")
    if not ids:
        raise ValueError(f"empty target encoding for record {record.get('id')!r}")
    eos = _eos_token_id(tokenizer)
    if eos is not None:
        ids = ids + [int(eos)]
    return ids


def _negative_ids_for_neg(
    neg: Mapping[str, Any],
    tokenizer: Any,
    output_format: str,
) -> list[int] | None:
    if output_format == "action_tokens":
        tokens = negative_target_tokens(neg)
        if not tokens:
            return None
        ids = action_tokens_to_ids(tokens, tokenizer)
    elif output_format == "compact":
        text = negative_compact_text(neg)
        if not text:
            return None
        ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
    else:
        return None
    if not ids:
        return None
    eos = _eos_token_id(tokenizer)
    if eos is not None:
        ids = ids + [int(eos)]
    return ids


# ---------------------------------------------------------------------------
# Validation profiles and parsing helpers


def _validation_profile(fmt: str, max_actions: int = 3) -> dict[str, Any]:
    return build_profile(
        format=fmt,
        coord_space="norm1000",
        supported_action_types=list(CANONICAL_ACTION_TYPES),
        confidence=True,
        max_actions=max_actions,
    )


def parse_generated_text(
    text: str,
    tokenizer: Any,
    output_format: str,
    *,
    token_strings: list[str] | None = None,
) -> dict[str, Any]:
    """Parse model output into canonical v3 actions for both supported formats."""
    profile = _validation_profile(output_format)
    actions: list[dict[str, Any]] = []
    thought = ""
    parse_ok = False
    parse_error = ""
    if output_format == "action_tokens":
        tokens = token_strings if token_strings is not None else ids_to_action_tokens(
            tokenizer.encode(text, add_special_tokens=False), tokenizer
        )
        last_error: Exception | None = None
        for candidate in ([tokens, text] if tokens else [text]):
            if not candidate:
                continue
            try:
                resp = parse_response_v2(candidate, profile)
                actions = resp.actions
                thought = resp.thought
                parse_ok = True
                parse_error = ""
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if not parse_ok:
            parse_error = str(last_error) if last_error is not None else "empty response"
    elif output_format == "compact":
        try:
            plans = parse_compact_plans_v2(text, COORD_BINS, COORD_BINS)
            if not plans:
                raise ActionError("compact response did not contain an action")
            actions = [
                validate_v3_action(canonicalize_model_action_keys(plan.action.to_dict()))
                for plan in plans
            ]
            parse_ok = True
            parse_error = ""
            try:
                resp = parse_response_v2(text, profile)
                thought = resp.thought
            except Exception:
                thought = ""
        except Exception as exc:  # noqa: BLE001
            parse_error = str(exc)
            parse_ok = False
    else:
        parse_error = f"unknown output format {output_format!r}"
    return {
        "actions": actions,
        "thought": thought,
        "parse_ok": bool(parse_ok),
        "parse_error": str(parse_error),
    }


# ---------------------------------------------------------------------------
# Real-model image validation and multimodal tensor helpers


_TEXT_ENCODE_KEYS = {"input_ids", "attention_mask", "labels", "token_type_ids"}
_IMAGE_MEDIA_METADATA_TOKENS = (
    "grid",
    "size",
    "mask",
    "ratio",
    "token_type",
    "position",
)


def _is_image_payload_key(key: Any) -> bool:
    """Return True for processor outputs that carry actual visual tensor payload."""
    low = str(key).lower()
    if low in _TEXT_ENCODE_KEYS:
        return False
    if any(token in low for token in _IMAGE_MEDIA_METADATA_TOKENS):
        return False
    if (
        "pixel" in low
        or "patch" in low
        or "img" in low
        or "visual" in low
        or "vision" in low
        or low in {
            "images",
            "image",
            "image_embeds",
            "image_embeddings",
            "image_features",
        }
    ):
        return True
    return low.startswith("image_") or low.startswith("visual_") or low.startswith("vision_")


def _is_sequence_aligned_media_key(key: Any) -> bool:
    low = str(key).lower()
    if low in {"attention_mask"}:
        return False
    if low in {"mm_token_type_ids", "position_ids"}:
        return True
    return (
        ("token_type" in low and ("id" in low or "mask" in low))
        or low in {"modality_mask", "token_mask", "image_token_mask", "input_token_mask"}
    )


def _media_value_nonempty(value: Any) -> bool:
    if value is None:
        return False
    if torch is not None and torch.is_tensor(value):
        return bool(value.numel() > 0)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return False
        return all(_media_value_nonempty(item) for item in value) or any(
            _media_value_nonempty(item) for item in value
        )
    if isinstance(value, Mapping):
        return bool(value) and any(_media_value_nonempty(item) for item in value.values())
    return True


def _move_media_value(value: Any, device: Any, dtype: Any) -> Any:
    if torch is None:
        return value
    if torch.is_tensor(value):
        if value.is_floating_point():
            return value.to(device=device, dtype=dtype)
        return value.to(device=device)
    if isinstance(value, tuple):
        return tuple(_move_media_value(item, device, dtype) for item in value)
    if isinstance(value, list):
        return [_move_media_value(item, device, dtype) for item in value]
    if isinstance(value, Mapping):
        return {key: _move_media_value(item, device, dtype) for key, item in value.items()}
    return value


def _validate_real_media_encoded(enc: Mapping[str, Any], image_paths: Sequence[str]) -> list[str]:
    """Fail closed when a real processor returns no actual encoded image tensor."""
    if not image_paths:
        raise ValueError("real-model encoding requires at least one image path")
    payload_keys: list[str] = []
    for key, value in enc.items():
        if not _is_image_payload_key(key):
            continue
        if _media_value_nonempty(value):
            payload_keys.append(str(key))
    if not payload_keys:
        raise RuntimeError(
            "processor did not encode image inputs: no non-empty image/pixel/visual "
            f"tensor payload found (output keys={sorted(str(k) for k in enc.keys())}); "
            "refusing silent text-only fallback"
        )
    return payload_keys


def _extend_sequence_aligned_media(
    media: Mapping[str, Any],
    prompt_len: int,
    extra_len: int,
) -> dict[str, Any]:
    """Extend sequence-aligned auxiliary tensors (e.g. mm_token_type_ids) with text tokens."""
    out = dict(media)
    if extra_len <= 0 or torch is None:
        return out
    for key, value in media.items():
        if not _is_sequence_aligned_media_key(key) or not torch.is_tensor(value):
            continue
        low = str(key).lower()
        if low == "position_ids":
            if value.ndim < 2 or int(value.shape[-1]) != int(prompt_len):
                continue
            inc = torch.arange(
                1,
                int(extra_len) + 1,
                dtype=value.dtype,
                device=value.device,
            )
            inc = inc.reshape(*([1] * (value.ndim - 1)), int(extra_len))
            extension = value[..., -1:] + inc
            out[key] = torch.cat([value, extension], dim=-1)
            continue
        if value.ndim != 2 or int(value.shape[0]) != 1 or int(value.shape[1]) != int(prompt_len):
            continue
        fill: Any = False if value.dtype == torch.bool else 0
        extension = torch.full(
            (1, int(extra_len)),
            fill,
            dtype=value.dtype,
            device=value.device,
        )
        out[key] = torch.cat([value, extension], dim=1)
    return out


def _slice_sequence_aligned_media(
    media: Mapping[str, Any], prompt_len: int
) -> dict[str, Any]:
    """Restore sequence-aligned auxiliary tensors to the prompt prefix length."""
    out = dict(media)
    if torch is None:
        return out
    for key, value in media.items():
        if not _is_sequence_aligned_media_key(key) or not torch.is_tensor(value):
            continue
        if value.ndim >= 2 and int(value.shape[-1]) >= int(prompt_len):
            if str(key).lower() == "position_ids" or (
                int(value.shape[0]) == 1 and int(value.shape[1]) >= int(prompt_len)
            ):
                out[key] = value[..., : int(prompt_len)]
    return out


def _validated_real_image_paths(
    record: Mapping[str, Any],
    image_root: str | Path | None = None,
) -> list[str]:
    """Validate that a real-model prompt has an existing current image (and prev if given)."""
    image = record.get("image")
    if not isinstance(image, (str, os.PathLike)) or not str(image).strip():
        raise ValueError(
            f"record {record.get('id')!r} has no image field; refusing text-only real-model encode"
        )
    paths = _record_image_paths(record, image_root)
    if not paths:
        raise ValueError(
            f"record {record.get('id')!r} resolved no image paths; refusing text-only real-model encode"
        )
    validated: list[str] = []
    for path in paths:
        candidate = Path(path)
        if not candidate.is_file():
            raise FileNotFoundError(
                f"record {record.get('id')!r}: image file not found: {candidate}"
            )
        validated.append(str(candidate))
    return validated


# ---------------------------------------------------------------------------
# ModelBundle


def _unwrap_peft_base(model_or_bundle: Any) -> Any:
    if isinstance(model_or_bundle, ModelBundle):
        model_or_bundle = model_or_bundle.model
    obj = model_or_bundle
    get_base = getattr(obj, "get_base_model", None)
    if callable(get_base):
        try:
            return get_base()
        except Exception:
            pass
    base_model = getattr(obj, "base_model", None)
    if base_model is not None:
        inner = getattr(base_model, "model", None)
        if inner is not None:
            return inner
        return base_model
    return obj


class ModelBundle:
    """Loaded model + tokenizer/processor + optional confidence head / MTP stack."""

    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        tokenizer: Any,
        output_format: str,
        device: Any,
        dtype: Any,
        config: Any,
        hidden_size: int,
        confidence_head: Any = None,
        mtp_stack: Any = None,
        is_mock: bool = False,
        old_vocab_size: int = 0,
        vocab_size: int = 0,
        special_tokens_added: int = 0,
        include_confidence_text: bool = False,
        checkpoint_dir: str | Path | None = None,
        adapter_dir: str | Path | None = None,
        seed: int = 42,
        model_family: str | None = None,
    ) -> None:
        if output_format not in {"compact", "action_tokens"}:
            raise ValueError(f"unsupported output_format {output_format!r}")
        self.model = model
        self.processor = processor if processor is not None else tokenizer
        self.tokenizer = tokenizer
        self.output_format = output_format
        self.device = device
        self.dtype = dtype
        self.config = config
        self.hidden_size = int(hidden_size)
        self.confidence_head = confidence_head
        self.mtp_stack = mtp_stack
        self.is_mock = bool(is_mock)
        self.old_vocab_size = int(old_vocab_size)
        self.vocab_size = int(vocab_size or _tokenizer_len(tokenizer))
        self.special_tokens_added = int(special_tokens_added)
        self.has_action_tokens = self.special_tokens_added > 0 or any(
            _convert_token_id(tokenizer, tok) is not None
            for tok in ("<|chunk_bos|>", "<|act_click|>", "<|x_000|>")
        )
        self.include_confidence_text = bool(include_confidence_text)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.adapter_dir = Path(adapter_dir) if adapter_dir is not None else None
        self.seed = int(seed)
        detected_family = str(model_family or "").strip().lower()
        if not detected_family:
            detected_family = detect_model_family(config)
        if (not detected_family or detected_family == "unknown") and model is not None:
            class_name = type(model).__name__.lower()
            if "tlive" in class_name:
                detected_family = "tlive_omni"
        if is_mock and (not detected_family or detected_family == "unknown"):
            detected_family = "mock_tiny"
        self.model_family = detected_family or "unknown"

    @property
    def base_model(self) -> Any:
        """Unwrapped base model with active PEFT LoRA modules still in place."""
        return _unwrap_peft_base(self.model)

    def _hook_base(self) -> Any:
        return self.base_model

    def _device_tensor(self, value: Any, *, dtype: Any = None) -> Any:
        _require_torch()
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        if value.is_floating_point():
            value = value.to(device=self.device, dtype=dtype or self.dtype)
        else:
            value = value.to(device=self.device)
        return value

    def _mock_media(self, record: Mapping[str, Any], image_root: Any) -> dict[str, Any]:
        paths = _record_image_paths(record, image_root)
        existing = [p for p in paths if p]
        media: dict[str, Any] = {}
        if existing:
            media["pixel_values"] = torch.full(
                (len(existing), 3), 0.5, dtype=torch.float32, device=self.device
            )
        return media

    def _encode_mock(
        self,
        record: Mapping[str, Any],
        *,
        image_root: Any,
        add_generation_prompt: bool,
        include_target: bool,
        target_format: str,
    ) -> dict[str, Any]:
        _require_torch()
        prompt_text = build_prompt_text(
            record,
            output_format=self.output_format,
            include_confidence_text=self.include_confidence_text,
        )
        if add_generation_prompt:
            prompt_text = prompt_text + "\nAssistant:"
        prompt_ids = [int(i) for i in self.tokenizer.encode(prompt_text, add_special_tokens=False)]
        if not prompt_ids:
            prompt_ids = [32]
        ids = list(prompt_ids)
        labels: list[int] | None = None
        if include_target:
            target_ids = _target_ids_for_record(
                record,
                self.tokenizer,
                target_format,
                include_confidence_text=self.include_confidence_text,
                has_action_tokens=self.has_action_tokens,
            )
            labels = [-100] * len(prompt_ids) + list(target_ids)
            ids = list(prompt_ids) + list(target_ids)
        out: dict[str, Any] = {
            "input_ids": torch.tensor([ids], dtype=torch.long, device=self.device),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long, device=self.device),
        }
        if labels is not None:
            out["labels"] = torch.tensor([labels], dtype=torch.long, device=self.device)
        out.update(self._mock_media(record, image_root))
        return out

    def _encode_real(
        self,
        record: Mapping[str, Any],
        *,
        image_root: Any,
        add_generation_prompt: bool,
        include_target: bool,
        target_format: str,
    ) -> dict[str, Any]:
        _require_torch()
        family = self.model_family or detect_model_family(self.config)
        image_paths = _validated_real_image_paths(record, image_root)
        image_field = "path" if family == "tlive_omni" else "image"
        messages = build_prompt_messages(
            record,
            image_root,
            output_format=self.output_format,
            include_confidence_text=self.include_confidence_text,
            image_field=image_field,
        )
        template_kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": add_generation_prompt,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if family == "tlive_omni":
            # Matches the reference TLive-Omni processor path (image path key
            # plus these TLive processor kwargs). Forward the configured
            # image_processor.size explicitly because TLiveOmniProcessorKwargs
            # otherwise resets longest_edge to 16,777,216 on every call.
            tlive_kwargs: dict[str, Any] = {
                "enable_thinking": False,
                "use_audio_in_video": False,
                "videos_kwargs": {},
            }
            img_proc = getattr(self.processor, "image_processor", None)
            img_size = getattr(img_proc, "size", None)
            if isinstance(img_size, Mapping) and img_size.get("longest_edge"):
                tlive_kwargs["images_kwargs"] = {"size": dict(img_size)}
            template_kwargs.update(tlive_kwargs)
        elif family == "qwen4":
            # Qwen4 thinks by default; OpenSkydive trains/serves the explicit
            # compact_v2 think: prefix, so disable hidden thinking by default.
            template_kwargs.update(qwen4_chat_template_kwargs())
        try:
            enc_raw = self.processor.apply_chat_template(messages, **template_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"processor.apply_chat_template failed for family {family}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if enc_raw is None:
            raise RuntimeError("processor chat template returned None")
        enc = dict(enc_raw)
        enc.pop("token_type_ids", None)
        prompt_ids = enc.get("input_ids")
        if prompt_ids is None:
            raise ValueError("processor chat template did not return input_ids")
        if not torch.is_tensor(prompt_ids):
            prompt_ids = torch.as_tensor(prompt_ids)
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        prompt_ids = prompt_ids.to(dtype=torch.long)
        prompt_mask = enc.get("attention_mask")
        if prompt_mask is None:
            prompt_mask = torch.ones_like(prompt_ids)
        else:
            if not torch.is_tensor(prompt_mask):
                prompt_mask = torch.as_tensor(prompt_mask)
            if prompt_mask.ndim == 1:
                prompt_mask = prompt_mask.unsqueeze(0)
            prompt_mask = prompt_mask.to(dtype=torch.long)
        media: dict[str, Any] = {}
        for key, value in enc.items():
            if key in {"input_ids", "attention_mask", "labels"} or value is None:
                continue
            media[key] = _move_media_value(value, self.device, self.dtype)
        _validate_real_media_encoded(media, image_paths)
        ids = prompt_ids
        mask = prompt_mask
        labels: Any = None
        if include_target:
            target_ids = _target_ids_for_record(
                record,
                self.tokenizer,
                target_format,
                include_confidence_text=self.include_confidence_text,
                has_action_tokens=self.has_action_tokens,
            )
            target_tensor = torch.tensor([target_ids], dtype=torch.long)
            plen = int(prompt_ids.shape[1])
            ids = torch.cat([prompt_ids, target_tensor], dim=1)
            mask = torch.cat([prompt_mask, torch.ones_like(target_tensor)], dim=1)
            labels = torch.full((1, int(ids.shape[1])), -100, dtype=torch.long)
            labels[:, plen:] = target_tensor
            media = _extend_sequence_aligned_media(media, plen, len(target_ids))
        out: dict[str, Any] = {
            "input_ids": ids.to(device=self.device),
            "attention_mask": mask.to(device=self.device),
            **media,
        }
        if labels is not None:
            out["labels"] = labels.to(device=self.device)
        return out

    def encode_record(
        self,
        record: dict,
        *,
        image_root: Any = None,
        add_generation_prompt: bool = False,
        include_target: bool = False,
        target_format: str | None = None,
    ) -> dict[str, Any]:
        """Encode one record to device tensors (prompt prefix + optional target)."""
        _require_torch()
        fmt = target_format or self.output_format
        if fmt not in {"compact", "action_tokens"}:
            raise ValueError(f"unsupported target format {fmt!r}")
        if self.is_mock:
            return self._encode_mock(
                record,
                image_root=image_root,
                add_generation_prompt=add_generation_prompt,
                include_target=include_target,
                target_format=fmt,
            )
        return self._encode_real(
            record,
            image_root=image_root,
            add_generation_prompt=add_generation_prompt,
            include_target=include_target,
            target_format=fmt,
        )

    def confidence_from_hidden(self, hidden: Any) -> float | None:
        """Map a last-token hidden state through the confidence head."""
        if self.confidence_head is None:
            return None
        _require_torch()
        with torch.no_grad():
            self.confidence_head.eval()
            if not torch.is_tensor(hidden):
                hidden = torch.as_tensor(hidden)
            if hidden.ndim == 3:
                hidden = hidden[:, -1, :]
            elif hidden.ndim == 2 and hidden.shape[0] > 1:
                hidden = hidden[-1:, :]
            elif hidden.ndim == 1:
                hidden = hidden.unsqueeze(0)
            value = self.confidence_head(hidden)
            if torch.is_tensor(value):
                return float(value.reshape(-1)[0].detach().float().item())
            return float(value)

    def _forward_model(  # pragma: no cover - thin forward wrapper used by generate
        self, inputs: Mapping[str, Any]
    ) -> Any:
        _require_torch()
        filtered = _filter_model_inputs(self.model, inputs)
        return self.model(**filtered)

    def _manual_generate(
        self,
        input_ids: Any,
        attention_mask: Any,
        media: Mapping[str, Any],
        max_new_tokens: int,
    ) -> list[int]:
        _require_torch()
        eos = _eos_token_id(self.tokenizer)
        generated: list[int] = []
        cur_ids = input_ids
        for _ in range(max(0, int(max_new_tokens))):
            inputs = {
                "input_ids": cur_ids,
                "attention_mask": torch.ones_like(cur_ids),
                **media,
            }
            out = self._forward_model(inputs)
            logits = getattr(out, "logits", None)
            if logits is None and isinstance(out, (tuple, list)):
                logits = out[0]
            if logits is None:
                raise RuntimeError("model forward did not return logits")
            next_id = int(torch.argmax(logits[0, -1, :].float()).item())
            if eos is not None and next_id == eos:
                break
            generated.append(next_id)
            next_tensor = torch.tensor(
                [[next_id]], dtype=torch.long, device=cur_ids.device
            )
            cur_ids = torch.cat([cur_ids, next_tensor], dim=1)
        return generated

    def _register_hidden_capture(self, captured: list[Any]) -> list[Any]:
        """Capture the last hidden state of each forward during model.generate().

        The confidence head consumes the post-final-norm hidden state at the last
        response token (the lm_head input). Recording it during generation avoids
        re-running a second full multimodal forward after generate() returns.
        """
        torch = _require_torch()
        handles: list[Any] = []

        def _capture(value: Any) -> None:
            if not torch.is_tensor(value) or value.numel() == 0:
                return
            if value.ndim >= 2:
                last = value.reshape(-1, int(value.shape[-1]))[-1]
            else:
                last = value.reshape(-1)
            captured.append(last.detach().clone())

        lm_head = find_lm_head(self._hook_base()) or find_lm_head(self.model)
        norm = find_final_norm(self._hook_base()) or find_final_norm(self.model)
        if lm_head is not None and hasattr(lm_head, "register_forward_pre_hook"):
            def _head_pre(module: Any, args: Any, kwargs: Any = None) -> None:
                value = args[0] if args else None
                if value is None and isinstance(kwargs, Mapping):
                    value = kwargs.get("hidden_states")
                    if value is None:
                        value = kwargs.get("input")
                _capture(value)

            try:
                handles.append(lm_head.register_forward_pre_hook(_head_pre, with_kwargs=True))
            except TypeError:  # pragma: no cover - older torch
                handles.append(
                    lm_head.register_forward_pre_hook(
                        lambda module, args: _head_pre(module, args, None)
                    )
                )
        elif norm is not None and hasattr(norm, "register_forward_hook"):
            def _norm_post(module: Any, args: Any, output: Any) -> None:
                value = output[0] if isinstance(output, (tuple, list)) and output else output
                _capture(value)

            handles.append(norm.register_forward_hook(_norm_post))
        return handles

    def _generate_ids(
        self,
        input_ids: Any,
        attention_mask: Any,
        media: Mapping[str, Any],
        max_new_tokens: int,
        *,
        capture_hidden: list[Any] | None = None,
    ) -> list[int]:
        _require_torch()
        handles = self._register_hidden_capture(capture_hidden) if capture_hidden is not None else []
        try:
            eos = _eos_token_id(self.tokenizer)
            if self.is_mock:
                return self._manual_generate(input_ids, attention_mask, media, max_new_tokens)
            generate = getattr(self.model, "generate", None)
            if not callable(generate):
                raise RuntimeError(
                    f"real model family {self.model_family!r} has no generate(); "
                    "refusing silent text/manual fallback"
                )
            gen_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                **media,
            }
            kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": False,
                "use_cache": True,
            }
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            if isinstance(pad_id, int) and not isinstance(pad_id, bool):
                kwargs["pad_token_id"] = pad_id
            if eos is not None:
                kwargs["eos_token_id"] = eos
            try:
                output = generate(**gen_inputs, **kwargs)
            except Exception as exc:
                raise RuntimeError(
                    f"model.generate failed for family {self.model_family!r}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            if torch.is_tensor(output):
                seq = output
            elif hasattr(output, "sequences"):
                seq = output.sequences
            elif isinstance(output, (list, tuple)) and output:
                seq = output[0]
            else:
                seq = None
            if seq is None or not torch.is_tensor(seq):
                raise RuntimeError(
                    f"model.generate for family {self.model_family!r} returned no token sequences"
                )
            if seq.ndim == 1:
                seq = seq.unsqueeze(0)
            plen = int(input_ids.shape[1])
            generated: list[int] = []
            for raw in seq[0, plen:].tolist():
                tid = int(raw)
                if eos is not None and tid == eos:
                    break
                generated.append(tid)
            return generated
        finally:
            for handle in handles:
                try:
                    handle.remove()
                except Exception:
                    pass

    def generate(
        self,
        record: dict,
        *,
        image_root: Any = None,
        max_new_tokens: int = 128,
    ) -> dict[str, Any]:
        """Greedy generation from the prompt (no target) with confidence and parsing."""
        _require_torch()
        enc = self.encode_record(
            record,
            image_root=image_root,
            add_generation_prompt=True,
            include_target=False,
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        media = {
            k: v
            for k, v in enc.items()
            if k not in {"input_ids", "attention_mask", "labels"}
        }
        if not self.is_mock:
            payload_keys = [
                key
                for key, value in media.items()
                if _is_image_payload_key(key) and _media_value_nonempty(value)
            ]
            if not payload_keys:
                raise RuntimeError(
                    "real-model generation has no encoded image payload; "
                    "refusing text-only generate"
                )
        # Confidence needs the hidden state of the last response token. Capture
        # it during generation (lm_head pre-hook) instead of re-running the whole
        # multimodal prompt afterwards. Only fall back to a second forward when
        # generation was truncated at max_new_tokens (the final token was sampled
        # but not yet consumed) or when a custom generate path bypassed lm_head.
        captured_hidden: list[Any] = []
        gen_ids = self._generate_ids(
            input_ids,
            attention_mask,
            media,
            int(max_new_tokens),
            capture_hidden=captured_hidden if self.confidence_head is not None else None,
        )
        raw_confidence: float | None = None
        if self.confidence_head is not None:
            hidden_last: Any = None
            if len(captured_hidden) == len(gen_ids) + 1:
                hidden_last = captured_hidden[-1]
            if hidden_last is None:
                full_ids = input_ids
                extra_len = 0
                if gen_ids:
                    extra_len = len(gen_ids)
                    gen_tensor = torch.tensor(
                        [gen_ids], dtype=torch.long, device=input_ids.device
                    )
                    full_ids = torch.cat([input_ids, gen_tensor], dim=1)
                media_full = _extend_sequence_aligned_media(
                    media, int(input_ids.shape[1]), extra_len
                )
                logits, hidden = _forward_with_hidden(
                    self.model,
                    self._hook_base(),
                    {
                        "input_ids": full_ids,
                        "attention_mask": torch.ones_like(full_ids),
                        **media_full,
                    },
                    want_hidden=True,
                )
                if hidden is None:
                    raise RuntimeError(
                        "confidence head is loaded but final hidden state was not captured "
                        f"for family {self.model_family!r}"
                    )
                if hidden.ndim == 3:
                    hidden_last = hidden[0, -1, :]
                elif hidden.ndim == 2:
                    hidden_last = hidden[-1, :]
                else:
                    hidden_last = hidden
            raw_confidence = self.confidence_from_hidden(hidden_last)
        eos = _eos_token_id(self.tokenizer)
        clean_ids = [int(i) for i in gen_ids if eos is None or int(i) != eos]
        if is_general_qa(record):
            # Free-text replay prompt: keep the generated text verbatim and do
            # not run action/compact parsers on it.
            text = self.tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
            token_strings = [line for line in text.splitlines() if line.strip()]
            parsed = {
                "parse_ok": False,
                "parse_error": "general_qa record: free-text response; no action parse",
                "actions": [],
                "thought": "",
            }
        elif self.output_format == "action_tokens":
            token_strings = ids_to_action_tokens(clean_ids, self.tokenizer)
            text = self.tokenizer.decode(clean_ids, skip_special_tokens=False).strip()
            parsed = parse_generated_text(
                text, self.tokenizer, self.output_format, token_strings=token_strings
            )
        else:
            text = self.tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
            token_strings = [line for line in text.splitlines() if line.strip()]
            parsed = parse_generated_text(text, self.tokenizer, self.output_format)
        return {
            "format": self.output_format,
            "text": text,
            "token_strings": token_strings,
            "token_ids": clean_ids,
            "raw_confidence": raw_confidence,
            "confidence": raw_confidence,
            "parse_ok": bool(parsed["parse_ok"]),
            "parse_error": str(parsed["parse_error"]),
            "actions": list(parsed["actions"]),
            "thought": str(parsed["thought"]),
        }


# ---------------------------------------------------------------------------
# Forward hooks, token weights, losses, RLCD


def _filter_model_inputs(model: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
    forward = getattr(model, "forward", model)
    sig = None
    try:
        sig = inspect.signature(forward)
    except (TypeError, ValueError):
        sig = None
    if sig is None:
        return {k: v for k, v in inputs.items() if k != "labels"}
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    out: dict[str, Any] = {}
    for key, value in inputs.items():
        if key == "labels":
            continue
        if key in params or has_var_kw:
            out[key] = value
    return out


def _forward_with_hidden(
    model: Any,
    hook_base: Any,
    inputs: Mapping[str, Any],
    *,
    want_hidden: bool = True,
) -> tuple[Any, Any]:
    """Run a model forward and capture the post-final-norm last hidden states."""
    _require_torch()
    captured: dict[str, Any] = {}
    handles: list[Any] = []
    if want_hidden:
        lm_head = find_lm_head(hook_base) or find_lm_head(model)
        norm = find_final_norm(hook_base) or find_final_norm(model)
        if lm_head is not None and hasattr(lm_head, "register_forward_pre_hook"):
            def _head_pre(module: Any, args: Any, kwargs: Any = None) -> None:
                value = args[0] if args else None
                if value is None and isinstance(kwargs, Mapping):
                    value = kwargs.get("hidden_states")
                    if value is None:
                        value = kwargs.get("input")
                if torch.is_tensor(value):
                    captured["hidden"] = value

            try:
                handles.append(lm_head.register_forward_pre_hook(_head_pre, with_kwargs=True))
            except TypeError:  # pragma: no cover - older torch
                handles.append(
                    lm_head.register_forward_pre_hook(
                        lambda module, args: _head_pre(module, args, None)
                    )
                )
        elif norm is not None and hasattr(norm, "register_forward_hook"):
            def _norm_post(module: Any, args: Any, output: Any) -> None:
                value = output[0] if isinstance(output, (tuple, list)) and output else output
                if torch.is_tensor(value):
                    captured["hidden"] = value

            handles.append(norm.register_forward_hook(_norm_post))
    try:
        filtered = _filter_model_inputs(model, inputs)
        if "use_cache" not in filtered:
            forward_fn = getattr(model, "forward", model)
            try:
                params = inspect.signature(forward_fn).parameters
            except (TypeError, ValueError):
                params = {}
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if "use_cache" in params or has_var_kw:
                filtered["use_cache"] = False
        image_keys = [
            str(key)
            for key, value in inputs.items()
            if _is_image_payload_key(key) and _media_value_nonempty(value)
        ]
        if image_keys:
            retained = [key for key in image_keys if key in filtered]
            if not retained:
                raise RuntimeError(
                    f"model forward does not accept image media inputs {sorted(image_keys)}; "
                    "refusing silent text-only forward"
                )
        if want_hidden and not handles and "output_hidden_states" not in filtered:
            forward = getattr(model, "forward", model)
            try:
                params = inspect.signature(forward).parameters
            except (TypeError, ValueError):
                params = {}
            if "output_hidden_states" in params:
                filtered["output_hidden_states"] = True
        out = model(**filtered)
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
    logits = getattr(out, "logits", None)
    if logits is None and isinstance(out, (tuple, list)):
        logits = out[0]
    hidden = captured.get("hidden") if want_hidden else None
    if want_hidden and hidden is None:
        hidden_states = getattr(out, "hidden_states", None)
        if hidden_states:
            hidden = hidden_states[-1]
    return logits, hidden


class _TokenWeights:
    def __init__(self, tokenizer: Any, output_format: str, coord_weight: float) -> None:
        self.tokenizer = tokenizer
        self.output_format = output_format
        self.coord_weight = float(coord_weight)
        self.coord_ids: set[int] = set()
        self._piece_cache: dict[int, bool] = {}
        if output_format == "action_tokens":
            for tok in coordinate_tokens():
                tid = _convert_token_id(tokenizer, tok)
                if tid is not None:
                    self.coord_ids.add(int(tid))

    def weights_for_labels(self, shift_labels: Any, *, plain: bool = False) -> Any:
        _require_torch()
        mask = shift_labels != -100
        flat = shift_labels[mask]
        out = torch.zeros(
            shift_labels.shape, dtype=torch.float32, device=shift_labels.device
        )
        if flat.numel() == 0:
            return out
        ids = [int(i) for i in flat.tolist()]
        if plain:
            # General-QA replay rows use uniform LM weights; numeric answer
            # tokens must not be upweighted like action coordinates.
            weights = [1.0] * len(ids)
        elif self.output_format == "action_tokens":
            weights = [
                self.coord_weight if idx in self.coord_ids else 1.0 for idx in ids
            ]
        else:
            weights = []
            for idx in ids:
                if idx not in self._piece_cache:
                    try:
                        piece = self.tokenizer.decode([idx], skip_special_tokens=True)
                    except Exception:
                        piece = ""
                    if not piece:
                        try:
                            piece = self.tokenizer.decode([idx], skip_special_tokens=False)
                        except Exception:
                            piece = ""
                    self._piece_cache[idx] = bool(
                        _NUMERIC_PIECE_RE.fullmatch(str(piece).strip())
                    )
                weights.append(self.coord_weight if self._piece_cache[idx] else 1.0)
        out[mask] = torch.tensor(weights, dtype=torch.float32, device=shift_labels.device)
        return out


def _shifted_token_logprobs(logits: Any, labels: Any) -> tuple[Any, Any, Any]:
    _require_torch()
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return token_logp, mask, shift_labels


def _record_reward_weight(record: Mapping[str, Any]) -> float:
    reward = record.get("reward")
    if reward is not None:
        try:
            val = float(reward)
        except (TypeError, ValueError):
            val = 0.0
        if math.isfinite(val) and val > 0:
            return val
    return 1.0


def weighted_action_loss(
    logits: Any,
    labels: Any,
    token_weights: _TokenWeights,
    *,
    sample_weight: float = 1.0,
    plain_token_weights: bool = False,
) -> Any:
    _require_torch()
    token_logp, mask, shift_labels = _shifted_token_logprobs(logits, labels)
    if not bool(mask.any().item()):
        return logits.sum() * 0.0
    ce = -token_logp
    weights = token_weights.weights_for_labels(shift_labels, plain=plain_token_weights)
    denom = weights.sum().clamp(min=1e-8)
    loss = (ce * weights).sum() / denom
    return loss * float(sample_weight)


def _confidence_loss(
    head: Any,
    hidden: Any,
    labels: Any,
    target: float | None,
    *,
    eos_token_id: int | None = None,
) -> Any:
    """BCE for the response confidence head at the final response-token hidden state.

    The supervised target sequence ends with an appended EOS token; excluding
    that trailing EOS matches inference, where ``generate`` strips EOS and
    scores confidence from the hidden state at the last generated response token.
    """
    _require_torch()
    if target is None:
        return labels.new_zeros((), dtype=torch.float32)
    if hidden is None:
        raise RuntimeError("hidden states were not captured for confidence head training")
    supervised = (labels[0] != -100).nonzero(as_tuple=False)
    if supervised.numel() == 0:
        raise ValueError("no supervised response tokens for confidence head")
    token_ids = [int(labels[0, int(pos[0].item())].item()) for pos in supervised]
    chosen = len(supervised) - 1
    if eos_token_id is not None:
        for index in range(len(token_ids) - 1, -1, -1):
            if token_ids[index] != int(eos_token_id):
                chosen = index
                break
    last_index = int(supervised[chosen, 0].item())
    if hidden.ndim == 3:
        if last_index < int(hidden.shape[1]):
            last_hidden = hidden[0, last_index, :]
        else:
            last_hidden = hidden[0, -1, :]
    elif hidden.ndim == 2:
        last_hidden = hidden[-1, :]
    else:
        last_hidden = hidden
    logits = head.forward_logits(last_hidden.unsqueeze(0)).reshape(-1).float()
    target_tensor = torch.tensor([float(target)], dtype=torch.float32, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, target_tensor)


def _confidence_loss_for_record(
    head: Any,
    hidden: Any,
    labels: Any,
    record: Mapping[str, Any],
    *,
    eos_token_id: int | None = None,
) -> tuple[Any, bool]:
    """Return ``(conf_loss, labeled)``; unlabeled records are masked with a detached 0."""
    _require_torch()
    target = confidence_target(record)
    if target is None:
        zero = torch.zeros((), dtype=torch.float32, device=labels.device)
        return zero, False
    loss = _confidence_loss(
        head,
        hidden,
        labels,
        target,
        eos_token_id=eos_token_id,
    )
    return loss, True


def _rlcd_loss_for_record(
    *,
    model: Any,
    hook_base: Any,
    enc: Mapping[str, Any],
    labels: Any,
    positive_logits: Any,
    record: Mapping[str, Any],
    tokenizer: Any,
    output_format: str,
    margin: float,
) -> tuple[Any, int]:
    """Offline RLCD-lite contrastive loss for one record (one negative forward at a time)."""
    _require_torch()
    zero = positive_logits.sum() * 0.0
    if is_general_qa(record):
        # Replay general-QA rows are never paired with action negatives.
        return zero, 0
    negatives = record.get("rlcd_negatives") or []
    if not isinstance(negatives, list) or not negatives:
        return zero, 0
    supervised = (labels[0] != -100).nonzero(as_tuple=False)
    if supervised.numel() == 0:
        return zero, 0
    prompt_len = int(supervised[0, 0].item())
    token_logp, mask, _ = _shifted_token_logprobs(positive_logits, labels)
    if not bool(mask.any().item()):
        return zero, 0
    pos_logp_mean = token_logp[mask].mean()
    prompt_ids = enc["input_ids"][:, :prompt_len]
    media = {
        k: v
        for k, v in enc.items()
        if k not in {"input_ids", "attention_mask", "labels"}
    }
    prompt_media = _slice_sequence_aligned_media(media, prompt_len)
    neg_losses: list[Any] = []
    neg_token_count = 0
    eos = _eos_token_id(tokenizer)
    for neg in negatives:
        if not isinstance(neg, Mapping):
            continue
        neg_ids = _negative_ids_for_neg(neg, tokenizer, output_format)
        if not neg_ids:
            continue
        neg_tensor = torch.tensor(
            [neg_ids], dtype=torch.long, device=enc["input_ids"].device
        )
        full_ids = torch.cat([prompt_ids, neg_tensor], dim=1)
        neg_labels = torch.full_like(full_ids, -100)
        neg_labels[:, prompt_len:] = neg_tensor
        neg_media = _extend_sequence_aligned_media(prompt_media, prompt_len, len(neg_ids))
        neg_inputs: dict[str, Any] = {
            "input_ids": full_ids,
            "attention_mask": torch.ones_like(full_ids),
            **neg_media,
        }
        neg_logits, _ = _forward_with_hidden(
            model, hook_base, neg_inputs, want_hidden=False
        )
        if neg_logits is None:
            continue
        neg_logp, neg_mask, _ = _shifted_token_logprobs(neg_logits, neg_labels)
        if not bool(neg_mask.any().item()):
            continue
        neg_logp_mean = neg_logp[neg_mask].mean()
        loss_neg = F.softplus(-(pos_logp_mean - neg_logp_mean - float(margin)))
        neg_losses.append(loss_neg)
        neg_token_count += int((neg_tensor != (eos if eos is not None else -999)).sum().item())
        del neg_logits, neg_inputs, full_ids, neg_labels
    if not neg_losses:
        return zero, 0
    return torch.stack(neg_losses).mean(), neg_token_count


# ---------------------------------------------------------------------------
# Model loading: mock checkpoints and real multimodal models


def _checkpoint_layout(
    model_spec: str, adapter: str | Path | None
) -> tuple[Path | None, Mapping[str, Any] | None, Path | None]:
    """Resolve (checkpoint_root, model_meta, adapter_dir) from --model/--adapter."""
    candidates: list[Path] = []
    if adapter is not None:
        ap = Path(adapter)
        if ap.is_dir():
            if ap.name == "adapter" and (ap.parent / "model_meta.json").is_file():
                candidates.append(ap.parent)
            candidates.append(ap)
        elif ap.is_file():
            candidates.append(ap.parent)
    mp = Path(model_spec)
    if mp.is_dir() and (mp / "model_meta.json").is_file():
        candidates.append(mp)
    root: Path | None = None
    meta: Mapping[str, Any] | None = None
    for candidate in candidates:
        meta_path = candidate / "model_meta.json"
        if meta_path.is_file():
            root = candidate
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                loaded = None
            if isinstance(loaded, Mapping):
                meta = loaded
            break
    adapter_dir: Path | None = None
    if root is not None and (root / "adapter").is_dir():
        adapter_dir = root / "adapter"
    if adapter is not None:
        ap = Path(adapter)
        if ap.is_dir() and (ap / "adapter_config.json").is_file():
            adapter_dir = ap
        elif ap.is_dir() and (ap / "adapter" / "adapter_config.json").is_file():
            adapter_dir = ap / "adapter"
    if root is None and adapter is not None:
        ap = Path(adapter)
        if ap.is_dir() and (ap / "adapter_config.json").is_file():
            adapter_dir = ap
    return root, meta, adapter_dir


def _save_new_token_rows(
    model: Any,
    old_vocab_size: int,
    vocab_size: int,
    path: Path,
) -> bool:
    _require_torch()
    if vocab_size <= old_vocab_size:
        return False
    embed = find_embed_tokens(model)
    head = find_lm_head(model)
    if embed is None or head is None:
        return False
    embed_new = embed.weight.detach()[old_vocab_size:vocab_size].cpu().clone()
    head_new = head.weight.detach()[old_vocab_size:vocab_size].cpu().clone()
    torch.save(
        {
            "old_vocab_size": int(old_vocab_size),
            "vocab_size": int(vocab_size),
            "embed_new": embed_new,
            "lm_head_new": head_new,
        },
        str(path),
    )
    return True


def _load_new_token_rows(model: Any, path: Path, *, old_vocab_size: int | None = None) -> int:
    _require_torch()
    if not path.is_file():
        return 0
    payload = _torch_load(path)
    if not isinstance(payload, Mapping):
        return 0
    embed = find_embed_tokens(model)
    head = find_lm_head(model)
    if embed is None or head is None:
        return 0
    old = int(payload.get("old_vocab_size", old_vocab_size or 0))
    embed_new = payload.get("embed_new")
    head_new = payload.get("lm_head_new")
    count = 0
    with torch.no_grad():
        if torch.is_tensor(embed_new):
            n = min(int(embed_new.shape[0]), max(0, int(embed.weight.shape[0]) - old))
            if n > 0:
                embed.weight[old : old + n].copy_(
                    embed_new[:n].to(device=embed.weight.device, dtype=embed.weight.dtype)
                )
                count = max(count, n)
        if torch.is_tensor(head_new):
            n = min(int(head_new.shape[0]), max(0, int(head.weight.shape[0]) - old))
            if n > 0:
                head.weight[old : old + n].copy_(
                    head_new[:n].to(device=head.weight.device, dtype=head.weight.dtype)
                )
                count = max(count, n)
    return count


def _read_local_raw_config(model_spec: str) -> dict[str, Any] | None:
    """Read a local config.json as-is (no remote code execution / no downloads)."""
    path = Path(model_spec)
    candidate: Path | None = None
    if path.is_dir():
        candidate = path / "config.json"
    elif path.is_file() and path.name == "config.json":
        candidate = path
    if candidate is None or not candidate.is_file():
        return None
    try:
        data = json.loads(candidate.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise RuntimeError(f"Failed to read local config.json at {candidate}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise RuntimeError(f"invalid config.json at {candidate}: expected a JSON object")
    return dict(data)


def _load_real_base_and_processor(
    model_spec: str,
    *,
    dtype_name: str,
    load_in_4bit: bool,
    trust_remote_code: bool,
    image_max_pixels: int = 0,
) -> tuple[Any, Any, Any, Any]:
    _require_torch()
    try:
        import transformers

        AutoConfig = getattr(transformers, "AutoConfig", None)
        AutoProcessor = getattr(transformers, "AutoProcessor", None)
        try:
            BitsAndBytesConfig = getattr(transformers, "BitsAndBytesConfig", None)
        except Exception:  # pragma: no cover - depends on transformers version
            BitsAndBytesConfig = None
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(f"transformers is required for real model loading: {exc}") from exc
    if AutoConfig is None or AutoProcessor is None:
        raise RuntimeError("transformers AutoConfig/AutoProcessor are unavailable")

    local_only = Path(model_spec).exists()
    raw_config: dict[str, Any] | None = None
    if local_only:
        raw_config = _read_local_raw_config(model_spec)
    raw_family = detect_model_family(raw_config) if raw_config is not None else "unknown"
    config_load_kwargs: dict[str, Any] = {
        "trust_remote_code": bool(trust_remote_code),
    }
    if local_only:
        config_load_kwargs["local_files_only"] = True

    # TLive-Omni ships custom remote code (TLiveOmniForConditionalGeneration +
    # its own AutoProcessor). Refuse to guess a text/Qwen3.5 class when remote
    # code was not explicitly allowed.
    if raw_family == "tlive_omni" and not trust_remote_code:
        raise RuntimeError(
            "TLive-Omni requires trust_remote_code=True (pass --trust-remote-code); "
            "refusing fallback to Qwen3.5/text-only loading"
        )
    if raw_family == "tlive_omni":
        # Reference TLive path loads its own AutoProcessor + AutoModelForCausalLM
        # directly. Still try trusted AutoConfig first for parity, but a local
        # config.json is sufficient metadata if custom config import is absent.
        try:
            config = AutoConfig.from_pretrained(model_spec, **config_load_kwargs)
        except Exception as exc:
            if trust_remote_code and raw_config is not None:
                log(
                    "warning: AutoConfig failed for TLive-Omni "
                    f"({type(exc).__name__}: {exc}); using local config.json metadata"
                )
                config = raw_config
            else:
                raise RuntimeError(
                    f"Failed to load TLive-Omni config for {model_spec!r} with "
                    f"trust_remote_code=True: {type(exc).__name__}: {exc}"
                ) from exc
    else:
        try:
            config = AutoConfig.from_pretrained(model_spec, **config_load_kwargs)
        except Exception as exc:
            suffix = (
                "; if this is TLive-Omni, pass --trust-remote-code (trust_remote_code=True)"
                if not trust_remote_code
                else ""
            )
            raise RuntimeError(
                f"Failed to load model config for {model_spec!r}: "
                f"{type(exc).__name__}: {exc}{suffix}"
            ) from exc
    obj_family = detect_model_family(config)
    if raw_family == "tlive_omni" or obj_family == "tlive_omni":
        family = "tlive_omni"
    elif raw_family != "unknown":
        family = raw_family
    else:
        family = obj_family
    if family == "tlive_omni" and not trust_remote_code:
        raise RuntimeError(
            "TLive-Omni requires trust_remote_code=True (pass --trust-remote-code); "
            "refusing fallback to a different model class"
        )
    if family == "qwen4" and not trust_remote_code:
        raise RuntimeError(
            "Qwen4-35B-A3B requires trust_remote_code=True (pass --trust-remote-code) "
            "for the official Qwen4Tokenizer/Qwen4VLProcessor and qwen4_moe config; "
            "refusing fallback to a generic processor"
        )

    model_cls, processor_cls, processor_name = resolve_model_classes(family)
    if model_cls is None or processor_cls is None:
        raise RuntimeError(
            f"no model/processor class available for {model_spec!r} (family {family})"
        )
    try:
        processor = processor_cls.from_pretrained(model_spec, **config_load_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load {processor_name} for family {family} from {model_spec!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if processor is None:
        raise RuntimeError(f"{processor_name} returned None for {model_spec!r}")
    if not callable(getattr(processor, "apply_chat_template", None)):
        raise RuntimeError(
            f"{processor_name} for family {family} has no callable apply_chat_template; "
            "refusing text-only fallback"
        )
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        if family == "tlive_omni":
            raise RuntimeError(
                "TLive-Omni AutoProcessor must expose .tokenizer; refusing text-only fallback"
            )
        tokenizer = processor
    if image_max_pixels:
        try:
            configure_image_pixels(processor, int(image_max_pixels))
        except Exception as exc:
            log(f"warning: could not apply image_max_pixels={image_max_pixels}: {exc}")
    dtype_obj = resolve_dtype(dtype_name)

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": bool(trust_remote_code),
        "low_cpu_mem_usage": True,
    }
    if local_only:
        model_kwargs["local_files_only"] = True
    if family not in {"tlive_omni", "qwen4"}:
        model_kwargs["attn_implementation"] = "sdpa"
    if load_in_4bit and family == "qwen4":
        log(
            "warning: bitsandbytes 4-bit quantizes Linear modules only; Qwen4 fused "
            "routed-expert parameters and the 20B PLE/ngram embedding stay full precision. "
            "Use the FP8/NVFP4 Qwen4 checkpoint path for 96GB training."
        )
    if load_in_4bit:
        if importlib.util.find_spec("bitsandbytes") is None:
            raise RuntimeError(
                "--load-in-4bit requires bitsandbytes, which is not installed in this "
                "environment. Install bitsandbytes or drop --load-in-4bit."
            )
        if BitsAndBytesConfig is None:
            raise RuntimeError("--load-in-4bit requires transformers.BitsAndBytesConfig")
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype_obj,
        )
        model_kwargs["device_map"] = "auto"

    def load_model(extra: dict[str, Any]) -> Any:
        kwargs = {**model_kwargs, **extra}
        if family == "tlive_omni":
            # Reference TLive path uses AutoModelForCausalLM with the standard
            # transformers dtype kwarg; keep torch_dtype compatibility fallback.
            try:
                return model_cls.from_pretrained(model_spec, dtype=dtype_obj, **kwargs)
            except TypeError:
                return model_cls.from_pretrained(model_spec, torch_dtype=dtype_obj, **kwargs)
        try:
            return model_cls.from_pretrained(model_spec, torch_dtype=dtype_obj, **kwargs)
        except TypeError:
            return model_cls.from_pretrained(model_spec, dtype=dtype_obj, **kwargs)

    try:
        model = load_model({})
    except Exception as exc:
        thinker_config = _mapping_get(config, "thinker_config", None)
        if family == "qwen2_5_omni" and thinker_config is not None:
            try:
                model = load_model({"config": thinker_config})
            except Exception as exc2:
                raise RuntimeError(
                    f"Failed to load qwen2_5_omni model {model_spec!r}: "
                    f"{type(exc2).__name__}: {exc2}"
                ) from exc2
        else:
            raise RuntimeError(
                f"Failed to load {family} model {model_spec!r} with "
                f"{model_cls.__name__}: {type(exc).__name__}: {exc}"
            ) from exc
    if family == "tlive_omni":
        class_name = type(model).__name__
        if "tlive" not in class_name.lower():
            raise RuntimeError(
                "TLive-Omni loading resolved to unexpected model class "
                f"{class_name!r} via {model_cls.__name__}; expected "
                "TLiveOmniForConditionalGeneration/AutoModelForCausalLM"
            )
    try:
        setattr(model, "_openskydive_model_family", family)
        setattr(model, "_openskydive_processor_name", processor_name)
    except Exception:
        pass
    if hasattr(model, "eval"):
        model.eval()
    model_config = getattr(model, "config", None) or config
    return model, processor, tokenizer, model_config


def _wrap_adapter(base_model: Any, adapter_dir: Path) -> Any:
    _require_torch()
    try:
        from peft import PeftModel
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(f"peft is required to load adapters: {exc}") from exc
    wrapped = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
    wrapped.eval()
    return wrapped


def _load_mock_from_meta(
    meta: Mapping[str, Any] | None,
    *,
    output_format: str,
    seed: int,
    mock_hidden_size: int,
    mock_num_layers: int,
    seed_arg: int,
) -> tuple[Any, MockTokenizer, MockProcessor, int, int, int, int]:
    _require_torch()
    mock_cfg = dict(meta.get("mock_config") or {}) if meta else {}
    old_vocab = int(
        mock_cfg.get("old_vocab_size")
        or (meta or {}).get("old_vocab_size")
        or MOCK_BASE_VOCAB_SIZE
    )
    hidden = int(
        mock_cfg.get("hidden_size")
        or (meta or {}).get("hidden_size")
        or mock_hidden_size
    )
    num_layers = int(
        mock_cfg.get("num_layers")
        or mock_cfg.get("mock_num_layers")
        or (meta or {}).get("mock_num_layers")
        or mock_num_layers
    )
    model_seed = int(mock_cfg.get("seed", (meta or {}).get("seed", seed_arg)))
    layer_types = mock_cfg.get("layer_types")
    if layer_types is not None:
        layer_types = list(layer_types)
    saved_vocab = mock_cfg.get("vocab_size") or (meta or {}).get("vocab_size")
    saved_vocab = int(saved_vocab) if saved_vocab is not None else None
    base = MockTinyVLM(
        vocab_size=old_vocab,
        hidden_size=hidden,
        num_layers=num_layers,
        seed=model_seed,
        layer_types=layer_types,
    )
    tokenizer = MockTokenizer(base_vocab_size=old_vocab)
    processor = MockProcessor(tokenizer)
    should_extend = (
        (saved_vocab is not None and saved_vocab > old_vocab)
        or output_format == "action_tokens"
        or (meta is not None and int(meta.get("special_tokens_added", 0) or 0) > 0)
    )
    special_added = 0
    if should_extend:
        info = ensure_action_tokens(tokenizer, base, seed=model_seed)
        special_added = int(info["special_tokens_added"])
        if saved_vocab is not None and saved_vocab > int(info["vocab_size"]):
            _resize_token_embeddings(base, saved_vocab, seed=model_seed)
    if saved_vocab is not None:
        embed = find_embed_tokens(base)
        if embed is not None and int(embed.weight.shape[0]) != saved_vocab:
            if int(embed.weight.shape[0]) < saved_vocab:
                _resize_token_embeddings(base, saved_vocab, seed=model_seed)
    embed = find_embed_tokens(base)
    vocab_size = int(embed.weight.shape[0]) if embed is not None else _tokenizer_len(tokenizer)
    return base, tokenizer, processor, old_vocab, vocab_size, special_added, model_seed


def _checkpoint_member_path(root: Path, meta: Mapping[str, Any] | None, key: str, default: str) -> Path:
    raw = meta.get(key) if isinstance(meta, Mapping) else None
    rel = str(raw).strip() if isinstance(raw, str) and raw.strip() else default
    rel_path = Path(rel)
    if rel_path.is_absolute():
        raise ValueError(f"checkpoint member {key} must be a relative path, got {rel!r}")
    root_resolved = root.resolve()
    candidate = (root / rel_path).resolve()
    try:
        within = candidate.is_relative_to(root_resolved)
    except AttributeError:  # pragma: no cover - Python < 3.9
        within = str(candidate).startswith(str(root_resolved))
    if not within:
        raise ValueError(f"checkpoint member {key} escapes checkpoint root: {rel!r}")
    return candidate


def load_mtp_stack(
    path_or_dir: str | Path | None,
    bundle_or_model: Any,
    *,
    num_layers: int = 3,
    device: str | Path | Any = "cpu",
) -> Any:
    """Load trained MTP layers from ``mtp_stack.pt`` onto a fresh frozen stack.

    Fails closed on missing/corrupted/partial state: the payload must contain
    every parameter of every trained MTP layer with matching shapes.
    """
    if path_or_dir is None:
        return None
    _require_torch()
    path = Path(path_or_dir)
    if path.is_dir():
        path = path / "mtp_stack.pt"
    if not path.is_file():
        return None
    payload = _torch_load(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"invalid mtp stack checkpoint at {path}")
    state = payload.get("state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"mtp stack checkpoint lacks state_dict parameters: {path}")
    trained_raw = payload.get("trained_layers")
    if trained_raw is None:
        raw = payload.get("num_layers", num_layers)
    else:
        raw = trained_raw
    if isinstance(raw, bool) or not isinstance(raw, int) or not 1 <= raw <= 3:
        raise ValueError(f"invalid mtp stack layer count in {path}: {raw!r}")
    saved_layers = int(raw)
    # Also ensure all state tensors belong to declared layers.
    layer_indices = set()
    for key in state:
        m = _MTP_STAGE_RE.match(str(key))
        if m is not None:
            layer_indices.add(int(m.group(1)))
    if layer_indices and max(layer_indices) >= saved_layers:
        raise ValueError(
            f"mtp stack checkpoint contains layer index {max(layer_indices)} beyond "
            f"declared trained_layers={saved_layers}: {path}"
        )
    base = _unwrap_peft_base(bundle_or_model)
    # Stage 1 and 2 checkpoints declare the eventual depth in num_layers.
    # Evaluating random layers would inflate the reported stack depth.
    capacity = int(payload.get("num_layers", num_layers))
    depth = int(payload.get("trained_layers", capacity))
    if not 1 <= depth <= capacity:
        raise ValueError(f"invalid trained MTP depth {depth} for capacity {capacity}")
    if depth != saved_layers:
        raise ValueError(
            f"inconsistent MTP depth at {path}: trained_layers={saved_layers}, depth={depth}"
        )
    stack = MTPStack.from_base(base, num_layers=depth)
    hidden_raw = payload.get("hidden_size")
    if hidden_raw is not None:
        try:
            hidden_saved = int(hidden_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid mtp stack hidden_size in {path}: {hidden_raw!r}") from exc
        if hidden_saved != int(stack.hidden_size):
            raise ValueError(
                f"mtp stack hidden_size mismatch at {path}: checkpoint={hidden_saved}, "
                f"model={stack.hidden_size}"
            )
    for key, attr in (
        ("base_decoder_layer_index", "base_decoder_layer_index"),
        ("base_decoder_layers_path", "base_decoder_layers_path"),
    ):
        if payload.get(key) is not None and getattr(stack, attr, None) is not None:
            if payload.get(key) != getattr(stack, attr):
                raise ValueError(
                    f"mtp stack {key} mismatch at {path}: checkpoint={payload.get(key)!r}, "
                    f"model={getattr(stack, attr)!r}"
                )
    expected = stack.state_dict()
    missing = sorted(k for k in expected if k not in state)
    unexpected = sorted(k for k in state if k not in expected)
    shape_mismatch = sorted(
        k
        for k in expected
        if k in state and tuple(getattr(state[k], "shape", ())) != tuple(expected[k].shape)
    )
    if missing or unexpected or shape_mismatch:
        raise ValueError(
            f"mtp stack checkpoint keys/shapes do not match model "
            f"(incompatible MTP layer weights) at {path}: "
            f"missing={missing[:6]} unexpected={unexpected[:6]} "
            f"shape_mismatch={shape_mismatch[:6]}"
        )
    stack.load_state_dict({k: state[k] for k in expected}, strict=True)
    stack.freeze_all()
    stack.eval()
    try:
        stack.to(device=device)
    except Exception:
        pass
    return stack


def load_v2_bundle(
    model: str,
    *,
    output_format: str | None = None,
    adapter: str | Path | None = None,
    dtype: str = "bf16",
    load_in_4bit: bool = False,
    vision_lora: bool = False,
    device: str | None = None,
    seed: int = 42,
    trust_remote_code: bool = False,
    mock_hidden_size: int = 32,
    mock_num_layers: int = 2,
    image_max_pixels: int = 0,
    _load_mtp: bool = True,
) -> ModelBundle:
    """Load a mock/real base model plus optional checkpoint adapter, head and MTP stack."""
    _require_torch()
    model_spec = str(model)
    root, meta, adapter_dir = _checkpoint_layout(model_spec, adapter)
    is_mock = model_spec == MOCK_MODEL_NAME or bool(meta and meta.get("mock"))
    if output_format is None:
        output_format = (
            str(meta.get("output_format"))
            if meta and meta.get("output_format")
            else "compact"
        )
    if output_format not in {"compact", "action_tokens"}:
        raise ValueError(f"unsupported output_format {output_format!r}")
    dev = resolve_device(device)
    dtype_obj = resolve_dtype(dtype, dev)
    dtype_name = resolve_dtype_name(dtype, dev)

    if is_mock:
        (
            base_model,
            tokenizer,
            processor,
            old_vocab_size,
            vocab_size,
            special_added,
            model_seed,
        ) = _load_mock_from_meta(
            meta,
            output_format=output_format,
            seed=seed,
            mock_hidden_size=mock_hidden_size,
            mock_num_layers=mock_num_layers,
            seed_arg=seed,
        )
        new_rows_path = (root / "new_token_rows.pt") if root is not None else None
        if new_rows_path is not None and new_rows_path.is_file():
            _load_new_token_rows(base_model, new_rows_path, old_vocab_size=old_vocab_size)
        base_model = base_model.to(device=dev)
        model = base_model
        if adapter_dir is not None and (adapter_dir / "adapter_config.json").is_file():
            model = _wrap_adapter(base_model, adapter_dir)
        model_config = getattr(base_model, "config", None)
        hidden_size = _hidden_size_from_config(model_config, base_model)
        model_family = "mock_tiny"
    else:
        base_spec = model_spec
        if (
            meta
            and Path(model_spec).is_dir()
            and (Path(model_spec) / "model_meta.json").is_file()
            and not (Path(model_spec) / "config.json").is_file()
        ):
            base_spec = str(meta.get("model") or meta.get("base_model") or model_spec)
        base_model, processor, tokenizer, model_config = _load_real_base_and_processor(
            base_spec,
            dtype_name=dtype_name,
            load_in_4bit=bool(load_in_4bit),
            trust_remote_code=bool(trust_remote_code),
            image_max_pixels=image_max_pixels,
        )
        old_vocab_size = int(
            (meta or {}).get("old_vocab_size")
            or getattr(getattr(base_model, "config", None), "vocab_size", 0)
            or _tokenizer_len(tokenizer)
        )
        special_added = 0
        saved_vocab = int(meta.get("vocab_size")) if meta and meta.get("vocab_size") else None
        should_extend = (
            output_format == "action_tokens"
            or (saved_vocab is not None and saved_vocab > old_vocab_size)
            or (meta is not None and int(meta.get("special_tokens_added", 0) or 0) > 0)
        )
        if should_extend:
            info = ensure_action_tokens(tokenizer, base_model, seed=seed)
            special_added = int(info["special_tokens_added"])
            old_vocab_size = min(old_vocab_size, int(info["old_vocab_size"]))
            if saved_vocab is not None and saved_vocab > int(info["vocab_size"]):
                _resize_token_embeddings(base_model, saved_vocab, seed=seed)
        if saved_vocab is not None:
            embed = find_embed_tokens(base_model)
            if embed is not None and int(embed.weight.shape[0]) < saved_vocab:
                _resize_token_embeddings(base_model, saved_vocab, seed=seed)
        if root is not None and (root / "new_token_rows.pt").is_file():
            _load_new_token_rows(
                base_model, root / "new_token_rows.pt", old_vocab_size=old_vocab_size
            )
        embed = find_embed_tokens(base_model)
        vocab_size = (
            int(embed.weight.shape[0]) if embed is not None else _tokenizer_len(tokenizer)
        )
        if not load_in_4bit:
            try:
                base_model = base_model.to(device=dev)
            except Exception:
                pass
        model = base_model
        if adapter_dir is not None and (adapter_dir / "adapter_config.json").is_file():
            model = _wrap_adapter(base_model, adapter_dir)
        hidden_size = _hidden_size_from_config(model_config, base_model)
        model_family = (
            str(getattr(base_model, "_openskydive_model_family", "") or "")
            or detect_model_family(model_config)
            or "unknown"
        )

    include_confidence_text = bool(
        (meta or {}).get("include_confidence_text", False)
    )
    bundle = ModelBundle(
        model=model,
        processor=processor,
        tokenizer=tokenizer,
        output_format=output_format,
        device=dev,
        dtype=dtype_obj,
        config=model_config,
        hidden_size=hidden_size,
        confidence_head=None,
        mtp_stack=None,
        is_mock=is_mock,
        old_vocab_size=old_vocab_size,
        vocab_size=vocab_size,
        special_tokens_added=special_added,
        include_confidence_text=include_confidence_text,
        checkpoint_dir=root,
        adapter_dir=adapter_dir,
        seed=seed,
        model_family=model_family,
    )
    if root is not None:
        meta_map = meta if isinstance(meta, Mapping) else {}
        head_path = _checkpoint_member_path(
            root, meta_map, "confidence_head_file", "confidence_head.pt"
        )
        head_declared = bool(meta_map.get("has_confidence_head"))
        if head_declared or head_path.is_file():
            if not head_path.is_file():
                raise FileNotFoundError(
                    f"checkpoint declares has_confidence_head=true but confidence head is missing: {head_path}"
                )
            bundle.confidence_head = load_confidence_head(
                head_path, hidden_size, device=dev
            )
            if bundle.confidence_head is None:
                raise RuntimeError(f"failed to load confidence head from {head_path}")
        mtp_path = _checkpoint_member_path(
            root, meta_map, "mtp_stack_file", "mtp_stack.pt"
        )
        mtp_declared = bool(meta_map.get("has_mtp_stack"))
        if _load_mtp and (mtp_declared or mtp_path.is_file()):
            if not mtp_path.is_file():
                raise FileNotFoundError(
                    f"checkpoint declares has_mtp_stack=true but mtp_stack.pt is missing: {mtp_path}"
                )
            mtp_layers = int(meta_map.get("mtp_num_layers", 3) or 3)
            bundle.mtp_stack = load_mtp_stack(
                mtp_path, bundle, num_layers=mtp_layers, device=dev
            )
            if bundle.mtp_stack is None:
                raise RuntimeError(f"failed to load mtp stack from {mtp_path}")
    return bundle


# ---------------------------------------------------------------------------
# Grad helpers and logging


def new_token_row_grad_norms(model: Any, old_vocab_size: int) -> dict[str, float]:
    """Return grad norms of new embedding/lm_head token rows (helper for tests/debug)."""
    _require_torch()
    base = _unwrap_peft_base(model)
    out = {"embed_tokens": 0.0, "lm_head": 0.0}
    embed = find_embed_tokens(base)
    head = find_lm_head(base)
    for name, module in (("embed_tokens", embed), ("lm_head", head)):
        weight = getattr(module, "weight", None)
        grad = getattr(weight, "grad", None)
        if grad is None:
            continue
        new_grad = grad[int(old_vocab_size) :]
        if new_grad.numel() == 0:
            continue
        out[name] = float(new_grad.detach().float().norm().item())
    return out


def _zero_old_rows_hook(old_vocab_size: int) -> Any:
    old_n = int(old_vocab_size)

    def hook(grad: Any) -> Any:
        if grad is None:
            return None
        if grad.shape[0] > old_n:
            grad[:old_n].zero_()
        else:
            grad.zero_()
        return grad

    return hook


def _clip_grad_norm_after(params: Sequence[Any], max_grad_norm: float) -> float:
    _require_torch()
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = 0.0
    for grad in grads:
        if not torch.isfinite(grad).all():
            grad.zero_()
            continue
        total_sq += float(grad.detach().float().pow(2).sum().item())
    total_norm = math.sqrt(total_sq) if total_sq > 0 else 0.0
    if not math.isfinite(total_norm):
        total_norm = 0.0
    if max_grad_norm and max_grad_norm > 0 and total_norm > max_grad_norm:
        scale = float(max_grad_norm) / (total_norm + 1e-12)
        for grad in grads:
            grad.mul_(scale)
        total_norm = float(max_grad_norm)
    return float(total_norm)


def _peak_vram_gb(device: Any) -> float:
    _require_torch()
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        try:
            return float(torch.cuda.max_memory_allocated() / 1e9)
        except Exception:
            return 0.0
    return 0.0


class StepLogger:
    """Mandatory per-step flushed JSON logger (stdout + files)."""

    def __init__(self, output_dir: Path, stage: str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stage = str(stage)
        self.steps_path = self.output_dir / "train_steps.jsonl"
        self.log_path = self.output_dir / "train.log"
        self.steps_path.write_text("", encoding="utf-8")
        self.log_path.write_text("", encoding="utf-8")

    def log_step(
        self,
        *,
        step: int,
        epoch: int,
        total_loss: float,
        action_loss: float,
        mtp_loss: float,
        conf_loss: float,
        rlcd_loss: float,
        mtp_weight: float,
        lr: float,
        grad_norm: float,
        tokens_per_sec: float,
        peak_vram_gb: float,
        general_qa_rows: int | None = None,
        general_qa_tokens: int | None = None,
        general_qa_loss: float | None = None,
    ) -> dict[str, Any]:
        row = {
            "timestamp": now_iso(),
            "stage": self.stage,
            "step": int(step),
            "epoch": int(epoch),
            "total_loss": _safe_float(total_loss),
            "action_loss": _safe_float(action_loss),
            "mtp_loss": _safe_float(mtp_loss),
            "conf_loss": _safe_float(conf_loss),
            "rlcd_loss": _safe_float(rlcd_loss),
            "mtp_weight": _safe_float(mtp_weight),
            "lr": _safe_float(lr),
            "grad_norm": _safe_float(grad_norm),
            "tokens_per_sec": _safe_float(tokens_per_sec),
            "peak_vram_gb": _safe_float(peak_vram_gb),
        }
        # Only mixed runs with replay rows add these keys, keeping action-only
        # step records byte-for-byte compatible with REQUIRED_STEP_FIELDS.
        if general_qa_rows is not None:
            row["general_qa_rows"] = int(general_qa_rows)
            row["general_qa_tokens"] = int(general_qa_tokens or 0)
            row["general_qa_loss"] = _safe_float(general_qa_loss)
        line = json.dumps(row, ensure_ascii=False)
        with self.steps_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
        print(line, flush=True)
        return row


# ---------------------------------------------------------------------------
# Base model construction and data loading


def _load_records(
    data_path: str | Path, max_records: int = 0, *, release_manifest: str | Path | None = None,
) -> tuple[list[dict[str, Any]], Path, Path]:
    path = Path(data_path)
    jsonl = path / "train.jsonl" if path.is_dir() else path
    if not jsonl.is_file():
        raise FileNotFoundError(f"training data not found: {jsonl}")
    root = jsonl.parent
    expected_sha = None
    if release_manifest is not None:
        from training.verify_v2_release import verify_release_manifest

        check = verify_release_manifest(release_manifest, training_path=jsonl)
        if not check["ok"]:
            codes = ", ".join(b["code"] for b in check["blockers"])
            raise ValueError(f"release verification failed for {release_manifest}: {codes}")
        root = Path(check["package_dir"])
        expected_sha = check["train_sha256"]
    records: list[dict[str, Any]] = []
    limit = int(max_records) if max_records and max_records > 0 else 0
    digest = hashlib.sha256()
    with jsonl.open("rb") as fh:
        for index, line in enumerate(fh, 1):
            if expected_sha:
                digest.update(line)
            if limit and len(records) >= limit:
                if expected_sha:
                    continue
                break
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict) or has_review_blocker(row):
                    raise ValueError(f"invalid or unapproved training row at {jsonl}:{index}")
                records.append(row)
    if expected_sha and digest.hexdigest() != expected_sha:
        raise ValueError("training data changed during release verification")
    if not records:
        raise ValueError(f"no training records found in {jsonl}")
    return records, jsonl, root


def _force_config_use_cache_false(target: Any) -> None:
    """Set use_cache=False on any nested config object/mapping without failing."""
    seen: set[int] = set()
    queue: list[Any] = [target]
    while queue:
        obj = queue.pop(0)
        if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        try:
            if isinstance(obj, dict):
                obj["use_cache"] = False
            elif hasattr(obj, "use_cache"):
                setattr(obj, "use_cache", False)
            elif hasattr(obj, "config"):
                cfg = getattr(obj, "config", None)
                if cfg is not None and cfg is not obj:
                    queue.append(cfg)
        except Exception:
            pass
        for key in ("text_config", "thinker_config", "language_config", "llm_config", "config"):
            try:
                child = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
            except Exception:
                child = None
            if child is not None and child is not obj:
                queue.append(child)
        if len(seen) > 64:
            break


def _enable_training_memory_options(
    wrapped: Any,
    base_model: Any,
    *,
    gradient_checkpointing: bool,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Disable KV cache during training and optionally enable checkpointing."""
    info: dict[str, Any] = {
        "use_cache_false": True,
        "gradient_checkpointing_requested": bool(gradient_checkpointing),
        "gradient_checkpointing_enabled": False,
        "gradient_checkpointing_method": None,
        "input_require_grads_enabled": False,
    }
    _force_config_use_cache_false(base_model)
    _force_config_use_cache_false(wrapped)
    if not gradient_checkpointing:
        return info
    targets: list[Any] = []
    for target in (base_model, wrapped):
        if target is not None and all(id(target) != id(item) for item in targets):
            targets.append(target)
    for target in targets:
        for name in ("activation_checkpointing_enable", "gradient_checkpointing_enable"):
            fn = getattr(target, name, None)
            if not callable(fn):
                continue
            try:
                try:
                    fn(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    try:
                        fn(use_reentrant=False)
                    except TypeError:
                        fn()
                info["gradient_checkpointing_enabled"] = True
                info["gradient_checkpointing_method"] = f"{type(target).__name__}.{name}"
                break
            except Exception:
                continue
        if info["gradient_checkpointing_enabled"]:
            break
    for target in targets:
        fn = getattr(target, "enable_input_require_grads", None)
        if callable(fn):
            try:
                fn()
                info["input_require_grads_enabled"] = True
                break
            except Exception:
                continue
    if gradient_checkpointing and not info["gradient_checkpointing_enabled"] and not is_mock:
        raise RuntimeError(
            "gradient checkpointing was requested but the loaded model exposes no "
            "activation_checkpointing_enable/gradient_checkpointing_enable method"
        )
    return info


def _build_base_for_training(
    args: argparse.Namespace, device: Any, dtype: Any
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    _require_torch()
    if args.model == MOCK_MODEL_NAME:
        model, tokenizer, processor = make_mock_model_and_tokenizer(
            hidden_size=args.mock_hidden_size,
            num_layers=args.mock_num_layers,
            seed=args.seed,
        )
        model = model.to(device=device, dtype=dtype)
        model.train()
        mock_cfg = {
            "hidden_size": int(args.mock_hidden_size),
            "num_layers": int(args.mock_num_layers),
            "seed": int(args.seed),
            "layer_types": list(model.layer_types),
            "old_vocab_size": MOCK_BASE_VOCAB_SIZE,
            "vocab_size": MOCK_BASE_VOCAB_SIZE,
        }
        return model, tokenizer, processor, model.config, {
            "mock": True,
            "mock_config": mock_cfg,
        }
    dtype_name = resolve_dtype_name(args.dtype, device)
    if getattr(device, "type", None) == "cpu":
        dtype_name = "fp32"
    model, processor, tokenizer, config = _load_real_base_and_processor(
        args.model,
        dtype_name=dtype_name,
        load_in_4bit=bool(args.load_in_4bit),
        trust_remote_code=bool(args.trust_remote_code),
        image_max_pixels=int(args.image_max_pixels),
    )
    if not args.load_in_4bit:
        model = model.to(device=device)
    model.train()
    return model, tokenizer, processor, config, {"mock": False}


def _count_branch_params(model: Any) -> dict[str, int]:
    counts = {"language": 0, "vision": 0, "audio": 0}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        low = name.lower()
        if re.search(r"(?:^|\.)(?:visual\w*|vision\w*)\.", low):
            counts["vision"] += int(param.numel())
        elif re.search(r"(?:^|\.)(?:audio_tower|audio\w*)\.", low):
            counts["audio"] += int(param.numel())
        else:
            counts["language"] += int(param.numel())
    return counts


def _estimate_record_tokens(
    record: Mapping[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
) -> int:
    try:
        if is_general_qa(record):
            prompt = _general_qa_prompt_text(record)
            answer = _general_qa_answer_text(record)
            prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
            answer_tokens = len(tokenizer.encode(answer, add_special_tokens=False))
            return prompt_tokens + answer_tokens + 1
        if args.output_format == "action_tokens":
            tokens = target_action_tokens(
                record, include_confidence_text=args.include_confidence_text
            )
            return len(action_tokens_to_ids(tokens, tokenizer)) + 1
        text = target_compact_text(
            record, include_confidence_text=args.include_confidence_text
        )
        return len(tokenizer.encode(text, add_special_tokens=False)) + 1
    except Exception:
        return 1


def _estimate_total_tokens(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    args: argparse.Namespace,
) -> int:
    if not records:
        return 0
    if len(records) > 256:
        stride = max(1, len(records) // 256)
        sample = list(records[::stride])[:256]
    else:
        sample = list(records)
    sample_sum = sum(_estimate_record_tokens(r, tokenizer, args) for r in sample)
    per_epoch = int(round(sample_sum * len(records) / max(1, len(sample))))
    total = per_epoch * max(1, int(args.epochs))
    if args.max_steps and args.max_steps > 0:
        planned_steps = max(1, int(args.epochs) * math.ceil(len(records) / max(1, int(args.grad_accum))))
        if args.max_steps < planned_steps:
            total = int(round(total * args.max_steps / planned_steps))
    return max(0, total)


# ---------------------------------------------------------------------------
# SFT training


@dataclass
class _GroupMetrics:
    total_loss: float = 0.0
    action_loss: float = 0.0
    conf_loss: float = 0.0
    rlcd_loss: float = 0.0
    count: int = 0
    tokens: int = 0
    new_row_grad_norm_max: float = 0.0
    action_count: int = 0
    general_qa_count: int = 0
    general_qa_loss: float = 0.0
    general_qa_tokens: int = 0

    def add(
        self,
        total: float,
        action: float,
        conf: float,
        rlcd: float,
        tokens: int,
        *,
        general_qa: bool = False,
    ) -> None:
        self.total_loss += float(total)
        if general_qa:
            self.general_qa_count += 1
            self.general_qa_loss += float(action)
            self.general_qa_tokens += int(tokens)
        else:
            self.action_count += 1
            self.action_loss += float(action)
        self.conf_loss += float(conf)
        self.rlcd_loss += float(rlcd)
        self.tokens += int(tokens)
        self.count += 1

    def averages(self) -> tuple[float, float, float, float]:
        n = max(1, self.count)
        action_n = max(1, self.action_count)
        return (
            self.total_loss / n,
            self.action_loss / action_n,
            self.conf_loss / n,
            self.rlcd_loss / n,
        )

    def general_qa_average(self) -> float:
        if not self.general_qa_count:
            return 0.0
        return self.general_qa_loss / self.general_qa_count


def _train_sft(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    data_path: Path,
    data_root: Path,
    device: Any,
    dtype: Any,
    out_dir: Path,
    logger: StepLogger,
) -> int:
    _require_torch()
    try:
        from peft import LoraConfig, get_peft_model
    except Exception as exc:  # pragma: no cover - depends on environment
        log(f"ERROR: peft is required for SFT training: {exc}")
        return 2
    t0 = time.time()
    base_model, tokenizer, processor, config, mock_info = _build_base_for_training(
        args, device, dtype
    )
    is_mock = bool(mock_info.get("mock"))

    action_info: dict[str, int] = {
        "old_vocab_size": MOCK_BASE_VOCAB_SIZE if is_mock else 0,
        "vocab_size": 0,
        "special_tokens_added": 0,
        "action_token_count": ACTION_TOKEN_COUNT,
    }
    if args.output_format == "action_tokens":
        info = ensure_action_tokens(tokenizer, base_model, seed=args.seed)
        action_info.update(
            old_vocab_size=int(info["old_vocab_size"]),
            vocab_size=int(info["vocab_size"]),
            special_tokens_added=int(info["special_tokens_added"]),
            action_token_count=ACTION_TOKEN_COUNT,
        )
    else:
        embed = find_embed_tokens(base_model)
        v = (
            int(embed.weight.shape[0])
            if embed is not None and getattr(embed, "weight", None) is not None
            else _tokenizer_len(tokenizer)
        )
        action_info.update(
            old_vocab_size=v,
            vocab_size=v,
            special_tokens_added=0,
            action_token_count=ACTION_TOKEN_COUNT,
        )
    if is_mock and mock_info.get("mock_config") is not None:
        mock_info["mock_config"]["vocab_size"] = int(action_info["vocab_size"])

    base_family = (
        "mock_tiny"
        if is_mock
        else (
            str(getattr(base_model, "_openskydive_model_family", "") or "")
            or detect_model_family(config)
            or "unknown"
        )
    )
    lora_mode = "vision-attn" if args.vision_lora else "none"
    qwen4_coverage: dict[str, Any] | None = None
    expected_lora_params = 0
    if base_family == "qwen4":
        if lora_mode != "none":
            log("ERROR: Qwen4 Skill LoRA keeps the vision tower frozen; --vision-lora is not supported for Qwen4")
            return 2
        lora_opts = qwen4_lora_targets("none")
        qwen4_coverage = validate_qwen4_lora_coverage(base_model, config)
        expected_lora_params = qwen4_lora_parameter_count(base_model, int(args.lora_r))
        log(
            "qwen4 LoRA targets: "
            f"counts={qwen4_coverage['counts']} expected={qwen4_coverage['expected']} "
            f"estimated_params={expected_lora_params:,} rank={int(args.lora_r)}"
        )
    else:
        lora_opts = lora_targets(lora_mode)
    lora_cfg = LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        **lora_opts,
        bias="none",
        task_type="CAUSAL_LM",
    )
    wrapped = get_peft_model(base_model, lora_cfg)
    actual_lora_params = sum(
        int(p.numel())
        for name, p in wrapped.named_parameters()
        if p.requires_grad and ".lora_" in name
    )
    if base_family == "qwen4":
        if actual_lora_params != expected_lora_params:
            raise RuntimeError(
                "Qwen4 LoRA parameter mismatch after PEFT injection: "
                f"expected={expected_lora_params} actual={actual_lora_params} "
                f"targets={lora_opts.get('target_modules')}"
            )
        # Fail closed if any PEFT adapter landed outside the intended projections.
        allowed_markers = (".linear_attn.in_proj_qkv.", ".linear_attn.in_proj_z.",
                            ".linear_attn.out_proj.", ".self_attn.q_proj.",
                            ".self_attn.k_proj.", ".self_attn.v_proj.",
                            ".self_attn.o_proj.", ".mlp.shared_expert.gate_proj.",
                            ".mlp.shared_expert.up_proj.", ".mlp.shared_expert.down_proj.")
        bad_adapters = sorted(
            name for name, p in wrapped.named_parameters()
            if p.requires_grad and ".lora_" in name and not any(m in name for m in allowed_markers)
        )
        if bad_adapters:
            raise RuntimeError(f"Qwen4 LoRA adapters outside allowed targets: {bad_adapters[:6]}")
    memory_info = _enable_training_memory_options(
        wrapped,
        base_model,
        gradient_checkpointing=bool(getattr(args, "gradient_checkpointing", False)),
        is_mock=is_mock,
    )
    if not (args.load_in_4bit and not is_mock):
        wrapped = wrapped.to(device=device)
    wrapped.train()

    old_vocab_size = int(action_info["old_vocab_size"])
    vocab_size = int(action_info["vocab_size"])
    embed = find_embed_tokens(base_model) or find_embed_tokens(wrapped)
    head = find_lm_head(base_model) or find_lm_head(wrapped)
    new_rows_enabled = False
    if vocab_size > old_vocab_size:
        hooked_ids: set[int] = set()
        for module in (embed, head):
            weight = getattr(module, "weight", None)
            if weight is None:
                continue
            weight.requires_grad_(True)
            if id(weight) not in hooked_ids:
                weight.register_hook(_zero_old_rows_hook(old_vocab_size))
                hooked_ids.add(id(weight))
            new_rows_enabled = True
    hidden_size = _hidden_size_from_config(config, base_model)
    confidence_head = ResponseConfidenceHead(hidden_size).to(
        device=device, dtype=torch.float32
    )
    confidence_head.train()

    trainable_modules = [wrapped, confidence_head]
    params: list[Any] = []
    seen_params: set[int] = set()
    for module in trainable_modules:
        for param in module.parameters():
            if not param.requires_grad or id(param) in seen_params:
                continue
            seen_params.add(id(param))
            params.append(param)
    if not params:
        log("ERROR: no trainable parameters")
        return 2
    optimizer = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=0.0)
    trainable_total = sum(int(p.numel()) for p in params)
    branch_counts = _count_branch_params(wrapped)
    lora_info = {
        "mode": lora_mode,
        "family": base_family,
        "r": int(args.lora_r),
        "lora_alpha": int(args.lora_alpha),
        "lora_dropout": float(args.lora_dropout),
        "target_modules": lora_opts.get("target_modules"),
        "exclude_modules": lora_opts.get("exclude_modules"),
        "vision_lora": bool(args.vision_lora),
        "trainable_by_branch": branch_counts,
        "estimated_lora_params": int(expected_lora_params),
        "actual_lora_params": int(actual_lora_params),
    }
    if qwen4_coverage is not None:
        lora_info["qwen4_coverage"] = {
            "complete": qwen4_coverage["complete"],
            "counts": qwen4_coverage["counts"],
            "expected": qwen4_coverage["expected"],
            "layers": qwen4_coverage["layers"],
            "projections": qwen4_coverage["projections"],
        }
    log(
        f"trainable params: {trainable_total:,} by branch: {branch_counts} "
        f"use_cache=False gradient_checkpointing={memory_info.get('gradient_checkpointing_enabled')}"
    )

    model_family = (
        "mock_tiny"
        if is_mock
        else (
            str(getattr(base_model, "_openskydive_model_family", "") or "")
            or detect_model_family(config)
            or "unknown"
        )
    )
    bundle = ModelBundle(
        model=wrapped,
        processor=processor,
        tokenizer=tokenizer,
        output_format=args.output_format,
        device=device,
        dtype=dtype,
        config=config,
        hidden_size=hidden_size,
        confidence_head=confidence_head,
        mtp_stack=None,
        is_mock=is_mock,
        old_vocab_size=old_vocab_size,
        vocab_size=vocab_size,
        special_tokens_added=int(action_info["special_tokens_added"]),
        include_confidence_text=bool(args.include_confidence_text),
        checkpoint_dir=out_dir,
        seed=args.seed,
        model_family=model_family,
    )
    token_weights = _TokenWeights(tokenizer, args.output_format, args.coord_weight)
    if args.output_format == "action_tokens" and not token_weights.coord_ids:
        raise RuntimeError("coordinate action token ids were not registered in tokenizer")

    planned_steps = max(
        1,
        int(args.epochs) * math.ceil(len(records) / max(1, int(args.grad_accum))),
    )
    if args.max_steps and args.max_steps > 0:
        planned_steps = min(planned_steps, int(args.max_steps))
    lr_schedule = str(getattr(args, "lr_schedule", "constant") or "constant")
    warmup_ratio = float(getattr(args, "warmup_ratio", 0.05) or 0.0)
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.1) or 0.0)
    general_qa_rows_in_data = sum(1 for r in records if is_general_qa(r))
    has_general_qa_dataset = general_qa_rows_in_data > 0
    log(
        f"SFT start: records={len(records)} format={args.output_format} "
        f"vocab={old_vocab_size}->{vocab_size} hidden={hidden_size} planned_steps={planned_steps} "
        f"lr_schedule={lr_schedule} general_qa={general_qa_rows_in_data}"
    )

    step = 0
    global_elapsed = 0.0
    new_row_grad_max = 0.0
    conf_labeled_steps = 0
    conf_masked_steps = 0
    general_qa_processed = 0
    general_qa_tokens_processed = 0
    general_qa_steps = 0
    losses_seen: list[dict[str, Any]] = []
    stop = False
    for epoch in range(int(args.epochs)):
        order = list(range(len(records)))
        random.Random(int(args.seed) + epoch).shuffle(order)
        for offset in range(0, len(order), max(1, int(args.grad_accum))):
            group = order[offset : offset + int(args.grad_accum)]
            if not group:
                continue
            optimizer.zero_grad(set_to_none=True)
            step_start = time.time()
            metrics = _GroupMetrics()
            valid_records = 0
            for idx in group:
                record = records[idx]
                is_replay = is_general_qa(record)
                enc = bundle.encode_record(
                    record,
                    image_root=data_root,
                    add_generation_prompt=True,
                    include_target=True,
                )
                labels = enc.pop("labels")
                logits, hidden = _forward_with_hidden(
                    wrapped, base_model, enc, want_hidden=True
                )
                if logits is None:
                    raise RuntimeError("model forward returned no logits")
                action_loss = weighted_action_loss(
                    logits,
                    labels,
                    token_weights,
                    sample_weight=_record_reward_weight(record),
                    plain_token_weights=is_replay,
                )
                conf_loss, conf_labeled = _confidence_loss_for_record(
                    confidence_head,
                    hidden,
                    labels,
                    record,
                    eos_token_id=_eos_token_id(tokenizer),
                )
                if conf_labeled:
                    conf_labeled_steps += 1
                else:
                    conf_masked_steps += 1
                if args.rlcd_weight > 0:
                    rlcd_loss, neg_tokens = _rlcd_loss_for_record(
                        model=wrapped,
                        hook_base=base_model,
                        enc=enc,
                        labels=labels,
                        positive_logits=logits,
                        record=record,
                        tokenizer=tokenizer,
                        output_format=args.output_format,
                        margin=float(args.rlcd_margin),
                    )
                else:
                    rlcd_loss = logits.sum() * 0.0
                    neg_tokens = 0
                total_loss = (
                    action_loss
                    + float(args.conf_weight) * conf_loss
                    + float(args.rlcd_weight) * rlcd_loss
                )
                if not torch.isfinite(total_loss):
                    log(f"warning: non-finite loss at record {record.get('id')!r}; skipping")
                    del enc, labels, logits, hidden, action_loss, conf_loss, rlcd_loss, total_loss
                    continue
                (total_loss / max(1, len(group))).backward()
                supervised_tokens = int((labels != -100).sum().item())
                metrics.add(
                    float(total_loss.detach().item()),
                    float(action_loss.detach().item()),
                    float(conf_loss.detach().item()),
                    float(rlcd_loss.detach().item() if torch.is_tensor(rlcd_loss) else rlcd_loss),
                    supervised_tokens + int(neg_tokens),
                    general_qa=is_replay,
                )
                if is_replay:
                    general_qa_processed += 1
                    general_qa_tokens_processed += supervised_tokens
                valid_records += 1
                del enc, labels, logits, hidden, action_loss, conf_loss, rlcd_loss, total_loss
            if valid_records == 0:
                optimizer.zero_grad(set_to_none=True)
                log("warning: group had no valid records; skipping optimizer step")
                continue
            grad_norm = _clip_grad_norm_after(params, float(args.max_grad_norm))
            if new_rows_enabled:
                norms = new_token_row_grad_norms(wrapped, old_vocab_size)
                row_norm = max(norms.values()) if norms else 0.0
                metrics.new_row_grad_norm_max = row_norm
                new_row_grad_max = max(new_row_grad_max, row_norm)
            if lr_schedule == "cosine" and planned_steps > 1:
                warmup_steps = max(1, int(round(planned_steps * warmup_ratio))) if warmup_ratio > 0 else 0
                if step < warmup_steps:
                    mult = float(step + 1) / float(max(1, warmup_steps))
                else:
                    prog = float(step - warmup_steps) / float(max(1, planned_steps - warmup_steps))
                    prog = min(1.0, max(0.0, prog))
                    mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = float(args.lr) * mult
            lr_now = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else float(args.lr)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            group_elapsed = max(time.time() - step_start, 1e-6)
            total_loss_avg, action_avg, conf_avg, rlcd_avg = metrics.averages()
            tokens_per_sec = (
                float(metrics.tokens) / group_elapsed if metrics.tokens > 0 else 0.0
            )
            if metrics.general_qa_count:
                general_qa_steps += 1
            step_log_kwargs: dict[str, Any] = {
                "step": step,
                "epoch": epoch + 1,
                "total_loss": total_loss_avg,
                "action_loss": action_avg,
                "mtp_loss": 0.0,
                "conf_loss": conf_avg,
                "rlcd_loss": rlcd_avg,
                "mtp_weight": 0.0,
                "lr": lr_now,
                "grad_norm": grad_norm,
                "tokens_per_sec": tokens_per_sec,
                "peak_vram_gb": _peak_vram_gb(device),
            }
            if has_general_qa_dataset:
                step_log_kwargs.update(
                    general_qa_rows=metrics.general_qa_count,
                    general_qa_tokens=metrics.general_qa_tokens,
                    general_qa_loss=metrics.general_qa_average(),
                )
            row = logger.log_step(**step_log_kwargs)
            loss_entry: dict[str, Any] = {
                "step": float(row["step"]),
                "total_loss": float(row["total_loss"]),
                "action_loss": float(row["action_loss"]),
                "conf_loss": float(row["conf_loss"]),
                "rlcd_loss": float(row["rlcd_loss"]),
            }
            if has_general_qa_dataset:
                loss_entry["general_qa_loss"] = float(row.get("general_qa_loss", 0.0))
                loss_entry["general_qa_rows"] = int(row.get("general_qa_rows", 0))
                loss_entry["general_qa_tokens"] = int(row.get("general_qa_tokens", 0))
            losses_seen.append(loss_entry)
            global_elapsed = time.time() - t0
            if has_general_qa_dataset:
                log(
                    f"step {step}/{planned_steps} epoch {epoch + 1} loss {row['total_loss']:.4f} "
                    f"action {row['action_loss']:.4f} conf {row['conf_loss']:.4f} "
                    f"rlcd {row['rlcd_loss']:.4f} general_qa {row['general_qa_loss']:.4f} "
                    f"general_qa_rows {row['general_qa_rows']} lr {lr_now:.2e} grad {row['grad_norm']:.3f}"
                )
            else:
                log(
                    f"step {step}/{planned_steps} epoch {epoch + 1} loss {row['total_loss']:.4f} "
                    f"action {row['action_loss']:.4f} conf {row['conf_loss']:.4f} "
                    f"rlcd {row['rlcd_loss']:.4f} lr {lr_now:.2e} grad {row['grad_norm']:.3f}"
                )
            if args.save_every and args.save_every > 0 and step % int(args.save_every) == 0:
                if not (args.max_steps and step >= args.max_steps) and step < planned_steps:
                    ckpt_dir = out_dir / f"step_{step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    wrapped.save_pretrained(ckpt_dir / "adapter")
                    save_confidence_head(
                        confidence_head,
                        ckpt_dir / "confidence_head.pt",
                        hidden_size=hidden_size,
                        format=args.output_format,
                        meta={"stage": args.stage, "step": step},
                    )
            if args.max_steps and args.max_steps > 0 and step >= args.max_steps:
                stop = True
                break
        if stop:
            break

    if step == 0:
        log("ERROR: no optimizer steps were performed")
        return 4

    # Save final SFT artifacts.
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    wrapped.save_pretrained(adapter_dir)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise RuntimeError("PEFT save_pretrained did not write adapter_config.json")
    new_rows_saved = _save_new_token_rows(
        base_model, old_vocab_size, vocab_size, out_dir / "new_token_rows.pt"
    )
    head_meta = {
        "stage": args.stage,
        "model": args.model,
        "output_format": args.output_format,
        "hidden_size": hidden_size,
        "trained_layers": 0,
    }
    save_confidence_head(
        confidence_head,
        out_dir / "confidence_head.pt",
        hidden_size=hidden_size,
        format=args.output_format,
        meta=head_meta,
    )
    final_step = step
    meta: dict[str, Any] = {
        "version": 1,
        "stage": args.stage,
        "output_format": args.output_format,
        "model": args.model,
        "base_model": args.model,
        "model_family": model_family,
        "mock": bool(is_mock),
        "seed": int(args.seed),
        "dtype": str(args.dtype),
        "compute_dtype": resolve_dtype_name(args.dtype, device),
        "device": str(device),
        "hidden_size": int(hidden_size),
        "vocab_size": int(vocab_size),
        "old_vocab_size": int(old_vocab_size),
        "action_token_count": ACTION_TOKEN_COUNT,
        "special_tokens_added": int(action_info["special_tokens_added"]),
        "has_confidence_head": True,
        "has_mtp_stack": False,
        "trained_layers": 0,
        "lora": lora_info,
        "lora_target_info": lora_info,
        "lora_target_modules": lora_info.get("target_modules"),
        "lora_exclude_modules": lora_info.get("exclude_modules"),
        "lora_r": int(args.lora_r),
        "lora_alpha": int(args.lora_alpha),
        "lora_dropout": float(args.lora_dropout),
        "trainable_params": int(trainable_total),
        "trainable_by_branch": branch_counts,
        "new_token_rows_enabled": bool(new_rows_enabled),
        "new_token_rows_file": "new_token_rows.pt" if new_rows_saved else None,
        "new_token_rows_grad_norm_max": float(new_row_grad_max),
        "final_step": int(final_step),
        "epochs": int(args.epochs),
        "max_steps": int(args.max_steps),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "coord_weight": float(args.coord_weight),
        "rlcd_weight": float(args.rlcd_weight),
        "rlcd_margin": float(args.rlcd_margin),
        "conf_weight": float(args.conf_weight),
        "conf_labeled_steps": int(conf_labeled_steps),
        "conf_masked_steps": int(conf_masked_steps),
        "include_confidence_text": bool(args.include_confidence_text),
        "image_max_pixels": int(args.image_max_pixels),
        "load_in_4bit": bool(args.load_in_4bit and not is_mock),
        "load_in_4bit_requested": bool(args.load_in_4bit),
        "trust_remote_code": bool(args.trust_remote_code),
        "vision_lora": bool(args.vision_lora),
        "gradient_checkpointing_requested": bool(getattr(args, "gradient_checkpointing", False)),
        "gradient_checkpointing_enabled": bool(memory_info.get("gradient_checkpointing_enabled")),
        "gradient_checkpointing": memory_info,
        "use_cache_during_training": False,
        "num_records": len(records),
        "data": str(data_path),
        "created": now_iso(),
    }
    if model_family == "qwen4":
        meta["qwen4"] = qwen4_model_metadata(config)
        if Path(str(args.model)).is_dir():
            try:
                meta["qwen4_mtp_audit"] = qwen4_mtp_audit_from_dir(args.model, config)
            except Exception as exc:
                meta["qwen4_mtp_audit_error"] = f"{type(exc).__name__}: {exc}"
    if has_general_qa_dataset:
        meta["general_qa_rows_in_data"] = int(general_qa_rows_in_data)
        meta["action_rows_in_data"] = int(len(records) - general_qa_rows_in_data)
        meta["general_qa_rows_processed"] = int(general_qa_processed)
        meta["general_qa_tokens_processed"] = int(general_qa_tokens_processed)
        meta["general_qa_steps"] = int(general_qa_steps)
    if is_mock:
        meta["mock_config"] = dict(mock_info.get("mock_config") or {})
        meta["mock_num_layers"] = int(args.mock_num_layers)
        meta["layer_types"] = list(getattr(base_model, "layer_types", []))
    (out_dir / "model_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = {
        "status": "ok",
        "stage": args.stage,
        "steps": int(final_step),
        "epochs": int(args.epochs),
        "elapsed_s": round(time.time() - t0, 3),
        "trainable_params": int(trainable_total),
        "trainable_by_branch": branch_counts,
        "use_cache_during_training": False,
        "gradient_checkpointing": memory_info,
        "new_token_rows_grad_norm_max": float(new_row_grad_max),
        "conf_labeled_steps": int(conf_labeled_steps),
        "conf_masked_steps": int(conf_masked_steps),
        "losses": losses_seen,
        "final_step": int(final_step),
        "output_dir": str(out_dir),
    }
    if has_general_qa_dataset:
        report["general_qa_rows_in_data"] = int(general_qa_rows_in_data)
        report["action_rows_in_data"] = int(len(records) - general_qa_rows_in_data)
        report["general_qa_rows_processed"] = int(general_qa_processed)
        report["general_qa_tokens_processed"] = int(general_qa_tokens_processed)
        report["general_qa_steps"] = int(general_qa_steps)
    (out_dir / "train_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(
        f"SFT complete: steps={final_step} elapsed={global_elapsed:.2f}s artifacts={out_dir}"
    )
    return 0


# ---------------------------------------------------------------------------
# Staged MTP training


def _state_dicts_equal(left: Any, right: Any) -> bool:
    _require_torch()
    try:
        ls = left.state_dict()
        rs = right.state_dict()
    except Exception:
        return False
    if set(ls.keys()) != set(rs.keys()):
        return False
    for key in ls:
        a = ls[key]
        b = rs[key]
        if tuple(a.shape) != tuple(b.shape):
            return False
        if not torch.equal(a.detach().cpu(), b.detach().cpu()):
            return False
    return True


def _copy_file_if_needed(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    if src.resolve() == dst.resolve():
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _copy_dir_if_needed(src: Path, dst: Path) -> bool:
    if not src.is_dir():
        return False
    if src.resolve() == dst.resolve():
        return True
    shutil.copytree(src, dst, dirs_exist_ok=True)
    return True


def _train_mtp(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    data_path: Path,
    data_root: Path,
    device: Any,
    dtype: Any,
    out_dir: Path,
    logger: StepLogger,
) -> int:
    _require_torch()
    if not args.init_from:
        log(f"ERROR: --init-from is required for stage {args.stage}")
        return 2
    init_dir = Path(args.init_from)
    meta_path = init_dir / "model_meta.json"
    if not init_dir.is_dir() or not meta_path.is_file():
        log(f"ERROR: --init-from must be a previous stage output directory with model_meta.json: {init_dir}")
        return 2
    init_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stage_index = int(args.stage[-1])
    if stage_index not in (1, 2, 3):
        log(f"ERROR: unsupported MTP stage {args.stage!r}")
        return 2
    effective_format = str(init_meta.get("output_format") or args.output_format)
    if effective_format != args.output_format:
        log(
            f"warning: using init_from output_format={effective_format!r} "
            f"instead of --output-format={args.output_format!r}"
        )
        args.output_format = effective_format
    if "include_confidence_text" in init_meta:
        effective_conf_text = bool(init_meta.get("include_confidence_text"))
        if effective_conf_text != bool(getattr(args, "include_confidence_text", False)):
            log(
                f"warning: using init_from include_confidence_text={effective_conf_text!r} "
                f"instead of --include-confidence-text={bool(getattr(args, 'include_confidence_text', False))!r}"
            )
        args.include_confidence_text = effective_conf_text
    if args.output_format not in {"compact", "action_tokens"}:
        log(f"ERROR: unsupported output format {args.output_format!r}")
        return 2
    if stage_index > 1:
        prev_stack_path = init_dir / "mtp_stack.pt"
        if not prev_stack_path.is_file():
            log(
                f"ERROR: --init-from for {args.stage} must contain mtp_stack.pt "
                f"from the previous stage: {prev_stack_path}"
            )
            return 2
    t0 = time.time()
    bundle = load_v2_bundle(
        args.model,
        output_format=args.output_format,
        adapter=str(init_dir),
        dtype=args.dtype,
        load_in_4bit=bool(args.load_in_4bit),
        vision_lora=bool(args.vision_lora),
        device=str(device),
        seed=args.seed,
        trust_remote_code=bool(args.trust_remote_code),
        mock_hidden_size=args.mock_hidden_size,
        mock_num_layers=args.mock_num_layers,
        image_max_pixels=int(args.image_max_pixels),
        _load_mtp=False,
    )
    bundle.include_confidence_text = bool(args.include_confidence_text)
    is_mock = bool(bundle.is_mock)
    wrapped = bundle.model
    unwrapped = bundle.base_model
    wrapped.eval()
    unwrapped.eval()
    for param in wrapped.parameters():
        param.requires_grad_(False)
    for param in unwrapped.parameters():
        param.requires_grad_(False)

    if bundle.model_family == "qwen4":
        # Qwen4 Gated Residual layers operate on hc_count * hidden (4x2048)
        # HC streams before hyper_connection_mixer, and Hugging Face ignores
        # checkpoint `mtp.*` weights.  The generic decoder-block-clone MTPStack
        # is therefore incompatible; fail closed instead of training a broken
        # stack.  See training/qwen4_arch.py::qwen4_mtp_weight_audit.
        if Path(str(args.model)).is_dir():
            qwen4_audit = qwen4_mtp_audit_from_dir(args.model, bundle.config)
            log(f"Qwen4 MTP weight audit: {qwen4_audit}")
        log(
            "ERROR: Qwen4 MTP training requires the HC-stream Qwen4 MTP adapter "
            "(pretrained mtp.* weights via custom loader / SGLang NEXTN); the generic "
            "MTPStack clones a decoder layer expecting post-mixer hidden states and is "
            "not supported for qwen4_moe. Use the S2b Qwen4 MTP implementation path."
        )
        return 2

    stack = MTPStack.from_base(unwrapped, num_layers=stage_index)
    previous_state_loaded = 0
    if stage_index > 1:
        prev_payload = _torch_load(init_dir / "mtp_stack.pt")
        prev_state = prev_payload.get("state_dict", {}) if isinstance(prev_payload, Mapping) else {}
        stack_state = stack.state_dict()
        needed_prefixes = tuple(f"mtp_layers.{i}." for i in range(stage_index - 1))
        to_load: dict[str, Any] = {}
        for key, value in prev_state.items():
            match = _MTP_STAGE_RE.match(str(key))
            if match is None:
                continue
            layer_idx = int(match.group(1))
            if layer_idx >= stage_index - 1:
                continue
            if key not in stack_state:
                raise ValueError(
                    f"previous mtp_stack.pt key {key!r} does not match current MTP stack structure"
                )
            if tuple(getattr(value, "shape", ())) != tuple(stack_state[key].shape):
                raise ValueError(f"previous mtp_stack.pt shape mismatch for {key!r}")
            to_load[key] = value
        missing_prev = [
            key
            for key in stack_state
            if key.startswith(needed_prefixes) and key not in to_load
        ]
        if missing_prev:
            raise ValueError(
                f"previous mtp_stack.pt is missing layer weights for {args.stage}: "
                f"{missing_prev[:8]}"
            )
        stack.load_state_dict(to_load, strict=False)
        previous_state_loaded = len(to_load)
        log(
            f"loaded previous MTP state from {init_dir / 'mtp_stack.pt'} "
            f"({previous_state_loaded} tensors, layers 0..{stage_index - 2})"
        )

    schedule = staged_mtp_schedule(3)
    stage_obj = schedule[stage_index - 1]
    stage_record = run_mtp_stage(stack, stage_obj)
    # Re-freeze the PEFT-wrapped base as well (stack.freeze_base already covers
    # the shared base module/embed/lm_head refs, but keep this explicit).
    for param in wrapped.parameters():
        param.requires_grad_(False)
    for param in unwrapped.parameters():
        param.requires_grad_(False)

    active_idx = stage_index - 1
    active_layer = stack.mtp_layers[active_idx]
    active_layer.train()
    stack.eval()
    active_layer.train()
    trainable_names = [
        name for name, param in stack.named_parameters() if param.requires_grad
    ]
    if not trainable_names or any(
        not name.startswith(f"mtp_layers.{active_idx}.") for name in trainable_names
    ):
        raise RuntimeError(
            f"MTP stage trainable parameters are not restricted to layer {active_idx}: "
            f"{trainable_names[:8]}"
        )
    trainable_count = sum(
        int(param.numel()) for param in stack.parameters() if param.requires_grad
    )
    if trainable_count <= 0:
        raise RuntimeError("MTP stage produced no trainable parameters")
    if trainable_count != int(stage_record.get("trainable_params", -1)):
        log(
            f"warning: trainable parameter count mismatch "
            f"{trainable_count} vs {stage_record.get('trainable_params')}"
        )
    frozen_layers = [i for i in range(stage_index - 1)]
    if any(
        param.requires_grad
        for i in range(stage_index - 1)
        for param in stack.mtp_layers[i].parameters()
    ):
        raise RuntimeError("frozen previous MTP layers became trainable")
    if any(param.requires_grad for param in unwrapped.parameters()):
        raise RuntimeError("base model parameters are not frozen during MTP training")

    # Verify initialization copies before any optimizer update.
    if stage_index == 1:
        source_layer = find_last_full_attention_layer(unwrapped)
        base_norm = find_final_norm(unwrapped)
        copy_check = {
            "stage": args.stage,
            "active_layer": active_idx,
            "source": "base_last_full_attention_layer",
            "source_layer_index": getattr(stack, "base_decoder_layer_index", None),
            "source_layer_path": getattr(stack, "base_decoder_layers_path", None),
            "decoder_weights_equal": _state_dicts_equal(
                active_layer.decoder, source_layer
            ),
            "norm_weights_equal": (
                _state_dicts_equal(active_layer.norm, base_norm)
                if base_norm is not None
                else False
            ),
        }
        if not copy_check["decoder_weights_equal"]:
            raise RuntimeError("MTP1 decoder weights do not match the base last full-attention layer")
    else:
        source_idx = active_idx - 1
        copy_check = {
            "stage": args.stage,
            "active_layer": active_idx,
            "source_layer": source_idx,
            "weights_equal": _state_dicts_equal(
                active_layer, stack.mtp_layers[source_idx]
            ),
        }
        if not copy_check["weights_equal"]:
            raise RuntimeError(
                f"MTP{stage_index} layer weights do not match cloned MTP{stage_index - 1} layer"
            )
    log(f"MTP init copy check: {copy_check}")

    params = [p for p in stack.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=0.0)

    total_tokens_estimate = _estimate_total_tokens(records, bundle.tokenizer, args)
    switch_tokens = scaled_switch_tokens(max(total_tokens_estimate, 2)) if total_tokens_estimate > 0 else 0
    log(
        f"MTP stage {args.stage}: records={len(records)} active_layer={active_idx} "
        f"trainable_params={trainable_count} tokens_estimate={total_tokens_estimate} "
        f"switch_tokens={switch_tokens} pre_layers_loaded={previous_state_loaded}"
    )

    planned_steps = max(
        1,
        int(args.epochs) * math.ceil(len(records) / max(1, int(args.grad_accum))),
    )
    if args.max_steps and args.max_steps > 0:
        planned_steps = min(planned_steps, int(args.max_steps))
    lr_schedule = str(getattr(args, "lr_schedule", "constant") or "constant")
    warmup_ratio = float(getattr(args, "warmup_ratio", 0.05) or 0.0)
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.1) or 0.0)
    step = 0
    tokens_seen = 0
    mtp_tokens_seen = 0
    losses_seen: list[dict[str, float]] = []
    stop = False
    for epoch in range(int(args.epochs)):
        order = list(range(len(records)))
        random.Random(int(args.seed) + epoch).shuffle(order)
        for offset in range(0, len(order), max(1, int(args.grad_accum))):
            group = order[offset : offset + int(args.grad_accum)]
            if not group:
                continue
            optimizer.zero_grad(set_to_none=True)
            step_start = time.time()
            group_loss_sum = 0.0
            group_count = 0
            group_tokens = 0
            mtp_weight = mtp_loss_weight(
                int(tokens_seen),
                switch_tokens=int(switch_tokens),
                early_weight=float(args.mtp_early_weight),
                late_weight=float(args.mtp_late_weight),
            )
            for idx in group:
                record = records[idx]
                enc = bundle.encode_record(
                    record,
                    image_root=data_root,
                    add_generation_prompt=True,
                    include_target=True,
                )
                labels = enc.pop("labels")
                input_ids = enc["input_ids"]
                attention_mask = enc.get("attention_mask")
                extras = {
                    k: v
                    for k, v in enc.items()
                    if k not in {"input_ids", "attention_mask", "labels"}
                }
                with torch.no_grad():
                    context = extract_base_mtp_context(
                        unwrapped,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        detach=True,
                        **extras,
                    )
                res = mtp_chunk_loss(
                    stack,
                    context.hidden_states,
                    input_ids,
                    labels=labels,
                    embed_tokens=context.embed_tokens or stack.embed_tokens,
                    lm_head=context.lm_head or stack.lm_head,
                    position_ids=context.position_ids,
                    attention_mask=context.attention_mask,
                    position_embeddings=context.position_embeddings,
                    rotary_emb=context.rotary_emb,
                    rope_position_ids=context.rope_position_ids,
                )
                if len(res.per_layer) <= active_idx:
                    raise RuntimeError("MTP chunk loss did not return the active layer loss")
                if active_idx < len(res.valid_counts) and res.valid_counts[active_idx] <= 0:
                    log(
                        f"warning: record {record.get('id')!r} has no valid MTP{stage_index} targets; skipping"
                    )
                    del enc, labels, context, res
                    continue
                active_loss = res.per_layer[active_idx]
                if not torch.isfinite(active_loss):
                    log(f"warning: non-finite MTP loss at record {record.get('id')!r}; skipping")
                    del enc, labels, context, res, active_loss
                    continue
                total_loss = active_loss * mtp_weight
                (total_loss / max(1, len(group))).backward()
                group_loss_sum += float(active_loss.detach().item())
                group_tokens += int((labels != -100).sum().item())
                group_count += 1
                del enc, labels, context, res, active_loss, total_loss
            if group_count == 0:
                optimizer.zero_grad(set_to_none=True)
                log("warning: MTP group had no valid records; skipping optimizer step")
                continue
            grad_norm = _clip_grad_norm_after(params, float(args.max_grad_norm))
            if lr_schedule == "cosine" and planned_steps > 1:
                warmup_steps = max(1, int(round(planned_steps * warmup_ratio))) if warmup_ratio > 0 else 0
                if step < warmup_steps:
                    mult = float(step + 1) / float(max(1, warmup_steps))
                else:
                    prog = float(step - warmup_steps) / float(max(1, planned_steps - warmup_steps))
                    prog = min(1.0, max(0.0, prog))
                    mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = float(args.lr) * mult
            lr_now = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else float(args.lr)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            tokens_seen += group_tokens
            mtp_tokens_seen += group_tokens
            mtp_loss_avg = group_loss_sum / max(1, group_count)
            total_loss_avg = mtp_loss_avg * mtp_weight
            group_elapsed = max(time.time() - step_start, 1e-6)
            tokens_per_sec = (
                float(group_tokens) / group_elapsed if group_tokens > 0 else 0.0
            )
            row = logger.log_step(
                step=step,
                epoch=epoch + 1,
                total_loss=total_loss_avg,
                action_loss=0.0,
                mtp_loss=mtp_loss_avg,
                conf_loss=0.0,
                rlcd_loss=0.0,
                mtp_weight=mtp_weight,
                lr=lr_now,
                grad_norm=grad_norm,
                tokens_per_sec=tokens_per_sec,
                peak_vram_gb=_peak_vram_gb(device),
            )
            losses_seen.append(
                {
                    "step": float(row["step"]),
                    "total_loss": float(row["total_loss"]),
                    "mtp_loss": float(row["mtp_loss"]),
                    "mtp_weight": float(row["mtp_weight"]),
                }
            )
            log(
                f"MTP step {step}/{planned_steps} epoch {epoch + 1} mtp_loss {row['mtp_loss']:.4f} "
                f"weight {row['mtp_weight']:.2f} total {row['total_loss']:.4f} "
                f"lr {lr_now:.2e} grad {row['grad_norm']:.3f}"
            )
            if args.save_every and args.save_every > 0 and step % int(args.save_every) == 0:
                if not (args.max_steps and step >= args.max_steps) and step < planned_steps:
                    ckpt_dir = out_dir / f"step_{step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    _copy_dir_if_needed(init_dir / "adapter", ckpt_dir / "adapter")
                    _copy_file_if_needed(
                        init_dir / "confidence_head.pt", ckpt_dir / "confidence_head.pt"
                    )
            if args.max_steps and args.max_steps > 0 and step >= args.max_steps:
                stop = True
                break
        if stop:
            break

    if step == 0:
        log("ERROR: no optimizer steps were performed for MTP stage")
        return 4

    # Self-contained artifacts: copy SFT/previous adapter, confidence head, new rows.
    adapter_copied = _copy_dir_if_needed(init_dir / "adapter", out_dir / "adapter")
    conf_copied = _copy_file_if_needed(
        init_dir / "confidence_head.pt", out_dir / "confidence_head.pt"
    )
    rows_src = init_dir / "new_token_rows.pt"
    rows_copied = _copy_file_if_needed(rows_src, out_dir / "new_token_rows.pt")
    if not adapter_copied:
        log("warning: init_from has no adapter/ directory to copy")

    mtp_state: dict[str, Any] = {}
    for layer_idx in range(stage_index):
        prefix = f"mtp_layers.{layer_idx}."
        for key, value in stack.mtp_layers[layer_idx].state_dict().items():
            mtp_state[prefix + key] = value.detach().cpu().clone()

    init_meta = dict(init_meta)
    mock_cfg = dict(init_meta.get("mock_config") or {})
    if is_mock and not mock_cfg:
        mock_cfg = {
            "hidden_size": int(getattr(bundle.config, "hidden_size", bundle.hidden_size)),
            "num_layers": int(getattr(bundle.config, "num_hidden_layers", args.mock_num_layers)),
            "seed": int(init_meta.get("seed", args.seed)),
            "layer_types": list(getattr(unwrapped, "layer_types", [])),
            "old_vocab_size": int(bundle.old_vocab_size),
            "vocab_size": int(bundle.vocab_size),
        }
    mtp_meta = {
        "stage": args.stage,
        "trained_layers": int(stage_index),
        "active_layer": int(active_idx),
        "init_from": str(init_dir),
        "output_format": args.output_format,
        "old_vocab_size": int(bundle.old_vocab_size),
        "vocab_size": int(bundle.vocab_size),
        "action_token_count": ACTION_TOKEN_COUNT,
        "hidden_size": int(stack.hidden_size),
        "seed": int(args.seed),
        "lr": float(args.lr),
        "epochs": int(args.epochs),
        "max_steps": int(args.max_steps),
        "grad_accum": int(args.grad_accum),
        "mtp_early_weight": float(args.mtp_early_weight),
        "mtp_late_weight": float(args.mtp_late_weight),
        "switch_tokens": int(switch_tokens),
        "total_tokens_estimate": int(total_tokens_estimate),
        "trainable_params": int(trainable_count),
        "trainable_layers": [int(active_idx)],
        "frozen_layers": [int(i) for i in frozen_layers],
        "trainable_parameter_names": list(trainable_names),
        "tokens_seen": int(tokens_seen),
        "copy_check": copy_check,
        "created": now_iso(),
    }
    if is_mock:
        mtp_meta["mock"] = True
        mtp_meta["mock_config"] = mock_cfg
    mtp_payload = {
        "version": 1,
        "stage": args.stage,
        "num_layers": 3,
        "trained_layers": int(stage_index),
        "state_dict": mtp_state,
        "base_decoder_layer_index": int(getattr(stack, "base_decoder_layer_index", -1)),
        "base_decoder_layers_path": getattr(stack, "base_decoder_layers_path", None),
        "hidden_size": int(stack.hidden_size),
        "layer_index": int(stage_index),
        "meta": mtp_meta,
    }
    torch.save(mtp_payload, str(out_dir / "mtp_stack.pt"))

    final_step = step
    meta = dict(init_meta)
    if is_mock:
        meta["mock"] = True
        meta["mock_config"] = mock_cfg
        meta["mock_num_layers"] = int(mock_cfg.get("num_layers", args.mock_num_layers))
        meta["layer_types"] = list(mock_cfg.get("layer_types", getattr(unwrapped, "layer_types", [])))
    meta.update(
        {
            "version": 1,
            "stage": args.stage,
            "output_format": args.output_format,
            "model": init_meta.get("model", args.model),
            "base_model": init_meta.get("base_model", init_meta.get("model", args.model)),
            "model_family": str(getattr(bundle, "model_family", "unknown")),
            "mock": bool(is_mock),
            "seed": int(args.seed),
            "dtype": str(args.dtype),
            "compute_dtype": resolve_dtype_name(args.dtype, device),
            "device": str(device),
            "hidden_size": int(stack.hidden_size),
            "vocab_size": int(bundle.vocab_size),
            "old_vocab_size": int(bundle.old_vocab_size),
            "action_token_count": ACTION_TOKEN_COUNT,
            "special_tokens_added": int(bundle.special_tokens_added),
            "has_confidence_head": bool(conf_copied),
            "has_mtp_stack": True,
            "trained_layers": int(stage_index),
            "mtp_num_layers": 3,
            "active_mtp_layer": int(active_idx),
            "mtp_trainable_layers": [int(active_idx)],
            "mtp_frozen_layers": [int(i) for i in frozen_layers],
            "mtp": {
                "stage": args.stage,
                "trained_layers": int(stage_index),
                "active_layer": int(active_idx),
                "num_layers": 3,
                "trainable_layers": [int(active_idx)],
                "frozen_layers": [int(i) for i in frozen_layers],
                "trainable_params": int(trainable_count),
                "trainable_parameter_names": list(trainable_names),
                "base_frozen": True,
                "adapter_frozen": True,
                "copy_check": copy_check,
                "mtp_early_weight": float(args.mtp_early_weight),
                "mtp_late_weight": float(args.mtp_late_weight),
                "switch_tokens": int(switch_tokens),
                "tokens_seen": int(tokens_seen),
                "base_decoder_layer_index": int(getattr(stack, "base_decoder_layer_index", -1)),
                "base_decoder_layers_path": getattr(stack, "base_decoder_layers_path", None),
            },
            "trainable_params": int(trainable_count),
            "init_from": str(init_dir),
            "final_step": int(final_step),
            "epochs": int(args.epochs),
            "max_steps": int(args.max_steps),
            "grad_accum": int(args.grad_accum),
            "lr": float(args.lr),
            "include_confidence_text": bool(args.include_confidence_text),
            "use_cache_during_mtp_training": False,
            "new_token_rows_file": "new_token_rows.pt" if rows_copied else None,
            "confidence_head_file": "confidence_head.pt" if conf_copied else None,
            "created": now_iso(),
        }
    )
    (out_dir / "model_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = {
        "status": "ok",
        "stage": args.stage,
        "steps": int(final_step),
        "epochs": int(args.epochs),
        "elapsed_s": round(time.time() - t0, 3),
        "init_from": str(init_dir),
        "trained_layers": int(stage_index),
        "active_layer": int(active_idx),
        "trainable_params": int(trainable_count),
        "trainable_parameter_names": list(trainable_names),
        "frozen_layers": [int(i) for i in frozen_layers],
        "stage_record": stage_record,
        "copy_check": copy_check,
        "previous_state_loaded": int(previous_state_loaded),
        "switch_tokens": int(switch_tokens),
        "total_tokens_estimate": int(total_tokens_estimate),
        "tokens_seen": int(tokens_seen),
        "mtp_losses": losses_seen,
        "output_dir": str(out_dir),
    }
    (out_dir / "train_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(
        f"MTP {args.stage} complete: steps={final_step} elapsed={time.time() - t0:.2f}s "
        f"artifacts={out_dir}"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data", default="", help="JSONL file or directory containing train.jsonl")
    parser.add_argument("--release-manifest", help="Verified release manifest, defaults to release_manifest.json beside training data for real models")
    parser.add_argument("--model", default=MOCK_MODEL_NAME, help="Model path/HF id or mock-tiny")
    parser.add_argument("--output", default="", help="Output directory")
    parser.add_argument(
        "--stage", choices=["sft", "mtp1", "mtp2", "mtp3"], default="sft"
    )
    parser.add_argument("--init-from", default=None, help="Previous stage output dir (required for MTP stages)")
    parser.add_argument(
        "--output-format", choices=["compact", "action_tokens"], default="action_tokens"
    )
    parser.add_argument("--vision-lora", action="store_true", help="Also add LoRA targets on visual tower projections")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable non-reentrant gradient checkpointing during SFT (recommended for 96GB runs)",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA 4-bit NF4 base loading (non-mock)")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--coord-weight", type=float, default=2.0)
    parser.add_argument("--rlcd-weight", type=float, default=0.1)
    parser.add_argument("--rlcd-margin", type=float, default=0.5)
    parser.add_argument("--conf-weight", type=float, default=1.0)
    parser.add_argument("--mtp-early-weight", type=float, default=0.3)
    parser.add_argument("--mtp-late-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--image-max-pixels", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--mock-hidden-size", type=int, default=32)
    parser.add_argument("--mock-num-layers", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--include-confidence-text", action="store_true")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    return parser


def _validate_args(args: argparse.Namespace) -> str | None:
    if not args.data:
        return "--data is required"
    if not args.output:
        return "--output is required"
    if args.grad_accum < 1:
        return "--grad-accum must be >= 1"
    if args.epochs < 1:
        return "--epochs must be >= 1"
    if args.max_steps < 0 or args.max_records < 0 or args.save_every < 0:
        return "--max-steps, --max-records and --save-every must be non-negative"
    if args.log_every < 1:
        return "--log-every must be >= 1"
    if args.mock_hidden_size <= 0 or args.mock_num_layers <= 0:
        return "--mock-hidden-size and --mock-num-layers must be positive"
    if args.lora_r <= 0 or args.lora_alpha <= 0:
        return "--lora-r and --lora-alpha must be positive"
    if not math.isfinite(args.lora_dropout) or not 0.0 <= args.lora_dropout < 1.0:
        return "--lora-dropout must be in [0, 1)"
    if not math.isfinite(args.lr) or args.lr < 0:
        return "--lr must be finite and non-negative"
    for name in (
        "coord_weight",
        "rlcd_weight",
        "rlcd_margin",
        "conf_weight",
        "mtp_early_weight",
        "mtp_late_weight",
        "max_grad_norm",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            return f"--{name.replace('_', '-')} must be finite and non-negative"
    if args.image_max_pixels < 0:
        return "--image-max-pixels must be non-negative"
    if args.stage != "sft" and not args.init_from:
        return f"--init-from is required for stage {args.stage}"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    os.environ["PYTHONUNBUFFERED"] = "1"
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    error = _validate_args(args)
    if error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.stage != "sft" and not (Path(args.init_from) / "model_meta.json").is_file():
        print(f"error: --init-from must contain model_meta.json: {args.init_from}", file=sys.stderr)
        return 2
    # Enforce release approval before device initialization, even in a minimal CLI install.
    try:
        manifest = args.release_manifest
        if args.model != MOCK_MODEL_NAME and not manifest:
            data = Path(args.data)
            manifest = (data if data.is_dir() else data.parent) / "release_manifest.json"
        records, data_path, data_root = _load_records(args.data, int(args.max_records), release_manifest=manifest)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if _TORCH_IMPORT_ERROR is not None:
        print(
            "error: training dependencies are missing (torch/peft/transformers): "
            f"{_TORCH_IMPORT_ERROR}",
            file=sys.stderr,
        )
        return 2
    if args.model != MOCK_MODEL_NAME and args.load_in_4bit:
        if importlib.util.find_spec("bitsandbytes") is None:
            print(
                "error: --load-in-4bit requires bitsandbytes, which is not installed in "
                "this environment",
                file=sys.stderr,
            )
            return 2

    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    try:
        device = resolve_device(args.device)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    dtype = resolve_dtype(args.dtype, device)
    dtype_name = resolve_dtype_name(args.dtype, device)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = StepLogger(out_dir, args.stage)
    log(
        f"train_omni_v2 stage={args.stage} model={args.model} format={args.output_format} "
        f"device={device} dtype={dtype_name} records={len(records)} output={out_dir}"
    )
    log(
        f"hyperparams: epochs={args.epochs} max_steps={args.max_steps} "
        f"grad_accum={args.grad_accum} lr={args.lr} lora_r={args.lora_r} "
        f"lora_alpha={args.lora_alpha} lora_dropout={args.lora_dropout} "
        f"vision_lora={args.vision_lora} load_in_4bit={args.load_in_4bit} "
        f"coord_weight={args.coord_weight} conf_weight={args.conf_weight} "
        f"rlcd_weight={args.rlcd_weight} rlcd_margin={args.rlcd_margin} seed={args.seed}"
    )
    try:
        if args.stage == "sft":
            return _train_sft(
                args, records, data_path, data_root, device, dtype, out_dir, logger
            )
        return _train_mtp(
            args, records, data_path, data_root, device, dtype, out_dir, logger
        )
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        # Surface dependency/config/model-loading errors cleanly (for example
        # TLive remote-code rejection, wrong class routing, or missing images).
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ACTION_TOKEN_COUNT",
    "MOCK_BASE_VOCAB_SIZE",
    "MOCK_MODEL_NAME",
    "ModelBundle",
    "MockProcessor",
    "MockTinyVLM",
    "MockTokenizer",
    "REQUIRED_STEP_FIELDS",
    "ResponseConfidenceHead",
    "StepLogger",
    "build_parser",
    "build_prompt_messages",
    "build_prompt_text",
    "confidence_target",
    "detect_model_family",
    "ensure_action_tokens",
    "is_general_qa",
    "ids_to_action_tokens",
    "action_tokens_to_ids",
    "load_confidence_head",
    "load_mtp_stack",
    "load_v2_bundle",
    "main",
    "make_mock_model_and_tokenizer",
    "negative_compact_text",
    "negative_target_tokens",
    "new_token_row_grad_norms",
    "parse_generated_text",
    "resolve_dtype",
    "resolve_dtype_name",
    "resolve_device",
    "resolve_model_classes",
    "save_confidence_head",
    "target_action_tokens",
    "target_actions",
    "target_compact_text",
    "weighted_action_loss",
]
