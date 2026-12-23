"""Protocol-v2 multi-source data cleaning, conversion, and mixture builder.

This is the stage-3 CPU data builder for ``openskydive.model_output.v2`` /
``openskydive.actions.v3`` training.  It is deliberately pure CPU/stdlib +
Pillow + existing repository protocol modules (no torch, no model downloads).

Inputs
------
* ``--video-dataset DIR`` (repeatable): protocol-v2 video datasets written by
  ``training/video_pipeline``.  Reads ``DIR/train.jsonl`` and ``DIR/eval.jsonl``
  (norm1000 targets are validated directly, never re-converted).
* ``--legacy-dataset PATH[:DOMAIN]`` (repeatable): legacy GUI JSONL/JSON files
  or dataset directories with ``train.jsonl``/``eval.jsonl``.  Pixel-space
  targets are converted to canonical ``actions.v3`` norm1000 integers with
  ``round(px * 1000 / (extent - 1))`` after verifying ``screen_size`` against
  the actual PIL image dimensions.  Already-norm1000 rows are validated only.
  Raw OSWorld-G records (``image_path``, ``image_size``, ``instruction``,
  ``box_type='bbox'``, xywh ``box_coordinates``, ``GUI_types``) become canonical
  grounding single clicks at the bbox centre.
* ``--frozen-eval FILE`` (repeatable): frozen eval manifests (JSONL or JSON
  array).  Together with every ``--video-dataset`` eval.jsonl (and legacy
  dataset eval.jsonl) these form the mandatory fail-closed leak gate.

Outputs (``--out DIR``)
-----------------------
``train.jsonl``, ``eval.jsonl``, ``mix_report.json``, ``isolation_report.json``,
``rlcd_pairs.jsonl``.  Every canonical row uses norm1000 canonical action dicts
whose ``target.compact`` / ``compact_v2`` / ``action_tokens`` round-trip through
the reference v2 parser and v2 action-token codec.  Compact lines use the v2
DSL; when a canonical optional field is not representable by the compact grammar
(for example ``drag.label`` or ``drag.path``), that line falls back to the
JSON-object line form accepted by ``parse_compact_plans_v2`` so the canonical
action is preserved exactly instead of silently dropping fields.

Example::

    python training/v2_data_mixer.py \\
        --video-dataset path/to/video_dataset \\
        --legacy-dataset path/to/legacy.jsonl:grounding \\
        --frozen-eval path/to/videocua120.jsonl \\
        --eval-image-root path/to/ombench \\
        --out /tmp/v2_mix --mixture-size 10000 --seed 42
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from openskydive.action_codec_v2 import decode_chunk_v2, encode_chunk_v2  # noqa: E402
from openskydive.actions import Action, ActionError, normalize_action  # noqa: E402
from openskydive.compact_v2 import (  # noqa: E402
    encode_action_compact_v2,
    parse_compact_plans_v2,
)
from openskydive.protocol import actions_v3 as _actions_v3  # noqa: E402
from openskydive.protocol.actions_v3 import (  # noqa: E402
    CANONICAL_ACTION_TYPES,
    TERMINAL_ACTION_TYPES,
    action_pixel_to_v3,
    validate_v3_action,
)
from openskydive.protocol.errors import ProtocolError  # noqa: E402
from training.v2_labels import OUTCOME_KEYS, SOURCE_KEYS, has_review_blocker, usable_confidence_score  # noqa: E402
from training.video_pipeline.config import PipelineConfig  # noqa: E402
from training.video_pipeline.temporal import can_chain as can_chain_video  # noqa: E402
from training.check_eval_isolation import (  # noqa: E402
    audit_isolation,
    base_task_id,
    build_manifest,
    image_identity,
    intermediate_refs,
    load_dataset,
    normalize_task_text,
    pixel_identity,
    resolve_image_path,
    resolve_row_images,
    row_dependency_ids,
    row_image_refs,
    source_task_hashes,
    task_hashes,
)

PROTOCOL_ID = "openskydive.model_output.v2"
ACTION_SCHEMA = "openskydive.actions.v3"
COORD_SPACE = "norm1000"
NORM_SIZE = 1001  # parse/encode width=height=1001 preserves norm1000 ints exactly

DOMAINS = (
    "grounding",
    "multistep_gui",
    "drawing_ink",
    "vector_annotation",
    "game_action",
)
DEFAULT_DOMAIN_TARGETS = {
    "grounding": 0.25,
    "multistep_gui": 0.30,
    "drawing_ink": 0.18,
    "vector_annotation": 0.12,
    "game_action": 0.15,
}
DEFAULT_DOMAIN_TARGETS_STRING = ",".join(
    f"{name}={DEFAULT_DOMAIN_TARGETS[name]}" for name in DOMAINS
)

RLCD_NEG_TYPES = ("coord_offset", "out_of_range", "wrong_action_type", "wrong_element")
ACTION_TOKENS_MAX = 3

_DOMAIN_ALIASES = {
    "grounding": "grounding",
    "ground": "grounding",
    "groundcua": "grounding",
    "ground_cua": "grounding",
    "osworldg": "grounding",
    "osworld_g": "grounding",
    "screenspot": "grounding",
    "multistep_gui": "multistep_gui",
    "multistep": "multistep_gui",
    "multi_step": "multistep_gui",
    "videocua": "multistep_gui",
    "video_cua": "multistep_gui",
    "policy": "multistep_gui",
    "mixed": "multistep_gui",
    "synthetic": "multistep_gui",
    "file_dialog": "multistep_gui",
    "wizard": "multistep_gui",
    "drawing_ink": "drawing_ink",
    "drawing": "drawing_ink",
    "draw": "drawing_ink",
    "ink": "drawing_ink",
    "paint": "drawing_ink",
    "painting": "drawing_ink",
    "sketch": "drawing_ink",
    "vector_annotation": "vector_annotation",
    "vector": "vector_annotation",
    "annotation": "vector_annotation",
    "annotate": "vector_annotation",
    "shape": "vector_annotation",
    "shapes": "vector_annotation",
    "game_action": "game_action",
    "game": "game_action",
    "games": "game_action",
    "desktop_game": "game_action",
    "desktop_game_v2": "game_action",
    "browser_game": "game_action",
    "open_app": "game_action",
}

_IMAGE_KEYS = ("image", "image_path", "prev_image", "prev_image_path")
_OWS_WORLD_RAW_KEYS = ("box_coordinates", "image_path", "box_type", "GUI_types", "instruction")


class MixError(ValueError):
    """Configuration or dataset-level error that aborts the build."""


class DropRow(Exception):
    """Internal control-flow exception carrying an audit drop reason."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


@dataclass
class MixOptions:
    """Options for :func:`build_mixture` (mirrors the CLI flags)."""

    out: Path
    video_datasets: list[Path] = field(default_factory=list)
    legacy_datasets: list[str] = field(default_factory=list)
    frozen_evals: list[Path] = field(default_factory=list)
    image_roots: list[Path] = field(default_factory=list)
    data_roots: list[Path] = field(default_factory=list)
    eval_image_roots: list[Path] = field(default_factory=list)
    mixture_size: int = 0
    seed: int = 42
    domain_targets: Sequence[str] | str | None = None
    temperature: float = 1.0
    rlcd_negatives: int = 2
    source_domains: Sequence[str] | None = None
    max_upsample_factor: float = 2.0


@dataclass
class EvalSet:
    path_text: str
    kind: str
    raw_rows: list[dict[str, Any]]
    roots: list[Path]
    source_file: Path
    load_error: str | None = None


@dataclass
class EvalIndex:
    """Strict four-dimension frozen-eval filter index (built before sampling)."""

    images: set[str] = field(default_factory=set)
    pixels: set[str] = field(default_factory=set)
    ids: set[str] = field(default_factory=set)
    base_ids: set[str] = field(default_factory=set)
    task_keys: set[str] = field(default_factory=set)
    texts: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)
    missing_images: list[str] = field(default_factory=list)
    sets: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SourceContext:
    kind: str  # "video_dataset" | "legacy"
    source_label: str
    source_index: int
    source_path: Path
    source_file: Path | None
    dataset_dir: Path | None
    spec_domain: str | None = None
    row_index: int = 0


# ---------------------------------------------------------------------------
# Numeric / pixel / confidence helpers
# ---------------------------------------------------------------------------


def pixel_to_norm1000(px: int | float, extent: int) -> int:
    """Protocol norm1000 formula, clamped to ``0..1000`` inclusive."""
    if isinstance(px, bool) or not isinstance(px, (int, float)):
        raise ValueError(f"pixel coordinate must be numeric, got {px!r}")
    val = float(px)
    if not math.isfinite(val):
        raise ValueError(f"pixel coordinate must be finite, got {px!r}")
    if extent <= 1:
        return 0
    result = int(round(val * 1000.0 / float(extent - 1)))
    return max(0, min(1000, result))


def pixel_delta_to_norm1000(delta: int | float, extent: int) -> int:
    """Signed pixel delta -> norm1000 delta (no clamping)."""
    if extent <= 1:
        return 0
    return int(round(float(delta) * 1000.0 / float(extent - 1)))


def _format_confidence(value: float) -> str:
    val = float(value)
    if not math.isfinite(val) or not 0.0 <= val <= 100.0:
        raise ValueError(f"confidence must be in [0, 100], got {value!r}")
    text = f"{val:.1f}".rstrip("0").rstrip(".")
    return text or "0"


def _to_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, str):
        try:
            val = float(value.strip())
        except ValueError:
            return None
        return val if math.isfinite(val) else None
    return None


def _is_invalid_action(raw: Any) -> bool:
    try:
        validate_v3_action(raw)
    except Exception:
        return True
    return False


def _classify_action_error(exc: BaseException) -> str:
    msg = str(exc).lower()
    if (
        "outside [" in msg
        or "out of norm1000 range" in msg
        or "pixel coordinate" in msg
        or ("norm1000" in msg and "range" in msg)
        or ("radius" in msg and "[0, 1000]" in msg)
        or ("dx/dy" in msg and "[-1000, 1000]" in msg)
        or ("move" in msg and "[-1000, 1000]" in msg)
    ):
        return "out_of_range"
    return "invalid_action"


# ---------------------------------------------------------------------------
# Canonical action / compact / token codec helpers
# ---------------------------------------------------------------------------


def canonical_action_to_action(action: Mapping[str, Any]) -> Action:
    """Validate a canonical v3 dict and build an :class:`Action` carrying norm1000 ints."""
    valid = validate_v3_action(dict(action))
    kwargs: dict[str, Any] = {}
    for key, value in valid.items():
        if key == "type":
            continue
        kwargs["drawing_id" if key == "id" else key] = value
    return Action(type=valid["type"], **kwargs)


def encode_action_tokens(actions: Sequence[Mapping[str, Any]]) -> list[str]:
    """Chunk-framed v2 action tokens for canonical norm1000 actions."""
    if not actions:
        raise ValueError("cannot encode an empty action sequence")
    objs = [canonical_action_to_action(action) for action in actions]
    return list(encode_chunk_v2(objs, NORM_SIZE, NORM_SIZE))


def decode_action_tokens(tokens: Iterable[str]) -> list[dict[str, Any]]:
    """Decode chunk-framed v2 tokens into validated canonical norm1000 action dicts."""
    decoded = decode_chunk_v2(list(tokens), NORM_SIZE, NORM_SIZE)
    return [validate_v3_action(item.to_dict()) for item in decoded]


def _dsl_line_roundtrips(line: str, action: Mapping[str, Any]) -> bool:
    try:
        plans = parse_compact_plans_v2(line, NORM_SIZE, NORM_SIZE)
    except Exception:
        return False
    if len(plans) != 1 or plans[0].confidence is not None:
        return False
    try:
        parsed = validate_v3_action(plans[0].action.to_dict())
    except Exception:
        return False
    return parsed == dict(action)


def encode_compact_lines(actions: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """Encode canonical actions as compact v2 lines.

    Returns ``(lines, formats)`` where each format is ``"dsl"`` or ``"json"``.
    A canonical field that the compact DSL cannot represent (for example
    ``drag.label`` / ``drag.path``) uses a single-line JSON object, which the
    reference ``parse_compact_plans_v2`` parser accepts, so the canonical action
    survives the round-trip exactly.
    """
    lines: list[str] = []
    formats: list[str] = []
    for raw in actions:
        action = validate_v3_action(dict(raw))
        line: str | None = None
        try:
            candidate = encode_action_compact_v2(action)
            if _dsl_line_roundtrips(candidate, action):
                line = candidate
        except Exception:
            line = None
        if line is not None:
            lines.append(line)
            formats.append("dsl")
            continue
        json_line = json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        lines.append(json_line)
        formats.append("json")
    return lines, formats


def build_compact_and_tokens(
    actions: Sequence[Mapping[str, Any]],
    confidence: float | None = None,
) -> dict[str, Any]:
    """Build canonical actions, ``compact_v2``, ``compact`` and ``action_tokens``."""
    validated = [validate_v3_action(dict(action)) for action in actions]
    if not validated:
        raise ValueError("action list is empty")
    lines, formats = encode_compact_lines(validated)
    compact_v2 = "\n".join(lines)
    compact = compact_v2
    if confidence is not None:
        compact += " conf=" + _format_confidence(confidence)
    tokens = encode_action_tokens(validated)
    return {
        "actions": validated,
        "compact_v2": compact_v2,
        "compact": compact,
        "action_tokens": tokens,
        "formats": formats,
    }


def _validate_compact_plain(actions: Sequence[Mapping[str, Any]], compact_v2: str) -> None:
    if not isinstance(compact_v2, str) or not compact_v2.strip():
        raise ValueError("compact_v2 is empty")
    plans = parse_compact_plans_v2(compact_v2, NORM_SIZE, NORM_SIZE)
    if len(plans) != len(actions):
        raise ValueError(
            f"compact_v2 parsed to {len(plans)} plans, expected {len(actions)}"
        )
    for plan in plans:
        if plan.confidence is not None:
            raise ValueError("compact_v2 must not contain a confidence suffix")
    parsed = [validate_v3_action(plan.action.to_dict()) for plan in plans]
    expected = [validate_v3_action(dict(action)) for action in actions]
    if parsed != expected:
        raise ValueError(f"compact_v2 roundtrip mismatch: {parsed!r} != {expected!r}")


def validate_roundtrips(row: Mapping[str, Any]) -> bool:
    """Validate compact/compact_v2/action_tokens round-trips of one canonical row.

    Raises ``ValueError`` on any mismatch and returns ``True`` on success.
    """
    if not isinstance(row, Mapping):
        raise ValueError("row must be a mapping")
    target = row.get("target")
    if not isinstance(target, Mapping):
        raise ValueError("row.target must be an object")
    target_kind = row.get("target_kind")
    if target_kind == "chunk":
        raw_actions = target.get("actions")
        if not isinstance(raw_actions, list) or not raw_actions:
            raise ValueError("chunk target must contain a non-empty actions list")
        actions = [dict(a) for a in raw_actions]
    elif target_kind == "single":
        raw_action = target.get("action")
        if not isinstance(raw_action, Mapping):
            raise ValueError("single target must contain an action object")
        actions = [dict(raw_action)]
    else:
        raise ValueError(f"invalid target_kind {target_kind!r}")

    if row.get("coord_space") != COORD_SPACE or target.get("coord_space") != COORD_SPACE:
        raise ValueError("coord_space must be norm1000 on row and target")

    expected = [validate_v3_action(action) for action in actions]
    if actions != expected:
        raise ValueError("target actions are not canonical actions.v3 dicts")

    if "chunk_len" in row and row.get("chunk_len") is not None:
        if type(row["chunk_len"]) is not int or row["chunk_len"] != len(expected):
            raise ValueError(
                f"chunk_len {row.get('chunk_len')!r} does not match {len(expected)} actions"
            )
    if target_kind == "single":
        if row.get("chunk_kind") not in (None, "single"):
            raise ValueError("single row chunk_kind must be 'single'")
    else:
        if row.get("chunk_kind") is not None and not isinstance(row.get("chunk_kind"), str):
            raise ValueError("chunk_kind must be a string")

    confidence = target.get("confidence")
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("target.confidence must be numeric or None")
        conf = float(confidence)
        if not math.isfinite(conf) or not 0.0 <= conf <= 100.0:
            raise ValueError(f"target.confidence out of range: {confidence!r}")
    if "confidence" in row:
        row_conf = row.get("confidence")
        if confidence is None:
            if row_conf is not None:
                raise ValueError("row.confidence present while target.confidence is None")
        elif row_conf is None:
            raise ValueError("row.confidence missing while target.confidence is present")
        else:
            if abs(float(row_conf) - float(confidence)) > 1e-6:
                raise ValueError("row.confidence != target.confidence")

    compact = target.get("compact")
    if not isinstance(compact, str) or not compact.strip():
        raise ValueError("target.compact is empty")
    plans = parse_compact_plans_v2(compact, NORM_SIZE, NORM_SIZE)
    if len(plans) != len(expected):
        raise ValueError(
            f"target.compact parsed to {len(plans)} plans, expected {len(expected)}"
        )
    parsed_conf: float | None = None
    # ``parse_compact_plans_v2`` attaches the single response-level confidence to
    # the first plan after validating that the suffix is only on the final line.
    for plan in plans:
        if plan.confidence is not None:
            if parsed_conf is not None:
                raise ValueError("multiple confidence suffixes in compact")
            parsed_conf = float(plan.confidence)
    parsed = [validate_v3_action(plan.action.to_dict()) for plan in plans]
    if parsed != expected:
        raise ValueError(f"target.compact roundtrip mismatch: {parsed!r} != {expected!r}")
    if confidence is None:
        if parsed_conf is not None:
            raise ValueError("target.compact has conf= but confidence is None")
    else:
        if parsed_conf is None or abs(parsed_conf - float(confidence)) > 0.051:
            raise ValueError(
                f"target.compact conf={parsed_conf!r} does not match confidence {confidence!r}"
            )

    compact_v2 = row.get("compact_v2")
    _validate_compact_plain(expected, compact_v2)

    tokens = row.get("action_tokens")
    if not isinstance(tokens, list) or not tokens or not all(isinstance(tok, str) for tok in tokens):
        raise ValueError("action_tokens must be a non-empty list of strings")
    decoded_actions = decode_action_tokens(tokens)
    if decoded_actions != expected:
        raise ValueError("action_tokens roundtrip mismatch")

    structured = row.get("target_structured")
    if isinstance(structured, Mapping):
        if target_kind == "chunk":
            if "actions" in structured and structured.get("actions") != target.get("actions"):
                raise ValueError("target_structured.actions mismatch")
        elif "action" in structured and structured.get("action") != target.get("action"):
            raise ValueError("target_structured.action mismatch")
        if (
            "instruction" in structured
            and structured.get("instruction") != row.get("instruction")
        ):
            raise ValueError("target_structured.instruction mismatch")
        if "compact" in structured and structured.get("compact") != compact:
            raise ValueError("target_structured.compact mismatch")
        if "confidence" in structured and structured.get("confidence") != confidence:
            raise ValueError("target_structured.confidence mismatch")
    return True


# ---------------------------------------------------------------------------
# Image inspection cache and path resolution
# ---------------------------------------------------------------------------


class ImageInspector:
    """Cached PIL validity/size inspection + SHA-256 digest per resolved path."""

    def __init__(self, *, pixel_cache: dict[str, str | None] | None = None) -> None:
        self._cache: dict[str, tuple[tuple[int, int] | None, str | None, str | None]] = {}
        self._pixels: dict[str, str | None] = {}
        self._by_digest = pixel_cache if pixel_cache is not None else {}

    def pixels(self, path: Path) -> str | None:
        """Cache only digests for the current mix, never the decoded screens."""
        key = os.path.normcase(os.path.abspath(str(path)))
        if key not in self._pixels:
            self._pixels[key] = image_identity(path, self._by_digest)[1]
        return self._pixels[key]

    def inspect(self, path: Path) -> tuple[tuple[int, int] | None, str | None, str | None]:
        key = os.path.normcase(os.path.abspath(str(path)))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        try:
            with Image.open(path) as image:
                size = (int(image.size[0]), int(image.size[1]))
                image.verify()
            if size[0] <= 0 or size[1] <= 0:
                raise ValueError(f"invalid image dimensions {size}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            result: tuple[tuple[int, int] | None, str | None, str | None] = (
                size,
                digest,
                None,
            )
        except Exception as exc:  # noqa: BLE001 - record unreadable image
            result = (None, None, str(exc))
        self._cache[key] = result
        return result


def _resolve_existing_image(
    reference: Any,
    *,
    roots: Sequence[Path],
    source_file: Path | None,
    inspector: ImageInspector,
    what: str = "image",
) -> tuple[str, tuple[int, int], str]:
    if not isinstance(reference, (str, os.PathLike)) or not str(reference).strip():
        raise DropRow("missing_image" if what == "image" else "prev_image_missing")
    resolved = resolve_image_path(reference, roots=roots, source_file=source_file)
    if resolved is None:
        raise DropRow("missing_image" if what == "image" else "prev_image_missing")
    path = Path(os.path.abspath(str(resolved)))
    size, digest, error = inspector.inspect(path)
    if size is None or digest is None:
        raise DropRow("bad_image" if what == "image" else "prev_image_bad", error or "")
    return str(path), size, digest


def _parse_screen_size(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    out: list[int] = []
    for item in value[:2]:
        if isinstance(item, bool):
            return None
        if isinstance(item, int):
            out.append(item)
        elif isinstance(item, float) and item.is_integer():
            out.append(int(item))
        else:
            return None
    if out[0] <= 0 or out[1] <= 0:
        return None
    return out[0], out[1]


# ---------------------------------------------------------------------------
# Domain classification / CLI override parsing
# ---------------------------------------------------------------------------


def normalize_domain_name(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return None
    if text in DOMAINS:
        return text
    return _DOMAIN_ALIASES.get(text)


def _classify_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    exact = normalize_domain_name(text)
    if exact is not None:
        return exact
    if any(token in text for token in ("groundcua", "grounding", "ground_cua", "screenspot")):
        return "grounding"
    if any(token in text for token in ("drawing_ink", "drawing", "painting", "paint", "sketch", "illustration", "ink")):
        return "drawing_ink"
    if any(token in text for token in ("vector_annotation", "vector", "annotation", "annotate")):
        return "vector_annotation"
    if any(token in text for token in ("desktop_game", "browser_game", "game_action", "game")):
        return "game_action"
    if text == "open_app":
        return "game_action"
    if any(
        token in text
        for token in (
            "videocua",
            "video_cua",
            "multistep",
            "multi_step",
            "policy",
            "mixed",
            "synthetic",
            "file_dialog",
            "wizard",
        )
    ):
        return "multistep_gui"
    return None


def classify_domain(
    record: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    *,
    override: str | None = None,
    kind: str = "legacy",
) -> str:
    """Map a source record + actions to one of the five canonical domains."""
    if override:
        normalized = normalize_domain_name(override)
        if normalized is not None:
            return normalized
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    candidates: list[Any] = []
    for key in ("domain", "category", "task_type", "source_dataset", "source", "dataset"):
        if key in record:
            candidates.append(record.get(key))
    for key in ("domain", "category", "task_type", "source_dataset", "source", "source_video"):
        if key in meta:
            candidates.append(meta.get(key))
    for candidate in candidates:
        classified = _classify_string(candidate)
        if classified is not None:
            return classified
    types = [str(action.get("type") or "") for action in actions if isinstance(action, Mapping)]
    if types:
        if any(
            t in {"ink", "ink_move", "ink_down", "ink_up", "stroke", "append", "fill", "hold"}
            for t in types
        ):
            return "drawing_ink"
        if any(t == "annotate" for t in types):
            return "vector_annotation"
    return "multistep_gui"


def parse_source_domain_list(specs: Sequence[str] | None) -> list[tuple[str, str]]:
    """Parse repeatable ``SOURCE=DOMAIN`` overrides."""
    out: list[tuple[str, str]] = []
    for spec in specs or ():
        if not isinstance(spec, str) or "=" not in spec:
            raise MixError(f"invalid --source-domain value {spec!r}; expected SOURCE=DOMAIN")
        needle, raw_domain = spec.split("=", 1)
        needle = needle.strip()
        domain = normalize_domain_name(raw_domain)
        if not needle:
            raise MixError(f"empty SOURCE in --source-domain {spec!r}")
        if domain is None:
            raise MixError(f"unknown domain {raw_domain!r} in --source-domain {spec!r}")
        out.append((needle, domain))
    return out


def parse_legacy_spec(spec: str) -> tuple[str, str | None]:
    """Split optional ``PATH[:DOMAIN]`` without breaking Windows drive paths."""
    if Path(spec).exists():
        return spec, None
    if ":" in spec:
        path_part, suffix = spec.rsplit(":", 1)
        domain = normalize_domain_name(suffix)
        if domain is not None and path_part:
            return path_part, domain
    return spec, None


def _effective_domain_override(
    spec_domain: str | None,
    source_overrides: Sequence[tuple[str, str]],
    source_label: str,
    source_path: Path,
    record: Mapping[str, Any],
) -> str | None:
    override = spec_domain
    haystack_parts = [source_label, str(source_path)]
    for key in ("source_dataset", "source", "domain", "category", "dataset", "source_name"):
        if record.get(key) is not None:
            haystack_parts.append(str(record.get(key)))
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    for key in ("source_dataset", "source", "source_video", "domain", "category"):
        if meta.get(key) is not None:
            haystack_parts.append(str(meta.get(key)))
    haystack = " ".join(haystack_parts).lower()
    for needle, domain in source_overrides:
        if needle.lower() in haystack:
            override = domain
    return override


def parse_domain_targets(values: Sequence[str] | str | None) -> dict[str, float]:
    """Parse and normalize ``domain=weight`` targets over the five domains."""
    if values is None:
        values = [DEFAULT_DOMAIN_TARGETS_STRING]
    if isinstance(values, str):
        values = [values]
    weights: dict[str, float] = {domain: 0.0 for domain in DOMAINS}
    seen = False
    for chunk in values:
        if not isinstance(chunk, str):
            raise MixError(f"invalid domain targets value {chunk!r}")
        for part in re.split(r"[,;]", chunk):
            item = part.strip()
            if not item:
                continue
            if "=" not in item:
                raise MixError(f"invalid --domain-targets entry {item!r}; expected DOMAIN=WEIGHT")
            name, raw_weight = item.split("=", 1)
            domain = normalize_domain_name(name.strip())
            if domain is None:
                raise MixError(f"unknown domain {name.strip()!r} in --domain-targets")
            try:
                weight = float(raw_weight)
            except ValueError as exc:
                raise MixError(f"invalid weight in --domain-targets entry {item!r}") from exc
            if not math.isfinite(weight) or weight < 0.0:
                raise MixError(f"domain weight must be finite and non-negative: {item!r}")
            weights[domain] = weight
            seen = True
    if not seen:
        raise MixError("--domain-targets must contain at least one DOMAIN=WEIGHT entry")
    total = sum(weights.values())
    if total <= 0.0:
        raise MixError("--domain-targets weights must sum to a positive value")
    return {domain: weights[domain] / total for domain in DOMAINS}


def compute_domain_allocations(
    available_counts: Mapping[str, int],
    target_weights: Mapping[str, float],
    total: int,
    *,
    temperature: float = 1.0,
) -> tuple[dict[str, int], dict[str, float], list[str]]:
    """Return largest-remainder per-domain counts + temperature-scaled weights."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise MixError("--temperature must be a positive finite number")
    if total < 0:
        raise MixError("mixture size must be non-negative")
    available_domains = [
        domain
        for domain in DOMAINS
        if int(available_counts.get(domain, 0)) > 0 and float(target_weights.get(domain, 0.0)) > 0.0
    ]
    if total == 0 or not available_domains:
        return {domain: 0 for domain in DOMAINS}, {domain: 0.0 for domain in DOMAINS}, []
    scaled: dict[str, float] = {}
    for domain in available_domains:
        weight = float(target_weights.get(domain, 0.0))
        scaled[domain] = weight ** (1.0 / float(temperature))
    scaled_sum = sum(scaled.values())
    if scaled_sum <= 0.0:
        return {domain: 0 for domain in DOMAINS}, {domain: 0.0 for domain in DOMAINS}, []
    effective = {domain: scaled[domain] / scaled_sum for domain in available_domains}
    raw = {domain: effective[domain] * float(total) for domain in available_domains}
    floors = {domain: int(math.floor(raw[domain])) for domain in available_domains}
    remainder = int(total - sum(floors.values()))
    order = sorted(
        available_domains,
        key=lambda domain: (-(raw[domain] - floors[domain]), DOMAINS.index(domain)),
    )
    idx = 0
    while remainder > 0 and order:
        floors[order[idx % len(order)]] += 1
        remainder -= 1
        idx += 1
    allocations = {domain: int(floors.get(domain, 0)) for domain in DOMAINS}
    full_effective = {domain: float(effective.get(domain, 0.0)) for domain in DOMAINS}
    return allocations, full_effective, available_domains


def compute_capped_allocations(
    available_counts: Mapping[str, int],
    target_weights: Mapping[str, float],
    total: int,
    *,
    temperature: float = 1.0,
    max_upsample_factor: float = 2.0,
) -> tuple[dict[str, int], dict[str, float], list[str], int, dict[str, Any]]:
    """Allocate domain quotas with a per-domain reuse/upsample cap.

    ``max_upsample_factor == 0`` keeps the legacy unlimited behavior; otherwise
    ``sampled_count <= floor(unique_available * max_upsample_factor)`` per
    domain (factor >= 1.0). Excess quota from capped scarce domains is
    redistributed by effective domain weights to domains with spare capacity.
    """
    factor = float(max_upsample_factor)
    if not math.isfinite(factor) or factor < 0 or (0 < factor < 1):
        raise MixError(
            "--max-upsample-factor must be 0 (unlimited) or a finite value >= 1.0"
        )
    if total < 0:
        raise MixError("mixture size must be non-negative")
    capacities: dict[str, int | None] = {}
    for domain in DOMAINS:
        available = int(available_counts.get(domain, 0))
        if available <= 0:
            capacities[domain] = 0
        elif factor == 0:
            capacities[domain] = None
        else:
            capacities[domain] = int(math.floor(available * factor + 1e-9))
    finite_caps = [cap for cap in capacities.values() if cap is not None]
    total_capacity = sum(finite_caps) if len(finite_caps) == len(DOMAINS) else None
    target_total = int(total)
    if total_capacity is not None and target_total > total_capacity:
        target_total = int(total_capacity)
    allocations, effective_weights, active_domains = compute_domain_allocations(
        available_counts,
        target_weights,
        target_total,
        temperature=temperature,
    )
    capped: dict[str, dict[str, int]] = {}
    for domain in DOMAINS:
        cap = capacities[domain]
        if cap is not None and allocations[domain] > cap:
            capped[domain] = {"requested": int(allocations[domain]), "capacity": int(cap)}
            allocations[domain] = int(cap)
    excess = target_total - sum(allocations.values())
    redistributed = 0
    while excess > 0:
        candidates = [
            domain
            for domain in active_domains
            if capacities[domain] is None or allocations[domain] < capacities[domain]
        ]
        if not candidates:
            break
        weight_sum = sum(float(effective_weights.get(domain, 0.0)) for domain in candidates)
        if weight_sum <= 0:
            break
        added = 0
        for domain in candidates:
            cap = capacities[domain]
            room = excess if cap is None else max(0, cap - allocations[domain])
            share = int(
                math.floor(excess * float(effective_weights.get(domain, 0.0)) / weight_sum)
            )
            inc = min(room, share)
            if inc > 0:
                allocations[domain] += inc
                added += inc
        if added == 0:
            order = sorted(
                candidates,
                key=lambda d: (-float(effective_weights.get(d, 0.0)), DOMAINS.index(d)),
            )
            for domain in order:
                if excess <= 0:
                    break
                cap = capacities[domain]
                if cap is None or allocations[domain] < cap:
                    allocations[domain] += 1
                    added += 1
                    excess -= 1
        else:
            excess -= added
        redistributed += added
    actual_total = sum(int(allocations.get(domain, 0)) for domain in DOMAINS)
    cap_info: dict[str, Any] = {
        "max_upsample_factor": factor,
        "requested_total": int(total),
        "target_total": int(target_total),
        "actual_total": int(actual_total),
        "capped_domains": capped,
        "redistributed_rows": int(redistributed),
        "capacities": {
            domain: (None if capacities[domain] is None else int(capacities[domain]))
            for domain in DOMAINS
        },
    }
    return allocations, effective_weights, active_domains, actual_total, cap_info


# ---------------------------------------------------------------------------
# Source loading and record conversion
# ---------------------------------------------------------------------------


def _unique_source_label(base: str, used: set[str]) -> str:
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(base)).strip("_") or "source"
    candidate = label
    index = 2
    while candidate in used:
        candidate = f"{label}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def load_json_records(path: Path) -> list[dict[str, Any]]:
    """Load a JSON array or JSONL file into a list of dict rows."""
    text = Path(path).read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if not stripped:
        return []
    if Path(path).suffix.lower() == ".json" or stripped.startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(data, list):
                return [dict(item) for item in data if isinstance(item, Mapping)]
            if isinstance(data, Mapping):
                for key in ("data", "rows", "records", "samples", "items"):
                    if isinstance(data.get(key), list):
                        return [dict(item) for item in data[key] if isinstance(item, Mapping)]
                return [dict(data)]
            raise MixError(f"unsupported JSON root in {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        item = line.strip()
        if not item:
            continue
        try:
            parsed = json.loads(item)
        except json.JSONDecodeError as exc:
            raise MixError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if isinstance(parsed, Mapping):
            rows.append(dict(parsed))
        elif isinstance(parsed, list):
            rows.extend(dict(entry) for entry in parsed if isinstance(entry, Mapping))
        else:
            raise MixError(f"{path}:{line_no}: expected a JSON object per line")
    return rows


def _looks_like_osworld_raw(record: Mapping[str, Any]) -> bool:
    if not (
        isinstance(record.get("box_coordinates"), (list, tuple))
        and (record.get("image_path") or record.get("image"))
    ):
        return False
    if isinstance(record.get("target"), Mapping) and (
        target_has_action(record.get("target"))  # type: ignore[arg-type]
    ):
        return False
    if record.get("action") is not None or isinstance(record.get("actions"), list):
        return False
    return "instruction" in record or "task" in record


def target_has_action(target: Mapping[str, Any]) -> bool:
    if isinstance(target.get("actions"), list) and target.get("actions"):
        return True
    return isinstance(target.get("action"), Mapping)


def _extract_task_text(record: Mapping[str, Any], target: Mapping[str, Any]) -> tuple[str, str]:
    task_raw = record.get("task")
    instr_raw = record.get("instruction")
    if instr_raw is None:
        instr_raw = target.get("instruction")
    if task_raw is None or not isinstance(task_raw, str) or not task_raw.strip():
        task_raw = instr_raw
    if instr_raw is None or not isinstance(instr_raw, str) or not instr_raw.strip():
        instr_raw = task_raw
    if (
        task_raw is None
        or not isinstance(task_raw, str)
        or not task_raw.strip()
        or instr_raw is None
        or not isinstance(instr_raw, str)
        or not instr_raw.strip()
    ):
        raise DropRow("missing_task_text")
    return task_raw.strip(), instr_raw.strip()


def _extract_history(record: Mapping[str, Any]) -> list[str]:
    raw = record.get("history")
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise DropRow("invalid_history")
    return [str(item) if item is not None else "" for item in raw]


def _extract_confidence(record: Mapping[str, Any], target: Mapping[str, Any]) -> float | None:
    if target.get("confidences") is not None:
        raise DropRow("invalid_confidence", "per-action confidences are not supported")
    raw_conf = target.get("confidence")
    if raw_conf is None:
        raw_conf = record.get("confidence")
    if raw_conf is None:
        compact = target.get("compact")
        if isinstance(compact, str) and compact.strip():
            match = re.search(r"(?:^|\s)conf=([0-9]+(?:\.[0-9]+)?)\s*$", compact.strip().splitlines()[-1])
            if match:
                raw_conf = match.group(1)
    if raw_conf is None:
        return None
    if isinstance(raw_conf, bool):
        raise DropRow("invalid_confidence", "confidence must be numeric")
    try:
        conf = float(raw_conf)
    except (TypeError, ValueError) as exc:
        raise DropRow("invalid_confidence", str(raw_conf)) from exc
    if not math.isfinite(conf) or not 0.0 <= conf <= 100.0:
        raise DropRow("invalid_confidence", str(raw_conf))
    return round(conf, 1)


def _extract_reward(record: Mapping[str, Any]) -> float:
    raw = record.get("reward", 1.0)
    if raw is None:
        return 1.0
    if isinstance(raw, bool):
        return 1.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value):
        return 1.0
    return value


def _extract_actions_and_kind(
    record: Mapping[str, Any], target: Mapping[str, Any]
) -> tuple[list[Any], str, str]:
    from_actions_list = False
    if isinstance(target.get("actions"), list):
        raw_actions = list(target["actions"])
        from_actions_list = True
    elif isinstance(target.get("action"), Mapping):
        raw_actions = [target["action"]]
    elif record.get("action") is not None:
        raw_actions = [record.get("action")]
    elif isinstance(record.get("actions"), list):
        raw_actions = list(record["actions"])
        from_actions_list = True
    else:
        raw_actions = []

    if not raw_actions:
        raise DropRow("empty_actions")
    if len(raw_actions) > ACTION_TOKENS_MAX:
        raise DropRow("chunk_too_long")

    declared = record.get("target_kind")
    if declared is None:
        declared = target.get("target_kind")
    declared_text = str(declared).strip().lower() if declared is not None else None
    if declared_text not in (None, "", "single", "chunk"):
        raise DropRow("invalid_target_kind", str(declared))
    is_chunk = declared_text == "chunk"
    if declared_text == "single" and from_actions_list and len(raw_actions) > 1:
        is_chunk = True
    if declared_text in (None, "") and from_actions_list and len(raw_actions) > 1:
        is_chunk = True
    if is_chunk and len(raw_actions) == 1:
        is_chunk = False
    if not is_chunk and len(raw_actions) != 1:
        raise DropRow("invalid_target_kind", "single target has multiple actions")

    if is_chunk:
        supplied_len = record.get("chunk_len")
        if supplied_len is None:
            supplied_len = target.get("chunk_len")
        if supplied_len is not None:
            if isinstance(supplied_len, bool) or not isinstance(supplied_len, int) or supplied_len != len(raw_actions):
                raise DropRow("chunk_len_mismatch", str(supplied_len))
        raw_kind = record.get("chunk_kind") or target.get("chunk_kind")
        if raw_kind is None:
            source_meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
            raw_kind = source_meta.get("chunk_kind")
        chunk_kind = str(raw_kind).strip() if raw_kind is not None else "next_actions"
        if not chunk_kind:
            chunk_kind = "next_actions"
        if chunk_kind == "single":
            chunk_kind = "next_actions"
        return raw_actions, "chunk", chunk_kind
    return raw_actions, "single", "single"


def _convert_pixel_action(raw_action: Any, width: int, height: int) -> dict[str, Any]:
    """Convert one legacy pixel-space action to canonical norm1000 via Action helpers."""
    if not isinstance(raw_action, Mapping):
        raise DropRow("invalid_action", "action must be a JSON object")
    try:
        normalized = normalize_action(dict(raw_action))
    except (ActionError, ProtocolError, ValueError, TypeError) as exc:
        raise DropRow(_classify_action_error(exc), str(exc)) from exc
    raw_dict = normalized.to_dict()
    atype = raw_dict.get("type")
    if atype not in CANONICAL_ACTION_TYPES:
        raise DropRow("invalid_action", f"unsupported action type {atype!r}")
    allowed = set(_actions_v3._ALLOWED_FIELDS.get(str(atype), set())) | {"type"}
    filtered = {key: value for key, value in raw_dict.items() if key in allowed}
    kwargs: dict[str, Any] = {}
    for key, value in filtered.items():
        if key == "type":
            continue
        kwargs["drawing_id" if key == "id" else key] = value
    try:
        action_obj = Action(type=str(atype), **kwargs)
        return action_pixel_to_v3(action_obj, width, height)
    except (ActionError, ProtocolError, ValueError, TypeError) as exc:
        raise DropRow(_classify_action_error(exc), str(exc)) from exc


def _make_unique_id(base: str, used_ids: set[str]) -> str:
    if base not in used_ids:
        used_ids.add(base)
        return base
    index = 2
    while f"{base}:d{index}" in used_ids:
        index += 1
    new_id = f"{base}:d{index}"
    used_ids.add(new_id)
    return new_id


def _build_canonical_row(
    *,
    record: Mapping[str, Any],
    source_ctx: SourceContext,
    split: str,
    source_label: str,
    source_path: Path,
    source_file: Path | None,
    roots: list[Path],
    inspector: ImageInspector,
    used_ids: set[str],
    domain_override: str | None,
    source_kind: str,
    image_ref: Any,
    prev_ref: Any,
    task: str,
    instruction: str,
    history: list[str],
    actions: list[dict[str, Any]],
    target_kind: str,
    chunk_kind: str,
    confidence: float | None,
    reward: float,
    source_id: str,
    task_id: str,
    episode_id: str | None,
    platform: str,
    lang: str,
    source_dataset: str,
    screen_size: list[int],
    image_path: str,
    image_sha: str,
    prev_image_path: str | None,
    domain: str,
    prev_image_sha: str | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    thought: str = "",
    message: str = "",
) -> dict[str, Any]:
    # Raw video exports retain their scores for the extraction quality audit.
    # Keep them out of every serialized training target, including Compact.
    quality = float(confidence) / 100.0 if confidence is not None else 1.0
    proxy_score = None
    if confidence is not None and not usable_confidence_score(record):
        proxy_score, confidence = confidence, None
    payload = build_compact_and_tokens(actions, confidence)
    canonical_actions = payload["actions"]
    formats = payload["formats"]
    compact_v2 = payload["compact_v2"]
    compact = payload["compact"]
    tokens = payload["action_tokens"]
    is_chunk = target_kind == "chunk"
    row: dict[str, Any] = {
        "id": "",
        "task_id": task_id,
        "episode_id": episode_id,
        "split": split,
        "domain": domain,
        "source_dataset": source_dataset,
        "source_id": source_id,
        "task": task,
        "instruction": instruction,
        "platform": platform,
        "lang": lang,
        "image": image_path,
        "prev_image": prev_image_path,
        "history": history,
        "screen_size": [int(screen_size[0]), int(screen_size[1])],
        "coord_space": COORD_SPACE,
        "target_kind": target_kind,
        "chunk_len": len(canonical_actions),
        "chunk_kind": chunk_kind,
        "target": {},
        "target_structured": {},
        "compact_v2": compact_v2,
        "action_tokens": tokens,
        "confidence": confidence,
        "reward": float(reward),
        "is_positive": True,
        "quality": quality,
        "rlcd_negatives": [],
        "meta": {},
    }
    target: dict[str, Any] = {
        "thought": thought,
        "message": message,
    }
    if is_chunk:
        target["actions"] = canonical_actions
    else:
        target["action"] = canonical_actions[0]
    target["compact"] = compact
    target["confidence"] = confidence
    target["coord_space"] = COORD_SPACE
    # Keep provenance in its original container so release checks can detect
    # conflicts between row, target and metadata labels.
    raw_target = record.get("target") if isinstance(record.get("target"), Mapping) else {}
    for key in (*OUTCOME_KEYS, *SOURCE_KEYS):
        if record.get(key) is not None:
            row[key] = record[key]
        if raw_target.get(key) is not None:
            target[key] = raw_target[key]
    row["target"] = target
    structured: dict[str, Any] = {"instruction": instruction, "thought": thought, "message": message}
    if is_chunk:
        structured["actions"] = canonical_actions
    else:
        structured["action"] = canonical_actions[0]
    structured["compact"] = compact
    structured["confidence"] = confidence
    structured["coord_space"] = COORD_SPACE
    row["target_structured"] = structured
    source_meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    meta: dict[str, Any] = copy.deepcopy(dict(source_meta))
    if "intermediate_sha256" in meta:
        refs = intermediate_refs(record)
        if not refs or not is_chunk or len(canonical_actions) != 3 or "obs_images" in meta:
            raise DropRow("invalid_chunk_observations")
        meta["obs_images"] = [image_path]
        for ref in refs:
            path, _, digest = _resolve_existing_image(
                ref, roots=roots, source_file=source_file, inspector=inspector
            )
            if digest != Path(ref).name:
                raise DropRow("chunk_observation_hash_mismatch")
            meta["obs_images"].append(path)
        del meta["intermediate_sha256"]
    elif meta.get("obs_images") is not None:
        refs = meta["obs_images"]
        if not isinstance(refs, list) or not all(isinstance(ref, str) and ref for ref in refs):
            raise DropRow("invalid_chunk_observations")
        meta["obs_images"] = [
            _resolve_existing_image(
                ref, roots=roots, source_file=source_file, inspector=inspector, what="image"
            )[0] for ref in refs
        ]
    if proxy_score is not None:
        meta["proxy_confidence"] = proxy_score
        meta.pop("confidence", None)
    meta.update(
        {
            "source_type": source_kind,
            "source_label": source_label,
            "source_index": source_ctx.source_index,
            "source_file": str(source_file) if source_file is not None else None,
            "original_id": source_id,
            "original_split": record.get("split"),
            "original_target_kind": record.get("target_kind"),
            "image_sha256": image_sha,
            "prev_image_sha256": prev_image_sha,
            "source_priority": (
                float(record.get("priority"))
                if isinstance(record.get("priority"), (int, float))
                and not isinstance(record.get("priority"), bool)
                else float(-source_ctx.source_index)
            ),
        }
    )
    step_value = record.get("step", source_meta.get("step"))
    if isinstance(step_value, (int, float)) and not isinstance(step_value, bool):
        meta["step"] = step_value
    elif isinstance(step_value, str):
        num = _to_number(step_value)
        if num is not None:
            meta["step"] = int(num) if float(num).is_integer() else num
    for causal_key in ("timestamp_s", "obs_timestamp_s", "obs_frame_index", "frame_index", "timestamp"):
        if meta.get(causal_key) is None and record.get(causal_key) is not None:
            meta[causal_key] = record.get(causal_key)
    if extra_meta:
        meta.update(copy.deepcopy(dict(extra_meta)))
    if any(fmt != "dsl" for fmt in formats):
        meta["compact_line_formats"] = formats
    row["meta"] = meta
    row["id"] = _make_unique_id(f"v2:{source_label}:{source_id}", used_ids)
    try:
        validate_roundtrips(row)
    except Exception as exc:  # noqa: BLE001 - convert to audited drop
        raise DropRow("roundtrip_validation_failed", str(exc)) from exc
    return row


def _osworld_label(record: Mapping[str, Any], instruction: str) -> str:
    for key in ("label", "target_label", "GUI", "gui_type"):
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()[:200]
    gui_types = record.get("GUI_types")
    if isinstance(gui_types, (list, tuple)):
        values = [str(item).strip() for item in gui_types if str(item).strip()]
        if values:
            text = ", ".join(values)
            return text[:200]
    elif gui_types is not None and str(gui_types).strip():
        return str(gui_types).strip()[:200]
    text = " ".join(instruction.split())
    return text[:200] if text else "ui element"


def _convert_osworld_raw(
    record: Mapping[str, Any],
    *,
    source_ctx: SourceContext,
    split: str,
    source_label: str,
    source_path: Path,
    source_file: Path | None,
    roots: list[Path],
    inspector: ImageInspector,
    used_ids: set[str],
    domain_override: str | None,
    row_index: int,
) -> dict[str, Any]:
    task, instruction = _extract_task_text(record, {})
    box_type = str(record.get("box_type") or "bbox").strip().lower()
    if box_type not in {"bbox", "box", "rectangle"}:
        raise DropRow("unsupported_box_type", box_type)
    box = record.get("box_coordinates")
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        raise DropRow("invalid_box_coordinates")
    try:
        x, y, width, height = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    except (TypeError, ValueError) as exc:
        raise DropRow("invalid_box_coordinates", str(exc)) from exc
    if not all(math.isfinite(v) for v in (x, y, width, height)):
        raise DropRow("invalid_box_coordinates")
    image_ref = record.get("image_path") or record.get("image")
    image_path, actual_size, image_sha = _resolve_existing_image(
        image_ref, roots=roots, source_file=source_file, inspector=inspector, what="image"
    )
    raw_size = record.get("image_size")
    if raw_size is not None:
        parsed_size = _parse_screen_size(raw_size)
        if parsed_size is None or parsed_size != actual_size:
            raise DropRow("screen_size_mismatch", f"{raw_size!r} != {actual_size!r}")
    actual_w, actual_h = actual_size
    center_x = x + width / 2.0
    center_y = y + height / 2.0
    if not all(math.isfinite(v) for v in (center_x, center_y)):
        raise DropRow("out_of_range", "non-finite bbox center")
    if not (0.0 <= center_x <= actual_w - 1) or not (0.0 <= center_y <= actual_h - 1):
        raise DropRow("out_of_range", f"bbox center ({center_x}, {center_y}) outside image")
    norm_x = pixel_to_norm1000(center_x, actual_w)
    norm_y = pixel_to_norm1000(center_y, actual_h)
    label = _osworld_label(record, instruction)
    try:
        action = validate_v3_action({"type": "click", "x": norm_x, "y": norm_y, "label": label})
    except Exception as exc:  # noqa: BLE001
        raise DropRow(_classify_action_error(exc), str(exc)) from exc
    prev_image_path: str | None = None
    prev_ref = record.get("prev_image") or record.get("prev_image_path")
    if prev_ref:
        prev_path, _, prev_sha = _resolve_existing_image(
            prev_ref, roots=roots, source_file=source_file, inspector=inspector, what="prev_image"
        )
        if prev_path == image_path or prev_sha == image_sha:
            raise DropRow("prev_image_equals_image")
        prev_image_path = prev_path
    history = _extract_history(record)
    source_id = str(record.get("id")) if record.get("id") is not None and str(record.get("id")) else f"{source_label}-row{row_index}"
    task_id = str(record.get("task_id")) if record.get("task_id") is not None else source_id
    episode_id = record.get("episode_id")
    domain = classify_domain(record, [action], override=domain_override or "grounding", kind="legacy")
    platform = str(record.get("platform") or "Desktop")
    lang = str(record.get("lang") or "en")
    source_dataset = str(record.get("source_dataset") or record.get("source") or "osworld_g")
    confidence = _extract_confidence(record, {})
    reward = _extract_reward(record)
    extra_meta = {
        "box_type": box_type,
        "box_coordinates": list(box[:4]),
        "GUI_types": record.get("GUI_types"),
        "raw_osworld_g": True,
        "source_row_index": row_index,
    }
    return _build_canonical_row(
        record=record,
        source_ctx=source_ctx,
        split=split,
        source_label=source_label,
        source_path=source_path,
        source_file=source_file,
        roots=roots,
        inspector=inspector,
        used_ids=used_ids,
        domain_override=domain_override,
        source_kind="osworld_raw",
        image_ref=image_ref,
        prev_ref=prev_ref,
        task=task,
        instruction=instruction,
        history=history,
        actions=[action],
        target_kind="single",
        chunk_kind="single",
        confidence=confidence,
        reward=reward,
        source_id=source_id,
        task_id=task_id,
        episode_id=str(episode_id) if episode_id is not None else None,
        platform=platform,
        lang=lang,
        source_dataset=source_dataset,
        screen_size=list(actual_size),
        image_path=image_path,
        image_sha=image_sha,
        prev_image_path=prev_image_path,
        domain=domain,
        extra_meta=extra_meta,
    )


def _review_exclusions(rows: Sequence[Mapping[str, Any]]) -> set[int]:
    """Apply explicit review decisions before canonicalization loses raw fields."""
    excluded = {i for i, row in enumerate(rows) if has_review_blocker(row)}
    if not excluded:
        return excluded
    blocked_ids: set[str] = set()
    blocked_frames: set[str] = set()
    for i in excluded:
        row = rows[i]
        blocked_ids.update(str(row[k]) for k in ("id", "source_id") if row.get(k))
        if row.get("target_kind", "single") == "single" and row.get("image"):
            blocked_frames.add(str(row["image"]))
    for i, row in enumerate(rows):
        if blocked_ids.intersection(row_dependency_ids(row)) or blocked_frames.intersection(row_image_refs(row)):
            excluded.add(i)
    return excluded


def convert_record(
    record: Mapping[str, Any],
    *,
    source_ctx: SourceContext,
    split: str,
    source_label: str,
    source_path: Path,
    source_file: Path | None,
    roots: list[Path],
    inspector: ImageInspector,
    used_ids: set[str],
    source_overrides: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Clean/convert one source record into a canonical output row or raise DropRow."""
    if not isinstance(record, Mapping):
        raise DropRow("invalid_record")
    if has_review_blocker(record):
        raise DropRow("review_not_approved")
    if _looks_like_osworld_raw(record):
        override = _effective_domain_override(
            source_ctx.spec_domain, source_overrides, source_label, source_path, record
        )
        return _convert_osworld_raw(
            record,
            source_ctx=source_ctx,
            split=split,
            source_label=source_label,
            source_path=source_path,
            source_file=source_file,
            roots=roots,
            inspector=inspector,
            used_ids=used_ids,
            domain_override=override,
            row_index=source_ctx.row_index,
        )

    target = record.get("target") if isinstance(record.get("target"), Mapping) else {}
    override = _effective_domain_override(
        source_ctx.spec_domain, source_overrides, source_label, source_path, record
    )
    task, instruction = _extract_task_text(record, target)
    history = _extract_history(record)

    raw_actions, target_kind, chunk_kind = _extract_actions_and_kind(record, target)

    image_ref = None
    for key in ("image", "image_path"):
        if record.get(key):
            image_ref = record.get(key)
            break
    if image_ref is None and target.get("image"):
        image_ref = target.get("image")
    image_path, actual_size, image_sha = _resolve_existing_image(
        image_ref, roots=roots, source_file=source_file, inspector=inspector, what="image"
    )

    raw_prev = None
    for key in ("prev_image", "prev_image_path"):
        if record.get(key):
            raw_prev = record.get(key)
            break
    if raw_prev is None and target.get("prev_image"):
        raw_prev = target.get("prev_image")
    prev_image_path: str | None = None
    prev_sha: str | None = None
    if raw_prev:
        prev_path, _, prev_sha = _resolve_existing_image(
            raw_prev, roots=roots, source_file=source_file, inspector=inspector, what="prev_image"
        )
        if prev_path == image_path or prev_sha == image_sha:
            raise DropRow("prev_image_equals_image")
        prev_image_path = prev_path

    raw_screen_size = record.get("screen_size")
    if raw_screen_size is None:
        raw_screen_size = target.get("screen_size")
    if raw_screen_size is None:
        screen_size = list(actual_size)
    else:
        parsed_size = _parse_screen_size(raw_screen_size)
        if parsed_size is None or parsed_size != actual_size:
            raise DropRow(
                "screen_size_mismatch", f"{raw_screen_size!r} != {actual_size!r}"
            )
        screen_size = list(parsed_size)
    width, height = int(screen_size[0]), int(screen_size[1])

    coord_space_raw = record.get("coord_space")
    if coord_space_raw is None:
        coord_space_raw = target.get("coord_space")
    if source_ctx.kind == "video_dataset":
        is_norm = True
    else:
        is_norm = str(coord_space_raw).strip().lower() == COORD_SPACE if coord_space_raw is not None else False

    converted_actions: list[dict[str, Any]] = []
    for raw_action in raw_actions:
        if is_norm:
            if not isinstance(raw_action, Mapping):
                raise DropRow("invalid_action", "action must be a JSON object")
            try:
                converted = validate_v3_action(dict(raw_action))
            except (ActionError, ProtocolError, ValueError, TypeError) as exc:
                raise DropRow(_classify_action_error(exc), str(exc)) from exc
        else:
            converted = _convert_pixel_action(raw_action, width, height)
        converted_actions.append(converted)

    confidence = _extract_confidence(record, target)
    reward = _extract_reward(record)
    source_id = str(record.get("id")) if record.get("id") is not None and str(record.get("id")) else f"{source_label}-row{source_ctx.row_index}"
    task_id = str(record.get("task_id")) if record.get("task_id") is not None else source_id
    episode_id = record.get("episode_id")
    if episode_id is None:
        episode_id = record.get("episode")
    meta_source = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    if episode_id is None:
        episode_id = meta_source.get("episode_id")
    platform = str(record.get("platform") or meta_source.get("platform") or "unknown")
    lang = str(record.get("lang") or meta_source.get("lang") or "en")
    source_dataset = str(
        record.get("source_dataset")
        or record.get("source")
        or meta_source.get("source_dataset")
        or meta_source.get("source")
        or meta_source.get("source_video")
        or source_label
    )
    domain = classify_domain(
        record,
        converted_actions,
        override=override,
        kind=source_ctx.kind,
    )
    thought_raw = target.get("thought")
    message_raw = target.get("message")
    thought = str(thought_raw) if thought_raw is not None else ""
    message = str(message_raw) if message_raw is not None else ""
    extra_meta = {"source_row_index": source_ctx.row_index}
    return _build_canonical_row(
        record=record,
        source_ctx=source_ctx,
        split=split,
        source_label=source_label,
        source_path=source_path,
        source_file=source_file,
        roots=roots,
        inspector=inspector,
        used_ids=used_ids,
        domain_override=override,
        source_kind=source_ctx.kind,
        image_ref=image_ref,
        prev_ref=raw_prev,
        task=task,
        instruction=instruction,
        history=history,
        actions=converted_actions,
        target_kind=target_kind,
        chunk_kind=chunk_kind,
        confidence=confidence,
        reward=reward,
        source_id=source_id,
        task_id=task_id,
        episode_id=str(episode_id) if episode_id is not None else None,
        platform=platform,
        lang=lang,
        source_dataset=source_dataset,
        screen_size=screen_size,
        image_path=image_path,
        image_sha=image_sha,
        prev_image_path=prev_image_path,
        prev_image_sha=prev_sha,
        domain=domain,
        extra_meta=extra_meta,
        thought=thought,
        message=message,
    )


# ---------------------------------------------------------------------------
# Deduplication / conflict resolution
# ---------------------------------------------------------------------------


def _row_actions(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    target = row.get("target") or {}
    if row.get("target_kind") == "chunk":
        return list(target.get("actions") or [])
    action = target.get("action")
    return [action] if isinstance(action, Mapping) else []


def _row_image_sha(
    row: Mapping[str, Any], inspector: ImageInspector | None = None, *, field: str = "image"
) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    sha = meta.get(f"{field}_sha256")
    if isinstance(sha, str) and sha:
        return sha
    path = row.get(field)
    if path and Path(str(path)).is_file():
        if inspector is not None:
            _, digest, _ = inspector.inspect(Path(str(path)))
            if digest:
                return digest
        return hashlib.sha256(Path(str(path)).read_bytes()).hexdigest()
    return str(path or "")


def _observation_key(row: Mapping[str, Any], inspector: ImageInspector | None) -> tuple[Any, ...]:
    return (
        _row_image_sha(row, inspector),
        _row_image_sha(row, inspector, field="prev_image") if row.get("prev_image") else None,
        normalize_task_text(row.get("task") or row.get("instruction") or ""),
        tuple(row.get("history") or []),
    )


def effective_dedup_key(row: Mapping[str, Any], inspector: ImageInspector | None = None) -> tuple[Any, ...]:
    """Use both observed frame hashes, normalized task and history for singles.

    Chunk/other output modes add ``(target_kind, chunk_len, chunk_kind)`` so
    intentional single + chunk variants from the same observation are preserved
    while same-mode conflicts collapse to one winner.
    """
    observation = _observation_key(row, inspector)
    target_kind = str(row.get("target_kind") or "single")
    if target_kind == "single":
        return observation
    return (
        *observation,
        target_kind,
        int(row.get("chunk_len") or len(_row_actions(row))),
        str(row.get("chunk_kind") or "next_actions"),
    )


def _action_signature(actions: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(
        json.dumps(dict(action), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for action in actions
    )


def _dedup_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    confidence = (row.get("target") or {}).get("confidence")
    has_conf = 1 if confidence is not None else 0
    conf_rank = float(confidence) if confidence is not None else -1.0
    reward = float(row.get("reward", 1.0) or 0.0)
    priority = float(meta.get("source_priority", 0.0) or 0.0)
    return (has_conf, conf_rank, reward, priority, str(row.get("id") or ""))


def deduplicate_rows(
    rows: Sequence[dict[str, Any]],
    *,
    inspector: ImageInspector | None = None,
    max_samples: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate valid canonical train rows, resolving same-input conflicts."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    order: list[tuple[Any, ...]] = []
    for row in rows:
        key = effective_dedup_key(row, inspector)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)

    kept: list[dict[str, Any]] = []
    duplicates_dropped = 0
    conflicts_resolved = 0
    conflict_samples: list[dict[str, Any]] = []
    for key in order:
        group = groups[key]
        if len(group) == 1:
            kept.append(group[0])
            continue
        winner = max(group, key=_dedup_sort_key)
        kept.append(winner)
        winner_sig = _action_signature(_row_actions(winner))
        dropped_ids: list[str] = []
        for candidate in group:
            if candidate is winner:
                continue
            dropped_ids.append(str(candidate.get("id") or ""))
            if _action_signature(_row_actions(candidate)) == winner_sig:
                duplicates_dropped += 1
            else:
                conflicts_resolved += 1
        if len(conflict_samples) < max_samples:
            conflict_samples.append(
                {
                    "image_sha256": key[0],
                    "prev_image_sha256": key[1],
                    "task": normalize_task_text(winner.get("task")),
                    "history": list(winner.get("history") or []),
                    "target_kind": winner.get("target_kind"),
                    "chunk_len": winner.get("chunk_len"),
                    "chunk_kind": winner.get("chunk_kind"),
                    "kept_id": winner.get("id"),
                    "dropped_ids": dropped_ids,
                    "kept_actions": _row_actions(winner),
                    "dropped_action_types": [
                        [str(a.get("type")) for a in _row_actions(c)]
                        for c in group
                        if c is not winner
                    ],
                }
            )
    stats = {
        "raw": len(rows),
        "kept": len(kept),
        "duplicates_dropped": duplicates_dropped,
        "conflicts_resolved": conflicts_resolved,
        "conflict_samples": conflict_samples,
    }
    return kept, stats


# ---------------------------------------------------------------------------
# MTP chunk alignment from runs of single-step rows
# ---------------------------------------------------------------------------


def _row_step(row: Mapping[str, Any]) -> float | None:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    return _to_number(meta.get("step"))


def _row_timestamp(row: Mapping[str, Any]) -> float | None:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    value = _to_number(meta.get("timestamp_s"))
    if value is None:
        value = _to_number(meta.get("obs_timestamp_s"))
    return value


def _row_obs_frame(row: Mapping[str, Any]) -> float | None:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    value = _to_number(meta.get("obs_frame_index"))
    if value is None:
        value = _to_number(meta.get("frame_index"))
    return value


def _single_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    step = _row_step(row)
    timestamp = _row_timestamp(row)
    frame = _row_obs_frame(row)
    source_index = _to_number(meta.get("source_row_index"))
    source_index_val = source_index if source_index is not None else 0.0
    if step is not None:
        return (
            0,
            step,
            timestamp if timestamp is not None else 0.0,
            frame if frame is not None else 0.0,
            source_index_val,
        )
    if timestamp is not None or frame is not None:
        return (
            1,
            timestamp if timestamp is not None else 0.0,
            frame if frame is not None else 0.0,
            source_index_val,
        )
    return (2, source_index_val)


def _causal_present(row: Mapping[str, Any]) -> bool:
    return _row_timestamp(row) is not None or _row_obs_frame(row) is not None


def _blocked_between(
    prev: Mapping[str, Any],
    cur: Mapping[str, Any],
    markers: Sequence[Mapping[str, Any]] | None,
) -> bool:
    """Return True when a filtered-out row lies causally between prev and cur."""
    if not markers:
        return False
    prev_step, cur_step = _row_step(prev), _row_step(cur)
    prev_ts, cur_ts = _row_timestamp(prev), _row_timestamp(cur)
    prev_frame, cur_frame = _row_obs_frame(prev), _row_obs_frame(cur)
    for marker in markers:
        m_step = _to_number(marker.get("step"))
        m_ts = _to_number(marker.get("timestamp_s"))
        m_frame = _to_number(marker.get("obs_frame_index"))
        if (
            prev_step is not None
            and cur_step is not None
            and m_step is not None
            and prev_step < m_step < cur_step
        ):
            return True
        if (
            prev_ts is not None
            and cur_ts is not None
            and m_ts is not None
            and prev_ts < m_ts < cur_ts
        ):
            return True
        if (
            prev_frame is not None
            and cur_frame is not None
            and m_frame is not None
            and prev_frame < m_frame < cur_frame
        ):
            return True
    return False


def _can_chain(
    run: list[dict[str, Any]],
    cur: dict[str, Any],
    inspector: ImageInspector | None = None,
    blocked_gaps: Mapping[tuple[Any, ...], Sequence[Mapping[str, Any]]] | None = None,
) -> bool:
    if not run:
        return False
    prev = run[-1]
    prev_meta, cur_meta = prev.get("meta") or {}, cur.get("meta") or {}
    if (_row_actions(prev) or [{}])[0].get("type") in TERMINAL_ACTION_TYPES:
        return False
    if any(m.get("source_type") == "video_dataset" or m.get("source_video") for m in (prev_meta, cur_meta)):
        if prev_meta.get("source_video") != cur_meta.get("source_video"):
            return False
        logged = any(m.get("media_kind") == "video" for m in (prev_meta, cur_meta))
        if not can_chain_video(PipelineConfig, prev, cur, logged_events=logged):
            return False
    prev_sha = _row_image_sha(prev, inspector)
    cur_sha = _row_image_sha(cur, inspector)
    if not prev_sha or not cur_sha or prev_sha == cur_sha:
        return False
    if any(_row_image_sha(item, inspector) == cur_sha for item in run):
        return False
    if blocked_gaps:
        markers = blocked_gaps.get(_filter_gap_key(prev)) or blocked_gaps.get(_filter_gap_key(cur))
        if _blocked_between(prev, cur, markers):
            return False
    step_prev, step_cur = _row_step(prev), _row_step(cur)
    prev_causal = _causal_present(prev)
    cur_causal = _causal_present(cur)
    if prev_causal or cur_causal:
        if not (prev_causal and cur_causal):
            return False
        ts_prev, ts_cur = _row_timestamp(prev), _row_timestamp(cur)
        if ts_prev is not None or ts_cur is not None:
            if ts_prev is None or ts_cur is None or not (ts_cur > ts_prev):
                return False
        frame_prev, frame_cur = _row_obs_frame(prev), _row_obs_frame(cur)
        if frame_prev is not None or frame_cur is not None:
            if frame_prev is None or frame_cur is None or not (frame_cur > frame_prev):
                return False
        if step_prev is not None or step_cur is not None:
            if step_prev is None or step_cur is None:
                return False
            if abs((step_cur - step_prev) - 1.0) >= 1e-9:
                return False
        return True
    if step_prev is None or step_cur is None:
        return False
    return abs((step_cur - step_prev) - 1.0) < 1e-9


def _chunk_signature(row: Mapping[str, Any], inspector: ImageInspector | None = None) -> tuple[Any, ...]:
    return (*_observation_key(row, inspector), _action_signature(_row_actions(row)))


def generate_mtp_chunks(
    rows: Sequence[dict[str, Any]],
    *,
    inspector: ImageInspector | None = None,
    used_ids: set[str] | None = None,
    blocked_gaps: Mapping[tuple[Any, ...], Sequence[Mapping[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate non-overlapping 3-action (+ short terminal remainder) chunks from singles."""
    used_ids = used_ids if used_ids is not None else set()
    existing_chunk_signatures: set[tuple[Any, ...]] = set()
    for row in rows:
        if row.get("target_kind") == "chunk":
            existing_chunk_signatures.add(_chunk_signature(row, inspector))

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    group_order: list[tuple[Any, ...]] = []
    for row in rows:
        if row.get("target_kind") != "single":
            continue
        meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
        if meta.get("chunk_policy_applied"):
            continue
        key = (
            meta.get("source_label"),
            row.get("task_id"),
            row.get("episode_id"),
        )
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append(row)

    generated: list[dict[str, Any]] = []
    stats = {
        "runs": 0,
        "generated_chunks": 0,
        "generated_by_len": Counter(),
        "skipped_existing_signature": 0,
        "skipped_existing_key": 0,
        "skipped_roundtrip": 0,
        "generated_ids": [],
    }
    chunk_counters: dict[tuple[Any, ...], int] = defaultdict(int)
    existing_keys = {effective_dedup_key(row, inspector) for row in rows}

    for key in group_order:
        ordered = sorted(groups[key], key=_single_sort_key)
        runs: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for row in ordered:
            if not current:
                current = [row]
                continue
            if _can_chain(current, row, inspector, blocked_gaps):
                current.append(row)
            else:
                runs.append(current)
                current = [row]
        if current:
            runs.append(current)

        for run in runs:
            stats["runs"] += 1
            for start in range(0, len(run), 3):
                group = run[start:start + 3]
                if not group:
                    continue
                if len(group) == 1:
                    action_type = (_row_actions(group[0]) or [{}])[0].get("type")
                    if action_type not in TERMINAL_ACTION_TYPES:
                        continue
                    chunk_kind = "short_terminal"
                elif len(group) == 2:
                    chunk_kind = "short_terminal"
                else:
                    chunk_kind = "next_actions"
                first = group[0]
                actions = [copy.deepcopy(_row_actions(item)[0]) for item in group]
                observation = _observation_key(first, inspector)
                signature = (*observation, _action_signature(actions))
                if signature in existing_chunk_signatures:
                    stats["skipped_existing_signature"] += 1
                    continue
                key_tuple = (
                    *observation,
                    "chunk",
                    len(actions),
                    chunk_kind,
                )
                if key_tuple in existing_keys:
                    stats["skipped_existing_key"] += 1
                    continue
                confidences = [(item.get("target") or {}).get("confidence") for item in group]
                # Only a one-step terminal window describes the same outcome.
                confidence = confidences[0] if len(group) == 1 else None
                reward = min(float(item.get("reward", 1.0)) for item in group)
                chunk_counters[key] += 1
                chunk_index = chunk_counters[key]
                meta_first = first.get("meta") if isinstance(first.get("meta"), Mapping) else {}
                source_label = str(meta_first.get("source_label") or "source")
                task_id = str(first.get("task_id") or "")
                base_id = f"v2:{source_label}:{task_id}-c{chunk_index:04d}"
                chunk_id = _make_unique_id(base_id, used_ids)
                source_id = str(first.get("source_id"))
                first_meta = copy.deepcopy(dict(meta_first))
                if len(group) > 1:
                    for key_name in (*OUTCOME_KEYS, *SOURCE_KEYS, "confidence"):
                        first_meta.pop(key_name, None)
                    if all(conf is not None for conf in confidences):
                        first_meta["min_step_confidence"] = min(float(c) for c in confidences)
                else:
                    for key_name in (*OUTCOME_KEYS, *SOURCE_KEYS):
                        for part in (first, first["target"]):
                            if part.get(key_name) is not None:
                                first_meta.setdefault(key_name, part[key_name])
                first_meta.update(
                    {
                        "generated_chunk": True,
                        "chunk_origin": "mtp_from_singles",
                        "source_single_ids": [item.get("id") for item in group],
                        "steps": [(item.get("meta") or {}).get("step") for item in group],
                        "obs_images": [item.get("image") for item in group],
                    }
                )
                task_keys = {key for item in group for key in source_task_hashes(item)}
                if task_keys:
                    first_meta["source_task_hashes"] = sorted(task_keys)
                timestamps = [_row_timestamp(item) for item in group]
                if all(ts is not None for ts in timestamps):
                    first_meta["timestamps_s"] = timestamps
                frames = [_row_obs_frame(item) for item in group]
                if all(frame is not None for frame in frames):
                    first_meta["frame_indices"] = [int(frame) for frame in frames]
                thought = str((first.get("target") or {}).get("thought") or "")
                message = str((first.get("target") or {}).get("message") or "")
                try:
                    payload = build_compact_and_tokens(actions, confidence)
                    target: dict[str, Any] = {
                        "thought": thought,
                        "message": message,
                        "actions": payload["actions"],
                        "compact": payload["compact"],
                        "confidence": confidence,
                        "coord_space": COORD_SPACE,
                    }
                    structured: dict[str, Any] = {
                        "instruction": first.get("instruction"),
                        "thought": thought,
                        "message": message,
                        "actions": payload["actions"],
                        "compact": payload["compact"],
                        "confidence": confidence,
                        "coord_space": COORD_SPACE,
                    }
                    row: dict[str, Any] = {
                        "id": chunk_id,
                        "task_id": first.get("task_id"),
                        "episode_id": first.get("episode_id"),
                        "split": first.get("split", "train"),
                        "domain": first.get("domain"),
                        "source_dataset": first.get("source_dataset"),
                        "source_id": source_id,
                        "task": first.get("task"),
                        "instruction": first.get("instruction"),
                        "platform": first.get("platform"),
                        "lang": first.get("lang"),
                        "image": first.get("image"),
                        "prev_image": first.get("prev_image"),
                        "history": list(first.get("history") or []),
                        "screen_size": list(first.get("screen_size") or [0, 0])[:2],
                        "coord_space": COORD_SPACE,
                        "target_kind": "chunk",
                        "chunk_len": len(payload["actions"]),
                        "chunk_kind": chunk_kind,
                        "target": target,
                        "target_structured": structured,
                        "compact_v2": payload["compact_v2"],
                        "action_tokens": payload["action_tokens"],
                        "confidence": confidence,
                        "reward": reward,
                        "is_positive": True,
                        "quality": min(float(item.get("quality", 1.0)) for item in group),
                        "rlcd_negatives": [],
                        "meta": first_meta,
                    }
                    if any(fmt != "dsl" for fmt in payload["formats"]):
                        first_meta["compact_line_formats"] = payload["formats"]
                    validate_roundtrips(row)
                except Exception:  # noqa: BLE001 - skip invalid generated chunk
                    stats["skipped_roundtrip"] += 1
                    continue
                generated.append(row)
                existing_chunk_signatures.add(signature)
                existing_keys.add(key_tuple)
                stats["generated_chunks"] += 1
                stats["generated_by_len"][len(actions)] += 1
                stats["generated_ids"].append(chunk_id)

    stats["generated_by_len"] = dict(sorted(stats["generated_by_len"].items()))
    return generated, stats


# ---------------------------------------------------------------------------
# Mixture sampling
# ---------------------------------------------------------------------------


def _sample_mixture_rows(
    rows_by_domain: Mapping[str, list[dict[str, Any]]],
    allocations: Mapping[str, int],
    *,
    seed: int,
    max_upsample_factor: float = 2.0,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Deterministic per-domain sampling with without-replacement then with-replacement."""
    sampled_by_domain: dict[str, list[dict[str, Any]]] = {}
    taken_ids = {str(row.get("id")) for rows in rows_by_domain.values() for row in rows}
    details: dict[str, dict[str, Any]] = {}
    for domain in DOMAINS:
        available = list(rows_by_domain.get(domain, []))
        target_count = int(allocations.get(domain, 0))
        details[domain] = {
            "available_unique": len(available),
            "unique_available": len(available),
            "available": len(available),
            "target_count": target_count,
            "sampled_count": 0,
            "sampled": 0,
            "unique_sampled_count": 0,
            "unique_sampled": 0,
            "upsampled_count": 0,
            "duplicate_copies": 0,
            "downsampled_count": 0,
            "reuse_rate": 0.0,
            "repeated_row_share": 0.0,
            "max_upsample_factor": float(max_upsample_factor),
        }
        if target_count <= 0 or not available:
            sampled_by_domain[domain] = []
            continue
        rng = random.Random(f"{seed}:{domain}")
        if target_count <= len(available):
            indices = rng.sample(range(len(available)), target_count)
            indices.sort()
            chosen = [copy.deepcopy(available[index]) for index in indices]
            unique_sampled = len(chosen)
            duplicate_copies = 0
            details[domain]["downsampled_count"] = len(available) - target_count
        else:
            chosen = [copy.deepcopy(row) for row in available]
            extra = target_count - len(available)
            copy_counts: dict[str, int] = defaultdict(int)
            for _ in range(extra):
                origin = available[rng.randrange(len(available))]
                base_id = str(origin.get("id"))
                copy_counts[base_id] += 1
                suffix = copy_counts[base_id]
                candidate = f"{base_id}:r{suffix}"
                while candidate in taken_ids:
                    suffix += 1
                    candidate = f"{base_id}:r{suffix}"
                taken_ids.add(candidate)
                duplicated = copy.deepcopy(origin)
                duplicated["id"] = candidate
                meta = duplicated.get("meta")
                if not isinstance(meta, dict):
                    meta = {}
                    duplicated["meta"] = meta
                meta["upsampled"] = True
                meta["repeat_of"] = base_id
                meta["repeat_index"] = suffix
                meta["sample_index"] = len(chosen)
                meta["sample_copy"] = suffix
                chosen.append(duplicated)
                details[domain]["upsampled_count"] += 1
            unique_sampled = len(available)
            duplicate_copies = extra
        sampled_by_domain[domain] = chosen
        details[domain]["sampled_count"] = len(chosen)
        details[domain]["sampled"] = len(chosen)
        details[domain]["unique_sampled_count"] = unique_sampled
        details[domain]["unique_sampled"] = unique_sampled
        details[domain]["duplicate_copies"] = duplicate_copies
        details[domain]["reuse_rate"] = (
            float(len(chosen)) / float(len(available)) if available else 0.0
        )
        details[domain]["repeated_row_share"] = (
            float(duplicate_copies) / float(len(chosen)) if chosen else 0.0
        )
    combined: list[dict[str, Any]] = []
    for domain in DOMAINS:
        combined.extend(sampled_by_domain.get(domain, []))
    return combined, details


def _chunk_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    target_kind_counts: Counter[str] = Counter()
    chunk_len_counts: Counter[int] = Counter()
    chunk_kind_counts: Counter[str] = Counter()
    action_count = 0
    for row in rows:
        kind = str(row.get("target_kind") or "single")
        target_kind_counts[kind] += 1
        target = row.get("target") if isinstance(row.get("target"), Mapping) else {}
        if kind == "chunk":
            actions = target.get("actions") if isinstance(target.get("actions"), list) else []
            length = int(row.get("chunk_len") or len(actions))
            chunk_len_counts[length] += 1
            chunk_kind_counts[str(row.get("chunk_kind") or "next_actions")] += 1
            action_count += len(actions)
        else:
            chunk_len_counts[1] += 1
            chunk_kind_counts[str(row.get("chunk_kind") or "single")] += 1
            action_count += 1
    total = len(rows)
    chunk_rows = sum(1 for row in rows if row.get("target_kind") == "chunk")
    three_action_rows = chunk_len_counts.get(3, 0)
    return {
        "total_rows": total,
        "target_kind_counts": {
            "single": target_kind_counts.get("single", 0),
            "chunk": target_kind_counts.get("chunk", 0),
        },
        "chunk_len_counts": {
            str(length): count for length, count in sorted(chunk_len_counts.items())
        },
        "chunk_kind_counts": dict(sorted(chunk_kind_counts.items())),
        "single_rows": total - chunk_rows,
        "chunk_rows": chunk_rows,
        "chunk_share": (chunk_rows / total) if total else 0.0,
        "three_action_rows": three_action_rows,
        "three_action_share": (three_action_rows / total) if total else 0.0,
        "three_action_share_of_chunks": (three_action_rows / chunk_rows) if chunk_rows else 0.0,
        "total_actions": action_count,
    }


# ---------------------------------------------------------------------------
# RLCD-lite synthetic hard negatives
# ---------------------------------------------------------------------------


def _make_coord_offset(action: Mapping[str, Any], rng: random.Random) -> dict[str, Any] | None:
    if "x" not in action or "y" not in action:
        return None
    try:
        x = int(action["x"])
        y = int(action["y"])
    except (TypeError, ValueError):
        return None
    new = copy.deepcopy(dict(action))
    mag_x = rng.randint(20, 80)
    mag_y = rng.randint(20, 80)
    sign_x = rng.choice((-1, 1))
    sign_y = rng.choice((-1, 1))
    candidates = [
        (max(0, min(1000, x + sign_x * mag_x)), max(0, min(1000, y + sign_y * mag_y))),
        (max(0, min(1000, x - sign_x * mag_x)), max(0, min(1000, y - sign_y * mag_y))),
        (max(0, min(1000, x + mag_x)), y),
        (max(0, min(1000, x - mag_x)), y),
        (x, max(0, min(1000, y + mag_y))),
        (x, max(0, min(1000, y - mag_y))),
    ]
    for nx, ny in candidates:
        if nx != x or ny != y:
            new["x"] = nx
            new["y"] = ny
            try:
                validated = validate_v3_action(new)
            except Exception:
                continue
            if validated != dict(action):
                return validated
    return None


def _make_out_of_range_action(action: Mapping[str, Any], rng: random.Random) -> dict[str, Any] | None:
    raw = copy.deepcopy(dict(action))
    atype = raw.get("type")
    if "x" in raw or "y" in raw:
        field_name = "x" if "x" in raw else "y"
        if "x" in raw and "y" in raw:
            field_name = rng.choice(("x", "y"))
        value = rng.choice((-20, 1020))
        raw[field_name] = value
        if _is_invalid_action(raw):
            return raw
        return None
    if atype == "scroll" and "amount" in raw:
        raw["amount"] = rng.choice((51, -51))
        if _is_invalid_action(raw):
            return raw
        return None
    if atype == "move" and ("dx" in raw or "dy" in raw):
        if "dx" in raw:
            raw["dx"] = 2000
        else:
            raw["dy"] = 2000
        if _is_invalid_action(raw):
            return raw
        return None
    if isinstance(raw.get("points"), list) and raw["points"]:
        try:
            mutated = copy.deepcopy(raw)
            mutated["points"][0][0] = 1020
            if _is_invalid_action(mutated):
                return mutated
        except Exception:
            pass
    return None


def _candidates_wrong_action_type(action: Mapping[str, Any]) -> list[dict[str, Any]]:
    t = action.get("type")
    label = action.get("label")
    candidates: list[dict[str, Any]] = []

    def add(candidate: dict[str, Any], *, preserve_label: bool = False) -> None:
        if preserve_label and label is not None:
            candidate["label"] = label
        candidates.append(candidate)

    if t == "click":
        add({"type": "right_click", "x": action["x"], "y": action["y"]}, preserve_label=True)
        add({"type": "double_click", "x": action["x"], "y": action["y"]}, preserve_label=True)
    elif t in {"right_click", "double_click", "middle_click"}:
        add({"type": "click", "x": action["x"], "y": action["y"]}, preserve_label=True)
        add({"type": "double_click" if t != "double_click" else "right_click", "x": action["x"], "y": action["y"]}, preserve_label=True)
    elif t == "type":
        add({"type": "key", "keys": "ctrl+c"})
    elif t in {"key", "key_down", "key_up"}:
        keys = str(action.get("keys") or "ctrl+c")
        add({"type": "type", "text": keys})
    elif t == "scroll":
        if action.get("amount") is not None:
            mutated = copy.deepcopy(dict(action))
            mutated["amount"] = -int(action["amount"])
            add(mutated)
        if action.get("dx") is not None or action.get("dy") is not None:
            mutated = copy.deepcopy(dict(action))
            mutated["dx"] = -int(action.get("dx") or 0)
            mutated["dy"] = -int(action.get("dy") or 0)
            add(mutated)
    elif t == "drag":
        candidate: dict[str, Any] = {"type": "move", "x": action["x"], "y": action["y"]}
        if action.get("speed") is not None:
            candidate["speed"] = action["speed"]
        add(candidate)
        add({"type": "click", "x": action["x"], "y": action["y"]}, preserve_label=True)
    elif t == "move":
        if "x" in action and "y" in action:
            add({"type": "click", "x": action["x"], "y": action["y"]})
    elif t == "open_app":
        add({"type": "type", "text": action["text"]})
    elif t in {"done", "ask"}:
        candidate = {"type": "noop"}
        if action.get("text") is not None:
            candidate["text"] = action["text"]
        add(candidate)
    elif t == "noop":
        add({"type": "wait", "duration_ms": 100})
    if t != "noop":
        add({"type": "noop", "text": "wrong action"})
    else:
        add({"type": "wait", "duration_ms": 100})
    return candidates


def _make_wrong_action_type(action: Mapping[str, Any], rng: random.Random) -> dict[str, Any] | None:
    for candidate in _candidates_wrong_action_type(action):
        try:
            validated = validate_v3_action(candidate)
        except Exception:
            continue
        if validated != dict(action):
            return validated
    return None


def _clamp_norm(value: int) -> int:
    return max(0, min(1000, int(value)))


def _make_wrong_element(action: Mapping[str, Any], rng: random.Random) -> dict[str, Any] | None:
    t = action.get("type")
    new = copy.deepcopy(dict(action))
    changed = False
    if t in {"click", "double_click", "right_click", "middle_click", "move"} and "x" in new and "y" in new:
        x, y = int(new["x"]), int(new["y"])
        nx = _clamp_norm(x + 250 if x <= 750 else x - 250)
        ny = _clamp_norm(y - 250 if y >= 250 else y + 250)
        if (nx, ny) == (x, y):
            nx, ny = _clamp_norm(1000 - x), _clamp_norm(1000 - y)
        if (nx, ny) != (x, y):
            new["x"], new["y"] = nx, ny
            changed = True
    elif t == "drag":
        for key in ("x", "to_x"):
            value = int(new[key])
            shifted = _clamp_norm(value + 250 if value <= 750 else value - 250)
            if shifted == value:
                shifted = _clamp_norm(1000 - value)
            new[key] = shifted
        for key in ("y", "to_y"):
            value = int(new[key])
            shifted = _clamp_norm(value - 250 if value >= 250 else value + 250)
            if shifted == value:
                shifted = _clamp_norm(1000 - value)
            new[key] = shifted
        changed = new != dict(action)
    if not changed:
        if t == "type":
            old = str(new.get("text") or "")
            new_text = (old + "?")[:16384] if len(old) < 16384 else (old[:-1] + "?")
            if new_text != old:
                new["text"] = new_text
                changed = True
        elif t in {"key", "key_down", "key_up"}:
            old = str(new.get("keys") or "")
            if t == "key_up" and not old:
                new["keys"] = "ctrl+v"
            else:
                new["keys"] = "ctrl+v" if old != "ctrl+v" else "ctrl+c"
            changed = True
        elif t == "open_app":
            old = str(new.get("text") or "")
            new["text"] = ((old + " (wrong)")[:500] or "wrong app")
            changed = True
        elif t in {"ask", "done", "noop"}:
            old = str(new.get("text") or "")
            new_text = (old + " (wrong)") if old else "wrong"
            new["text"] = new_text
            changed = True
        elif t == "annotate":
            shape = new.get("shape")
            old = new.get("text")
            if shape in {"text", "label"} or old is not None:
                old_text = str(old or "")
                new_text = (old_text + " (wrong)") if old_text else "wrong"
                new_text = new_text[:500]
                new["text"] = new_text
                changed = new != dict(action)
        elif t == "ink" and new.get("tool") == "text1":
            old = str(new.get("text") or "")
            new["text"] = ((old + " (wrong)") if old else "wrong")[:500]
            changed = new != dict(action)
        elif "label" in new:
            old = str(new.get("label") or "")
            new["label"] = ((old + " (wrong)") if old else "wrong element")[:200]
            changed = new != dict(action)
    if not changed:
        return None
    try:
        validated = validate_v3_action(new)
    except Exception:
        return None
    if validated == dict(action):
        return None
    return validated


def _ensure_valid_negative_payload(
    new_actions: list[dict[str, Any]],
    original_actions: list[dict[str, Any]],
) -> dict[str, Any] | None:
    try:
        validated = [validate_v3_action(dict(action)) for action in new_actions]
    except Exception:
        return None
    if validated == original_actions:
        return None
    try:
        payload = build_compact_and_tokens(validated, None)
        _validate_compact_plain(payload["actions"], payload["compact_v2"])
        if decode_action_tokens(payload["action_tokens"]) != payload["actions"]:
            return None
    except Exception:
        return None
    return payload


def _invalid_compact_line(action: Mapping[str, Any]) -> str:
    try:
        return encode_action_compact_v2(dict(action))
    except Exception:
        try:
            atype = str(action.get("type") or "click")
            if "x" in action and "y" in action:
                return f"{atype} {int(action['x'])} {int(action['y'])}"
            if atype == "scroll" and "amount" in action:
                return f"scroll {int(action['amount'])}"
            if atype == "move" and "dx" in action and "dy" in action:
                return f"move {int(action['dx']):+d} {int(action['dy']):+d}"
        except Exception:
            pass
        return json.dumps(dict(action), ensure_ascii=False, separators=(",", ":"))


def build_negative(
    row: Mapping[str, Any],
    requested_type: str,
    rng: random.Random,
) -> tuple[dict[str, Any], bool] | None:
    """Build one synthetic RLCD negative; returns ``(negative, was_fallback)``."""
    target = row.get("target") or {}
    is_chunk = row.get("target_kind") == "chunk"
    original_actions = (
        [copy.deepcopy(a) for a in target.get("actions") or []]
        if is_chunk
        else [copy.deepcopy(target.get("action"))]
    )
    original_valid = [validate_v3_action(a) for a in original_actions]
    type_order = [
        RLCD_NEG_TYPES[(RLCD_NEG_TYPES.index(requested_type) + offset) % len(RLCD_NEG_TYPES)]
        for offset in range(len(RLCD_NEG_TYPES))
    ]
    action_indices = list(range(len(original_actions)))
    for attempt_type in type_order:
        for action_index in action_indices:
            original = original_actions[action_index]
            if attempt_type == "coord_offset":
                mutated = _make_coord_offset(original, rng)
                if mutated is None:
                    continue
                new_actions = copy.deepcopy(original_actions)
                new_actions[action_index] = mutated
                payload = _ensure_valid_negative_payload(new_actions, original_valid)
                if payload is None:
                    continue
                neg_type = attempt_type
                was_fallback = attempt_type != requested_type
                actions = payload["actions"]
                target_obj: dict[str, Any] = {
                    "confidence": None,
                    "coord_space": COORD_SPACE,
                }
                if is_chunk:
                    target_obj["actions"] = actions
                    raw_key_value = copy.deepcopy(actions)
                    raw_key = "raw_actions"
                else:
                    target_obj["action"] = actions[0]
                    raw_key_value = copy.deepcopy(actions[0])
                    raw_key = "raw_action"
                target_obj["compact"] = payload["compact_v2"]
                negative: dict[str, Any] = {
                    "neg_type": neg_type,
                    raw_key: raw_key_value,
                    "compact_v2": payload["compact_v2"],
                    "action_tokens": payload["action_tokens"],
                    "target": target_obj,
                    "reward": 0.0,
                    "is_positive": False,
                }
                return negative, was_fallback
            if attempt_type == "out_of_range":
                mutated = _make_out_of_range_action(original, rng)
                if mutated is None:
                    continue
                if not _is_invalid_action(mutated):
                    continue
                new_actions = copy.deepcopy(original_actions)
                new_actions[action_index] = mutated
                lines: list[str] = []
                for idx, item in enumerate(new_actions):
                    if idx == action_index:
                        lines.append(_invalid_compact_line(item))
                    else:
                        item_lines, _ = encode_compact_lines([item])
                        lines.extend(item_lines)
                compact_v2 = "\n".join(lines)
                target_obj = {
                    "confidence": None,
                    "coord_space": COORD_SPACE,
                }
                if is_chunk:
                    target_obj["actions"] = new_actions
                    raw_key_value = copy.deepcopy(new_actions)
                    raw_key = "raw_actions"
                else:
                    target_obj["action"] = new_actions[0]
                    raw_key_value = copy.deepcopy(new_actions[0])
                    raw_key = "raw_action"
                target_obj["compact"] = compact_v2
                negative = {
                    "neg_type": attempt_type,
                    raw_key: raw_key_value,
                    "compact_v2": compact_v2,
                    "action_tokens": None,
                    "target": target_obj,
                    "reward": 0.0,
                    "is_positive": False,
                }
                return negative, (attempt_type != requested_type)
            if attempt_type == "wrong_action_type":
                mutated = _make_wrong_action_type(original, rng)
                if mutated is None:
                    continue
                new_actions = copy.deepcopy(original_actions)
                new_actions[action_index] = mutated
                payload = _ensure_valid_negative_payload(new_actions, original_valid)
                if payload is None:
                    continue
                actions = payload["actions"]
                target_obj = {"confidence": None, "coord_space": COORD_SPACE}
                if is_chunk:
                    target_obj["actions"] = actions
                    raw_key_value = copy.deepcopy(actions)
                    raw_key = "raw_actions"
                else:
                    target_obj["action"] = actions[0]
                    raw_key_value = copy.deepcopy(actions[0])
                    raw_key = "raw_action"
                target_obj["compact"] = payload["compact_v2"]
                negative = {
                    "neg_type": attempt_type,
                    raw_key: raw_key_value,
                    "compact_v2": payload["compact_v2"],
                    "action_tokens": payload["action_tokens"],
                    "target": target_obj,
                    "reward": 0.0,
                    "is_positive": False,
                }
                return negative, (attempt_type != requested_type)
            if attempt_type == "wrong_element":
                mutated = _make_wrong_element(original, rng)
                if mutated is None:
                    continue
                new_actions = copy.deepcopy(original_actions)
                new_actions[action_index] = mutated
                payload = _ensure_valid_negative_payload(new_actions, original_valid)
                if payload is None:
                    continue
                actions = payload["actions"]
                target_obj = {"confidence": None, "coord_space": COORD_SPACE}
                if is_chunk:
                    target_obj["actions"] = actions
                    raw_key_value = copy.deepcopy(actions)
                    raw_key = "raw_actions"
                else:
                    target_obj["action"] = actions[0]
                    raw_key_value = copy.deepcopy(actions[0])
                    raw_key = "raw_action"
                target_obj["compact"] = payload["compact_v2"]
                negative = {
                    "neg_type": attempt_type,
                    raw_key: raw_key_value,
                    "compact_v2": payload["compact_v2"],
                    "action_tokens": payload["action_tokens"],
                    "target": target_obj,
                    "reward": 0.0,
                    "is_positive": False,
                }
                return negative, (attempt_type != requested_type)
    return None


def attach_rlcd_negatives(
    train_rows: list[dict[str, Any]],
    *,
    negatives_per_row: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach deterministic RLCD-lite hard negatives to every positive train row."""
    if negatives_per_row <= 0:
        for row in train_rows:
            row["rlcd_negatives"] = []
        return [], {
            "enabled": False,
            "negatives_per_row": 0,
            "rows_with_negatives": 0,
            "rows_without_negatives": len(train_rows),
            "total_negatives": 0,
            "by_type": {},
            "fallback_count": 0,
            "pairs_written": 0,
        }
    rng = random.Random(f"{seed}:rlcd")
    pairs: list[dict[str, Any]] = []
    by_type: Counter[str] = Counter()
    row_cursor = 0
    rows_with = 0
    fallback_count = 0
    for row in train_rows:
        actions = _row_actions(row)
        negatives: list[dict[str, Any]] = []
        if actions:
            for k in range(negatives_per_row):
                requested = RLCD_NEG_TYPES[(row_cursor + k) % len(RLCD_NEG_TYPES)]
                result = build_negative(row, requested, rng)
                if result is None:
                    continue
                negative, was_fallback = result
                negatives.append(negative)
                by_type[str(negative.get("neg_type"))] += 1
                if was_fallback:
                    fallback_count += 1
                pair = {
                    "pair_id": f"{row['id']}:neg{k + 1:02d}",
                    "positive_id": row["id"],
                    "image": row["image"],
                    "task": row["task"],
                    "n_actions": len(actions),
                    "positive": {
                        "target": row["target"],
                        "compact_v2": row["compact_v2"],
                        "action_tokens": row["action_tokens"],
                        "reward": row["reward"],
                        "is_positive": True,
                    },
                    "negative": negative,
                }
                pairs.append(pair)
        row["rlcd_negatives"] = negatives
        if negatives:
            rows_with += 1
        row_cursor += negatives_per_row
    stats = {
        "enabled": True,
        "negatives_per_row": int(negatives_per_row),
        "rows_with_negatives": rows_with,
        "rows_without_negatives": len(train_rows) - rows_with,
        "total_negatives": sum(len(row.get("rlcd_negatives") or []) for row in train_rows),
        "by_type": dict(sorted(by_type.items())),
        "fallback_count": fallback_count,
        "pairs_written": len(pairs),
    }
    return pairs, stats


# ---------------------------------------------------------------------------
# Leak gate
# ---------------------------------------------------------------------------


def _audit_identity_view(row: Mapping[str, Any]) -> dict[str, Any]:
    view = dict(row)
    source_id = row.get("source_id")
    if isinstance(source_id, str) and source_id:
        view["id"] = source_id
    return view


def _make_eval_resolver(eval_set: EvalSet):
    roots = list(eval_set.roots)

    def resolve(row: Mapping[str, Any]) -> list[Path]:
        return resolve_row_images(row, roots=roots, source_file=eval_set.source_file)

    return resolve


def collect_eval_sets(options: MixOptions, legacy_roots: Sequence[Path]) -> list[EvalSet]:
    """Collect every frozen/held-out eval manifest before processing train rows."""
    eval_sets: list[EvalSet] = []
    for dir_arg in options.video_datasets:
        folder = Path(dir_arg)
        if not folder.is_dir():
            raise MixError(f"video dataset directory not found: {folder}")
        files = _source_paths_for_legacy_dir(folder)
        if not files:
            raise MixError(f"video dataset has no train.jsonl/eval.jsonl: {folder}")
        roots = [folder, *options.image_roots, *options.data_roots]
        eval_file = folder / "eval.jsonl"
        if eval_file.is_file():
            try:
                rows = load_json_records(eval_file)
                err = None
            except Exception as exc:  # noqa: BLE001 - fail closed in isolation report
                rows = []
                err = str(exc)
            eval_sets.append(
                EvalSet(
                    path_text=str(eval_file),
                    kind="video_eval",
                    raw_rows=rows,
                    roots=roots,
                    source_file=eval_file,
                    load_error=err,
                )
            )
    for spec in options.legacy_datasets:
        path_str, _ = parse_legacy_spec(spec)
        legacy_path = Path(path_str)
        if not legacy_path.exists():
            raise MixError(f"legacy dataset path not found: {legacy_path}")
        if legacy_path.is_dir():
            files = _source_paths_for_legacy_dir(legacy_path)
            if not files:
                raise MixError(
                    f"legacy dataset directory has no train.jsonl/eval.jsonl: {legacy_path}"
                )
            roots = [legacy_path, *legacy_roots]
            eval_file = legacy_path / "eval.jsonl"
            if eval_file.is_file():
                try:
                    rows = load_json_records(eval_file)
                    err = None
                except Exception as exc:  # noqa: BLE001
                    rows = []
                    err = str(exc)
                eval_sets.append(
                    EvalSet(
                        path_text=str(eval_file),
                        kind="legacy_eval",
                        raw_rows=rows,
                        roots=roots,
                        source_file=eval_file,
                        load_error=err,
                    )
                )
        else:
            try:
                rows = load_json_records(legacy_path)
                err = None
            except Exception as exc:  # noqa: BLE001
                rows = []
                err = str(exc)
            eval_split_rows = [row for row in rows if row.get("split") == "eval"]
            if eval_split_rows or err is not None:
                eval_sets.append(
                    EvalSet(
                        path_text=f"{legacy_path}#eval",
                        kind="legacy_eval_split",
                        raw_rows=eval_split_rows,
                        roots=list(legacy_roots),
                        source_file=legacy_path,
                        load_error=err,
                    )
                )
    frozen_roots = [*options.eval_image_roots, *options.image_roots, *options.data_roots]
    for frozen_arg in options.frozen_evals:
        frozen_path = Path(frozen_arg)
        try:
            rows = [dict(row) for row in load_dataset(frozen_path)]
            err = None
        except Exception as exc:  # noqa: BLE001 - fail closed in isolation report
            rows = []
            err = str(exc)
        eval_sets.append(
            EvalSet(
                path_text=str(frozen_path),
                kind="frozen_eval",
                raw_rows=rows,
                roots=frozen_roots,
                source_file=frozen_path,
                load_error=err,
            )
        )
    # A default video export may have a zero-row sidecar. It supplies no
    # isolation evidence. Explicit frozen inputs must always be populated.
    return [item for item in eval_sets if item.raw_rows or item.load_error or item.kind == "frozen_eval"]


def build_eval_filter_index(
    eval_sets: Sequence[EvalSet], *, _pixel_cache: dict[str, str | None] | None = None,
) -> EvalIndex:
    """Build the strict four-dimension index (image/prev sha, id, base id, task text)."""
    index = EvalIndex()
    for eval_set in eval_sets:
        entry: dict[str, Any] = {
            "path": eval_set.path_text,
            "kind": eval_set.kind,
            "rows": len(eval_set.raw_rows),
            "ok": False,
        }
        if eval_set.load_error is not None:
            entry["error"] = eval_set.load_error
            index.errors.append(f"{eval_set.path_text}: {eval_set.load_error}")
            index.sets.append(entry)
            continue
        resolver = _make_eval_resolver(eval_set)
        try:
            manifest = build_manifest(eval_set.raw_rows, resolve_images=resolver, _pixel_cache=_pixel_cache)
        except Exception as exc:  # noqa: BLE001 - fail closed
            entry["error"] = f"manifest error: {exc}"
            index.errors.append(f"{eval_set.path_text}: manifest error: {exc}")
            index.sets.append(entry)
            continue
        index.images.update(str(item) for item in manifest["images"])
        index.pixels.update(manifest["pixels"])
        index.ids.update(str(item) for item in manifest["ids"])
        index.base_ids.update(str(item) for item in manifest["base_ids"])
        index.task_keys.update(manifest["task_hashes"])
        index.texts.update(str(item) for item in manifest["texts"])
        missing = list(manifest["missing_images"])
        if missing:
            index.missing_images.extend(missing)
            msg = f"missing eval images ({len(missing)}): {missing[:5]}"
            entry["error"] = msg
            index.errors.append(f"{eval_set.path_text}: {msg}")
        entry.update(
            {
                "images": len(manifest["images"]),
                "ids": len(manifest["ids"]),
                "base_ids": len(manifest["base_ids"]),
                "task_texts": len(manifest["texts"]),
                "missing_images": len(missing),
            }
        )
        index.sets.append(entry)
    return index


def _row_id_variants(row: Mapping[str, Any]) -> set[str]:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    values = [
        row.get("source_id"),
        meta.get("original_id"),
        row.get("task_id"),
        row.get("id"),
        *row_dependency_ids(row),
    ]
    variants: set[str] = set()
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        variants.add(text)
        if ":" in text:
            suffix = text.rsplit(":", 1)[-1].strip()
            if suffix:
                variants.add(suffix)
    return variants


def match_eval_filter(
    row: Mapping[str, Any],
    eval_index: EvalIndex,
    inspector: ImageInspector | None = None,
) -> list[str]:
    """Return blocking dimensions for a train row against the strict eval index."""
    if (
        not eval_index.images
        and not eval_index.pixels
        and not eval_index.ids
        and not eval_index.base_ids
        and not eval_index.task_keys
        and not eval_index.texts
    ):
        return []
    reasons: list[str] = []
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}

    def matches_image(ref: Any, digest: str) -> bool:
        if digest in eval_index.images:
            return True
        if not ref or not eval_index.pixels or not isinstance(ref, (str, os.PathLike)):
            return False
        path = Path(ref)
        if not path.is_file():
            return False  # Missing observations fail the separate media checks.
        identity = inspector.pixels(path) if inspector is not None else pixel_identity(path)
        return identity in eval_index.pixels

    image_sha = _row_image_sha(row, inspector)
    if matches_image(row.get("image"), image_sha):
        reasons.append("image")
    else:
        other = {"image_path": row.get("image_path"), "images": row.get("images"), "meta": meta}
        if any(matches_image(ref, _row_image_sha({"image": ref}, inspector))
               for ref in row_image_refs(other) if ref != row.get("image")):
            reasons.append("image")
    prev_sha = _row_image_sha(row, inspector, field="prev_image")
    prev_path = row.get("prev_image_path")
    if ((prev_sha and prev_sha != image_sha and matches_image(row.get("prev_image"), prev_sha))
            or (prev_path and matches_image(prev_path, _row_image_sha({"image": prev_path}, inspector)))):
        reasons.append("prev_image")
    variants = _row_id_variants(row)
    if any(value in eval_index.ids for value in variants):
        reasons.append("original_id")
    if (any(base_task_id(value) in eval_index.base_ids for value in variants)
            or not eval_index.task_keys.isdisjoint(task_hashes(row))):
        reasons.append("base_task_id")
    for value in (row.get("task"), row.get("instruction")):
        normalized = normalize_task_text(value)
        if normalized and normalized in eval_index.texts:
            reasons.append("task_text")
            break
    return reasons


def _filter_gap_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    return (meta.get("source_label"), row.get("task_id"), row.get("episode_id"))


def _record_filter_gap(
    gaps: dict[tuple[Any, ...], list[dict[str, Any]]],
    row: Mapping[str, Any],
) -> None:
    gaps.setdefault(_filter_gap_key(row), []).append(
        {
            "id": row.get("id"),
            "source_id": row.get("source_id"),
            "step": _row_step(row),
            "timestamp_s": _row_timestamp(row),
            "obs_frame_index": _row_obs_frame(row),
        }
    )


def build_isolation_report(
    train_audit_rows: Sequence[Mapping[str, Any]],
    eval_sets: Sequence[EvalSet],
    *, _pixel_cache: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Run the mandatory fail-closed four-dimension audit per eval set."""
    train_view = [_audit_identity_view(row) for row in train_audit_rows]
    per_set: list[dict[str, Any]] = []
    blocking_overlap_total = 0
    blocking_missing_total = 0
    overlap_dims = ("image", "id", "base_task_id", "task_text")
    # Recheck file bytes for each set. Reuse only the pixel identity of a known digest.
    pixel_cache = _pixel_cache if _pixel_cache is not None else {}
    for eval_set in eval_sets:
        base_entry: dict[str, Any] = {
            "path": eval_set.path_text,
            "kind": eval_set.kind,
            "rows": len(eval_set.raw_rows),
            "ok": False,
            "overlap_counts": {key: 0 for key in overlap_dims},
            "overlap_ids": {key: [] for key in overlap_dims},
            "task_text_overlap_count": 0,
            "task_text_overlap_ids": [],
            "train_missing_image_count": 0,
            "eval_missing_image_count": 0,
            "train_rows": len(train_view),
            "eval_rows": len(eval_set.raw_rows),
            "ignore_task_text": False,
        }
        if eval_set.load_error is not None:
            base_entry["error"] = eval_set.load_error
            per_set.append(base_entry)
            continue
        if not eval_set.raw_rows:
            base_entry["error"] = "empty evaluation dataset"
            per_set.append(base_entry)
            continue
        eval_view = [_audit_identity_view(row) for row in eval_set.raw_rows]
        resolver = _make_eval_resolver(eval_set)
        try:
            audit = audit_isolation(
                train_view,
                eval_view,
                resolve_eval_images=resolver,
                ignore_task_text=False,
                _pixel_cache=pixel_cache,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed on audit errors
            base_entry["error"] = f"audit error: {exc}"
            per_set.append(base_entry)
            continue
        counts = audit["overlap_counts"]
        base_entry["ok"] = bool(audit["ok"])
        base_entry["overlap_counts"] = counts
        base_entry["overlap_ids"] = audit["overlap_ids"]
        base_entry["task_text_overlap_count"] = int(counts.get("task_text", 0))
        base_entry["task_text_overlap_ids"] = list(audit["overlap_ids"].get("task_text", []))
        base_entry["train_missing_image_count"] = int(audit["train_missing_image_count"])
        base_entry["eval_missing_image_count"] = int(audit["eval_missing_image_count"])
        base_entry["train_missing_images"] = list(audit["train_missing_images"][:20])
        base_entry["eval_missing_images"] = list(audit["eval_missing_images"][:20])
        base_entry["train_rows"] = int(audit["train_rows"])
        base_entry["eval_rows"] = int(audit["eval_rows"])
        base_entry["images_hashed"] = {
            "train": audit["counts"]["train"]["images_hashed"],
            "eval": audit["counts"]["eval"]["images_hashed"],
        }
        blocking_overlap_total += sum(int(counts.get(key, 0)) for key in overlap_dims)
        blocking_missing_total += int(audit["train_missing_image_count"]) + int(
            audit["eval_missing_image_count"]
        )
        per_set.append(base_entry)

    configured = bool(eval_sets)
    load_errors = [
        entry
        for entry in per_set
        if entry.get("error") is not None and not bool(entry.get("ok"))
    ]
    overall_ok = (
        configured
        and not load_errors
        and all(bool(entry["ok"]) for entry in per_set)
        and blocking_overlap_total == 0
        and blocking_missing_total == 0
    )
    error = None
    if not configured:
        error = "no eval manifests or video/legacy eval files configured"
    elif load_errors:
        error = "eval manifest read/audit error: " + "; ".join(
            f"{entry.get('path')}: {entry.get('error')}" for entry in load_errors[:3]
        )
    elif blocking_missing_total > 0:
        error = f"missing images in final audit: {blocking_missing_total}"
    elif blocking_overlap_total > 0:
        error = f"residual eval overlap in final audit: {blocking_overlap_total}"
    return {
        "ok": overall_ok,
        "ignore_task_text": False,
        "strict_dimensions": list(overlap_dims),
        "blocking_overlap_total": blocking_overlap_total,
        "blocking_missing_total": blocking_missing_total,
        "train_rows_audited": len(train_view),
        "train_rows": len(train_view),
        "eval_sets": per_set,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Main build pipeline
# ---------------------------------------------------------------------------


def _source_paths_for_legacy_dir(folder: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for split_name, filename in (("train", "train.jsonl"), ("eval", "eval.jsonl")):
        candidate = folder / filename
        if candidate.is_file():
            out.append((split_name, candidate))
    return out


def _desktop_episode(row: Mapping[str, Any]) -> tuple[str, str] | None:
    """Identify ordered desktop imports even across several input files."""
    meta = row.get("meta")
    if not isinstance(meta, Mapping) or meta.get("media_kind") not in ("sequence", "video", "trajectory"):
        return None
    source, episode = meta.get("source_sha256"), row.get("episode_id")
    return (str(source), str(episode)) if source and episode else None


def build_mixture(
    options: MixOptions, *, _pixel_cache: dict[str, str | None] | None = None,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Run the full build, write output files, and return ``(exit_code, mix_report, isolation_report)``."""
    t0 = time.time()
    if options.mixture_size < 0:
        raise MixError("--mixture-size must be non-negative")
    if options.rlcd_negatives < 0:
        raise MixError("--rlcd-negatives must be non-negative")
    factor = float(options.max_upsample_factor)
    if not math.isfinite(factor) or factor < 0 or (0 < factor < 1):
        raise MixError(
            "--max-upsample-factor must be 0 (unlimited) or a finite value >= 1.0"
        )
    if not math.isfinite(options.temperature) or options.temperature <= 0:
        raise MixError("--temperature must be a positive finite number")
    target_weights = parse_domain_targets(options.domain_targets)
    source_overrides = parse_source_domain_list(options.source_domains)

    out_dir = Path(options.out)
    image_roots = [Path(root) for root in options.image_roots]
    data_roots = [Path(root) for root in options.data_roots]
    eval_image_roots = [Path(root) for root in options.eval_image_roots]
    legacy_roots = [*image_roots, *data_roots]
    eval_sets = collect_eval_sets(options, legacy_roots)
    pixel_cache = _pixel_cache if _pixel_cache is not None else {}
    eval_index = build_eval_filter_index(eval_sets, _pixel_cache=pixel_cache)
    filtered_gaps: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    filter_by_dimension: Counter[str] = Counter()
    filter_source: dict[str, dict[str, Any]] = {}
    filter_samples: list[dict[str, Any]] = []

    used_ids: set[str] = set()
    used_labels: set[str] = set()
    inspector = ImageInspector(pixel_cache=pixel_cache)
    dropped: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    source_stats: dict[str, Any] = {}
    all_valid_train: list[dict[str, Any]] = []
    pending: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    held_episodes: set[tuple[str, str]] = set()
    incomplete: set[tuple[str, str]] = set()
    eval_output_rows: list[dict[str, Any]] = []
    input_raw_counts: Counter[str] = Counter()

    def record_drop(stats: dict[str, Any], reason: str, detail: str = "",
                    record: Mapping[str, Any] | None = None) -> None:
        if record and (episode := _desktop_episode(record)):
            incomplete.add(episode)
        dropped[reason] += 1
        stats["dropped"][reason] = int(stats["dropped"].get(reason, 0)) + 1
        if detail:
            warning_counts[f"drop:{reason}"] += 1

    def record_filter(
        row: dict[str, Any], stats: dict[str, Any], source_key: str, reasons: list[str],
    ) -> None:
        stats["train_before_filter"] = int(stats.get("train_before_filter", 0)) + 1
        source_entry = filter_source.setdefault(
            source_key,
            {"before": 0, "after": 0, "removed": 0, "by_dimension": Counter()},
        )
        source_entry["before"] += 1
        if not reasons:
            stats["train_after_filter"] = int(stats.get("train_after_filter", 0)) + 1
            source_entry["after"] += 1
            all_valid_train.append(row)
            stats["kept_train"] += 1
            return
        stats["filtered_eval_overlap"] = int(stats.get("filtered_eval_overlap", 0)) + 1
        stats["train_after_filter"] = int(stats.get("train_after_filter", 0))
        by_dim = stats.setdefault("filtered_eval_by_dimension", {})
        for reason in reasons:
            by_dim[reason] = int(by_dim.get(reason, 0)) + 1
            filter_by_dimension[reason] += 1
            source_entry["by_dimension"][reason] += 1
        source_entry["removed"] += 1
        if len(filter_samples) < 50:
            filter_samples.append(
                {
                    "id": row.get("source_id") or row.get("id"),
                    "source": source_key,
                    "task": normalize_task_text(row.get("task")),
                    "reasons": reasons,
                }
            )
        _record_filter_gap(filtered_gaps, row)
        record_drop(
            stats,
            "eval_overlap",
            f"{row.get('source_id') or row.get('id')}: {','.join(reasons)}",
        )

    def route_row(row: dict[str, Any], stats: dict[str, Any], source_key: str) -> None:
        if row.get("split") == "eval":
            eval_output_rows.append(row)
            stats["kept_eval"] = int(stats.get("kept_eval", 0)) + 1
            return
        reasons = match_eval_filter(row, eval_index, inspector)
        if reasons:
            if episode := _desktop_episode(row):
                held_episodes.add(episode)
            record_filter(row, stats, source_key, reasons)
        else:
            # A later match can invalidate an earlier response. Preserve input order.
            pending.append((row, stats, source_key))

    # --- video datasets -----------------------------------------------------
    for source_index, dir_arg in enumerate(options.video_datasets):
        folder = Path(dir_arg)
        if not folder.is_dir():
            raise MixError(f"video dataset directory not found: {folder}")
        label = _unique_source_label(f"video_{folder.name}", used_labels)
        stats: dict[str, Any] = {
            "kind": "video_dataset",
            "path": str(folder),
            "raw": 0,
            "kept_train": 0,
            "kept_eval": 0,
            "dropped": {},
            "files": [],
        }
        roots = [folder, *image_roots, *data_roots]
        files = _source_paths_for_legacy_dir(folder)
        if not files:
            raise MixError(f"video dataset has no train.jsonl/eval.jsonl: {folder}")
        for split_name, file_path in files:
            stats["files"].append(str(file_path))
            rows = load_json_records(file_path)
            excluded = _review_exclusions(rows)
            for row_index, record in enumerate(rows):
                stats["raw"] += 1
                split = "eval" if split_name == "eval" or record.get("split") == "eval" else "train"
                input_raw_counts[split] += 1
                ctx = SourceContext(
                    kind="video_dataset",
                    source_label=label,
                    source_index=source_index,
                    source_path=folder,
                    source_file=file_path,
                    dataset_dir=folder,
                    row_index=row_index,
                )
                try:
                    if row_index in excluded:
                        raise DropRow("review_not_approved")
                    row = convert_record(
                        record,
                        source_ctx=ctx,
                        split=split,
                        source_label=label,
                        source_path=folder,
                        source_file=file_path,
                        roots=roots,
                        inspector=inspector,
                        used_ids=used_ids,
                        source_overrides=source_overrides,
                    )
                except DropRow as exc:
                    record_drop(stats, exc.reason, exc.detail, record)
                    continue
                route_row(row, stats, str(folder))
        source_stats[str(folder)] = stats

    # --- legacy datasets ----------------------------------------------------
    for source_index, spec in enumerate(options.legacy_datasets):
        path_str, spec_domain = parse_legacy_spec(spec)
        legacy_path = Path(path_str)
        if not legacy_path.exists():
            raise MixError(f"legacy dataset path not found: {legacy_path}")
        if legacy_path.is_dir():
            label = _unique_source_label(f"legacy_{legacy_path.name}", used_labels)
            stats = {
                "kind": "legacy_dataset",
                "path": str(legacy_path),
                "raw": 0,
                "kept_train": 0,
                "kept_eval": 0,
                "dropped": {},
                "files": [],
            }
            roots = [legacy_path, *legacy_roots]
            files = _source_paths_for_legacy_dir(legacy_path)
            if not files:
                raise MixError(f"legacy dataset directory has no train.jsonl/eval.jsonl: {legacy_path}")
            for split_name, file_path in files:
                stats["files"].append(str(file_path))
                rows = load_json_records(file_path)
                excluded = _review_exclusions(rows)
                for row_index, record in enumerate(rows):
                    stats["raw"] += 1
                    split = "eval" if split_name == "eval" or record.get("split") == "eval" else "train"
                    input_raw_counts[split] += 1
                    ctx = SourceContext(
                        kind="legacy",
                        source_label=label,
                        source_index=source_index,
                        source_path=legacy_path,
                        source_file=file_path,
                        dataset_dir=legacy_path,
                        spec_domain=spec_domain,
                        row_index=row_index,
                    )
                    try:
                        if row_index in excluded:
                            raise DropRow("review_not_approved")
                        row = convert_record(
                            record,
                            source_ctx=ctx,
                            split=split,
                            source_label=label,
                            source_path=legacy_path,
                            source_file=file_path,
                            roots=roots,
                            inspector=inspector,
                            used_ids=used_ids,
                            source_overrides=source_overrides,
                        )
                    except DropRow as exc:
                        record_drop(stats, exc.reason, exc.detail, record)
                        continue
                    route_row(row, stats, str(legacy_path))
        else:
            label = _unique_source_label(f"legacy_{legacy_path.stem}", used_labels)
            stats = {
                "kind": "legacy_file",
                "path": str(legacy_path),
                "raw": 0,
                "kept_train": 0,
                "kept_eval": 0,
                "dropped": {},
                "files": [str(legacy_path)],
            }
            roots = legacy_roots
            rows = load_json_records(legacy_path)
            excluded = _review_exclusions(rows)
            for row_index, record in enumerate(rows):
                stats["raw"] += 1
                split = "eval" if record.get("split") == "eval" else "train"
                input_raw_counts[split] += 1
                ctx = SourceContext(
                    kind="legacy",
                    source_label=label,
                    source_index=source_index,
                    source_path=legacy_path,
                    source_file=legacy_path,
                    dataset_dir=None,
                    spec_domain=spec_domain,
                    row_index=row_index,
                )
                try:
                    if row_index in excluded:
                        raise DropRow("review_not_approved")
                    row = convert_record(
                        record,
                        source_ctx=ctx,
                        split=split,
                        source_label=label,
                        source_path=legacy_path,
                        source_file=legacy_path,
                        roots=roots,
                        inspector=inspector,
                        used_ids=used_ids,
                        source_overrides=source_overrides,
                    )
                except DropRow as exc:
                    record_drop(stats, exc.reason, exc.detail, record)
                    continue
                route_row(row, stats, str(legacy_path))
        source_stats[str(legacy_path)] = stats

    for row, stats, source_key in pending:
        episode = _desktop_episode(row)
        if episode in held_episodes:
            record_filter(row, stats, source_key, ["related_episode"])
        elif episode in incomplete:
            record_drop(stats, "incomplete_desktop_episode")
        else:
            record_filter(row, stats, source_key, [])
    pending.clear()

    # --- dedup / conflicts --------------------------------------------------
    dedup_raw = len(all_valid_train)
    kept_rows, dedup_stats = deduplicate_rows(all_valid_train, inspector=inspector)
    dedup_stats["raw"] = dedup_raw
    dedup_stats["kept"] = len(kept_rows)

    # --- MTP chunks from singles -------------------------------------------
    generated_chunks, mtp_stats = generate_mtp_chunks(
        kept_rows,
        inspector=inspector,
        used_ids=used_ids,
        blocked_gaps=filtered_gaps,
    )
    premixture_rows = [*kept_rows, *generated_chunks]
    dedup_stats["kept_before_chunks"] = len(kept_rows)
    dedup_stats["kept_with_generated_chunks"] = len(premixture_rows)

    # --- mixture sampling ---------------------------------------------------
    rows_by_domain: dict[str, list[dict[str, Any]]] = {domain: [] for domain in DOMAINS}
    for row in premixture_rows:
        domain = str(row.get("domain") or "multistep_gui")
        if domain not in rows_by_domain:
            domain = "multistep_gui"
        rows_by_domain[domain].append(row)
    available_counts = {domain: len(rows_by_domain[domain]) for domain in DOMAINS}
    mixture_total = int(options.mixture_size) if options.mixture_size > 0 else len(premixture_rows)
    (
        allocations,
        effective_weights,
        active_domains,
        allocated_total,
        cap_info,
    ) = compute_capped_allocations(
        available_counts,
        target_weights,
        mixture_total,
        temperature=options.temperature,
        max_upsample_factor=factor,
    )
    train_out_rows, sampling_details = _sample_mixture_rows(
        rows_by_domain,
        allocations,
        seed=options.seed,
        max_upsample_factor=factor,
    )
    # Keep a deterministic ordering by domain + original input order already
    # produced by _sample_mixture_rows; validate unique ids.
    final_ids = [row["id"] for row in train_out_rows]
    if len(final_ids) != len(set(final_ids)):
        seen: set[str] = set()
        for row in train_out_rows:
            candidate = row["id"]
            suffix = 2
            while candidate in seen:
                candidate = f"{row['id']}:u{suffix}"
                suffix += 1
            row["id"] = candidate
            seen.add(candidate)
            warning_counts["duplicate_final_id_fixed"] += 1

    domain_stats: dict[str, dict[str, Any]] = {}
    for domain in DOMAINS:
        detail = dict(sampling_details.get(domain, {}))
        target_count = int(allocations.get(domain, 0))
        detail.update(
            {
                "target_weight": float(target_weights.get(domain, 0.0)),
                "effective_weight": float(effective_weights.get(domain, 0.0)),
                "effective_target_share": (
                    float(target_count) / float(len(train_out_rows))
                    if train_out_rows
                    else 0.0
                ),
                "target_count": target_count,
                "available_unique": available_counts.get(domain, 0),
                "available": available_counts.get(domain, 0),
                "capacity": cap_info["capacities"].get(domain),
                "allocation_capped": domain in (cap_info.get("capped_domains") or {}),
            }
        )
        domain_stats[domain] = detail

    # --- RLCD negatives -----------------------------------------------------
    pairs, rlcd_stats = attach_rlcd_negatives(
        train_out_rows,
        negatives_per_row=int(options.rlcd_negatives),
        seed=int(options.seed),
    )

    # --- leak gate ----------------------------------------------------------
    # Strict four-dimension audit runs after filtering, dedup, chunking,
    # sampling and RLCD generation, on the final emitted train rows.
    isolation_report = build_isolation_report(train_out_rows, eval_sets, _pixel_cache=pixel_cache)

    # --- reports and output files ------------------------------------------
    chunk_stats = _chunk_stats(train_out_rows)
    chunk_stats_premixture = _chunk_stats(premixture_rows)
    dropped_dict = {key: int(count) for key, count in sorted(dropped.items())}
    warnings = [f"{key}: {count}" for key, count in sorted(warning_counts.items())]
    filter_sources_report = {
        key: {
            "before": int(entry["before"]),
            "after": int(entry["after"]),
            "removed": int(entry["removed"]),
            "by_dimension": {k: int(v) for k, v in sorted(entry["by_dimension"].items())},
        }
        for key, entry in sorted(filter_source.items())
    }
    filter_before = sum(entry["before"] for entry in filter_sources_report.values())
    filter_after = sum(entry["after"] for entry in filter_sources_report.values())
    eval_filter_report = {
        "strict": True,
        "dimensions": [
            "image",
            "prev_image",
            "original_id",
            "base_task_id",
            "task_text",
            "related_episode",
        ],
        "before": int(filter_before),
        "after": int(filter_after),
        "removed": int(filter_before - filter_after),
        "by_dimension": {key: int(filter_by_dimension.get(key, 0)) for key in (
            "image", "prev_image", "original_id", "base_task_id", "task_text", "related_episode"
        )},
        "by_source": filter_sources_report,
        "samples": filter_samples,
        "eval_index_errors": list(eval_index.errors),
        "eval_missing_images": list(eval_index.missing_images[:50]),
    }
    domain_reuse = {
        domain: {
            "unique_available": int(domain_stats[domain].get("unique_available", 0)),
            "unique_sampled_count": int(domain_stats[domain].get("unique_sampled_count", 0)),
            "sampled_count": int(domain_stats[domain].get("sampled_count", 0)),
            "duplicate_copies": int(domain_stats[domain].get("duplicate_copies", 0)),
            "reuse_rate": float(domain_stats[domain].get("reuse_rate", 0.0)),
            "repeated_row_share": float(domain_stats[domain].get("repeated_row_share", 0.0)),
        }
        for domain in DOMAINS
    }
    valid_counts = {
        "train_raw": int(input_raw_counts.get("train", 0)),
        "eval_raw": int(input_raw_counts.get("eval", 0)),
        "train_before_eval_filter": int(filter_before),
        "train_after_eval_filter": int(filter_after),
        "train_filtered_eval_overlap": int(filter_before - filter_after),
        "train_valid_before_dedup": dedup_raw,
        "train_after_dedup": len(kept_rows),
        "train_after_chunks": len(premixture_rows),
        "train_after_mixture": len(train_out_rows),
        "eval_valid": len(eval_output_rows),
        "eval_output": len(eval_output_rows),
        "train": len(premixture_rows),
        "eval": len(eval_output_rows),
    }
    mix_report: dict[str, Any] = {
        "protocol": PROTOCOL_ID,
        "action_schema": ACTION_SCHEMA,
        "coord_space": COORD_SPACE,
        "out_dir": str(out_dir),
        "seed": int(options.seed),
        "temperature": float(options.temperature),
        "mixture_size_requested": int(options.mixture_size),
        "mixture_size_actual": len(train_out_rows),
        "rlcd_negatives_requested": int(options.rlcd_negatives),
        "source_stats": source_stats,
        "eval_filter": eval_filter_report,
        "dropped": dropped_dict,
        "warnings": warnings,
        "warning_counts": dict(sorted(warning_counts.items())),
        "valid_counts": valid_counts,
        "dedup": dedup_stats,
        "mtp_stats": {
            "runs": int(mtp_stats.get("runs", 0)),
            "generated_chunks": int(mtp_stats.get("generated_chunks", 0)),
            "generated_by_len": {
                str(length): count
                for length, count in (mtp_stats.get("generated_by_len") or {}).items()
            },
            "skipped_existing_signature": int(mtp_stats.get("skipped_existing_signature", 0)),
            "skipped_existing_key": int(mtp_stats.get("skipped_existing_key", 0)),
            "skipped_roundtrip": int(mtp_stats.get("skipped_roundtrip", 0)),
            "generated_ids": list(mtp_stats.get("generated_ids") or []),
        },
        "chunk_stats": chunk_stats,
        "chunk_stats_pre_mixture": chunk_stats_premixture,
        "domain_stats": domain_stats,
        "domain_reuse": domain_reuse,
        "mixture": {
            "requested_size": int(options.mixture_size),
            "actual_size": len(train_out_rows),
            "allocated_total": int(allocated_total),
            "available_total": len(premixture_rows),
            "temperature": float(options.temperature),
            "active_domains": list(active_domains),
            "max_upsample_factor": factor,
            "allocation_caps": cap_info,
            "allocations": {domain: int(allocations.get(domain, 0)) for domain in DOMAINS},
            "effective_weights": {
                domain: float(effective_weights.get(domain, 0.0)) for domain in DOMAINS
            },
        },
        "rlcd_stats": rlcd_stats,
        "eval_counts": {
            "rows": len(eval_output_rows),
            "frozen_eval_sets": len(eval_sets),
        },
        "isolation": {
            "ok": bool(isolation_report.get("ok")),
            "eval_sets": len(isolation_report.get("eval_sets") or []),
            "blocking_overlap_total": int(isolation_report.get("blocking_overlap_total", 0)),
            "blocking_missing_total": int(isolation_report.get("blocking_missing_total", 0)),
        },
        "elapsed_s": round(time.time() - t0, 3),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train_out_rows),
        encoding="utf-8",
    )
    (out_dir / "eval.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in eval_output_rows),
        encoding="utf-8",
    )
    (out_dir / "rlcd_pairs.jsonl").write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs),
        encoding="utf-8",
    )
    (out_dir / "mix_report.json").write_text(
        json.dumps(mix_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "isolation_report.json").write_text(
        json.dumps(isolation_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    exit_code = 0 if isolation_report.get("ok") else 2
    return exit_code, mix_report, isolation_report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Protocol-v2 multi-source cleaning/conversion/mixture builder (stage 3)."
    )
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument(
        "--video-dataset",
        action="append",
        default=[],
        help="Video dataset directory with train.jsonl/eval.jsonl (repeatable)",
    )
    parser.add_argument(
        "--legacy-dataset",
        action="append",
        default=[],
        help="Legacy GUI JSONL/JSON or dataset directory; optional PATH:DOMAIN suffix (repeatable)",
    )
    parser.add_argument(
        "--frozen-eval",
        action="append",
        default=[],
        help="Frozen eval manifest JSONL/JSON file (repeatable)",
    )
    parser.add_argument(
        "--image-root",
        action="append",
        default=[],
        help="Additional image root for legacy datasets (repeatable)",
    )
    parser.add_argument(
        "--data-root",
        action="append",
        default=[],
        help="Additional data root for legacy datasets (repeatable)",
    )
    parser.add_argument(
        "--eval-image-root",
        action="append",
        default=[],
        help="Image root for frozen eval manifests (repeatable)",
    )
    parser.add_argument(
        "--mixture-size",
        type=int,
        default=0,
        help="Exact output train rows; 0 keeps the total unique train count after rebalancing",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default 42)")
    parser.add_argument(
        "--domain-targets",
        action="append",
        default=None,
        help="Domain target weights 'grounding=0.25,...' (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Target weight temperature (p_d ** (1/T)); default 1.0",
    )
    parser.add_argument(
        "--rlcd-negatives",
        type=int,
        default=2,
        help="Synthetic hard negatives per positive train row (0 disables; default 2)",
    )
    parser.add_argument(
        "--max-upsample-factor",
        type=float,
        default=2.0,
        help=(
            "Maximum sampled rows per unique row per domain (default 2.0; "
            "0 = unlimited). Excess quota is redistributed to domains with capacity."
        ),
    )
    parser.add_argument(
        "--source-domain",
        action="append",
        default=[],
        help="Override domain by substring: SOURCE=DOMAIN (repeatable)",
    )
    return parser


def options_from_args(args: argparse.Namespace) -> MixOptions:
    return MixOptions(
        out=Path(args.out),
        video_datasets=[Path(item) for item in (args.video_dataset or [])],
        legacy_datasets=list(args.legacy_dataset or []),
        frozen_evals=[Path(item) for item in (args.frozen_eval or [])],
        image_roots=[Path(item) for item in (args.image_root or [])],
        data_roots=[Path(item) for item in (args.data_root or [])],
        eval_image_roots=[Path(item) for item in (args.eval_image_root or [])],
        mixture_size=int(args.mixture_size),
        seed=int(args.seed),
        domain_targets=args.domain_targets,
        temperature=float(args.temperature),
        rlcd_negatives=int(args.rlcd_negatives),
        source_domains=list(args.source_domain or []),
        max_upsample_factor=float(args.max_upsample_factor),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        options = options_from_args(args)
        exit_code, _, isolation_report = build_mixture(options)
    except (MixError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if exit_code != 0:
        print(
            "ERROR: eval isolation gate failed: "
            f"{isolation_report.get('error') or isolation_report.get('blocking_overlap_total')}",
            file=sys.stderr,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
