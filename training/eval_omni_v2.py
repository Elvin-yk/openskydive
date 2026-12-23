"""Protocol-v2 multi-domain evaluation and per-length confidence calibration.

This module evaluates protocol-v2 models produced by ``training.train_omni_v2``
(``openskydive.model_output.v2`` / ``openskydive.actions.v3``) on:

* General GUI grounding manifests (gc73, VideoCUA-120, OSWorld-G dev100, plus
  custom ``--benchmark name=path`` manifests).  Raw manifest rows are converted
  to canonical prompt records, ``bundle.generate`` is called, and predicted
  norm1000 click coordinates are converted back to screen pixels for
  bbox/point hit metrics.
* Canonical v2 multi-domain evaluation sets (directories with ``eval.jsonl``
  or direct ``.jsonl`` files).  Actions are compared exactly after
  ``validate_v3_action`` and typed geometry errors are reported.
* MTP draft-layer token acceptance (teacher-forced next-token top-1/top-3
  acceptance at each MTP depth) using the loaded ``MTPStack``.
* Per-output-length confidence calibration.  Model confidence is one scalar in
  ``[0, 100]`` per response interpreted as joint whole-response success
  probability (``raw_semantics="joint"``).  Independent isotonic tables are
  fit per ``n_actions`` via :class:`openskydive.confidence.LengthCalibrator`
  and routing is simulated with :func:`openskydive.confidence.decide_route`.

Important semantics documented in the report:

* ``median_px_error`` / ``mean_px_error`` are computed only over parsed
  predictions that produced a point (misses are reflected by ``parse_rate``
  and hit rates); ``px_error_n`` reports the number of contributing rows.
* Geometry errors only pair aligned actions (same position) whose action type
  matches; annotation shapes must also belong to the same geometry family.
  Line and drag endpoint errors average the start-point and end-point
  Euclidean pixel errors for each matched action pair.  Trajectory errors use
  bidirectional mean nearest-neighbor (Chamfer) distance in pixels and
  separate ordered endpoint errors to expose reversed strokes.
* Calibration samples use the actual parsed response length when it is in
  ``1..MAX_ACTIONS`` or the gold chunk length for invalid outputs. Success is taken from an explicit
  row label (``rollout_success`` / ``verifier_success`` / ``success``) when
  present. Otherwise the diagnostic requires canonical exact match of the
  entire response, including its length. This fallback never trains a table.
* ``--calibration-data`` / ``--calibration-jsonl`` rows without an image (or
  marked ``precomputed: true``) may supply precomputed samples with
  ``raw_confidence`` (or ``confidence``), ``n_actions`` and
  ``success`` / ``rollout_success`` fields without running generation.

Example::

    python training/eval_omni_v2.py --model mock-tiny \\
        --gc73 TMP/ombench/gc73.jsonl \\
        --eval-domains data/v2_eval \\
        --calibration-jsonl data/heldout_rollouts.jsonl \\
        --fit-calibrator training/outputs/calibrator.json \\
        --output training/outputs/eval_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.confidence import (  # noqa: E402
    DEFAULT_TARGET_PER_STEP,
    MAX_ACTIONS,
    CalibrationSample,
    LengthCalibrator,
    decide_route,
)
from openskydive.protocol.actions_v3 import validate_v3_action
from openskydive.protocol.client_v2 import canonicalize_model_action_keys  # noqa: E402
from training.v2_labels import has_review_blocker, usable_confidence_score  # noqa: E402
from training.check_eval_isolation import (  # noqa: E402
    base_task_id, normalize_task_text, row_dependency_ids, row_image_refs,
)

TOLERANCE_PX = 24.0
CLICK_LIKE_TYPES = {"click", "double_click", "right_click", "middle_click"}
POINTER_TYPES = CLICK_LIKE_TYPES | {
    "move",
    "scroll",
    "review",
    "confirm",
    "hold",
    "mouse_down",
    "ink_down",
    "ink_move",
    "ink_up",
}
BOX_SHAPES = {"rect", "highlight", "platter"}
LINE_SHAPES = {"line", "arrow"}
GEOMETRY_KEYS = (
    "box_iou",
    "box_corner_px",
    "circle_center_px",
    "circle_radius_px",
    "line_endpoint_px",
    "trajectory_px",
    "trajectory_endpoint_px",
    "drag_endpoint_px",
    "click_endpoint_px",
)


class RowError(ValueError):
    """An evaluation row is malformed or lacks required fields."""


class CalibrationSplitError(ValueError):
    """Fitting requires disjoint calibration and evaluation data."""


class MissingImageError(RowError):
    """An image referenced by an evaluation row could not be resolved."""


# ---------------------------------------------------------------------------
# Logging / small utilities


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def _warn(message: str) -> None:
    print(f"[warn] {message}", file=sys.stderr, flush=True)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if _is_number(value):
        return str(value)
    return ""


def _valid_extent_pair(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    if not (_is_number(value[0]) and _is_number(value[1])):
        return None
    width = int(round(float(value[0])))
    height = int(round(float(value[1])))
    if width <= 0 or height <= 0:
        return None
    return [width, height]


def _image_size_px(path: Path) -> list[int] | None:
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as image:
            return [int(image.size[0]), int(image.size[1])]
    except Exception:  # noqa: BLE001 - image probing is best effort
        return None


def _norm_to_pixel(coord: Any, extent: int) -> int:
    """Convert a norm1000 coordinate to a pixel index (matches actions.v3)."""
    if extent <= 1:
        return 0
    value = max(0, min(1000, int(coord)))
    return int(round(value * (extent - 1) / 1000.0))


def _pixel_to_norm(coord: Any, extent: int) -> int:
    if extent <= 1:
        return 0
    value = float(coord)
    value = max(0.0, min(float(extent - 1), value))
    return max(0, min(1000, int(round(value * 1000.0 / (extent - 1)))))


# ---------------------------------------------------------------------------
# Manifest loading, image path resolution


def load_json_rows(
    path: str | os.PathLike[str],
    *,
    errors: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load JSONL or JSON-array rows; optionally collect malformed-line errors."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if not stripped:
        return []
    if file_path.suffix.lower() == ".json" or stripped.startswith("["):
        data = json.loads(text)
        if isinstance(data, list):
            rows = []
            for index, item in enumerate(data):
                if isinstance(item, dict):
                    rows.append(item)
                else:
                    message = f"row {index} is not a JSON object"
                    if errors is None:
                        raise ValueError(message)
                    errors.append(message)
            return rows
        if isinstance(data, dict):
            for key in ("rows", "data", "records", "items"):
                if isinstance(data.get(key), list):
                    return [row for row in data[key] if isinstance(row, dict)]
            return [data]
        message = "dataset JSON must be an array or object"
        if errors is None:
            raise ValueError(message)
        errors.append(message)
        return []

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            message = f"line {line_number}: invalid JSON ({exc})"
            if errors is None:
                raise ValueError(message) from exc
            errors.append(message)
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            message = f"line {line_number}: row is not a JSON object"
            if errors is None:
                raise ValueError(message)
            errors.append(message)
    return rows


def resolve_image_reference(
    reference: Any,
    *,
    manifest_path: str | os.PathLike[str] | None = None,
    image_roots: Iterable[str | os.PathLike[str]] = (),
) -> Path | None:
    """Resolve an image reference using roots, manifest parent/ancestors, cwd.

    Search order mirrors ``training.check_eval_isolation.candidate_image_paths``:
    explicit ``--image-root`` values first, then the manifest's parent and up
    to three ancestors, then the current working directory.
    """
    if not isinstance(reference, (str, os.PathLike)):
        return None
    text = os.fspath(reference).strip()
    if not text:
        return None
    ref_path = Path(text)
    if ref_path.is_absolute():
        try:
            return ref_path if ref_path.is_file() else None
        except OSError:
            return None

    bases: list[Path] = []
    seen: set[str] = set()

    def add_base(base: Path | None) -> None:
        if base is None:
            return
        key = str(base)
        if key not in seen:
            seen.add(key)
            bases.append(base)

    for root in image_roots or ():
        if root is not None and str(root) != "":
            add_base(Path(root))
    if manifest_path is not None:
        try:
            manifest = Path(manifest_path).resolve()
        except OSError:
            manifest = Path(manifest_path)
        directory = manifest if manifest.is_dir() else manifest.parent
        for _ in range(4):  # manifest parent + up to 3 ancestors
            add_base(directory)
            if directory.parent == directory:
                break
            directory = directory.parent
    add_base(Path.cwd())

    for base in bases:
        candidate = base / ref_path
        try:
            if candidate.is_file():
                try:
                    return candidate.resolve()
                except OSError:
                    return candidate
        except OSError:
            continue
    return None


def resolve_eval_domain_path(path: str | os.PathLike[str]) -> Path:
    """Resolve an ``--eval-domains`` argument to a concrete rows file."""
    target = Path(path)
    if target.is_dir():
        preferred = target / "eval.jsonl"
        if preferred.is_file():
            return preferred
        candidates = sorted(p for p in target.glob("*.jsonl") if p.is_file())
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise FileNotFoundError(f"no eval.jsonl or *.jsonl found in {target}")
        raise ValueError(
            f"multiple JSONL files in {target}; pass the eval file explicitly"
        )
    if target.is_file():
        return target
    raise FileNotFoundError(f"eval dataset not found: {target}")


# ---------------------------------------------------------------------------
# GUI benchmark row normalization


def _row_target_actions(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    target = row.get("target")
    if isinstance(target, dict):
        if isinstance(target.get("actions"), list):
            return [item for item in target["actions"] if isinstance(item, dict)]
        if isinstance(target.get("action"), dict):
            return [target["action"]]
        if "type" in target or "action_type" in target:
            return [dict(target)]
    elif isinstance(target, list):
        return [item for item in target if isinstance(item, dict)]
    structured = row.get("target_structured")
    if isinstance(structured, dict):
        if isinstance(structured.get("actions"), list):
            return [item for item in structured["actions"] if isinstance(item, dict)]
        if isinstance(structured.get("action"), dict):
            return [structured["action"]]
    actions = row.get("actions")
    if isinstance(actions, list):
        return [item for item in actions if isinstance(item, dict)]
    action = row.get("action")
    if isinstance(action, dict):
        return [action]
    return []


def _parse_xy(value: Any) -> list[float] | None:
    if isinstance(value, Mapping):
        raw_x = value.get("x", value.get("px"))
        raw_y = value.get("y", value.get("py"))
        if _is_number(raw_x) and _is_number(raw_y):
            return [float(raw_x), float(raw_y)]
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        if _is_number(value[0]) and _is_number(value[1]):
            return [float(value[0]), float(value[1])]
    return None


def _four_numbers(value: Any, field: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise RowError(f"{field} must contain 4 numbers")
    values: list[float] = []
    for item in value:
        if not _is_number(item):
            raise RowError(f"{field} must contain finite numbers")
        values.append(float(item))
    return values


def _sort_box_xyxy(values: Sequence[float]) -> list[float]:
    x1, x2 = sorted((float(values[0]), float(values[2])))
    y1, y2 = sorted((float(values[1]), float(values[3])))
    if x1 == x2 or y1 == y2:
        raise RowError("bbox must have positive area")
    return [x1, y1, x2, y2]


def _polygon_points(value: Any, field: str = "box_coordinates") -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) < 6 or len(value) % 2:
        raise RowError(f"{field} polygon must contain an even number (>= 6) of coordinates")
    if any(not _is_number(item) for item in value):
        raise RowError(f"{field} polygon must contain finite numbers")
    return [[float(value[i]), float(value[i + 1])] for i in range(0, len(value), 2)]


def _polygon_bbox(points: Sequence[Sequence[float]]) -> list[float]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return _sort_box_xyxy([min(xs), min(ys), max(xs), max(ys)])


def _point_in_polygon(px: float, py: float, points: Sequence[Sequence[float]]) -> bool:
    inside = False
    j = len(points) - 1
    for i in range(len(points)):
        xi, yi = float(points[i][0]), float(points[i][1])
        xj, yj = float(points[j][0]), float(points[j][1])
        if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def extract_bbox_xyxy(row: Mapping[str, Any]) -> list[float] | None:
    """Extract a pixel xyxy bbox from known benchmark schemas.

    OSWorld-G ``polygon`` boxes are represented by the polygon's bounding box
    for generic metrics; :func:`normalize_gui_row` also preserves the actual
    polygon for exact point-in-polygon scoring.
    """
    if row.get("bbox") is not None:
        values = _four_numbers(row["bbox"], "bbox")
        fmt = str(row.get("bbox_format") or row.get("box_format") or "").lower()
        if fmt in {"xywh", "xywh_px"} or (
            not fmt and str(row.get("box_type") or "").lower() == "xywh"
        ):
            x, y, width, height = values
            values = [x, y, x + width, y + height]
        return _sort_box_xyxy(values)
    if row.get("box_coordinates") is not None:
        box_type = str(row.get("box_type") or "").lower()
        if box_type == "polygon":
            return _polygon_bbox(_polygon_points(row["box_coordinates"]))
        values = _four_numbers(row["box_coordinates"], "box_coordinates")
        if box_type in {"xyxy", "box_xyxy"}:
            return _sort_box_xyxy(values)
        # OSWorld-G dev100 schema: box_type="bbox", box_coordinates=[x, y, w, h].
        x, y, width, height = values
        return _sort_box_xyxy([x, y, x + width, y + height])
    if row.get("bbox_xywh") is not None:
        x, y, width, height = _four_numbers(row["bbox_xywh"], "bbox_xywh")
        return _sort_box_xyxy([x, y, x + width, y + height])
    if row.get("bbox_xyxy") is not None:
        return _sort_box_xyxy(_four_numbers(row["bbox_xyxy"], "bbox_xyxy"))
    return None


def _row_task_text(row: Mapping[str, Any]) -> str:
    for key in ("task", "prompt", "instruction", "question", "goal", "description"):
        text = _as_text(row.get(key))
        if text:
            return text
    return ""


def _row_history(row: Mapping[str, Any]) -> list[str]:
    history = row.get("history")
    if isinstance(history, list):
        return [str(item) for item in history if item is not None]
    if isinstance(history, str) and history.strip():
        return [history.strip()]
    history_text = row.get("history_text")
    if isinstance(history_text, str) and history_text.strip():
        parts = [part.strip() for part in history_text.split(";") if part.strip()]
        return parts or [history_text.strip()]
    return []


def _screen_size_from_row(
    row: Mapping[str, Any],
    image_path: Path | None = None,
) -> list[int] | None:
    for key in ("screen_size", "image_size", "screen", "resolution"):
        pair = _valid_extent_pair(row.get(key))
        if pair is not None:
            return pair
    if image_path is not None:
        return _image_size_px(image_path)
    return None


def normalize_gui_row(
    row: Mapping[str, Any],
    *,
    manifest_path: str | os.PathLike[str] | None = None,
    image_roots: Iterable[str | os.PathLike[str]] = (),
    benchmark: str = "",
    index: int | None = None,
) -> dict[str, Any]:
    """Normalize a raw GUI benchmark row into a canonical prompt record + meta.

    Raises :class:`MissingImageError` when the image (or explicit ``prev_image``)
    cannot be resolved and :class:`RowError` for malformed rows.
    """
    if not isinstance(row, Mapping):
        raise RowError("row must be a JSON object")

    row_id = row.get("id", row.get("task_id"))
    if row_id is None:
        row_id = f"{benchmark or 'benchmark'}:{index if index is not None else 0}"
    row_id = str(row_id)

    image_ref = row.get("image", row.get("image_path"))
    if not isinstance(image_ref, (str, os.PathLike)) or not os.fspath(image_ref).strip():
        raise MissingImageError(f"row {row_id}: missing image field")
    image_path = resolve_image_reference(
        image_ref, manifest_path=manifest_path, image_roots=image_roots
    )
    if image_path is None:
        raise MissingImageError(f"row {row_id}: image not found: {image_ref!r}")

    prev_path: Path | None = None
    prev_ref = row.get("prev_image", row.get("prev_image_path"))
    if prev_ref is not None and str(prev_ref).strip():
        prev_path = resolve_image_reference(
            prev_ref, manifest_path=manifest_path, image_roots=image_roots
        )
        if prev_path is None:
            raise MissingImageError(
                f"row {row_id}: prev_image not found: {prev_ref!r}"
            )

    screen = _screen_size_from_row(row, image_path)
    if screen is None:
        raise RowError(f"row {row_id}: missing screen_size")
    width, height = int(screen[0]), int(screen[1])

    task = _row_task_text(row)
    if not task:
        raise RowError(f"row {row_id}: missing task/prompt/instruction")

    bbox = extract_bbox_xyxy(row)
    polygon: list[list[float]] | None = None
    if str(row.get("box_type") or "").lower() == "polygon" and row.get("box_coordinates") is not None:
        polygon = _polygon_points(row["box_coordinates"])
    explicit_point: list[float] | None = None
    for key in ("point", "target_point"):
        if row.get(key) is not None:
            explicit_point = _parse_xy(row.get(key))
            if explicit_point is None:
                raise RowError(f"row {row_id}: invalid {key}")
            break

    actions = _row_target_actions(row)
    expected_type: str | None = None
    action_label: str | None = None
    action_point: list[float] | None = None
    if actions:
        first = actions[0]
        raw_type = first.get("type") or first.get("action_type")
        if isinstance(raw_type, str) and raw_type.strip():
            expected_type = raw_type.strip().lower()
        raw_label = first.get("label")
        if isinstance(raw_label, str) and raw_label.strip():
            action_label = raw_label.strip()
        target_obj = row.get("target")
        structured_obj = row.get("target_structured")
        coord_space = str(
            row.get("coord_space")
            or row.get("target_coord_space")
            or (target_obj.get("coord_space") if isinstance(target_obj, Mapping) else None)
            or (
                structured_obj.get("coord_space")
                if isinstance(structured_obj, Mapping)
                else None
            )
            or ""
        ).lower()
        for action in actions:
            raw_x = action.get("x")
            raw_y = action.get("y")
            if _is_number(raw_x) and _is_number(raw_y):
                if coord_space == "norm1000":
                    action_point = [
                        float(_norm_to_pixel(raw_x, width)),
                        float(_norm_to_pixel(raw_y, height)),
                    ]
                else:
                    action_point = [float(raw_x), float(raw_y)]
                break
    if expected_type is None:
        expected_type = "click"

    point = explicit_point if explicit_point is not None else action_point
    if bbox is None and point is None:
        raise RowError(f"row {row_id}: row has neither bbox nor point")
    center = (
        [(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0]
        if bbox is not None
        else None
    )
    reference_point = point if point is not None else center
    if reference_point is None:
        raise RowError(f"row {row_id}: row has no target point or bbox center")

    label = action_label or _as_text(row.get("target_label")) or _as_text(row.get("label"))
    label = (label or "ui element")[:100]
    norm_x = _pixel_to_norm(reference_point[0], width)
    norm_y = _pixel_to_norm(reference_point[1], height)
    if expected_type in CLICK_LIKE_TYPES:
        target_action: dict[str, Any] = {
            "type": expected_type,
            "x": norm_x,
            "y": norm_y,
            "label": label,
        }
    elif actions:
        try:
            target_action = validate_v3_action(actions[0])
        except Exception:  # noqa: BLE001 - prompt-only target; fall back to click
            target_action = {"type": "click", "x": norm_x, "y": norm_y, "label": label}
    else:
        target_action = {"type": "click", "x": norm_x, "y": norm_y, "label": label}

    record = {
        "id": row_id,
        "task": task,
        "instruction": task,
        "image": str(image_path),
        "prev_image": str(prev_path) if prev_path is not None else None,
        "history": _row_history(row),
        "screen_size": [int(width), int(height)],
        "target_kind": "single",
        "coord_space": "norm1000",
        "domain": row.get("domain") or row.get("category") or benchmark or None,
        "source_dataset": row.get("source_dataset")
        or row.get("category")
        or benchmark
        or None,
        "platform": row.get("platform"),
        "target": {
            "thought": "",
            "message": "",
            "action": target_action,
            "confidence": None,
        },
        "confidence": None,
    }
    meta = {
        "benchmark": benchmark,
        "id": row_id,
        "index": index,
        "task": task,
        "image": str(image_path),
        "screen_size": [int(width), int(height)],
        "expected_action_type": expected_type,
        "bbox": bbox,
        "polygon": polygon,
        "point": point,
        "center": center,
        "reference_point": reference_point,
        "has_bbox": bbox is not None,
        "has_polygon": polygon is not None,
        "has_point": point is not None,
        "platform": row.get("platform"),
        "row": row,
    }
    return {"record": record, "meta": meta}


# ---------------------------------------------------------------------------
# Generate-result normalization


def _parse_result_fallback(
    result: Mapping[str, Any],
    output_format: str,
) -> tuple[list[dict[str, Any]], bool, str]:
    """Best-effort parse of compact text or action-token strings if needed."""
    fmt = str(result.get("format") or output_format or "compact").lower()
    text = result.get("text")
    token_strings = result.get("token_strings")
    try:
        if (fmt in {"action_tokens", "action-tokens", "tokens"} or not text) and isinstance(
            token_strings, list
        ):
            from openskydive.action_codec_v2 import decode_chunk_v2

            tokens = [str(token) for token in token_strings]
            actions: list[dict[str, Any]] = []
            if tokens:
                if tokens[0] != "<|chunk_bos|>" or tokens[-1] != "<|chunk_eos|>":
                    tokens = ["<|chunk_bos|>", *tokens, "<|chunk_eos|>"]
                decoded = decode_chunk_v2(tokens, 1001, 1001)
                actions = [
                    validate_v3_action(canonicalize_model_action_keys(action.to_dict()))
                    for action in decoded
                ]
            if actions:
                return actions, True, ""
        if isinstance(text, str) and text.strip():
            from openskydive.compact_v2 import parse_compact_plans_v2

            plans = parse_compact_plans_v2(text, 1001, 1001)
            actions = [
                validate_v3_action(canonicalize_model_action_keys(plan.action.to_dict()))
                for plan in plans
            ]
            if actions:
                return actions, True, ""
            return [], False, "no actions parsed"
    except Exception as exc:  # noqa: BLE001 - fallback parse failure is reported
        return [], False, str(exc)
    return [], False, "no parseable action payload"


def normalize_generate_result(
    result: Any,
    *,
    output_format: str = "compact",
) -> dict[str, Any]:
    """Normalize a ``bundle.generate`` result into validated canonical actions."""
    if not isinstance(result, Mapping):
        return {
            "parse_ok": False,
            "parse_error": "generate result is not an object",
            "actions": [],
            "raw_confidence": None,
            "confidence": None,
            "thought": "",
            "text": None,
        }

    raw_confidence = result.get("raw_confidence")
    confidence = result.get("confidence")
    thought = result.get("thought") if isinstance(result.get("thought"), str) else ""
    text = result.get("text") if isinstance(result.get("text"), str) else None
    parse_error = str(result.get("parse_error") or "")
    parse_ok_raw = result.get("parse_ok")
    actions: list[dict[str, Any]] = []
    validation_failed = False
    raw_actions = result.get("actions")

    if isinstance(raw_actions, list) and raw_actions:
        for raw_action in raw_actions:
            try:
                actions.append(validate_v3_action(canonicalize_model_action_keys(raw_action)))
            except Exception as exc:  # noqa: BLE001 - parse failure
                validation_failed = True
                if not parse_error:
                    parse_error = f"invalid predicted action: {exc}"
                break
    elif raw_actions is None:
        fallback_actions, fallback_ok, fallback_error = _parse_result_fallback(
            result, output_format
        )
        if fallback_ok:
            actions = fallback_actions
            if parse_ok_raw is None:
                parse_ok_raw = True
        else:
            if not parse_error:
                parse_error = fallback_error
            if parse_ok_raw is None:
                parse_ok_raw = False
    elif isinstance(raw_actions, list) and not raw_actions:
        if parse_ok_raw is None:
            parse_ok_raw = False
    else:
        validation_failed = True
        if not parse_error:
            parse_error = "generate result actions must be a list"

    if validation_failed:
        parse_ok = False
        actions = []
    elif isinstance(parse_ok_raw, bool):
        parse_ok = parse_ok_raw
    else:
        parse_ok = bool(actions)
    if parse_ok and not actions:
        parse_ok = False
        if not parse_error:
            parse_error = "no parseable action"
    if not parse_ok:
        actions = []

    return {
        "parse_ok": parse_ok,
        "parse_error": parse_error,
        "actions": actions,
        "raw_confidence": raw_confidence,
        "confidence": confidence,
        "thought": thought,
        "text": text,
    }


def first_action_type(actions: Sequence[Mapping[str, Any]]) -> str | None:
    for action in actions:
        if isinstance(action, Mapping):
            value = action.get("type")
            if isinstance(value, str) and value:
                return value.lower()
    return None


def first_predicted_point(
    actions: Sequence[Mapping[str, Any]],
    screen_size: Sequence[int],
) -> list[int] | None:
    """Return the first predicted action point converted from norm1000 to pixels."""
    if len(screen_size) < 2:
        return None
    width, height = int(screen_size[0]), int(screen_size[1])
    for action in actions:
        if not isinstance(action, Mapping):
            continue
        raw_x = action.get("x")
        raw_y = action.get("y")
        if _is_number(raw_x) and _is_number(raw_y):
            return [
                _norm_to_pixel(raw_x, width),
                _norm_to_pixel(raw_y, height),
            ]
    return None


# ---------------------------------------------------------------------------
# GUI prediction scoring


def evaluate_gui_prediction(
    meta: Mapping[str, Any],
    result: Any,
    *,
    output_format: str = "compact",
    tolerance_px: float = TOLERANCE_PX,
) -> dict[str, Any]:
    """Score one GUI prediction against normalized row metadata."""
    normalized = normalize_generate_result(result, output_format=output_format)
    actions = normalized["actions"]
    parse_ok = normalized["parse_ok"]
    pred_point = (
        first_predicted_point(actions, meta["screen_size"]) if parse_ok else None
    )
    pred_type = first_action_type(actions) if parse_ok else None
    expected_type = str(meta.get("expected_action_type") or "click").lower()
    action_type_ok = parse_ok and pred_type == expected_type

    bbox = meta.get("bbox")
    point = meta.get("point")
    center = meta.get("center")
    reference_point = meta.get("reference_point")
    if reference_point is None:
        reference_point = point if point is not None else center

    bbox_hit = False
    point_hit_24 = False
    center24 = False
    px_error: float | None = None

    if pred_point is not None:
        px, py = float(pred_point[0]), float(pred_point[1])
        dist_point = (
            math.hypot(px - float(point[0]), py - float(point[1]))
            if point is not None
            else None
        )
        dist_center = (
            math.hypot(px - float(center[0]), py - float(center[1]))
            if center is not None
            else None
        )
        polygon = meta.get("polygon")
        if polygon:
            bbox_hit = _point_in_polygon(px, py, polygon)
        elif bbox is not None:
            x1, y1, x2, y2 = (float(value) for value in bbox)
            bbox_hit = x1 <= px <= x2 and y1 <= py <= y2
        if point is not None and dist_point is not None:
            point_hit_24 = dist_point <= tolerance_px
        elif dist_center is not None:
            point_hit_24 = dist_center <= tolerance_px
        if bbox is not None:
            center24 = (dist_center is not None and dist_center <= tolerance_px) or (
                dist_point is not None and dist_point <= tolerance_px
            )
        else:
            center24 = point_hit_24
        if bbox is None:
            # Point-only benchmarks use the 24 px point tolerance as primary hit.
            bbox_hit = point_hit_24
        if reference_point is not None:
            px_error = math.hypot(
                px - float(reference_point[0]), py - float(reference_point[1])
            )
        elif dist_point is not None:
            px_error = dist_point
        elif dist_center is not None:
            px_error = dist_center

    return {
        "parse_ok": parse_ok,
        "parse_error": normalized["parse_error"],
        "pred_actions": actions,
        "pred_action_type": pred_type,
        "pred_point": pred_point,
        "expected_action_type": expected_type,
        "action_type_ok": bool(action_type_ok),
        "bbox_hit": bool(bbox_hit),
        "point_hit_24": bool(point_hit_24),
        "center24": bool(center24),
        "px_error": px_error,
        "raw_confidence": normalized["raw_confidence"],
        "confidence": normalized["confidence"],
        "text": normalized["text"],
        "thought": normalized["thought"],
    }


def summarize_gui_records(
    records: Sequence[Mapping[str, Any]],
    *,
    missing_images: int = 0,
    row_errors: int = 0,
    rows_total: int | None = None,
) -> dict[str, Any]:
    """Aggregate scored GUI rows into benchmark/overall metrics."""
    count = len(records)
    parsed = sum(1 for record in records if record.get("parse_ok"))
    type_hits = sum(1 for record in records if record.get("action_type_ok"))
    bbox_hits = sum(1 for record in records if record.get("bbox_hit"))
    point_hits = sum(1 for record in records if record.get("point_hit_24"))
    center_hits = sum(1 for record in records if record.get("center24"))
    errors = [
        float(record["px_error"])
        for record in records
        if record.get("px_error") is not None
    ]
    total = (
        int(rows_total)
        if rows_total is not None
        else count + int(missing_images) + int(row_errors)
    )
    median_error = statistics.median(errors) if errors else None
    mean_error = sum(errors) / len(errors) if errors else None
    bbox_hit_rate = bbox_hits / count if count else 0.0
    return {
        "n": count,
        "rows_total": total,
        "missing_images": int(missing_images),
        "row_errors": int(row_errors),
        "parse_rate": parsed / count if count else 0.0,
        "action_type_acc": type_hits / count if count else 0.0,
        "bbox_hit": bbox_hit_rate,
        "bbox_hit_rate": bbox_hit_rate,
        "bbox_hit_count": int(bbox_hits),
        "point_hit_24": point_hits / count if count else 0.0,
        "point_hit_24_count": int(point_hits),
        "center24": center_hits / count if count else 0.0,
        "center24_count": int(center_hits),
        "median_px_error": median_error,
        "mean_px_error": mean_error,
        "median_point_px_error": median_error,
        "mean_point_px_error": mean_error,
        "px_error_n": len(errors),
    }


def _gui_prediction_dump_record(
    meta: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    result: Any,
) -> dict[str, Any]:
    text = evaluation.get("text")
    if text is None and isinstance(result, Mapping) and isinstance(result.get("text"), str):
        text = result["text"]
    return {
        "kind": "gui",
        "benchmark": meta.get("benchmark"),
        "id": meta.get("id"),
        "task": meta.get("task"),
        "image": meta.get("image"),
        "screen_size": meta.get("screen_size"),
        "expected_action_type": meta.get("expected_action_type"),
        "gt_bbox": meta.get("bbox"),
        "gt_point": meta.get("point"),
        "reference_point": meta.get("reference_point"),
        "parse_ok": evaluation.get("parse_ok"),
        "parse_error": evaluation.get("parse_error"),
        "pred_action_type": evaluation.get("pred_action_type"),
        "pred_point": evaluation.get("pred_point"),
        "pred_point_norm": _pred_point_norm(evaluation, meta.get("screen_size")),
        "pred_actions": evaluation.get("pred_actions"),
        "text": text,
        "thought": evaluation.get("thought"),
        "raw_confidence": evaluation.get("raw_confidence"),
        "confidence": evaluation.get("confidence"),
        "action_type_ok": evaluation.get("action_type_ok"),
        "bbox_hit": evaluation.get("bbox_hit"),
        "point_hit_24": evaluation.get("point_hit_24"),
        "center24": evaluation.get("center24"),
        "px_error": evaluation.get("px_error"),
    }


def _pred_point_norm(
    evaluation: Mapping[str, Any], screen_size: Any
) -> list[int] | None:
    point = evaluation.get("pred_point")
    actions = evaluation.get("pred_actions") or []
    if point is None or not isinstance(screen_size, (list, tuple)) or len(screen_size) < 2:
        return None
    for action in actions:
        if isinstance(action, Mapping) and _is_number(action.get("x")) and _is_number(action.get("y")):
            return [int(action["x"]), int(action["y"])]
    return None


# ---------------------------------------------------------------------------
# Canonical v2 action comparison and geometry metrics


def extract_gold_actions(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return validated canonical v3 gold actions from a v2 eval record."""
    actions = _row_target_actions(record)
    if not actions:
        raise RowError("record has no target action or actions")
    try:
        return [validate_v3_action(action) for action in actions]
    except Exception as exc:  # noqa: BLE001
        raise RowError(f"invalid gold action: {exc}") from exc


def _box_px(
    action: Mapping[str, Any], width: int, height: int
) -> tuple[float, float, float, float] | None:
    values = [action.get("x"), action.get("y"), action.get("to_x"), action.get("to_y")]
    if not all(_is_number(value) for value in values):
        return None
    x, y, to_x, to_y = (float(value) for value in values)
    x1, x2 = sorted((float(_norm_to_pixel(x, width)), float(_norm_to_pixel(to_x, width))))
    y1, y2 = sorted((float(_norm_to_pixel(y, height)), float(_norm_to_pixel(to_y, height))))
    return x1, y1, x2, y2


def _box_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    inter_x1 = max(first[0], second[0])
    inter_y1 = max(first[1], second[1])
    inter_x2 = min(first[2], second[2])
    inter_y2 = min(first[3], second[3])
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 1.0 if first == second else 0.0
    return inter_area / union


def _box_corner_error_px(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    corners_a = (
        (first[0], first[1]),
        (first[2], first[1]),
        (first[0], first[3]),
        (first[2], first[3]),
    )
    corners_b = (
        (second[0], second[1]),
        (second[2], second[1]),
        (second[0], second[3]),
        (second[2], second[3]),
    )
    return sum(
        math.hypot(a[0] - b[0], a[1] - b[1])
        for a, b in zip(corners_a, corners_b)
    ) / 4.0


def _point_px(
    action: Mapping[str, Any], width: int, height: int
) -> tuple[float, float] | None:
    raw_x = action.get("x")
    raw_y = action.get("y")
    if not (_is_number(raw_x) and _is_number(raw_y)):
        return None
    return (
        float(_norm_to_pixel(raw_x, width)),
        float(_norm_to_pixel(raw_y, height)),
    )


def _circle_center_px(
    action: Mapping[str, Any], width: int, height: int
) -> tuple[float, float] | None:
    return _point_px(action, width, height)


def _circle_radius_px(
    action: Mapping[str, Any], width: int, height: int
) -> float | None:
    radius = action.get("radius")
    if _is_number(radius):
        return float(int(round(float(radius) * (width - 1) / 1000.0)))
    center = _point_px(action, width, height)
    if center is None:
        return None
    raw_tx = action.get("to_x")
    raw_ty = action.get("to_y")
    if not (_is_number(raw_tx) and _is_number(raw_ty)):
        return None
    # Circle encoded as center + edge point: radius is the pixel distance.
    edge_x = float(_norm_to_pixel(raw_tx, width))
    edge_y = float(_norm_to_pixel(raw_ty, height))
    return math.hypot(edge_x - center[0], edge_y - center[1])


def _endpoints_px(
    action: Mapping[str, Any], width: int, height: int
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    start = _point_px(action, width, height)
    if start is None:
        return None
    raw_tx = action.get("to_x")
    raw_ty = action.get("to_y")
    if not (_is_number(raw_tx) and _is_number(raw_ty)):
        return None
    end = (
        float(_norm_to_pixel(raw_tx, width)),
        float(_norm_to_pixel(raw_ty, height)),
    )
    return start, end


def _trajectory_points_px(
    action: Mapping[str, Any], width: int, height: int
) -> list[tuple[float, float]] | None:
    points = action.get("points")
    if not isinstance(points, list) or not points:
        return None
    converted: list[tuple[float, float]] = []
    for point in points:
        if (
            not isinstance(point, (list, tuple))
            or len(point) < 2
            or not _is_number(point[0])
            or not _is_number(point[1])
        ):
            return None
        converted.append(
            (
                float(_norm_to_pixel(point[0], width)),
                float(_norm_to_pixel(point[1], height)),
            )
        )
    return converted


def _chamfer_px(
    first: Sequence[tuple[float, float]], second: Sequence[tuple[float, float]]
) -> float | None:
    if not first or not second:
        return None

    def directional(src: Sequence[tuple[float, float]], dst: Sequence[tuple[float, float]]) -> float:
        distances = [
            min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in dst) for p in src
        ]
        return sum(distances) / len(distances)

    return 0.5 * (directional(first, second) + directional(second, first))


def _geometry_category(action: Mapping[str, Any]) -> str | None:
    action_type = action.get("type")
    if action_type == "annotate":
        shape = str(action.get("shape") or "").lower()
        if shape in BOX_SHAPES:
            return "box"
        if shape == "circle":
            return "circle"
        if shape in LINE_SHAPES:
            return "line"
        if shape == "polyline":
            return "trajectory"
        return None
    if action_type == "drag":
        return "drag"
    if action_type in POINTER_TYPES:
        return "pointer"
    if action_type in {"ink", "append"}:
        return "trajectory"
    return None


def geometry_metrics_for_pair(
    predicted: Mapping[str, Any],
    gold: Mapping[str, Any],
    width: int,
    height: int,
) -> dict[str, list[float]]:
    """Compute per-metric geometry error samples for one aligned action pair."""
    samples: dict[str, list[float]] = {key: [] for key in GEOMETRY_KEYS}
    if not isinstance(predicted, Mapping) or not isinstance(gold, Mapping):
        return samples
    if predicted.get("type") != gold.get("type"):
        return samples
    category = _geometry_category(gold)
    if category is None or _geometry_category(predicted) != category:
        return samples

    if category == "box":
        pred_box = _box_px(predicted, width, height)
        gold_box = _box_px(gold, width, height)
        if pred_box is not None and gold_box is not None:
            samples["box_iou"].append(_box_iou(pred_box, gold_box))
            samples["box_corner_px"].append(_box_corner_error_px(pred_box, gold_box))
    elif category == "circle":
        pred_center = _circle_center_px(predicted, width, height)
        gold_center = _circle_center_px(gold, width, height)
        if pred_center is not None and gold_center is not None:
            samples["circle_center_px"].append(
                math.hypot(
                    pred_center[0] - gold_center[0],
                    pred_center[1] - gold_center[1],
                )
            )
            pred_radius = _circle_radius_px(predicted, width, height)
            gold_radius = _circle_radius_px(gold, width, height)
            if pred_radius is not None and gold_radius is not None:
                samples["circle_radius_px"].append(abs(pred_radius - gold_radius))
    elif category == "line":
        pred_points = _endpoints_px(predicted, width, height)
        gold_points = _endpoints_px(gold, width, height)
        if pred_points is not None and gold_points is not None:
            start_error = math.hypot(
                pred_points[0][0] - gold_points[0][0],
                pred_points[0][1] - gold_points[0][1],
            )
            end_error = math.hypot(
                pred_points[1][0] - gold_points[1][0],
                pred_points[1][1] - gold_points[1][1],
            )
            samples["line_endpoint_px"].append(0.5 * (start_error + end_error))
    elif category == "drag":
        pred_points = _endpoints_px(predicted, width, height)
        gold_points = _endpoints_px(gold, width, height)
        if pred_points is not None and gold_points is not None:
            start_error = math.hypot(
                pred_points[0][0] - gold_points[0][0],
                pred_points[0][1] - gold_points[0][1],
            )
            end_error = math.hypot(
                pred_points[1][0] - gold_points[1][0],
                pred_points[1][1] - gold_points[1][1],
            )
            samples["drag_endpoint_px"].append(0.5 * (start_error + end_error))
    elif category == "pointer":
        pred_point = _point_px(predicted, width, height)
        gold_point = _point_px(gold, width, height)
        if pred_point is not None and gold_point is not None:
            samples["click_endpoint_px"].append(
                math.hypot(
                    pred_point[0] - gold_point[0],
                    pred_point[1] - gold_point[1],
                )
            )
    elif category == "trajectory":
        pred_points = _trajectory_points_px(predicted, width, height)
        gold_points = _trajectory_points_px(gold, width, height)
        distance = _chamfer_px(pred_points or [], gold_points or [])
        if distance is not None:
            samples["trajectory_px"].append(distance)
        if pred_points and gold_points and min(len(pred_points), len(gold_points)) >= 2:
            samples["trajectory_endpoint_px"].append(
                (math.dist(pred_points[0], gold_points[0])
                 + math.dist(pred_points[-1], gold_points[-1])) / 2
            )
    return samples


def _summarize_values(values: Sequence[float]) -> dict[str, Any]:
    numeric = [float(value) for value in values]
    if not numeric:
        return {"mean": None, "median": None, "n": 0}
    return {
        "mean": sum(numeric) / len(numeric),
        "median": statistics.median(numeric),
        "n": len(numeric),
    }


def summarize_geometry(
    geometry: Mapping[str, Iterable[float]] | None,
) -> dict[str, dict[str, Any]]:
    source = geometry or {}
    summary: dict[str, dict[str, Any]] = {}
    for key in GEOMETRY_KEYS:
        summary[key] = _summarize_values(list(source.get(key) or []))
    # Convenience aliases: the detailed metric list names some keys with an
    # explicit ``_error`` suffix while the compact nested schema omits it.
    aliases = {
        "box_corner_px_error": "box_corner_px",
        "circle_center_px_error": "circle_center_px",
        "circle_radius_px_error": "circle_radius_px",
        "line_endpoint_px_error": "line_endpoint_px",
        "trajectory_px_error": "trajectory_px",
        "trajectory_endpoint_px_error": "trajectory_endpoint_px",
        "drag_endpoint_px_error": "drag_endpoint_px",
        "click_endpoint_px_error": "click_endpoint_px",
        "pointer_px": "click_endpoint_px",
        "pointer_px_error": "click_endpoint_px",
    }
    for alias, key in aliases.items():
        summary[alias] = dict(summary[key])
    return summary


# ---------------------------------------------------------------------------
# Canonical v2 evaluation items and aggregation


def resolve_v2_record(
    row: Mapping[str, Any],
    *,
    manifest_path: str | os.PathLike[str] | None = None,
    image_roots: Iterable[str | os.PathLike[str]] = (),
    dataset_name: str = "",
    index: int | None = None,
) -> dict[str, Any]:
    """Resolve a canonical v2 eval row into an absolute-path record + gold."""
    if not isinstance(row, Mapping):
        raise RowError("row must be a JSON object")
    row_id = str(row.get("id", row.get("task_id", f"{dataset_name}:{index}")))
    try:
        gold_actions = extract_gold_actions(row)
    except RowError:
        raise

    record = dict(row)
    image_ref = row.get("image", row.get("image_path"))
    if not isinstance(image_ref, (str, os.PathLike)) or not os.fspath(image_ref).strip():
        raise MissingImageError(f"row {row_id}: missing image field")
    image_path = resolve_image_reference(
        image_ref, manifest_path=manifest_path, image_roots=image_roots
    )
    if image_path is None:
        raise MissingImageError(f"row {row_id}: image not found: {image_ref!r}")
    record["image"] = str(image_path)

    prev_ref = row.get("prev_image", row.get("prev_image_path"))
    if prev_ref is not None and str(prev_ref).strip():
        prev_path = resolve_image_reference(
            prev_ref, manifest_path=manifest_path, image_roots=image_roots
        )
        if prev_path is None:
            raise MissingImageError(
                f"row {row_id}: prev_image not found: {prev_ref!r}"
            )
        record["prev_image"] = str(prev_path)
    elif "prev_image" in record:
        record["prev_image"] = None

    screen = _screen_size_from_row(row, image_path) or [1280, 800]
    record["screen_size"] = [int(screen[0]), int(screen[1])]

    task = _row_task_text(row)
    if not task:
        raise RowError(f"row {row_id}: missing task/instruction")
    record["task"] = task

    target = record.get("target")
    if isinstance(target, dict):
        target_copy = dict(target)
        if isinstance(target.get("actions"), list):
            target_copy["actions"] = gold_actions
        elif isinstance(target.get("action"), dict):
            target_copy["action"] = gold_actions[0]
        record["target"] = target_copy
    else:
        record["target"] = {
            "thought": "",
            "message": "",
            "actions" if len(gold_actions) > 1 else "action": (
                gold_actions if len(gold_actions) > 1 else gold_actions[0]
            ),
        }
    record["target_kind"] = record.get("target_kind") or (
        "chunk" if len(gold_actions) > 1 else "single"
    )
    if len(gold_actions) > 1 and "chunk_len" not in record:
        record["chunk_len"] = len(gold_actions)

    return {
        "record": record,
        "gold_actions": gold_actions,
        "screen_size": [int(screen[0]), int(screen[1])],
        "dataset": dataset_name,
    }


def build_v2_eval_item(
    row: Mapping[str, Any],
    result: Any,
    *,
    dataset_name: str = "",
    output_format: str = "compact",
    gold_actions: Sequence[Mapping[str, Any]] | None = None,
    screen_size: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compare one generated v2 result against a canonical eval row."""
    gold = (
        [validate_v3_action(action) for action in gold_actions]
        if gold_actions is not None
        else extract_gold_actions(row)
    )
    if not gold:
        raise RowError("empty gold actions")
    screen = (
        _valid_extent_pair(list(screen_size))
        if screen_size is not None
        else None
    ) or _valid_extent_pair(row.get("screen_size")) or _valid_extent_pair(
        row.get("image_size")
    )
    if screen is None:
        screen = [1280, 800]
    width, height = int(screen[0]), int(screen[1])

    normalized = normalize_generate_result(result, output_format=output_format)
    parse_ok = normalized["parse_ok"]
    pred = normalized["actions"] if parse_ok else []
    gold_len = len(gold)
    pred_len = len(pred)

    position_matches: list[bool] = []
    for position in range(gold_len):
        match = parse_ok and position < pred_len and pred[position] == gold[position]
        position_matches.append(bool(match))

    accepted_prefix_len = 0
    if parse_ok:
        for position in range(min(gold_len, pred_len)):
            if pred[position] == gold[position]:
                accepted_prefix_len += 1
            else:
                break

    aligned_pairs = list(zip(pred, gold)) if parse_ok else []
    aligned_type_matches = [
        bool(p.get("type") == g.get("type")) for p, g in aligned_pairs
    ]
    geometry: dict[str, list[float]] = {key: [] for key in GEOMETRY_KEYS}
    for pred_action, gold_action in aligned_pairs:
        pair_samples = geometry_metrics_for_pair(pred_action, gold_action, width, height)
        for key, values in pair_samples.items():
            if values:
                geometry.setdefault(key, []).extend(values)

    raw_confidence_value, raw_confidence_fallback = _extract_raw_confidence(result)
    domain = (
        row.get("domain")
        or row.get("category")
        or dataset_name
        or "unknown"
    )
    source_dataset = (
        row.get("source_dataset")
        or row.get("category")
        or dataset_name
        or "unknown"
    )
    target_kind = row.get("target_kind") or ("chunk" if gold_len > 1 else "single")
    first_match = bool(
        parse_ok and pred_len > 0 and pred[0] == gold[0]
    )
    full_match = bool(
        parse_ok
        and pred_len == gold_len
        and gold_len > 0
        and all(pred[position] == gold[position] for position in range(gold_len))
    )
    return {
        "id": row.get("id", row.get("task_id")),
        "dataset": dataset_name or "unknown",
        "domain": str(domain),
        "source_dataset": str(source_dataset),
        "target_kind": str(target_kind),
        "screen_size": [width, height],
        "gold_actions": gold,
        "gold_len": gold_len,
        "pred_actions": pred,
        "pred_len": pred_len,
        "parse_ok": bool(parse_ok),
        "parse_error": normalized["parse_error"],
        "raw_confidence": normalized["raw_confidence"],
        "confidence": normalized["confidence"],
        "raw_confidence_used": raw_confidence_value,
        "raw_confidence_fallback": bool(raw_confidence_fallback),
        "thought": normalized["thought"],
        "text": normalized["text"],
        "length_match": bool(parse_ok and pred_len == gold_len),
        "first_action_match": first_match,
        "full_chunk_match": full_match,
        "position_matches": position_matches,
        "accepted_prefix_len": accepted_prefix_len,
        "first_action_type_match": bool(
            parse_ok
            and pred_len > 0
            and pred[0].get("type") == gold[0].get("type")
        ),
        "aligned_type_matches": aligned_type_matches,
        "geometry": geometry,
        "row": dict(row),
    }


def aggregate_v2_items(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-row v2 comparison items into metric dictionaries."""
    count = len(items)
    parsed = sum(1 for item in items if item.get("parse_ok"))
    length_matches = sum(1 for item in items if item.get("length_match"))
    first_matches = sum(1 for item in items if item.get("first_action_match"))
    full_matches = sum(1 for item in items if item.get("full_chunk_match"))
    first_type_matches = sum(1 for item in items if item.get("first_action_type_match"))

    max_position = 3
    for item in items:
        gold_len = int(item.get("gold_len") or len(item.get("position_matches") or []))
        max_position = max(max_position, gold_len)
    position_hits = [0] * (max_position + 1)
    position_counts = [0] * (max_position + 1)
    for item in items:
        matches = item.get("position_matches") or []
        gold_len = int(item.get("gold_len") or len(matches))
        for position in range(1, gold_len + 1):
            position_counts[position] += 1
            if position - 1 < len(matches) and matches[position - 1]:
                position_hits[position] += 1
    per_position_acc = {
        str(position): (
            position_hits[position] / position_counts[position]
            if position_counts[position]
            else 0.0
        )
        for position in range(1, max_position + 1)
    }
    per_position_n = {
        str(position): position_counts[position]
        for position in range(1, max_position + 1)
    }

    prefix_lengths = [int(item.get("accepted_prefix_len") or 0) for item in items]
    prefix_rates = []
    for item, prefix in zip(items, prefix_lengths):
        gold_len = int(item.get("gold_len") or len(item.get("position_matches") or []))
        prefix_rates.append(prefix / gold_len if gold_len else 0.0)

    aligned_total = 0
    aligned_hits = 0
    for item in items:
        matches = item.get("aligned_type_matches") or []
        aligned_total += len(matches)
        aligned_hits += sum(1 for match in matches if match)

    geometry_values: dict[str, list[float]] = {key: [] for key in GEOMETRY_KEYS}
    for item in items:
        geometry = item.get("geometry") or {}
        for key, values in geometry.items():
            if key not in geometry_values:
                continue
            geometry_values[key].extend(float(value) for value in values)

    return {
        "n": count,
        "parse_rate": parsed / count if count else 0.0,
        "length_match_rate": length_matches / count if count else 0.0,
        "first_action_acc": first_matches / count if count else 0.0,
        "full_chunk_acc": full_matches / count if count else 0.0,
        "per_position_acc": per_position_acc,
        "per_position_n": per_position_n,
        "accepted_prefix_len": (
            sum(prefix_lengths) / count if count else 0.0
        ),
        "accepted_prefix_rate": (
            sum(prefix_rates) / count if count else 0.0
        ),
        "first_action_type_acc": first_type_matches / count if count else 0.0,
        "action_type_acc": aligned_hits / aligned_total if aligned_total else 0.0,
        "aligned_pairs": aligned_total,
        "geometry": summarize_geometry(geometry_values),
    }


def build_v2_metrics(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return overall and grouped v2 metrics (domain, source_dataset, chunk_len)."""
    by_domain: dict[str, list[Mapping[str, Any]]] = {}
    by_source: dict[str, list[Mapping[str, Any]]] = {}
    by_chunk_len: dict[int, list[Mapping[str, Any]]] = {}
    for item in items:
        by_domain.setdefault(str(item.get("domain") or "unknown"), []).append(item)
        by_source.setdefault(
            str(item.get("source_dataset") or "unknown"), []
        ).append(item)
        gold_len = int(item.get("gold_len") or len(item.get("gold_actions") or []))
        by_chunk_len.setdefault(gold_len, []).append(item)

    chunk_lengths = sorted(set(by_chunk_len) | {1, 2, 3})
    return {
        "overall": aggregate_v2_items(items),
        "by_domain": {
            key: aggregate_v2_items(group) for key, group in sorted(by_domain.items())
        },
        "by_source_dataset": {
            key: aggregate_v2_items(group) for key, group in sorted(by_source.items())
        },
        "by_chunk_len": {
            str(length): aggregate_v2_items(by_chunk_len.get(length, []))
            for length in chunk_lengths
        },
    }


# ---------------------------------------------------------------------------
# Calibration sample extraction, fitting, report


def _parse_success_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        if numeric == 0.0:
            return False
        if numeric == 1.0:
            return True
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def extract_explicit_success(row: Mapping[str, Any]) -> tuple[bool | None, str | None]:
    """Return an explicit success label if the row carries one."""
    sources: list[Mapping[str, Any]] = [row]
    meta = row.get("meta")
    if isinstance(meta, Mapping):
        sources.append(meta)
    for source in sources:
        for key in ("rollout_success", "verifier_success", "success"):
            if key in source and source.get(key) is not None:
                parsed = _parse_success_value(source.get(key))
                if parsed is not None:
                    return parsed, key
    return None, None


def _extract_raw_confidence(result: Any) -> tuple[float, bool]:
    """Return ``(raw_confidence, used_fallback_50)`` from a generate result."""
    if not isinstance(result, Mapping):
        return 50.0, True
    value = result.get("raw_confidence", result.get("confidence"))
    if _is_number(value) and 0.0 <= value <= 100.0:
        return float(value), False
    return 50.0, True


def calibration_sample_from_item(
    item: Mapping[str, Any],
    row: Mapping[str, Any] | None = None,
) -> tuple[CalibrationSample, dict[str, Any]]:
    """Build one calibration sample from a v2 eval item and its source row."""
    raw = item.get("raw_confidence_used")
    fallback = bool(item.get("raw_confidence_fallback"))
    if not _is_number(raw):
        raw, fallback = 50.0, True
    raw_value = max(0.0, min(100.0, float(raw)))

    gold_len = int(item.get("gold_len") or len(item.get("gold_actions") or []))
    pred_len = int(item.get("pred_len") or len(item.get("pred_actions") or []))
    parse_ok = bool(item.get("parse_ok"))
    if parse_ok and 1 <= pred_len <= MAX_ACTIONS:
        n_actions = pred_len
        n_source = "response_len"
    else:
        n_actions = min(max(gold_len, 1), MAX_ACTIONS)
        n_source = "gold_chunk_len"

    source_row = row if isinstance(row, Mapping) else item.get("row") or {}
    explicit, label_key = extract_explicit_success(source_row)
    if explicit is not None:
        success = explicit
        success_source = f"explicit:{label_key}"
    else:
        success = bool(item.get("full_chunk_match"))
        success_source = "exact_match_full_response"

    sample = CalibrationSample(raw_value, int(n_actions), bool(success))
    meta = {
        "n_actions_source": n_source,
        "success_source": success_source,
        "raw_confidence_fallback": bool(fallback),
        "gold_len": gold_len,
        "pred_len": pred_len,
        "row_id": item.get("id"),
        "domain": item.get("domain"),
        "source_dataset": item.get("source_dataset"),
    }
    return sample, meta


def precomputed_calibration_sample(
    row: Mapping[str, Any],
) -> tuple[CalibrationSample, dict[str, Any]]:
    """Parse a precomputed calibration row (no image/generation required)."""
    if not isinstance(row, Mapping):
        raise RowError("calibration row must be a JSON object")
    raw_value: float | None = None
    raw_fallback = False
    for key in ("raw_confidence", "confidence"):
        if key in row and row.get(key) is not None:
            value = row.get(key)
            if key == "confidence" and not usable_confidence_score(row):
                raise RowError("calibration requires an observed raw_confidence, not a proxy score")
            if not _is_number(value) or not 0.0 <= value <= 100.0:
                raise RowError(f"calibration {key} must be a finite number in [0, 100]")
            raw_value = float(value)
            break
    if raw_value is None:
        raw_value = 50.0
        raw_fallback = True
    raw_n_actions = row.get("n_actions")
    n_source = "row"
    if raw_n_actions is None:
        actions = _row_target_actions(row)
        raw_n_actions = len(actions) if actions else 1
        n_source = "inferred"
    if (
        isinstance(raw_n_actions, bool)
        or not isinstance(raw_n_actions, int)
        or not 1 <= raw_n_actions <= MAX_ACTIONS
    ):
        raise RowError(
            f"calibration n_actions must be an integer in 1..{MAX_ACTIONS}, got {raw_n_actions!r}"
        )

    explicit, label_key = extract_explicit_success(row)
    if explicit is None:
        raise RowError(
            "precomputed calibration row requires success/rollout_success/verifier_success"
        )
    sample = CalibrationSample(raw_value, int(raw_n_actions), bool(explicit))
    return sample, {
        "n_actions_source": n_source,
        "success_source": f"explicit:{label_key}",
        "raw_confidence_fallback": bool(raw_fallback),
        "row_id": row.get("id"),
    }


def fit_and_export_calibrator(
    samples: Iterable[CalibrationSample | tuple[float, int, bool]],
    path: str | os.PathLike[str],
) -> LengthCalibrator:
    """Fit a joint-semantics per-length calibrator and write pure JSON."""
    materialized = [
        sample
        if isinstance(sample, CalibrationSample)
        else CalibrationSample(sample[0], sample[1], sample[2])
        for sample in samples
    ]
    calibrator = LengthCalibrator(raw_semantics="joint").fit(materialized)
    target = Path(path)
    if target.exists() and target.is_dir():
        target = target / "length_calibrator.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    calibrator.save(target)
    return calibrator


def build_calibration_report(
    samples: Iterable[CalibrationSample | tuple[float, int, bool]],
    calibrator: LengthCalibrator | None = None,
    *,
    target_per_step: float = DEFAULT_TARGET_PER_STEP,
    calibrator_path: str | None = None,
    calibrator_saved: bool = False,
    calibrator_fitted: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the calibration / per-length routing report section."""
    materialized = [
        sample
        if isinstance(sample, CalibrationSample)
        else CalibrationSample(sample[0], sample[1], sample[2])
        for sample in samples
    ]
    active = calibrator if calibrator is not None else LengthCalibrator(raw_semantics="joint")
    observed_lengths = sorted({sample.n_actions for sample in materialized})
    lengths = sorted(set(observed_lengths) | set(active.tables) | {1, 2, 3})

    evaluation = active.evaluate(materialized) if materialized else {}
    per_length: dict[str, dict[str, Any]] = {}
    for length in lengths:
        key = str(length)
        if length in evaluation:
            entry = dict(evaluation[length])
            entry["n"] = int(entry.get("n", 0))
            entry["brier"] = entry.get("mean_brier")
            entry["calibrated_brier"] = entry.get("calibrated_brier")
        else:
            entry = {
                "n": 0,
                "mean_brier": None,
                "brier": None,
                "calibrated_brier": None,
                "mean_raw": None,
                "mean_success": None,
                "ece": None,
                "raw_ece": None,
            }
        per_length[key] = entry

    threshold_map = active.length_thresholds(
        target_per_step=target_per_step, lengths=tuple(lengths)
    )
    thresholds_raw = {
        str(length): round(float(threshold_map[length]), 6) for length in lengths
    }
    target_joint_by_length = {
        str(length): float(target_per_step) ** length for length in lengths
    }
    calibrated_joint_at_threshold = {
        str(length): round(
            float(active.calibrate(threshold_map[length], length)), 9
        )
        for length in lengths
    }

    grouped: dict[int, list[CalibrationSample]] = {}
    for sample in materialized:
        grouped.setdefault(sample.n_actions, []).append(sample)

    grid_values = (0.0, 25.0, 50.0, 75.0, 90.0, 100.0)
    routing_simulation: dict[str, dict[str, Any]] = {}
    for length in lengths:
        group = grouped.get(length, [])
        threshold = float(threshold_map[length])
        routed_l1 = 0
        routed_l2 = 0
        l1_successes = 0
        l2_successes = 0
        for sample in group:
            decision = decide_route(
                active,
                sample.raw_confidence,
                sample.n_actions,
                target_per_step,
            )
            if decision.route == "L1":
                routed_l1 += 1
                l1_successes += 1 if sample.success else 0
            else:
                routed_l2 += 1
                l2_successes += 1 if sample.success else 0
        total = len(group)
        successful = l1_successes + l2_successes
        routing_simulation[str(length)] = {
            "n": total,
            "n_samples": total,
            "threshold_raw": round(threshold, 6),
            "threshold": round(threshold, 6),
            "target_joint": target_joint_by_length[str(length)],
            "routed_l1": routed_l1,
            "routed_l2": routed_l2,
            "l1_count": routed_l1,
            "l2_count": routed_l2,
            "l1": routed_l1,
            "l2": routed_l2,
            "l1_rate": routed_l1 / total if total else None,
            "l2_rate": routed_l2 / total if total else None,
            "observed_success_rate": successful / total if total else None,
            "l1_success_rate": (
                l1_successes / routed_l1 if routed_l1 else None
            ),
            "l2_success_rate": (
                l2_successes / routed_l2 if routed_l2 else None
            ),
            "raw_grid": [
                {
                    "raw": raw,
                    "route": decide_route(
                        active, raw, length, target_per_step
                    ).route,
                }
                for raw in grid_values
            ],
        }

    samples_by_length = {
        str(length): len(grouped.get(length, [])) for length in lengths
    }
    report: dict[str, Any] = {
        "raw_semantics": active.raw_semantics,
        "target_per_step": float(target_per_step),
        "samples_count": len(materialized),
        "samples_by_n_actions": samples_by_length,
        "success_semantics": (
            "explicit rollout_success/verifier_success/success row label when "
            "present, otherwise canonical exact match of the complete response including length"
        ),
        "n_actions_semantics": (
            f"parsed response action count in 1..{MAX_ACTIONS}, otherwise gold chunk length"
        ),
        "per_length": per_length,
        "thresholds_raw": thresholds_raw,
        "target_joint_by_length": target_joint_by_length,
        "calibrated_joint_at_threshold": calibrated_joint_at_threshold,
        "calibrated_joint_by_length": calibrated_joint_at_threshold,
        "routing_simulation": routing_simulation,
        "calibrator_path": str(calibrator_path) if calibrator_path else None,
        "calibrator_saved": bool(calibrator_saved),
        "calibrator_fitted": bool(calibrator_fitted),
    }
    if extra:
        report.update(extra)
    return report


# ---------------------------------------------------------------------------
# MTP draft-layer token acceptance


def _mtp_stack_layers(stack: Any) -> list[Any]:
    if stack is None:
        return []
    layers = getattr(stack, "mtp_layers", None)
    if layers is not None:
        try:
            return list(layers)
        except TypeError:
            return []
    return []


def _mtp_stack_has_layers(stack: Any) -> bool:
    return len(_mtp_stack_layers(stack)) > 0


def _unwrap_base_model(model: Any) -> Any:
    """Return the underlying model exposing decoder layers/final norm."""
    try:
        from training.mtp_stages import find_decoder_layers

        try:
            find_decoder_layers(model)
            return model
        except Exception:  # noqa: BLE001 - try wrappers below
            pass
    except Exception:  # noqa: BLE001 - optional helper
        pass

    current = model
    seen: set[int] = set()
    for _ in range(5):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        base = getattr(current, "base_model", None)
        candidate = getattr(base, "model", None) if base is not None else None
        if candidate is not None and candidate is not base:
            current = candidate
        elif base is not None and base is not current:
            current = base
        else:
            inner = getattr(current, "model", None)
            if inner is not None and inner is not current:
                current = inner
            else:
                break
        try:
            from training.mtp_stages import find_decoder_layers

            find_decoder_layers(current)
            return current
        except Exception:  # noqa: BLE001
            continue
    return current


def _bundle_device(bundle: Any) -> Any:
    device = getattr(bundle, "device", None)
    if device is not None:
        return device
    model = getattr(bundle, "model", None)
    if model is not None and hasattr(model, "parameters"):
        try:
            return next(model.parameters()).device
        except Exception:  # noqa: BLE001
            return None
    return None


def _move_tensors(value: Any, device: Any) -> Any:
    if device is None:
        return value
    try:
        import torch

        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, Mapping):
            return {key: _move_tensors(item, device) for key, item in value.items()}
    except Exception:  # noqa: BLE001
        return value
    return value


def mtp_layer_logits_acceptance(
    logits: Any,
    labels: Any,
    depth: int,
    *,
    ignore_index: int = -100,
) -> dict[str, int]:
    """Compute top-1/top-3 acceptance counts for one MTP depth.

    ``logits`` is aligned as produced by ``MTPStack.forward_layers`` with shape
    ``(B, T - depth - 1, V)``; targets are ``labels[:, depth + 1 : depth + 1 + L]``
    matching :func:`training.mtp_stages.mtp_chunk_loss`.
    """
    import torch

    if not torch.is_tensor(logits) or logits.ndim != 3:
        raise ValueError("logits must be a tensor with shape (batch, valid_len, vocab)")
    if not torch.is_tensor(labels) or labels.ndim != 2:
        raise ValueError("labels must be a tensor with shape (batch, seq)")
    if depth < 1:
        raise ValueError("depth must be >= 1")
    batch, valid_len, _vocab = logits.shape
    total_len = labels.shape[1]
    usable = min(int(valid_len), total_len - int(depth) - 1)
    if usable <= 0:
        return {"n_positions": 0, "top1_correct": 0, "top3_correct": 0}
    usable_logits = logits[:, :usable, :]
    targets = labels[:, depth + 1 : depth + 1 + usable]
    if targets.shape[0] != batch:
        raise ValueError("logits and labels batch sizes differ")
    mask = targets != ignore_index
    n_positions = int(mask.sum().item())
    if n_positions == 0:
        return {"n_positions": 0, "top1_correct": 0, "top3_correct": 0}
    k = min(3, usable_logits.shape[-1])
    topk = usable_logits.topk(k=k, dim=-1).indices
    target_expanded = targets.unsqueeze(-1)
    top1_matches = topk[..., 0] == targets
    topk_matches = (topk == target_expanded).any(dim=-1)
    return {
        "n_positions": n_positions,
        "top1_correct": int((top1_matches & mask).sum().item()),
        "top3_correct": int((topk_matches & mask).sum().item()),
    }


def run_mtp_acceptance(
    bundle: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    image_root: str | os.PathLike[str] | None = None,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Teacher-forced MTP token acceptance on canonical v2 eval records."""
    stack = getattr(bundle, "mtp_stack", None)
    layers = _mtp_stack_layers(stack)
    if not layers:
        return {
            "loaded": False,
            "enabled": False,
            "num_layers": 0,
            "rows_evaluated": 0,
            "rows_skipped": 0,
            "n_positions": 0,
            "layers": [],
            "top1_accept_rate": {},
            "top3_accept_rate": {},
            "errors": [],
        }

    import torch

    from training.mtp_stages import extract_base_mtp_context

    num_layers = len(layers)
    stats = [
        {"n_positions": 0, "top1_correct": 0, "top3_correct": 0}
        for _ in range(num_layers)
    ]
    rows_evaluated = 0
    rows_skipped = 0
    errors: list[str] = []
    model = getattr(bundle, "model", None)
    base_model = _unwrap_base_model(model)
    device = _bundle_device(bundle)
    output_format = getattr(bundle, "output_format", None) or "compact"
    selected = list(records)
    if max_rows is not None and max_rows > 0:
        selected = selected[:max_rows]

    was_training = getattr(model, "training", None)
    if hasattr(model, "eval"):
        model.eval()
    try:
        with torch.no_grad():
            for record in selected:
                try:
                    encoded = bundle.encode_record(
                        record,
                        image_root=image_root,
                        include_target=True,
                        target_format=output_format,
                    )
                    encoded = _move_tensors(encoded, device)
                    input_ids = encoded.get("input_ids")
                    labels = encoded.get("labels")
                    if input_ids is None or labels is None:
                        raise ValueError("encode_record did not return input_ids/labels")
                    attention_mask = encoded.get("attention_mask")
                    position_ids = encoded.get("position_ids")
                    extras = {
                        key: value
                        for key, value in encoded.items()
                        if key
                        not in {
                            "input_ids",
                            "attention_mask",
                            "labels",
                            "position_ids",
                        }
                    }
                    context = extract_base_mtp_context(
                        base_model,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        **extras,
                    )
                    embed_tokens = context.embed_tokens
                    if embed_tokens is None:
                        embed_tokens = getattr(stack, "embed_tokens", None)
                    lm_head = context.lm_head
                    if lm_head is None:
                        lm_head = getattr(stack, "lm_head", None)
                    rotary_emb = context.rotary_emb
                    if rotary_emb is None:
                        rotary_emb = getattr(stack, "rotary_emb", None)
                    outputs = stack.forward_layers(
                        context.hidden_states,
                        input_ids,
                        embed_tokens=embed_tokens,
                        lm_head=lm_head,
                        position_ids=context.position_ids,
                        attention_mask=context.attention_mask,
                        position_embeddings=context.position_embeddings,
                        rotary_emb=rotary_emb,
                        rope_position_ids=context.rope_position_ids,
                    )
                    outputs_list = list(outputs)
                    for layer_index in range(num_layers):
                        output = (
                            outputs_list[layer_index]
                            if layer_index < len(outputs_list)
                            else None
                        )
                        if output is None:
                            continue
                        logits = getattr(output, "logits", None)
                        if logits is None:
                            continue
                        layer_result = mtp_layer_logits_acceptance(
                            logits, labels, layer_index + 1
                        )
                        stats[layer_index]["n_positions"] += layer_result["n_positions"]
                        stats[layer_index]["top1_correct"] += layer_result["top1_correct"]
                        stats[layer_index]["top3_correct"] += layer_result["top3_correct"]
                    rows_evaluated += 1
                except Exception as exc:  # noqa: BLE001 - report per-row failure
                    rows_skipped += 1
                    if len(errors) < 50:
                        row_id = record.get("id") if isinstance(record, Mapping) else None
                        errors.append(f"row {row_id}: {type(exc).__name__}: {exc}")
    finally:
        if was_training is not None and hasattr(model, "train"):
            model.train(bool(was_training))

    layer_reports: list[dict[str, Any]] = []
    top1_rates: dict[str, float | None] = {}
    top3_rates: dict[str, float | None] = {}
    for layer_index, layer_stats in enumerate(stats):
        count = int(layer_stats["n_positions"])
        top1 = layer_stats["top1_correct"] / count if count else None
        top3 = layer_stats["top3_correct"] / count if count else None
        key = str(layer_index + 1)
        top1_rates[key] = top1
        top3_rates[key] = top3
        layer_reports.append(
            {
                "layer": layer_index + 1,
                "depth": layer_index + 1,
                "top1": top1,
                "top3": top3,
                "top1_accept_rate": top1,
                "top3_accept_rate": top3,
                "n_positions": count,
                "top1_correct": int(layer_stats["top1_correct"]),
                "top3_correct": int(layer_stats["top3_correct"]),
            }
        )
    return {
        "loaded": True,
        "enabled": True,
        "num_layers": num_layers,
        "rows_evaluated": rows_evaluated,
        "rows_skipped": rows_skipped,
        "n_positions": sum(item["n_positions"] for item in stats),
        "layers": layer_reports,
        "per_layer": layer_reports,
        "top1_accept_rate": top1_rates,
        "top3_accept_rate": top3_rates,
        "errors": errors,
        "error": errors[0] if errors else None,
    }


# ---------------------------------------------------------------------------
# CLI / orchestration


def _read_checkpoint_meta(path: str | os.PathLike[str] | None) -> dict[str, Any] | None:
    if not path:
        return None
    target = Path(path)
    candidates: list[Path] = []
    if target.is_file():
        candidates.append(target)
    else:
        candidates.append(target / "model_meta.json")
        if target.name == "adapter":
            candidates.append(target.parent / "model_meta.json")
    for candidate in candidates:
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8-sig"))
            except Exception:  # noqa: BLE001 - metadata is optional
                continue
            if isinstance(data, dict):
                return data
    return None


def _output_format_from_meta(meta: Mapping[str, Any] | None) -> str | None:
    if not isinstance(meta, Mapping):
        return None
    for source in (meta, meta.get("config"), meta.get("mock")):
        if not isinstance(source, Mapping):
            continue
        for key in ("output_format", "format"):
            value = source.get(key)
            if value in {"compact", "action_tokens"}:
                return str(value)
    return None


def _meta_has_mock_config(meta: Mapping[str, Any] | None) -> bool:
    if not isinstance(meta, Mapping):
        return False
    return any("mock" in str(key).lower() for key in meta.keys())


def resolve_output_format(args: argparse.Namespace) -> str:
    if getattr(args, "output_format", None) in {"compact", "action_tokens"}:
        return str(args.output_format)
    for candidate in (args.checkpoint, args.model):
        if not candidate:
            continue
        meta = _read_checkpoint_meta(candidate)
        inferred = _output_format_from_meta(meta)
        if inferred:
            return inferred
    return "compact"


def resolve_output_path(args: argparse.Namespace) -> Path:
    if getattr(args, "output", None):
        return Path(args.output)
    base = (
        Path(args.output_dir)
        if getattr(args, "output_dir", None)
        else Path.cwd()
    )
    return base / "eval_report.json"


def _load_bundle_for_args(args: argparse.Namespace, output_format: str) -> Any:
    from training.train_omni_v2 import load_v2_bundle

    checkpoint = getattr(args, "checkpoint", None)
    metadata = _read_checkpoint_meta(checkpoint) or _read_checkpoint_meta(args.model)
    device = getattr(args, "device", None)
    if device in (None, "", "auto"):
        device = None
    kwargs: dict[str, Any] = {
        "output_format": output_format,
        "adapter": checkpoint,
        "dtype": getattr(args, "dtype", "bf16"),
        "load_in_4bit": bool(getattr(args, "load_in_4bit", False)),
        "vision_lora": bool(getattr(args, "vision_lora", False)),
        "device": device,
        "seed": int(getattr(args, "seed", 42)),
        "trust_remote_code": bool(getattr(args, "trust_remote_code", False)),
        "image_max_pixels": int(getattr(args, "image_max_pixels", 0)),
    }
    model_name = str(args.model)
    looks_mock = model_name == "mock-tiny" or "mock" in Path(model_name).name.lower()
    if looks_mock and not _meta_has_mock_config(metadata):
        kwargs["mock_hidden_size"] = int(getattr(args, "mock_hidden_size", 32))
        kwargs["mock_num_layers"] = int(getattr(args, "mock_num_layers", 2))
    return load_v2_bundle(model_name, **kwargs)


def _add_row_error(
    errors: list[dict[str, Any]],
    *,
    kind: str,
    source: str,
    index: int | None,
    row_id: Any,
    error: str,
) -> None:
    errors.append(
        {
            "kind": kind,
            "source": source,
            "index": index,
            "id": str(row_id) if row_id is not None else None,
            "error": error,
        }
    )


def _split_keys(
    row: Mapping[str, Any], manifest: Path, roots: Sequence[Path], hashes: dict[Path, str]
) -> set[tuple[str, str]]:
    """Identify shared records and frames even when a manifest has been copied."""
    keys = {
        (field, str(row[field])) for field in ("id", "task_id", "episode_id")
        if row.get(field) is not None and str(row[field]).strip()
    }
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    identities = [row.get(k) for k in ("id", "source_id", "task_id")] + list(row_dependency_ids(row))
    keys.update(("base_task_id", base_task_id(value)) for value in identities if value and base_task_id(value))
    for field in ("task", "instruction", "prompt"):
        text = normalize_task_text(row.get(field))
        if text:
            keys.add(("task_text", text))
    for field in ("image", "prev_image"):
        declared = row.get(f"{field}_sha256") or meta.get(f"{field}_sha256")
        if declared:
            keys.add(("frame", str(declared).lower()))
    for ref in row_image_refs(row):
        path = resolve_image_reference(ref, manifest_path=manifest, image_roots=roots)
        if path is not None:
            if path not in hashes:
                hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            keys.add(("frame", hashes[path]))
    return keys


def _write_predictions_dump(path: str | os.PathLike[str], records: Sequence[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        target.write_text(
            json.dumps(list(records), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_evaluation(
    args: argparse.Namespace,
    bundle: Any,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run all requested evaluations and return the JSON report dictionary."""
    output_path = output_path or resolve_output_path(args)
    image_roots = [Path(root) for root in (getattr(args, "image_root", None) or [])]
    max_records = int(getattr(args, "max_records", 0) or 0)
    max_new_tokens = int(getattr(args, "max_new_tokens", 128))
    resolved_format = resolve_output_format(args)
    bundle_format = getattr(bundle, "output_format", None) or resolved_format
    target_per_step = float(
        getattr(args, "target_per_step", DEFAULT_TARGET_PER_STEP)
    )

    row_errors: list[dict[str, Any]] = []
    prediction_dump: list[dict[str, Any]] = []
    dump_enabled = bool(getattr(args, "dump_predictions", None))
    fit_requested = (
        getattr(args, "fit_calibrator", None) is not None
        or getattr(args, "calibrator_out", None) is not None
    )
    calibration_paths = list(getattr(args, "calibration_data", None) or []) + list(
        getattr(args, "calibration_jsonl", None) or []
    )
    if fit_requested and not calibration_paths:
        raise CalibrationSplitError("fitting requires separate --calibration-jsonl or --calibration-data")
    eval_files: set[Path] = set()
    eval_keys: set[tuple[str, str]] = set()
    frame_hashes: dict[Path, str] = {}

    def reserve_evaluation_rows(manifest: Path, rows: Sequence[Any]) -> None:
        if fit_requested:
            eval_files.add(manifest.resolve())
            for row in rows:
                if isinstance(row, Mapping):
                    eval_keys.update(_split_keys(row, manifest, image_roots, frame_hashes))

    # ---- GUI benchmarks -------------------------------------------------
    benchmark_specs: list[tuple[str, str]] = []
    if getattr(args, "gc73", None):
        benchmark_specs.append(("gc73", str(args.gc73)))
    if getattr(args, "videocua120", None):
        benchmark_specs.append(("videocua120", str(args.videocua120)))
    if getattr(args, "osworldg", None):
        benchmark_specs.append(("osworldg", str(args.osworldg)))
    for spec in getattr(args, "benchmark", None) or []:
        if "=" not in spec:
            raise ValueError(f"--benchmark expects name=path, got {spec!r}")
        name, _, path = spec.partition("=")
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"--benchmark expects name=path, got {spec!r}")
        benchmark_specs.append((name, path))
    seen_benchmarks: set[str] = set()
    for name, _path in benchmark_specs:
        if name in seen_benchmarks:
            raise ValueError(f"duplicate benchmark name {name!r}")
        seen_benchmarks.add(name)

    gui_benchmarks: dict[str, dict[str, Any]] = {}
    gui_all_scored: list[dict[str, Any]] = []
    gui_missing_total = 0
    gui_row_errors_total = 0
    gui_rows_total_total = 0

    for benchmark_name, manifest_path_str in benchmark_specs:
        manifest_path = Path(manifest_path_str)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"benchmark manifest not found: {manifest_path}")
        load_errors: list[str] = []
        raw_rows = load_json_rows(manifest_path, errors=load_errors)
        reserve_evaluation_rows(manifest_path, raw_rows)
        for message in load_errors:
            gui_row_errors_total += 1
            _add_row_error(
                row_errors,
                kind="benchmark",
                source=benchmark_name,
                index=None,
                row_id=None,
                error=message,
            )
            _warn(f"{benchmark_name}: {message}")
        rows_total = len(raw_rows) + len(load_errors)
        if max_records > 0:
            raw_rows = raw_rows[:max_records]
        benchmark_missing = 0
        benchmark_errors = len(load_errors)
        scored: list[dict[str, Any]] = []
        _log(
            f"evaluating GUI benchmark {benchmark_name}: {manifest_path} "
            f"({len(raw_rows)} rows)"
        )
        for index, row in enumerate(raw_rows):
            try:
                normalized = normalize_gui_row(
                    row,
                    manifest_path=manifest_path,
                    image_roots=image_roots,
                    benchmark=benchmark_name,
                    index=index,
                )
            except MissingImageError as exc:
                benchmark_missing += 1
                _warn(str(exc))
                continue
            except RowError as exc:
                benchmark_errors += 1
                _add_row_error(
                    row_errors,
                    kind="benchmark",
                    source=benchmark_name,
                    index=index,
                    row_id=row.get("id") if isinstance(row, Mapping) else None,
                    error=str(exc),
                )
                _warn(f"{benchmark_name}[{index}]: {exc}")
                continue
            normalized_record = normalized["record"]
            meta = normalized["meta"]
            try:
                result = bundle.generate(
                    normalized_record,
                    image_root=None,
                    max_new_tokens=max_new_tokens,
                )
            except Exception as exc:  # noqa: BLE001 - skip row on generation failure
                benchmark_errors += 1
                _add_row_error(
                    row_errors,
                    kind="benchmark",
                    source=benchmark_name,
                    index=index,
                    row_id=meta.get("id"),
                    error=f"generate failed: {type(exc).__name__}: {exc}",
                )
                _warn(f"{benchmark_name}[{index}] generate failed: {exc}")
                continue
            evaluation = evaluate_gui_prediction(
                meta, result, output_format=bundle_format
            )
            scored_row = {
                **meta,
                **evaluation,
                "benchmark": benchmark_name,
            }
            scored.append(scored_row)
            if dump_enabled:
                prediction_dump.append(
                    _gui_prediction_dump_record(meta, evaluation, result)
                )
        metrics = summarize_gui_records(
            scored,
            missing_images=benchmark_missing,
            row_errors=benchmark_errors,
            rows_total=rows_total,
        )
        gui_benchmarks[benchmark_name] = metrics
        gui_all_scored.extend(scored)
        gui_missing_total += benchmark_missing
        gui_row_errors_total += benchmark_errors
        gui_rows_total_total += rows_total
        _log(
            f"{benchmark_name}: n={metrics['n']} parse={metrics['parse_rate']:.3f} "
            f"hit={metrics['bbox_hit_rate']:.3f} missing={benchmark_missing}"
        )

    gui_overall = summarize_gui_records(
        gui_all_scored,
        missing_images=gui_missing_total,
        row_errors=gui_row_errors_total,
        rows_total=gui_rows_total_total,
    )

    # ---- v2 multi-domain eval sets -------------------------------------
    v2_items: list[dict[str, Any]] = []
    v2_missing = 0
    v2_row_errors = 0
    v2_datasets: list[dict[str, Any]] = []
    mtp_records: list[dict[str, Any]] = []
    calibration_samples: list[tuple[CalibrationSample, dict[str, Any]]] = []
    fit_samples: list[tuple[CalibrationSample, dict[str, Any]]] = []
    extra_samples = fit_samples if fit_requested else calibration_samples

    for domain_path in getattr(args, "eval_domains", None) or []:
        eval_file = resolve_eval_domain_path(domain_path)
        dataset_name = eval_file.parent.name or eval_file.stem
        load_errors = []
        raw_rows = load_json_rows(eval_file, errors=load_errors)
        reserve_evaluation_rows(eval_file, raw_rows)
        for message in load_errors:
            v2_row_errors += 1
            _add_row_error(
                row_errors,
                kind="v2",
                source=str(eval_file),
                index=None,
                row_id=None,
                error=message,
            )
            _warn(f"{eval_file}: {message}")
        if max_records > 0:
            raw_rows = raw_rows[:max_records]
        dataset_items: list[dict[str, Any]] = []
        dataset_missing = 0
        dataset_errors = len(load_errors)
        _log(
            f"evaluating v2 domain {dataset_name}: {eval_file} ({len(raw_rows)} rows)"
        )
        for index, row in enumerate(raw_rows):
            try:
                resolved = resolve_v2_record(
                    row,
                    manifest_path=eval_file,
                    image_roots=image_roots,
                    dataset_name=dataset_name,
                    index=index,
                )
            except MissingImageError as exc:
                v2_missing += 1
                dataset_missing += 1
                _warn(str(exc))
                continue
            except RowError as exc:
                v2_row_errors += 1
                dataset_errors += 1
                _add_row_error(
                    row_errors,
                    kind="v2",
                    source=str(eval_file),
                    index=index,
                    row_id=row.get("id") if isinstance(row, Mapping) else None,
                    error=str(exc),
                )
                _warn(f"{dataset_name}[{index}]: {exc}")
                continue
            record = resolved["record"]
            try:
                result = bundle.generate(
                    record,
                    image_root=None,
                    max_new_tokens=max_new_tokens,
                )
            except Exception as exc:  # noqa: BLE001
                v2_row_errors += 1
                dataset_errors += 1
                _add_row_error(
                    row_errors,
                    kind="v2",
                    source=str(eval_file),
                    index=index,
                    row_id=record.get("id"),
                    error=f"generate failed: {type(exc).__name__}: {exc}",
                )
                _warn(f"{dataset_name}[{index}] generate failed: {exc}")
                continue
            item = build_v2_eval_item(
                record,
                result,
                dataset_name=dataset_name,
                output_format=bundle_format,
                gold_actions=resolved["gold_actions"],
                screen_size=resolved["screen_size"],
            )
            item["dataset"] = dataset_name
            dataset_items.append(item)
            sample, sample_meta = calibration_sample_from_item(item, record)
            calibration_samples.append((sample, {"source": f"eval:{dataset_name}", **sample_meta}))
            if getattr(args, "mtp_acceptance", None) is not False:
                mtp_records.append(record)
            if dump_enabled:
                prediction_dump.append(
                    {
                        "kind": "v2",
                        "dataset": dataset_name,
                        "id": item.get("id"),
                        "domain": item.get("domain"),
                        "source_dataset": item.get("source_dataset"),
                        "target_kind": item.get("target_kind"),
                        "screen_size": item.get("screen_size"),
                        "parse_ok": item.get("parse_ok"),
                        "parse_error": item.get("parse_error"),
                        "pred_actions": item.get("pred_actions"),
                        "gold_actions": item.get("gold_actions"),
                        "first_action_match": item.get("first_action_match"),
                        "full_chunk_match": item.get("full_chunk_match"),
                        "position_matches": item.get("position_matches"),
                        "accepted_prefix_len": item.get("accepted_prefix_len"),
                        "raw_confidence": item.get("raw_confidence"),
                        "confidence": item.get("confidence"),
                        "text": item.get("text"),
                        "thought": item.get("thought"),
                    }
                )
        v2_items.extend(dataset_items)
        v2_datasets.append(
            {
                "name": dataset_name,
                "path": str(eval_file),
                "n": len(dataset_items),
                "rows_total": len(raw_rows) + len(load_errors),
                "missing_images": dataset_missing,
                "row_errors": dataset_errors,
            }
        )
        metrics = aggregate_v2_items(dataset_items)
        _log(
            f"{dataset_name}: n={metrics['n']} parse={metrics['parse_rate']:.3f} "
            f"first={metrics['first_action_acc']:.3f} "
            f"full={metrics['full_chunk_acc']:.3f} missing={dataset_missing}"
        )

    v2_metrics = build_v2_metrics(v2_items)
    v2_overall = v2_metrics["overall"]
    v2_section = {
        "overall": v2_overall,
        "by_domain": v2_metrics["by_domain"],
        "by_source_dataset": v2_metrics["by_source_dataset"],
        "by_chunk_len": v2_metrics["by_chunk_len"],
        "n": v2_overall["n"],
        "missing_images": v2_missing,
        "row_errors": v2_row_errors,
        "datasets": v2_datasets,
        "geometry": v2_overall["geometry"],
    }

    # ---- optional calibration-data / calibration-jsonl ------------------
    calibration_missing = 0
    calibration_row_errors = 0
    for calibration_path in calibration_paths:
        try:
            cal_file = resolve_eval_domain_path(calibration_path)
        except (FileNotFoundError, ValueError) as exc:
            calibration_row_errors += 1
            _add_row_error(
                row_errors,
                kind="calibration",
                source=str(calibration_path),
                index=None,
                row_id=None,
                error=str(exc),
            )
            _warn(f"calibration data {calibration_path}: {exc}")
            continue
        if cal_file.resolve() in eval_files:
            raise CalibrationSplitError(f"calibration manifest also used for evaluation: {cal_file}")
        load_errors = []
        raw_rows = load_json_rows(cal_file, errors=load_errors)
        for message in load_errors:
            calibration_row_errors += 1
            _add_row_error(
                row_errors,
                kind="calibration",
                source=str(cal_file),
                index=None,
                row_id=None,
                error=message,
            )
            _warn(f"{cal_file}: {message}")
        if max_records > 0:
            raw_rows = raw_rows[:max_records]
        source_label = f"calibration:{cal_file.name}"
        _log(f"evaluating calibration data {cal_file} ({len(raw_rows)} rows)")
        for index, row in enumerate(raw_rows):
            if not isinstance(row, Mapping):
                calibration_row_errors += 1
                _add_row_error(
                    row_errors,
                    kind="calibration",
                    source=str(cal_file),
                    index=index,
                    row_id=None,
                    error="row is not a JSON object",
                )
                continue
            if fit_requested:
                if has_review_blocker(row):
                    raise CalibrationSplitError(f"{cal_file}[{index}] has a blocked review decision")
                overlap = eval_keys & _split_keys(row, cal_file, image_roots, frame_hashes)
                if overlap:
                    field, _ = min(overlap)
                    raise CalibrationSplitError(
                        f"{cal_file}[{index}] overlaps evaluation data ({field})"
                    )
            has_image = bool(row.get("image") or row.get("image_path"))
            has_explicit_success = extract_explicit_success(row)[0] is not None
            has_explicit_conf = any(
                key in row and row.get(key) is not None
                for key in ("raw_confidence", "confidence")
            )
            has_target_actions = bool(_row_target_actions(row))
            precomputed = (
                bool(row.get("precomputed"))
                or not has_image
                or (not has_target_actions and has_explicit_conf and has_explicit_success)
            )
            if precomputed:
                try:
                    sample, sample_meta = precomputed_calibration_sample(row)
                except RowError as exc:
                    calibration_row_errors += 1
                    _add_row_error(
                        row_errors,
                        kind="calibration",
                        source=str(cal_file),
                        index=index,
                        row_id=row.get("id"),
                        error=str(exc),
                    )
                    _warn(f"{cal_file}[{index}]: {exc}")
                    continue
                extra_samples.append((sample, {"source": source_label, **sample_meta}))
                continue
            try:
                resolved = resolve_v2_record(
                    row,
                    manifest_path=cal_file,
                    image_roots=image_roots,
                    dataset_name=f"calibration:{cal_file.parent.name or cal_file.stem}",
                    index=index,
                )
            except MissingImageError as exc:
                calibration_missing += 1
                _warn(str(exc))
                continue
            except RowError as exc:
                calibration_row_errors += 1
                _add_row_error(
                    row_errors,
                    kind="calibration",
                    source=str(cal_file),
                    index=index,
                    row_id=row.get("id"),
                    error=str(exc),
                )
                _warn(f"{cal_file}[{index}]: {exc}")
                continue
            record = resolved["record"]
            try:
                result = bundle.generate(
                    record,
                    image_root=None,
                    max_new_tokens=max_new_tokens,
                )
            except Exception as exc:  # noqa: BLE001
                calibration_row_errors += 1
                _add_row_error(
                    row_errors,
                    kind="calibration",
                    source=str(cal_file),
                    index=index,
                    row_id=record.get("id"),
                    error=f"generate failed: {type(exc).__name__}: {exc}",
                )
                _warn(f"{cal_file}[{index}] generate failed: {exc}")
                continue
            item = build_v2_eval_item(
                record,
                result,
                dataset_name=source_label,
                output_format=bundle_format,
                gold_actions=resolved["gold_actions"],
                screen_size=resolved["screen_size"],
            )
            sample, sample_meta = calibration_sample_from_item(item, record)
            extra_samples.append((sample, {"source": source_label, **sample_meta}))

    # ---- fit / export calibrator ---------------------------------------
    sample_objects = [sample for sample, _meta in calibration_samples]
    samples_by_source = Counter(meta["source"] for _, meta in calibration_samples)
    n_actions_sources = Counter(meta["n_actions_source"] for _, meta in calibration_samples)
    success_sources = Counter(meta["success_source"] for _, meta in calibration_samples)
    raw_fallback_count = sum(
        1
        for sample, meta in calibration_samples
        if meta.get("raw_confidence_fallback")
    )
    # The score, outcome and length must describe an observed response.
    eligible = [
        (sample, meta) for sample, meta in fit_samples
        if not meta["raw_confidence_fallback"]
        and meta["success_source"].startswith("explicit:")
        and meta["n_actions_source"] in {"row", "response_len"}
    ]
    calibrator = LengthCalibrator(raw_semantics="joint")
    calibrator_path: str | None = None
    calibrator_saved = False
    calibrator_fitted = False
    fit_error: str | None = None
    if fit_requested:
        if eligible:
            try:
                fit_value = getattr(args, "fit_calibrator", None)
                if fit_value:
                    target_path = Path(fit_value)
                elif getattr(args, "calibrator_out", None):
                    target_path = Path(args.calibrator_out)
                else:
                    target_path = output_path.parent / "length_calibrator.json"
                if target_path.exists() and target_path.is_dir():
                    target_path = target_path / "length_calibrator.json"
                calibrator = fit_and_export_calibrator((sample for sample, _ in eligible), target_path)
                calibrator_path = str(target_path)
                calibrator_saved = True
                calibrator_fitted = True
                _log(
                    f"fit per-length calibrator on {len(eligible)} samples -> {target_path}"
                )
            except Exception as exc:  # noqa: BLE001
                fit_error = f"{type(exc).__name__}: {exc}"
                _warn(f"failed to fit calibrator: {fit_error}")
                calibrator = LengthCalibrator(raw_semantics="joint")
        else:
            fit_error = "no calibration samples with observed confidence, length and explicit success"
            _warn(fit_error)

    calibration_extra = {
        "fit_samples_count": len(eligible),
        "fit_samples_by_source": dict(Counter(meta["source"] for _, meta in eligible)),
        "fit_excluded_count": len(fit_samples) - len(eligible),
        "samples_by_source": dict(sorted(samples_by_source.items())),
        "n_actions_source_counts": dict(sorted(n_actions_sources.items())),
        "success_source_counts": dict(sorted(success_sources.items())),
        "raw_confidence_fallback_count": int(raw_fallback_count),
        "missing_images": int(calibration_missing),
        "row_errors": int(calibration_row_errors),
        "fit_error": fit_error,
    }
    calibration_report = build_calibration_report(
        sample_objects,
        calibrator,
        target_per_step=target_per_step,
        calibrator_path=calibrator_path,
        calibrator_saved=calibrator_saved,
        calibrator_fitted=calibrator_fitted,
        extra=calibration_extra,
    )

    # ---- MTP acceptance -------------------------------------------------
    stack = getattr(bundle, "mtp_stack", None)
    mtp_loaded = _mtp_stack_has_layers(stack)
    mtp_enabled_pref = getattr(args, "mtp_acceptance", None)
    if not mtp_loaded:
        mtp_report: dict[str, Any] = {
            "loaded": False,
            "enabled": False,
            "num_layers": 0,
            "rows_evaluated": 0,
            "rows_skipped": 0,
            "n_positions": 0,
            "layers": [],
            "top1_accept_rate": {},
            "top3_accept_rate": {},
            "errors": [],
        }
    elif mtp_enabled_pref is False:
        mtp_report = {
            "loaded": True,
            "enabled": False,
            "num_layers": len(_mtp_stack_layers(stack)),
            "rows_evaluated": 0,
            "rows_skipped": 0,
            "n_positions": 0,
            "layers": [],
            "top1_accept_rate": {},
            "top3_accept_rate": {},
            "errors": [],
        }
    else:
        _log(
            f"running MTP acceptance on {len(mtp_records)} records "
            f"({len(_mtp_stack_layers(stack))} MTP layers)"
        )
        try:
            mtp_report = run_mtp_acceptance(bundle, mtp_records)
            mtp_report["enabled"] = True
        except Exception as exc:  # noqa: BLE001 - never fail evaluation on MTP
            mtp_report = {
                "loaded": True,
                "enabled": True,
                "num_layers": len(_mtp_stack_layers(stack)),
                "rows_evaluated": 0,
                "rows_skipped": len(mtp_records),
                "n_positions": 0,
                "layers": [],
                "top1_accept_rate": {},
                "top3_accept_rate": {},
                "errors": [f"{type(exc).__name__}: {exc}"],
                "error": f"{type(exc).__name__}: {exc}",
            }
            _warn(f"MTP acceptance failed: {exc}")
        for error in (mtp_report.get("errors") or [])[:3]:
            _warn(f"mtp: {error}")

    mtp_report["measurement"] = "teacher_forced_token_accuracy"
    mtp_report["decoding_speedup_measured"] = False
    if dump_enabled and getattr(args, "dump_predictions", None):
        _write_predictions_dump(args.dump_predictions, prediction_dump)
        _log(f"wrote {len(prediction_dump)} predictions to {args.dump_predictions}")

    # Flatten the active evaluation family into ``overall`` for convenience,
    # while always exposing both families under ``overall["gui"]`` and
    # ``overall["v2"]``.
    v2_requested = bool(
        getattr(args, "eval_domains", None)
        or getattr(args, "calibration_data", None)
        or getattr(args, "calibration_jsonl", None)
    )
    if v2_requested or not gui_benchmarks:
        overall_base = dict(v2_overall)
    else:
        overall_base = dict(gui_overall)
    overall_section = {
        **overall_base,
        "gui": gui_overall,
        "v2": v2_overall,
    }

    report: dict[str, Any] = {
        "model": getattr(args, "model", None),
        "model_family": getattr(bundle, "model_family", None),
        "checkpoint": getattr(args, "checkpoint", None),
        "output_format": bundle_format,
        "seed": getattr(args, "seed", None),
        "target_per_step": target_per_step,
        "benchmarks": gui_benchmarks,
        "benchmarks_overall": gui_overall,
        "gui": {
            "benchmarks": gui_benchmarks,
            "overall": gui_overall,
            "missing_images": gui_missing_total,
            "row_errors": gui_row_errors_total,
        },
        "overall_gui": gui_overall,
        "eval_domains": v2_section,
        "v2": v2_section,
        "v2_overall": v2_overall,
        "overall": overall_section,
        "geometry": v2_overall["geometry"],
        "calibration": calibration_report,
        "mtp": mtp_report,
        "missing_images": gui_missing_total + v2_missing + calibration_missing,
        "row_errors": row_errors,
    }
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a protocol-v2 omni model on GUI benchmarks and canonical "
            "v2 multi-domain eval sets, with MTP acceptance and per-length "
            "confidence calibration."
        )
    )
    parser.add_argument("--model", required=True, help="Model id/path or mock-tiny")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional checkpoint directory (passed as adapter to load_v2_bundle)",
    )
    parser.add_argument(
        "--output-format",
        choices=("compact", "action_tokens"),
        default=None,
        help="Generation format (default: infer from model_meta.json, else compact)",
    )
    parser.add_argument("--gc73", default=None, help="gc73 JSONL manifest path")
    parser.add_argument(
        "--videocua120", default=None, help="VideoCUA-120 JSONL manifest path"
    )
    parser.add_argument(
        "--osworldg", default=None, help="OSWorld-G dev100 JSONL manifest path"
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Additional GUI benchmark manifest (repeatable)",
    )
    parser.add_argument(
        "--eval-domains",
        action="append",
        default=[],
        metavar="PATH",
        help="Canonical v2 eval directory (with eval.jsonl) or JSONL file (repeatable)",
    )
    parser.add_argument(
        "--image-root",
        action="append",
        default=[],
        metavar="ROOT",
        help="Additional image search root (repeatable)",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=128, help="Generation token budget"
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Optional per-set record limit (0 = all)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="auto", help="Torch device or 'auto' (default)"
    )
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--vision-lora", action="store_true")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow trusted custom model code (required for TLive-Omni)",
    )
    parser.add_argument(
        "--image-max-pixels",
        type=int,
        default=0,
        help="Optional image pixel budget passed to the processor (0 = model default)",
    )
    parser.add_argument("--mock-hidden-size", type=int, default=32)
    parser.add_argument("--mock-num-layers", type=int, default=2)
    parser.add_argument(
        "--fit-calibrator",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Fit only on separate labeled --calibration-jsonl or --calibration-data "
            "records (optional PATH, default next to the report)"
        ),
    )
    parser.add_argument(
        "--calibrator-out",
        default=None,
        metavar="PATH",
        help="Alternative calibrator output path",
    )
    parser.add_argument(
        "--calibration-data",
        action="append",
        default=[],
        metavar="PATH",
        help="Additional calibration JSONL/dir (repeatable)",
    )
    parser.add_argument(
        "--calibration-jsonl",
        action="append",
        default=[],
        metavar="PATH",
        help="Additional calibration JSONL file (repeatable alias)",
    )
    parser.add_argument(
        "--target-per-step",
        type=float,
        default=DEFAULT_TARGET_PER_STEP,
        help="Per-step routing target for L1/L2 thresholds (default 0.90)",
    )
    parser.add_argument(
        "--output", default=None, help="Report JSON output path (default eval_report.json)"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default output directory for report and calibrator",
    )
    parser.add_argument(
        "--dump-predictions",
        default=None,
        help="Optional path for per-row prediction dump (.jsonl or .json)",
    )
    parser.add_argument(
        "--mtp-acceptance",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run MTP token acceptance when a stack is loaded (default: on)",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, bundle: Any | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    output_path = resolve_output_path(args)
    resolved_format = resolve_output_format(args)
    if bundle is None:
        try:
            bundle = _load_bundle_for_args(args, resolved_format)
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr, flush=True)
            return 2
    else:
        if not hasattr(bundle, "output_format"):
            try:
                setattr(bundle, "output_format", resolved_format)
            except Exception:  # noqa: BLE001
                pass
    try:
        report = run_evaluation(args, bundle, output_path=output_path)
    except CalibrationSplitError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output_path.write_text(text + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    return 2 if report["calibration"]["fit_error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
