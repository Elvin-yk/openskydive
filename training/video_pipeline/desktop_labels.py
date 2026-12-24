"""Offline desktop labels. Interpret data only, never execute a trajectory."""

from __future__ import annotations

import math
from typing import Any

from openskydive.actions import Action
from openskydive.protocol.actions_v3 import action_pixel_to_v3, validate_v3_action
from training.v2_data_mixer import build_compact_and_tokens, classify_domain, validate_roundtrips
from training.v2_labels import has_review_blocker


def osworld_action(raw: dict) -> dict:
    """Translate self-contained structured OSWorld actions (desktop_env/actions.py)."""
    kind = raw["action_type"]
    params = raw.get("parameters", {})
    if not isinstance(params, dict) or set(raw) - {"action_type", "parameters"}:
        raise ValueError("invalid OSWorld parameters")
    p = {k: v for k, v in params.items() if v is not None}
    if kind in ("CLICK", "DOUBLE_CLICK", "RIGHT_CLICK", "MOVE_TO"):
        allowed = {"x", "y", "button", "num_clicks"} if kind == "CLICK" else {"x", "y"}
        if not {"x", "y"} <= p.keys() or not p.keys() <= allowed:
            raise ValueError("implicit cursor position")
        if kind == "CLICK" and "num_clicks" in p:
            p["click_count"] = p.pop("num_clicks")
        return {"type": "move" if kind == "MOVE_TO" else kind.lower(), **p}
    if kind == "TYPING" and set(p) == {"text"}:
        return {"type": "type", **p}
    if kind in ("PRESS", "KEY_DOWN", "KEY_UP") and set(p) == {"key"}:
        return {"type": "key" if kind == "PRESS" else kind.lower(), "keys": p["key"]}
    if kind == "HOTKEY" and set(p) == {"keys"} and isinstance(p["keys"], list):
        return {"type": "key", "keys": "+".join(p["keys"])}
    if kind == "SCROLL" and set(p) <= {"dx", "dy"} and all(type(v) is int for v in p.values()):
        # OSWorld emits wheel steps. v3 dx/dy would mean screen pixels.
        axes = [axis for axis in ("dy", "dx") if p.get(axis)]
        if len(axes) == 1:
            axis = axes[0]
            return {"type": "scroll", "axis": "vertical" if axis == "dy" else "horizontal",
                    "amount": -p[axis] if axis == "dy" else p[axis]}
    raise ValueError("unsupported or stateful OSWorld action")


class MissingCoordinateSpace(ValueError):
    """The source must declare units before positional labels can be used."""


def normalize_label(label: dict, width: int, height: int, *, label_space: str | None = None) -> dict:
    """Require the original frame size and explicit units for positioned labels."""
    for name in ("image_size", "screen_size"):
        if name in label and label[name] != [width, height]:
            raise ValueError("image size mismatch")
    raw = label.get("action")
    target = label.get("target", {})
    if (not isinstance(target, dict) or label.get("target_kind", "single") != "single"
            or "actions" in target or "actions" in label):
        raise ValueError("expected one action")
    if "target" in label:
        if "action" in label or "box_coordinates" in label or "action" not in target:
            raise ValueError("ambiguous action source")
        if "action_tokens" in label or "compact_v2" in label or "compact" in target:
            validate_roundtrips(label)
        raw = target["action"]
    declared = [s for s in (label_space, label.get("coord_space"), target.get("coord_space")) if s is not None]
    if any(s not in ("pixel", "norm1000") or s != declared[0] for s in declared):
        raise ValueError("invalid or conflicting coordinate spaces")
    space = declared[0] if declared else None
    if "box_coordinates" in label:
        if raw is not None or label.get("box_type", "bbox") != "bbox" or space not in (None, "pixel"):
            raise ValueError("ambiguous box label")
        x, y, w, h = label["box_coordinates"]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError("invalid bounding box")
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height and min(w, h) >= 1):
            raise ValueError("bounding box outside frame")
        raw = {"type": "click", "x": x + (w - 1) / 2, "y": y + (h - 1) / 2}
        space = "pixel"
    if not isinstance(raw, dict):
        raise ValueError("expected a structured action")
    if "action_type" in raw:
        if space not in (None, "pixel"):
            raise ValueError("OSWorld uses pixels")
        raw, space = osworld_action(raw), "pixel"
    if space == "norm1000":
        return validate_v3_action(raw)
    if space != "pixel":
        if space is None and not ({"x", "y", "to_x", "to_y", "path", "points", "radius", "dx", "dy"} & raw.keys()):
            return validate_v3_action(raw)
        raise MissingCoordinateSpace("declare pixel or norm1000 units")
    # Keep all fields. In particular a misspelled button or count must not
    # silently turn a different action into a default left click.
    fields = {("drawing_id" if k == "id" else k): v for k, v in raw.items()}
    for key in ("points", "path"):
        if key in fields and not all(isinstance(pt, list) and len(pt) == 2 for pt in fields[key]):
            raise ValueError("invalid point")
    return action_pixel_to_v3(Action(**fields), width, height)


def build_sample(
    *, sample_id: str, episode: str, step: int, task: str, category: str,
    image: str, size: list[int], action: dict, meta: dict[str, Any],
    platform: str = "unknown", history: list[str] | None = None, prev_image: str | None = None,
) -> dict:
    """Use the same serialization and round-trip checks as the v2 mixer."""
    encoded = build_compact_and_tokens([action])
    target = {"action": encoded["actions"][0], "compact": encoded["compact"],
              "coord_space": "norm1000", "confidence": None, "thought": "", "message": ""}
    domain = classify_domain({}, [action])
    if domain == "multistep_gui" and meta["media_kind"] == "image" and action["type"] == "click":
        domain = "grounding"
    row = {
        "id": sample_id, "task_id": episode, "episode_id": episode, "step": step, "split": "train",
        "category": category, "domain": domain, "platform": platform, "modality": "text",
        "lang": "zh" if any("\u4e00" <= c <= "\u9fff" for c in task) else "en",
        "task": task, "instruction": task, "image": image, "screen_size": size,
        "prev_image": prev_image, "history": history or [], "coord_space": "norm1000",
        "target_kind": "single", "target": target,
        "compact_v2": encoded["compact_v2"], "action_tokens": encoded["action_tokens"],
        "meta": {**meta, "category": category,
                 "chunk_policy_applied": not (meta["media_kind"] == "video" and meta["operator"] == "input_label")},
    }
    if not task.strip() or has_review_blocker(row):
        raise ValueError("ineligible training row")
    validate_roundtrips(row)
    return row
