"""Build a private trajectory index following the ProCUA hierarchy."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable

from .v2_labels import has_negative_outcome, has_review_blocker
from .video_pipeline.desktop_labels import normalize_label

SCHEMA = "openskydive.trajectory.nv.v1"


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _optional(source: dict, *names: str) -> dict:
    return {key: _text(source.get(key)) for key in names if _text(source.get(key))}


def procua_origin(step: dict, action: dict, step_index: int, action_index: int) -> tuple[dict, dict]:
    """Keep the original array offsets even across unsupported or missing records."""
    group = _optional(step, "subgoal", "subgoal_intent")
    group["source_step_index"] = step_index
    origin = _optional(action, "action_type", "pyautogui_command")
    origin["source_action_index"] = action_index
    return group, origin


def _single(row: dict, label_space: str | None) -> dict:
    meta = row.get("meta") or {}
    size = row.get("screen_size")
    if not (isinstance(size, list) and len(size) == 2 and all(type(n) is int and n > 0 for n in size)):
        raise ValueError("expected a valid screen_size")
    rid, image = _text(row.get("id")), _text(row.get("image"))
    if not rid or not image:
        raise ValueError("missing row id or screenshot")
    entry = dict(row_id=rid, screenshot=image, screen_size=size,
                 action=normalize_label(row, *size, label_space=label_space))
    step = row.get("step", meta.get("step"))
    if step is not None:
        if type(step) is not int or step < 0:
            raise ValueError(f"{rid}: invalid step")
        entry["step"] = step
    for key in ("timestamp_s", "obs_timestamp_s"):
        value = row.get(key, meta.get(key))
        if value is not None:
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{rid}: invalid {key}")
            entry[key] = value
    if "obs_timestamp_s" in entry and "timestamp_s" in entry and entry["obs_timestamp_s"] >= entry["timestamp_s"]:
        raise ValueError(f"{rid}: observation must precede action")
    entry.update(_optional(meta, "action_source", "groundcua_id", "application", "os"))
    entry.update(_optional(row, "groundcua_id", "application", "os", "platform"))
    if entry.get("platform") == "unknown":
        del entry["platform"]
    return entry


def build_trajectory(rows: list[dict], *, label_space: str | None = None,
                     origins: dict | None = None) -> dict:
    """Project one ordered task. Origins are joins captured during ProCUA conversion."""
    first = rows[0]
    task_id = _text(first.get("task_id")) or _text(first.get("id"))
    goal = _text(first.get("task")) or _text(first.get("instruction"))
    if not task_id or not goal:
        raise ValueError("missing task identity or goal")
    metadata = dict(task_id=task_id, coord_space="norm1000",
                    **_optional(first, "episode_id", "split", "source_dataset", "source"))
    groups = []
    previous = None
    last_step = None
    last_time = None
    for row in rows:
        if goal != (_text(row.get("task")) or _text(row.get("instruction"))):
            raise ValueError(f"{task_id}: conflicting goals")
        action = _single(row, label_space)
        step = action.get("step")
        if step is not None:
            if last_step is not None and step <= last_step:
                raise ValueError(f"{task_id}: unordered steps")
            last_step = step
        if "timestamp_s" in action:
            if last_time is not None and action["timestamp_s"] < last_time:
                raise ValueError(f"{task_id}: unordered timestamps")
            last_time = action["timestamp_s"]
        if origins is not None:
            # The legacy importer also uses platform for a fallback dataset name.
            action.pop("platform", None)
            group, source = origins[action["row_id"]]
            action.update(source)
        else:
            group = _optional(row.get("meta") or {}, "subgoal", "subgoal_intent")
            group.update(_optional(row, "subgoal", "subgoal_intent"))
        if previous != group:
            groups.append({**group, "actions": []})
            previous = group
        groups[-1]["actions"].append(action)
    return dict(schema=SCHEMA, trajectory_id=task_id, goal=goal, metadata=metadata, steps=groups)


def procua_trajectory(records, origins, source, source_digest, coords):
    item = build_trajectory([r for r in records if r["target_kind"] == "single"],
                            label_space="pixel", origins=origins)
    if source.get("trajectory_id"):
        item["trajectory_id"] = str(source["trajectory_id"])
    metadata = source.get("metadata")
    if isinstance(metadata, dict):
        item["metadata"].update(_optional(metadata, "os", "application", "platform"))
    item["metadata"].update(
        source_sha256=source_digest,
        source_coords=coords,
        source_action_count=sum(len(s["actions"]) for s in source["steps"]
                                if isinstance(s, dict) and isinstance(s.get("actions"), list)),
        indexed_source_actions=len({(g["source_step_index"], a["source_action_index"])
                                    for g, a in origins.values()}),
    )
    return item


def write_index(path: Path, trajectories: Iterable[dict]) -> int:
    """Publish a complete file exclusively, even if another writer races us."""
    count = 0
    seen = set()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "index"
        with staged.open("w", encoding="utf-8", newline="\n") as stream:
            for item in trajectories:
                key = item["trajectory_id"]
                if key in seen:
                    raise ValueError(f"duplicate trajectory id: {key}")
                seen.add(key)
                stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
        os.link(staged, path)
    return count


def export_rows(source: Path, out: Path, *, label_space: str | None = None) -> dict:
    """Group existing single targets. No media, original JSONL or release state is edited."""
    stats = Counter()
    groups: dict[tuple, list] = {}
    row_ids = set()
    split = None
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("record_type") == "general_qa" or row.get("target_kind") == "chunk":
                stats["skipped_qa" if row.get("record_type") == "general_qa" else "skipped_chunks"] += 1
                continue
            if has_review_blocker(row) or has_negative_outcome(row):
                stats["excluded"] += 1
                continue
            if split is None:
                split = _text(row.get("split"))
            if split != _text(row.get("split")):
                raise ValueError("use a separate file for each split")
            rid = _text(row.get("id"))
            if not rid or rid in row_ids:
                raise ValueError(f"missing or duplicate row id: {rid}")
            row_ids.add(rid)
            key = (_text(row.get("episode_id")), _text(row.get("task_id")) or rid)
            groups.setdefault(key, []).append(row)
            stats["actions"] += 1
    if not groups:
        raise ValueError("no single actions to index")

    def trajectories():
        for (episode, task), rows in groups.items():
            item = build_trajectory(rows, label_space=label_space)
            for key in ("source", "source_dataset"):
                if len({_text(r.get(key)) for r in rows}) > 1:
                    raise ValueError(f"{task}: conflicting sources")
            if episode and episode != task:
                item["trajectory_id"] = json.dumps([episode, task], ensure_ascii=False, separators=(",", ":"))
            item["metadata"]["source_sha256"] = digest.hexdigest()
            yield item

    stats["trajectories"] = write_index(out, trajectories())
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One existing single-step JSONL split")
    parser.add_argument("--out", type=Path, required=True, help="New private JSONL index")
    parser.add_argument("--label-space", choices=("pixel", "norm1000"), help="Units for legacy actions")
    args = parser.parse_args()
    print(json.dumps(export_rows(args.input, args.out, label_space=args.label_space)))


if __name__ == "__main__":
    main()
