"""CPU stage: build protocol-v2 temporal image+action dataset records.

Guarantees enforced here:
* one single-step record per observation frame (no 1-to-many same-image target
  conflicts), ``prev_image`` is always a distinct earlier observation frame;
* sliding ``history`` of the previous H executed compact actions per task;
* MTP 3-action chunks are gated by adjacent time / frame-gap / spatial-shift
  limits (causally consecutive) and validated through the reference parser;
* long pen strokes also emit a low-level streaming-ink 3-action chunk
  ``ink_down -> append -> ink_up`` from the same initial observation;
* every response carries one optional scalar confidence in 0..100, serialized
  once as ``conf=NN.N`` at the end of the final compact line.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from openskydive.compact_v2 import parse_compact_plans_v2
from openskydive.protocol.actions_v3 import validate_v3_action

from .clean import canvas_contains
from .config import PipelineConfig
from .labels import (
    compact_line,
    compact_with_confidence,
    compute_confidence,
    validate_chunk_roundtrip,
    validate_compact_roundtrip,
)

_CONF_SUFFIX_RE = re.compile(r"^(.*?)\s+conf=([0-9]+(?:\.[0-9]+)?)\s*$")


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger is not None:
        logger(message)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(text)).strip("_").lower()
    return slug or "video"


def instruction_for_segment(
    cfg: PipelineConfig,
    tags: list[str] | None,
    vlm_instruction: str | None = None,
) -> str:
    if cfg.instruction:
        return cfg.instruction
    if vlm_instruction:
        return vlm_instruction
    base = "Continue painting the digital illustration"
    if tags:
        return f"{base} ({', '.join(tags)}) in {cfg.platform}."
    return f"{base} in {cfg.platform}."


def _event_meta(ev: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    prov = source.get("provenance") or {}
    box = ev.get("canvas_box_px")
    points = (ev.get("pixel") or {}).get("points")
    outside = None
    if box is not None and points:
        outside = [i for i, (x, y) in enumerate(points) if not canvas_contains(box, x, y)]
    return {
        "source_video": source.get("id"),
        "source_url": prov.get("source_url"),
        "license": prov.get("license"),
        "timestamp_s": ev.get("t"),
        "obs_timestamp_s": ev.get("obs_t"),
        "frame_index": ev.get("frame_index"),
        "obs_frame_index": ev.get("obs_frame_index"),
        "shape_kind": ev.get("shape_kind"),
        "tool": ev.get("tool", "pen"),
        "filled": bool(ev.get("filled", False)),
        "direction_source": ev.get("direction_source"),
        "canvas_box_px": box,
        "canvas_filter_box_px": ev.get("canvas_filter_box_px"),
        "outside_canvas_point_indices": outside,
        "fit_score": ev.get("fit_score"),
        "color_delta": ev.get("color_delta"),
        "confidence": ev.get("confidence"),
        "pixel": ev.get("pixel"),
        "clip_label": ev.get("clip_label"),
        "clip_conf": ev.get("clip_conf"),
        "segment_id": ev.get("segment_id"),
    }


def _attach_segments(events: list[dict[str, Any]], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept = [s for s in segments if s.get("keep")]
    out: list[dict[str, Any]] = []
    for ev in events:
        seg_id = ev.get("segment_id")
        seg = next((s for s in kept if s["id"] == seg_id), None)
        if seg is None:
            t = float(ev["t"])
            seg = next((s for s in kept if s["t0"] - 1e-6 <= t <= s["t1"] + 1e-6), None)
            if seg is not None:
                ev = dict(ev, segment_id=seg["id"])
        if seg is not None:
            out.append(ev)
    return out


def _event_area(ev: dict[str, Any]) -> int:
    pix = ev.get("pixel") or {}
    try:
        return int(pix.get("area") or 0)
    except Exception:
        return 0


def _primary_events(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep one primary event per observation frame (no same-image conflicts)."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for ev in events:
        key = ev.get("obs_frame_index")
        if key is None:
            key = round(float(ev.get("obs_t", ev.get("t", 0.0))), 4)
        groups.setdefault(key, []).append(ev)
    out: list[dict[str, Any]] = []
    dropped = 0
    for key, group in groups.items():
        if len(group) > 1:
            group = sorted(group, key=lambda e: (_event_area(e), str(e.get("event_id"))), reverse=True)
            dropped += len(group) - 1
        out.append(group[0])
    return out, dropped


def _centroid(ev_or_record: dict[str, Any], *, record: bool = False) -> tuple[float, float] | None:
    if record:
        pix = ((ev_or_record.get("meta") or {}).get("pixel")) or {}
        frame_size = ev_or_record.get("screen_size") or [1280, 720]
    else:
        pix = ev_or_record.get("pixel") or {}
        frame_size = ev_or_record.get("frame_size") or [1280, 720]
    kind = pix.get("kind")
    if kind == "box" and pix.get("box"):
        b = pix["box"]
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
    if kind == "circle" and pix.get("circle"):
        c = pix["circle"]
        return (float(c[0]), float(c[1]))
    pts = pix.get("points") or []
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _split_sessions(
    cfg: PipelineConfig,
    kept: list[dict[str, Any]],
    by_segment: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    sessions: list[dict[str, Any]] = []
    for seg in kept:
        seg_events = by_segment.get(seg["id"]) or []
        if not seg_events:
            continue
        current: list[dict[str, Any]] = []
        start_t = last_t = None
        for ev in seg_events:
            t = float(ev["t"])
            if current and (t - last_t > cfg.session_gap_s or t - start_t > cfg.session_max_s):
                sessions.append({"segment": seg, "events": current})
                current = []
            if not current:
                start_t = t
            current.append(ev)
            last_t = t
        if current:
            sessions.append({"segment": seg, "events": current})
    return sessions


def _event_confidence(ev: dict[str, Any]) -> float:
    if ev.get("confidence") is not None:
        return round(max(0.0, min(100.0, float(ev["confidence"]))), 1)
    return compute_confidence(
        float(ev.get("fit_score", 0.5)),
        float(ev.get("color_delta", 24.0)),
        float(ev.get("clip_conf", 0.5)),
    )


def _single_record(
    cfg: PipelineConfig,
    source: dict[str, Any],
    episode_id: str,
    task_id: str,
    split: str,
    step: int,
    ev: dict[str, Any],
    task: str,
    tags: list[str],
    prev_image: str | None,
    history: list[str],
) -> dict[str, Any]:
    action = validate_v3_action(ev["action"])
    plain_compact = ev["compact"]
    confidence = _event_confidence(ev)
    compact = compact_with_confidence(plain_compact, confidence)
    validate_compact_roundtrip(action, compact, confidence=confidence)
    meta = _event_meta(ev, source)
    meta["confidence"] = confidence
    meta["compact"] = plain_compact
    return {
        "id": f"{task_id}-s{step:04d}",
        "task_id": task_id,
        "episode_id": episode_id,
        "split": split,
        "domain": cfg.domain,
        "category": cfg.domain,
        "platform": cfg.platform,
        "lang": "en",
        "modality": "text",
        "task": task,
        "instruction": task,
        "image": ev["obs_image"],
        "audio": None,
        "history": list(history),
        "target_kind": "single",
        "coord_space": "norm1000",
        "target": {
            "thought": "",
            "message": "",
            "action": action,
            "compact": compact,
            "confidence": confidence,
            "coord_space": "norm1000",
        },
        "target_structured": {
            "instruction": task,
            "action": action,
            "compact": compact,
            "confidence": confidence,
            "thought": "",
        },
        "step": step,
        "screen_size": [int(ev["frame_size"][0]), int(ev["frame_size"][1])],
        "prev_image": prev_image,
        "segment_id": ev.get("segment_id"),
        "segment_tags": tags,
        "meta": meta,
    }


def _chunk_record(
    cfg: PipelineConfig,
    source: dict[str, Any],
    episode_id: str,
    task_id: str,
    split: str,
    chunk_index: int,
    chunk_kind: str,
    actions: list[dict[str, Any]],
    lines: list[str],
    confidence: float,
    first: dict[str, Any],
    task: str,
    tags: list[str],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    plain_chunk = "\n".join(lines)
    compact_chunk = compact_with_confidence(plain_chunk, confidence)
    validate_chunk_roundtrip(actions, compact_chunk, confidence=confidence)
    prefix = "c" if chunk_kind == "next_actions" else "l"
    meta: dict[str, Any] = {
        "source_video": source.get("id"),
        "segment_id": first.get("segment_id"),
        "chunk_kind": chunk_kind,
        "timestamps_s": [r["meta"]["timestamp_s"] for r in [first]],
        "obs_images": [first["image"]],
        "compacts": lines,
        "confidence": confidence,
    }
    if extra_meta:
        meta.update(extra_meta)
    return {
        "id": f"{task_id}-{prefix}{chunk_index:04d}",
        "task_id": task_id,
        "episode_id": episode_id,
        "split": split,
        "domain": cfg.domain,
        "category": cfg.domain,
        "platform": cfg.platform,
        "lang": "en",
        "modality": "text",
        "task": task,
        "instruction": task,
        "image": first["image"],
        "audio": None,
        "history": list(first["history"]),
        "target_kind": "chunk",
        "chunk_len": len(actions),
        "chunk_kind": chunk_kind,
        "coord_space": "norm1000",
        "target": {
            "thought": "",
            "message": "",
            "actions": actions,
            "compact": compact_chunk,
            "compact_lines": lines,
            "confidence": confidence,
            "coord_space": "norm1000",
        },
        "target_structured": {
            "instruction": task,
            "actions": actions,
            "compact": compact_chunk,
            "confidence": confidence,
            "thought": "",
        },
        "step": first["step"],
        "screen_size": first["screen_size"],
        "prev_image": first["prev_image"],
        "segment_id": first.get("segment_id"),
        "segment_tags": tags,
        "meta": meta,
    }


def _can_chain(cfg: PipelineConfig, prev: dict[str, Any], cur: dict[str, Any]) -> bool:
    """Causal adjacency gate for cross-frame MTP chunks."""
    try:
        t_prev, t_cur = float(prev["meta"]["timestamp_s"]), float(cur["meta"]["timestamp_s"])
        f_prev = int(prev["meta"].get("obs_frame_index") or 0)
        f_cur = int(cur["meta"].get("obs_frame_index") or 0)
    except Exception:
        return False
    dt = t_cur - t_prev
    if dt <= 0 or dt > cfg.chunk_max_dt_s:
        return False
    if f_cur <= f_prev or (f_cur - f_prev) > cfg.chunk_max_frame_gap:
        return False
    c1 = _centroid(prev, record=True)
    c2 = _centroid(cur, record=True)
    if c1 is not None and c2 is not None:
        w, h = cur.get("screen_size") or [1280, 720]
        diag = math.hypot(float(w), float(h))
        if math.hypot(c2[0] - c1[0], c2[1] - c1[1]) > cfg.chunk_max_shift_frac * diag:
            return False
    return True


def _low_level_ink_actions(action: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Split one atomic pen stroke into ink_down -> append -> ink_up."""
    if action.get("type") != "ink" or action.get("tool") != "pen":
        return None
    points = action.get("points") or []
    if len(points) < 3:
        return None
    p0, middle, plast = points[0], points[1:-1], points[-1]
    down: dict[str, Any] = {"type": "ink_down", "x": int(p0[0]), "y": int(p0[1]), "tool": "pen"}
    if action.get("color") is not None:
        down["color"] = action["color"]
    if action.get("width") is not None:
        down["width"] = action["width"]
    append_action: dict[str, Any] = {"type": "append", "points": [[int(p[0]), int(p[1])] for p in middle]}
    up: dict[str, Any] = {"type": "ink_up", "x": int(plast[0]), "y": int(plast[1])}
    try:
        return [validate_v3_action(a) for a in (down, append_action, up)]
    except Exception:
        return None


def build_dataset(
    cfg: PipelineConfig,
    source: dict[str, Any],
    segments: list[dict[str, Any]],
    events: list[dict[str, Any]],
    out_dir: Path,
    *,
    episode_id: str,
    segment_tags: dict[str, list[str]] | None = None,
    segment_instructions: dict[str, dict[str, Any]] | None = None,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Write ``train.jsonl`` / ``eval.jsonl`` / ``meta.json`` for the dataset."""
    t0 = time.time()
    segment_tags = segment_tags or {}
    segment_instructions = segment_instructions or {}
    kept = [s for s in sorted(segments, key=lambda s: s["t0"]) if s.get("keep")]
    events = _attach_segments(events, kept)
    events, dropped_same_obs = _primary_events(events)

    by_segment: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in kept}
    for ev in events:
        by_segment.setdefault(str(ev["segment_id"]), []).append(ev)
    for seg_id in by_segment:
        by_segment[seg_id].sort(key=lambda e: (
            float(e["t"]), int(e.get("obs_frame_index", 0)), int(e.get("frame_index", 0)), str(e.get("event_id"))
        ))

    sessions = _split_sessions(cfg, kept, by_segment)
    n_sessions = len(sessions)
    eval_idxs: set[int] = set()
    if cfg.eval_fraction > 0 and n_sessions:
        # Hold out the chronological tail tasks until roughly eval_fraction of
        # single-step actions is covered (robust to tiny fragmented tail tasks).
        counts = [len(sess["events"]) for sess in sessions]
        total_singles = sum(counts)
        target = max(1, int(round(total_singles * cfg.eval_fraction)))
        acc = 0
        for idx in range(n_sessions - 1, -1, -1):
            eval_idxs.add(idx)
            acc += counts[idx]
            if acc >= target:
                break

    records: list[dict[str, Any]] = []
    task_summaries: list[dict[str, Any]] = []
    k = max(1, int(cfg.chunk_size))
    h_len = max(0, int(cfg.history_len))

    for sess_idx, sess in enumerate(sessions):
        seg = sess["segment"]
        seg_id = seg["id"]
        seg_events = sess["events"]
        vlm_info = segment_instructions.get(seg_id) or {}
        vlm_task = vlm_info.get("task")
        vlm_tags = vlm_info.get("tags") or []
        tags = vlm_tags or segment_tags.get(seg_id) or []
        task = instruction_for_segment(cfg, tags, vlm_instruction=vlm_task)
        task_id = f"{episode_id}-t{sess_idx:03d}"
        split = "eval" if sess_idx in eval_idxs else "train"

        singles: list[dict[str, Any]] = []
        prev_image: str | None = None
        prev_key: Any = None
        history_window: list[str] = []
        seen_obs: set[Any] = set()
        for ev in seg_events:
            obs_key = ev.get("obs_frame_index")
            if obs_key is None:
                obs_key = round(float(ev.get("obs_t", ev.get("t", 0.0))), 4)
            if obs_key in seen_obs:
                continue  # safety: strict one single per observation frame
            seen_obs.add(obs_key)
            step = len(singles) + 1
            rec = _single_record(
                cfg, source, episode_id, task_id, split, step, ev, task, tags,
                prev_image if prev_image != ev["obs_image"] else None,
                history_window[-h_len:] if h_len else [],
            )
            singles.append(rec)
            prev_image = ev["obs_image"]
            prev_key = obs_key
            history_window.append(ev["compact"])
        if not singles:
            continue

        chunks: list[dict[str, Any]] = []
        # --- (a) cross-frame MTP chunks, strictly adjacent in time/frame/space ---
        if k > 1 and cfg.chunk_max_dt_s > 0:
            runs: list[list[dict[str, Any]]] = []
            cur_run = [singles[0]]
            for prev_rec, cur_rec in zip(singles, singles[1:]):
                if _can_chain(cfg, prev_rec, cur_rec):
                    cur_run.append(cur_rec)
                else:
                    runs.append(cur_run)
                    cur_run = [cur_rec]
            runs.append(cur_run)
            c_idx = 0
            for run in runs:
                for start in range(0, len(run) - k + 1, k):
                    group = run[start:start + k]
                    actions = [r["target"]["action"] for r in group]
                    lines = [r["meta"]["compact"] for r in group]
                    conf = min(float(r["target"]["confidence"]) for r in group)
                    c_idx += 1
                    chunks.append(_chunk_record(
                        cfg, source, episode_id, task_id, split, c_idx, "next_actions",
                        actions, lines, conf, group[0], task, tags,
                        extra_meta={
                            "timestamps_s": [r["meta"]["timestamp_s"] for r in group],
                            "obs_images": [r["image"] for r in group],
                            "chunk_span_s": round(group[-1]["meta"]["timestamp_s"] - group[0]["meta"]["timestamp_s"], 3),
                            "frame_gaps": [
                                int(b["meta"]["obs_frame_index"]) - int(a["meta"]["obs_frame_index"])
                                for a, b in zip(group, group[1:])
                            ],
                        },
                    ))
        # --- (b) low-level streaming ink chunks from one long pen stroke ---
        if cfg.low_level_ink_chunks:
            l_idx = 0
            for rec in singles:
                action = rec["target"]["action"]
                if len(action.get("points") or []) < max(3, int(cfg.low_level_min_points)):
                    continue
                ll_actions = _low_level_ink_actions(action)
                if not ll_actions:
                    continue
                lines = [compact_line(a) for a in ll_actions]
                conf = float(rec["target"]["confidence"])
                l_idx += 1
                chunks.append(_chunk_record(
                    cfg, source, episode_id, task_id, split, l_idx, "low_level_ink",
                    ll_actions, lines, conf, rec, task, tags,
                    extra_meta={
                        "source_single_id": rec["id"],
                        "timestamps_s": [rec["meta"]["timestamp_s"]],
                        "obs_images": [rec["image"]],
                    },
                ))
        records.extend(singles)
        records.extend(chunks)
        times = [float(e["t"]) for e in seg_events]
        task_summaries.append({
            "task_id": task_id,
            "segment_id": seg_id,
            "split": split,
            "t0": round(min(times), 3),
            "t1": round(max(times), 3),
            "duration_s": round(max(times) - min(times), 3),
            "tags": tags,
            "instruction": task,
            "singles": len(singles),
            "chunks": len(chunks),
            "chunk_kinds": dict(Counter(r["chunk_kind"] for r in chunks)),
            "by_kind": dict(Counter(r["meta"]["shape_kind"] for r in singles)),
            "by_tool": dict(Counter(r["meta"].get("tool", "pen") for r in singles)),
        })

    train = [r for r in records if r["split"] == "train"]
    evaluation = [r for r in records if r["split"] == "eval"]
    for name, rows in (("train.jsonl", train), ("eval.jsonl", evaluation)):
        (out_dir / name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )

    meta = {
        "pipeline": "openskydive.video_pipeline",
        "pipeline_version": "0.2.0",
        "protocol": "openskydive.model_output.v2",
        "action_schema": "openskydive.actions.v3",
        "coord_space": "norm1000",
        "domain": cfg.domain,
        "episode_id": episode_id,
        "source": {
            "id": source.get("id"),
            "sha256": source.get("sha256"),
            "video": source.get("video"),
            "provenance": source.get("provenance") or {},
        },
        "counts": {
            "records": len(records),
            "train": len(train),
            "eval": len(evaluation),
            "singles": sum(1 for r in records if r["target_kind"] == "single"),
            "chunks": sum(1 for r in records if r["target_kind"] == "chunk"),
            "chunks_next_actions": sum(1 for r in records if r.get("chunk_kind") == "next_actions"),
            "chunks_low_level_ink": sum(1 for r in records if r.get("chunk_kind") == "low_level_ink"),
            "tasks": len(task_summaries),
            "segments": len({s["segment_id"] for s in task_summaries}),
            "dropped_same_obs": dropped_same_obs,
            "by_action_type": dict(Counter(
                a["type"]
                for r in records
                for a in (r["target"].get("actions") if isinstance(r["target"].get("actions"), list) else [r["target"].get("action")])
                if isinstance(a, dict)
            )),
            "by_shape_kind": dict(Counter(
                r["meta"]["shape_kind"] for r in records if r["target_kind"] == "single"
            )),
            "by_tool": dict(Counter(
                r["meta"].get("tool", "pen") for r in records if r["target_kind"] == "single"
            )),
        },
        "tasks": task_summaries,
        "config": cfg.to_dict(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    elapsed = round(time.time() - t0, 2)
    _log(logger, f"  [dataset] {len(records)} records ({len(train)} train / {len(evaluation)} eval, "
                 f"{meta['counts']['chunks']} chunks: {meta['counts']['chunks_next_actions']} next_actions + "
                 f"{meta['counts']['chunks_low_level_ink']} low_level_ink, {len(task_summaries)} tasks, "
                 f"dropped_same_obs={dropped_same_obs}) in {elapsed}s")
    return meta


def validate_dataset(dataset_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Validate a protocol-v2 dataset dir (norm1000 + compact roundtrip + media)."""
    errors: list[str] = []
    report: dict[str, Any] = {"path": str(dataset_dir)}
    task_sets: dict[str, set[str]] = {}
    for split in ("train", "eval"):
        path = dataset_dir / f"{split}.jsonl"
        if not path.is_file():
            errors.append(f"missing {path}")
            continue
        rows = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"{split}: line {line_no}: invalid JSON: {exc}")
        ids: set[str] = set()
        kinds: Counter = Counter()
        chunk_kinds: Counter = Counter()
        actions: Counter = Counter()
        image_sizes: dict[str, tuple[int, int] | str] = {}
        seen_single_inputs: set[tuple[Any, ...]] = set()
        for row in rows:
            rid = str(row.get("id") or "")
            if not rid:
                errors.append(f"{split}: record missing id")
            elif rid in ids:
                errors.append(f"{split}: duplicate id {rid}")
            ids.add(rid)
            for key in ("task", "image", "target", "history"):
                if key not in row:
                    errors.append(f"{rid}: missing {key}")
            if row.get("coord_space") != "norm1000":
                errors.append(f"{rid}: coord_space must be norm1000")
            if not isinstance(row.get("history"), list):
                errors.append(f"{rid}: history must be a list")
            img_rel = str(row.get("image") or "")
            img_path = dataset_dir / img_rel
            if img_rel not in image_sizes:
                try:
                    with Image.open(img_path) as im:
                        image_sizes[img_rel] = im.size
                except Exception as exc:  # noqa: BLE001
                    image_sizes[img_rel] = str(exc)
            actual = image_sizes[img_rel]
            if isinstance(actual, str):
                errors.append(f"{rid}: bad image {img_rel}: {actual}")
            size = row.get("screen_size")
            if not (isinstance(size, list) and len(size) == 2 and all(type(v) is int and v > 0 for v in size)):
                errors.append(f"{rid}: invalid screen_size")
            elif isinstance(actual, tuple) and tuple(size) != actual:
                errors.append(f"{rid}: screen_size {size} differs from image {actual}")
            if row.get("prev_image") and row.get("prev_image") == row.get("image"):
                errors.append(f"{rid}: prev_image equals image")
            target = row.get("target")
            if not isinstance(target, dict):
                errors.append(f"{rid}: target must be object")
                continue
            kinds[str(row.get("target_kind", "single"))] += 1
            if row.get("target_kind") == "chunk":
                chunk_kinds[str(row.get("chunk_kind", "next_actions"))] += 1
            raw_actions = target.get("actions") if isinstance(target.get("actions"), list) else [target.get("action")]
            compact = target.get("compact")
            confidence = target.get("confidence")
            if confidence is not None:
                try:
                    cf = float(confidence)
                    if not (0.0 <= cf <= 100.0) or not math.isfinite(cf):
                        raise ValueError
                except Exception:
                    errors.append(f"{rid}: invalid confidence {confidence!r}")
                    confidence = None
            if not isinstance(compact, str) or not compact.strip():
                errors.append(f"{rid}: target.compact missing")
                compact_lines: list[str] = []
            else:
                compact_lines = compact.splitlines()
            if len(compact_lines) != len(raw_actions):
                errors.append(f"{rid}: compact has {len(compact_lines)} lines but {len(raw_actions)} actions")
            # Response-level confidence must appear once, at the end of the final line only.
            parsed_conf = None
            if compact_lines:
                m = _CONF_SUFFIX_RE.match(compact_lines[-1])
                if m:
                    parsed_conf = float(m.group(2))
                for earlier in compact_lines[:-1]:
                    if _CONF_SUFFIX_RE.match(earlier):
                        errors.append(f"{rid}: conf= suffix only allowed on the final line")
                if confidence is not None and parsed_conf is None:
                    errors.append(f"{rid}: target.confidence present but compact lacks conf= suffix")
                if parsed_conf is not None and (confidence is None or abs(parsed_conf - float(confidence)) > 0.051):
                    errors.append(f"{rid}: compact conf={parsed_conf} != target.confidence={confidence}")
            for idx, raw in enumerate(raw_actions):
                try:
                    action = validate_v3_action(raw)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{rid}: action[{idx}] invalid: {exc}")
                    continue
                actions[str(action.get("type"))] += 1
                if idx < len(compact_lines):
                    try:
                        validate_compact_roundtrip(
                            action, compact_lines[idx],
                            confidence=parsed_conf if (idx == len(compact_lines) - 1 and parsed_conf is not None) else None,
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{rid}: compact[{idx}] {exc}")
            if row.get("target_kind") == "chunk" and int(row.get("chunk_len") or 0) != len(raw_actions):
                errors.append(f"{rid}: chunk_len mismatch")
            if row.get("target_kind") == "single":
                key = (row.get("image"), row.get("task"), tuple(row.get("history") or []))
                if key in seen_single_inputs:
                    errors.append(f"{rid}: duplicate single-step input (same image/task/history)")
                seen_single_inputs.add(key)
        report[split] = {
            "records": len(rows),
            "target_kinds": dict(kinds),
            "chunk_kinds": dict(chunk_kinds),
            "action_types": dict(actions),
        }
        task_sets[split] = {str(r.get("task_id") or "") for r in rows}
    overlap = task_sets.get("train", set()) & task_sets.get("eval", set())
    report["task_id_overlap"] = sorted(overlap)
    if overlap:
        errors.append(f"train/eval task_id overlap: {sorted(overlap)[:5]}")
    report["errors"] = len(errors)
    return report, errors
