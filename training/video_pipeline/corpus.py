"""Corpus finalization: isolation-aware splits, zero-overlap checks, manifest."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from .config import PipelineConfig

LICENSE_WHITELIST = {
    "cc0", "cc0-1.0", "public domain", "publicdomain", "cc-by-4.0", "cc-by-3.0",
    "cc by 4.0", "cc by 3.0", "mit", "apache-2.0", "apache 2.0",
}


def normalize_license(value: Any) -> str:
    s = str(value or "").strip().lower()
    s = s.replace("http://", "").replace("https://", "").replace("creativecommons.org/licenses/", "cc-")
    s = s.replace("/", "-")
    s = s.replace("cc-by-4.0-", "cc-by-4.0")
    return s.strip("- ")


def license_is_trainable(value: Any) -> bool:
    s = normalize_license(value)
    if not s or "not-declared" in s or s in {"none", "unknown", "null"}:
        return False
    if s in LICENSE_WHITELIST:
        return True
    return False


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger:
        logger(message)


def _meta(rec: dict[str, Any]) -> dict[str, Any]:
    return rec.get("meta") or {}


def record_start_ts(rec: dict[str, Any]) -> float:
    meta = _meta(rec)
    for key in ("action_start_s", "timestamp_s", "obs_timestamp_s"):
        val = meta.get(key)
        if val is None or isinstance(val, (list, tuple, dict)):
            continue
        try:
            return float(val)
        except (TypeError, ValueError):
            continue
    ts = meta.get("timestamps_s")
    if isinstance(ts, list) and ts:
        try:
            return float(ts[0])
        except (TypeError, ValueError):
            pass
    return 0.0


def record_end_ts(rec: dict[str, Any]) -> float:
    meta = _meta(rec)
    vals = []
    for key in ("log_timestamp_s", "end_timestamp_s", "timestamp_s", "action_start_s"):
        if meta.get(key) is not None:
            try:
                vals.append(float(meta[key]))
            except (TypeError, ValueError):
                pass
    ts = meta.get("timestamps_s")
    if isinstance(ts, list) and ts:
        try:
            vals.extend(float(x) for x in ts)
        except (TypeError, ValueError):
            pass
    return max(vals) if vals else record_start_ts(rec)


def _is_single(rec: dict[str, Any]) -> bool:
    return rec.get("target_kind", "single") == "single"


def split_by_contiguous_gap(
    singles: list[dict[str, Any]],
    eval_fraction: float,
    gap_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Chronological split at a real idle gap >= gap_s (single-task datasets)."""
    ordered = sorted(singles, key=lambda r: (record_start_ts(r), int(r.get("step") or 0), str(r.get("id"))))
    n = len(ordered)
    if n < 2 or eval_fraction <= 0:
        return ordered, []
    target_cut = max(1, min(n - 1, int(round(n * (1.0 - eval_fraction)))))
    candidates: list[tuple[int, int]] = []
    for i in range(1, n):
        gap = record_start_ts(ordered[i]) - record_end_ts(ordered[i - 1])
        if gap >= gap_s:
            candidates.append((abs(i - target_cut), i))
    if not candidates:
        return ordered, []
    candidates.sort()
    cut = candidates[0][1]
    return ordered[:cut], ordered[cut:]


def _member_ids(
    rec: dict[str, Any],
    by_task_compact: dict[tuple[str, str], list[dict[str, Any]]],
) -> list[str]:
    if _is_single(rec):
        return [str(rec["id"])]
    meta = _meta(rec)
    if meta.get("source_single_id"):
        return [str(meta["source_single_id"])]
    if isinstance(meta.get("member_single_ids"), list):
        return [str(x) for x in meta["member_single_ids"]]
    return []


def task_text_key(rec: dict[str, Any]) -> str:
    """Compare original instructions without case, whitespace, or appended history."""
    text = str(rec.get("task") or rec.get("instruction") or "")
    return " ".join(text.split("\nPrevious actions", 1)[0].split()).casefold()


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def referenced_images(rec: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if rec.get("image"):
        out.append(str(rec["image"]))
    if rec.get("prev_image"):
        out.append(str(rec["prev_image"]))
    meta = _meta(rec)
    if isinstance(meta.get("obs_images"), list):
        out.extend(str(x) for x in meta["obs_images"] if x)
    return list(dict.fromkeys(out))


def compute_isolation(
    rows_train: list[dict[str, Any]],
    rows_eval: list[dict[str, Any]],
    dataset_dir: Path,
    *,
    split_mode: str = "contiguous_gap",
) -> dict[str, Any]:
    """Verify zero cross-split overlap on image/prev hashes, task text, ids."""
    dataset_dir = Path(dataset_dir)
    cache: dict[str, str] = {}

    def hashes(rows: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
        all_h: set[str] = set()
        for r in rows:
            for rel in referenced_images(r):
                if rel not in cache:
                    p = dataset_dir / rel
                    cache[rel] = _hash_file(p) if p.is_file() else f"missing:{rel}"
                all_h.add(cache[rel])
        return all_h, set()

    train_h, _ = hashes(rows_train)
    eval_h, _ = hashes(rows_eval)
    img_overlap = sorted(train_h & eval_h)
    # id overlap
    id_overlap = sorted({str(r["id"]) for r in rows_train} & {str(r["id"]) for r in rows_eval})
    # task text overlap (compare per task)
    train_texts = {task_text_key(r) for r in rows_train}
    eval_texts = {task_text_key(r) for r in rows_eval}
    text_overlap = sorted(train_texts & eval_texts)
    train_tasks = {str(r.get("task_id") or "") for r in rows_train}
    eval_tasks = {str(r.get("task_id") or "") for r in rows_eval}
    task_overlap = sorted(train_tasks & eval_tasks)
    # temporal gap for contiguous split (within same episode)
    gap = None
    if rows_train and rows_eval and split_mode == "contiguous_gap":
        train_max = max(record_end_ts(r) for r in rows_train)
        eval_min = min(record_start_ts(r) for r in rows_eval)
        gap = round(eval_min - train_max, 3)
    return {
        "split_mode": split_mode,
        "train_records": len(rows_train),
        "eval_records": len(rows_eval),
        "unique_image_hashes_train": len(train_h),
        "unique_image_hashes_eval": len(eval_h),
        "image_hash_overlap": len(img_overlap),
        "image_overlap_examples": img_overlap[:5],
        "task_id_overlap": len(task_overlap),
        "task_id_overlap_examples": task_overlap[:5],
        "task_text_overlap": len(text_overlap),
        "task_text_overlap_examples": text_overlap[:5],
        "id_overlap": len(id_overlap),
        "id_overlap_examples": id_overlap[:5],
        "gap_seconds": gap,
        "missing_images": sum(v.startswith("missing:") for v in cache.values()),
        "valid": bool(rows_train and rows_eval) and not (
            img_overlap or id_overlap or text_overlap or task_overlap
            or any(v.startswith("missing:") for v in cache.values())
            or "" in train_texts or "" in eval_texts
            or (gap is not None and gap < 3.0)
        ),
    }


def finalize_dataset_splits(
    dataset_dir: Path,
    cfg: PipelineConfig,
    *,
    eval_fraction: float = 0.15,
    logger: Callable[[str], None] | None = None,
    extra_removals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Re-assign train/eval splits with isolation, disjoint texts/hashes, and write.

    Records are read from existing train.jsonl/eval.jsonl (combined).  Splitting
    is by episode when multiple episodes exist; otherwise chronological at a
    real idle gap >= ``cfg.isolation_gap_s``.  Cross-split image hash conflicts
    are dropped and recorded. A repeated instruction invalidates the split.
    """
    dataset_dir = Path(dataset_dir)
    rows: list[dict[str, Any]] = []
    for fn in ("train.jsonl", "eval.jsonl"):
        p = dataset_dir / fn
        if p.is_file():
            rows.extend(json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    removals: list[dict[str, Any]] = list(extra_removals or [])
    singles = [r for r in rows if _is_single(r)]
    chunks = [r for r in rows if not _is_single(r)]

    episodes = sorted({str(r.get("episode_id") or r.get("task_id") or r.get("id")) for r in singles})
    split_mode = "episode"
    eval_ids: set[str] = set()
    if len(episodes) > 1:
        n_eval = max(1, int(round(len(episodes) * eval_fraction))) if eval_fraction > 0 else 0
        eval_eps = set(episodes[-n_eval:]) if n_eval else set()
        for r in singles:
            ep = str(r.get("episode_id") or r.get("task_id") or r.get("id"))
            if ep in eval_eps:
                eval_ids.add(str(r["id"]))
    else:
        split_mode = "contiguous_gap"
        task_ids = sorted({str(r.get("task_id")) for r in singles},
                          key=lambda tid: min(record_start_ts(r) for r in singles if str(r.get("task_id")) == tid))
        if len(task_ids) > 1:
            by_task = {tid: [r for r in singles if str(r.get("task_id")) == tid] for tid in task_ids}
            task_start = {tid: min(record_start_ts(r) for r in by_task[tid]) for tid in task_ids}
            task_end = {tid: max(record_end_ts(r) for r in by_task[tid]) for tid in task_ids}
            task_texts = {tid: {task_text_key(r) for r in by_task[tid]} for tid in task_ids}
            total = len(singles)
            target_n_eval = max(1, int(round(total * eval_fraction))) if eval_fraction > 0 else 0
            best = None
            if target_n_eval > 0:
                for b in range(1, len(task_ids)):
                    train_t, eval_t = task_ids[:b], task_ids[b:]
                    gap = min(task_start[t] for t in eval_t) - max(task_end[t] for t in train_t)
                    if gap < cfg.isolation_gap_s:
                        continue
                    # Prefer a boundary whose holdout instructions are disjoint
                    # from train; otherwise the split would be invalid by text key.
                    train_texts = set().union(*(task_texts[t] for t in train_t))
                    eval_texts = set().union(*(task_texts[t] for t in eval_t))
                    if not train_texts.isdisjoint(eval_texts):
                        continue
                    n_eval = sum(len(by_task[t]) for t in eval_t)
                    score = abs(n_eval - target_n_eval)
                    if best is None or score < best[0]:
                        best = (score, set(eval_t))
            if best is not None:
                eval_ids = {str(r["id"]) for tid in best[1] for r in by_task[tid]}
            else:
                _log(logger, f"  [corpus] no task boundary with >= {cfg.isolation_gap_s}s gap; eval split empty")
        else:
            _log(logger, "  [corpus] one task cannot provide an independent holdout")
    # Do not assign unresolved or cross-boundary chunks to the training split.
    from .quality import _chunk_member_ids as _match_chunk_members

    by_task_compact: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in singles:
        compact = str(_meta(s).get("compact") or "")
        if not compact:
            tgt = s.get("target") or {}
            compact = str(tgt.get("compact") or "")
            if " conf=" in compact:
                compact = compact.rsplit(" conf=", 1)[0].strip()
        by_task_compact[(str(s.get("task_id")), compact)].append(s)
    known_ids = {str(r["id"]) for r in singles}
    excluded_chunks = set()
    for r in chunks:
        mids = _match_chunk_members(r, by_task_compact)
        if not mids and isinstance(_meta(r).get("member_single_ids"), list):
            mids = [str(x) for x in _meta(r)["member_single_ids"]]
        if not mids or not set(mids) <= known_ids or (set(mids) & eval_ids and set(mids) - eval_ids):
            excluded_chunks.add(r["id"])
            removals.append({"record_id": r["id"], "layer": "isolation",
                             "reasons": ["missing_or_cross_split_chunk_member"]})
            continue
        r["split"] = "eval" if set(mids) <= eval_ids else "train"
    rows = [r for r in rows if r["id"] not in excluded_chunks]
    for r in singles:
        r["split"] = "eval" if str(r["id"]) in eval_ids else "train"
    # task id disjointness: chunks share task id with member singles; okay same split.
    # remove eval records whose image/prev hashes collide with train records
    train_rows = [r for r in rows if r.get("split") != "eval"]
    eval_rows = [r for r in rows if r.get("split") == "eval"]
    iso = compute_isolation(train_rows, eval_rows, dataset_dir, split_mode=split_mode)
    if iso["image_hash_overlap"]:
        train_h = set()
        for r in train_rows:
            for rel in referenced_images(r):
                p = dataset_dir / rel
                if p.is_file():
                    train_h.add(_hash_file(p))
        drop_eval = set()
        for r in eval_rows:
            hs = set()
            for rel in referenced_images(r):
                p = dataset_dir / rel
                if p.is_file():
                    hs.add(_hash_file(p))
            if hs & train_h:
                drop_eval.add(str(r["id"]))
                removals.append({
                    "record_id": r["id"], "task_id": r.get("task_id"), "split": "eval",
                    "target_kind": r.get("target_kind", "single"),
                    "timestamp_s": record_start_ts(r),
                    "reasons": ["cross_split_image_hash_overlap"], "layer": "isolation",
                })
        # drop chunks depending on removed eval singles (record each removal)
        if drop_eval:
            for r in list(eval_rows):
                if not _is_single(r):
                    rid = str(r["id"])
                    if rid in drop_eval:
                        continue
                    mids = _match_chunk_members(r, by_task_compact)
                    if not mids and isinstance(_meta(r).get("member_single_ids"), list):
                        mids = [str(x) for x in _meta(r)["member_single_ids"]]
                    if any(m in drop_eval for m in mids):
                        drop_eval.add(rid)
                        removals.append({
                            "record_id": r["id"], "task_id": r.get("task_id"), "split": "eval",
                            "target_kind": r.get("target_kind", "chunk"),
                            "timestamp_s": record_start_ts(r),
                            "reasons": ["cross_split_dependent_chunk"], "layer": "isolation",
                        })
        rows = [r for r in rows if str(r["id"]) not in drop_eval]
        train_rows = [r for r in rows if r.get("split") != "eval"]
        eval_rows = [r for r in rows if r.get("split") == "eval"]
        iso = compute_isolation(train_rows, eval_rows, dataset_dir, split_mode=split_mode)
    # ensure task_id disjoint (for contiguous split across tasks)
    if iso["task_id_overlap"]:
        train_tasks = {str(r.get("task_id")) for r in train_rows}
        drop_ids = {str(r["id"]) for r in eval_rows if str(r.get("task_id")) in train_tasks}
        for r in eval_rows:
            if str(r["id"]) in drop_ids:
                removals.append({
                    "record_id": r["id"], "task_id": r.get("task_id"), "split": "eval",
                    "target_kind": r.get("target_kind", "single"),
                    "timestamp_s": record_start_ts(r),
                    "reasons": ["task_id_overlap_with_train"], "layer": "isolation",
                })
        rows = [r for r in rows if str(r["id"]) not in drop_ids]
        train_rows = [r for r in rows if r.get("split") != "eval"]
        eval_rows = [r for r in rows if r.get("split") == "eval"]
        iso = compute_isolation(train_rows, eval_rows, dataset_dir, split_mode=split_mode)
    # write
    for fn, split_rows in (("train.jsonl", train_rows), ("eval.jsonl", eval_rows)):
        (dataset_dir / fn).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in split_rows), encoding="utf-8"
        )
    (dataset_dir / "isolation.json").write_text(json.dumps(iso, indent=2, ensure_ascii=False), encoding="utf-8")
    if removals:
        qdir = dataset_dir / "quality"
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / "removals_splits.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in removals), encoding="utf-8"
        )
    _log(logger, f"  [corpus] split mode={split_mode} train={len(train_rows)} eval={len(eval_rows)} "
                 f"gap={iso.get('gap_seconds')} overlaps(img/id/task/text)="
                 f"{iso['image_hash_overlap']}/{iso['id_overlap']}/{iso['task_id_overlap']}/{iso['task_text_overlap']} "
                 f"valid={iso['valid']}")
    return iso


def dataset_stats(rows: list[dict[str, Any]], dataset_dir: Path) -> dict[str, Any]:
    singles = [r for r in rows if _is_single(r)]
    chunks = [r for r in rows if not _is_single(r)]
    images = set()
    for r in rows:
        images.update(referenced_images(r))
    hashes = set()
    for rel in images:
        p = Path(dataset_dir) / rel
        if p.is_file():
            hashes.add(_hash_file(p))
    actions = Counter()
    kinds = Counter()
    tools = Counter()
    for r in singles:
        tgt = r.get("target") or {}
        a = tgt.get("action") or {}
        actions[str(a.get("type"))] += 1
        meta = _meta(r)
        kinds[str(meta.get("shape_kind") or a.get("type"))] += 1
        tools[str(meta.get("tool") or "n/a")] += 1
    return {
        "records": len(rows),
        "singles": len(singles),
        "chunks": len(chunks),
        "chunk_kinds": dict(Counter(str(r.get("chunk_kind") or "next_actions") for r in chunks)),
        "unique_image_files": len(images),
        "unique_image_hashes": len(hashes),
        "unique_tasks": len({str(r.get("task_id")) for r in rows}),
        "unique_inputs": len({(str(r.get("image")), str(r.get("task")), tuple(r.get("history") or [])) for r in singles}),
        "action_types": dict(actions),
        "shape_kinds": dict(kinds),
        "tools": dict(tools),
        "confidence_range": [
            min((float((r.get("target") or {}).get("confidence")) for r in singles), default=None),
            max((float((r.get("target") or {}).get("confidence")) for r in singles), default=None),
        ],
        "history_lengths": dict(Counter(len(r.get("history") or []) for r in singles)),
    }
