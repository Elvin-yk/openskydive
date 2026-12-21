"""Fail-closed train/eval isolation checker for JSONL dataset builds.

Checks exact sample-level overlap on four dimensions:

1. image SHA-256 (actual bytes)
2. record ``id``
3. base task id (strip trailing ``-sN`` / ``-chunkN`` suffixes)
4. normalized task text (``task`` or ``instruction``; strip everything from
   ``\\nPrevious actions`` onward)

Usage::

    python training/check_eval_isolation.py \
        --train data/v6_real/train_structured.clean.jsonl \
        --eval ombench/videocua120.jsonl \
        --image-root data/v6_real --eval-image-root ombench

Exit code is 1 when any overlap exists (or an image cannot be resolved).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

_SUFFIX_RE = re.compile(r"(?:-chunk\d+|-s\d+)+$", re.I)


def normalize_task_text(value: Any) -> str:
    """Normalize task/instruction text for leak comparison."""
    text = str(value or "").strip()
    marker = "\nPrevious actions"
    if marker in text:
        text = text.split(marker, 1)[0]
    return " ".join(text.split())


def base_task_id(value: Any) -> str:
    """Strip trailing ``-sN`` and ``-chunkN`` suffixes from a record id/task id."""
    return _SUFFIX_RE.sub("", str(value or "").strip())


def file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _row_task_text(row: Mapping[str, Any]) -> str:
    for key in ("task", "instruction", "prompt"):
        if row.get(key):
            return normalize_task_text(row.get(key))
    return ""


def _resolve_row_image(row: Mapping[str, Any], root: Path) -> Path | None:
    image = row.get("image")
    if not image:
        return None
    p = Path(str(image))
    return p if p.is_absolute() else root / p


def build_manifest(
    rows: Iterable[Mapping[str, Any]],
    *,
    resolve_image: Callable[[Mapping[str, Any]], Path | None],
) -> dict[str, Any]:
    images: set[str] = set()
    ids: set[str] = set()
    base_ids: set[str] = set()
    texts: set[str] = set()
    missing: list[str] = []
    for row in rows:
        rid = row.get("id")
        if rid is not None:
            ids.add(str(rid))
            base_ids.add(base_task_id(rid))
        if row.get("task_id") is not None:
            base_ids.add(base_task_id(row.get("task_id")))
        text = _row_task_text(row)
        if text:
            texts.add(text)
        path = resolve_image(row)
        if path is not None:
            digest = file_sha256(path)
            if digest is None:
                missing.append(str(path))
            else:
                images.add(digest)
    return {
        "images": images,
        "ids": ids,
        "base_ids": base_ids,
        "texts": texts,
        "missing_images": sorted(set(missing)),
        "n_rows": sum(1 for _ in rows) if isinstance(rows, list) else None,
    }


def audit_isolation(
    train_rows: Iterable[Mapping[str, Any]],
    eval_rows: Iterable[Mapping[str, Any]],
    *,
    resolve_image: Callable[[Mapping[str, Any]], Path | None],
    resolve_eval_image: Callable[[Mapping[str, Any]], Path | None] | None = None,
) -> dict[str, Any]:
    """Return overlap counts and offending ids; ``ok`` is True only if zero."""
    eval_list = list(eval_rows)
    train_list = list(train_rows)
    eval_manifest = build_manifest(eval_list, resolve_image=resolve_eval_image or resolve_image)
    counts = {"image": 0, "id": 0, "base_task_id": 0, "task_text": 0}
    offending: dict[str, list[str]] = {k: [] for k in counts}
    for row in train_list:
        rid = str(row.get("id") or "")
        if rid and rid in eval_manifest["ids"]:
            counts["id"] += 1
            offending["id"].append(rid)
        if rid and base_task_id(rid) in eval_manifest["base_ids"]:
            counts["base_task_id"] += 1
            offending["base_task_id"].append(rid)
        elif row.get("task_id") is not None and base_task_id(row.get("task_id")) in eval_manifest["base_ids"]:
            counts["base_task_id"] += 1
            offending["base_task_id"].append(rid or base_task_id(row.get("task_id")))
        text = _row_task_text(row)
        if text and text in eval_manifest["texts"]:
            counts["task_text"] += 1
            offending["task_text"].append(rid)
        path = resolve_image(row)
        if path is not None:
            digest = file_sha256(path)
            if digest in eval_manifest["images"]:
                counts["image"] += 1
                offending["image"].append(rid)
    missing = eval_manifest["missing_images"]
    return {
        "ok": not any(counts.values()) and not missing,
        "train_rows": len(train_list),
        "eval_rows": len(eval_list),
        "eval_unique": {
            "images": len(eval_manifest["images"]),
            "ids": len(eval_manifest["ids"]),
            "base_task_ids": len(eval_manifest["base_ids"]),
            "task_texts": len(eval_manifest["texts"]),
        },
        "overlap_counts": counts,
        "overlap_ids": {k: v[:50] for k, v in offending.items()},
        "eval_missing_images": missing[:20],
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="append", required=True, help="Training JSONL (repeatable)")
    parser.add_argument("--eval", action="append", required=True, help="Evaluation JSONL (repeatable)")
    parser.add_argument("--image-root", default=".", help="Root for train row image paths")
    parser.add_argument("--eval-image-root", default=None, help="Root for eval row image paths (defaults to --image-root)")
    parser.add_argument("--report", default="", help="Optional JSON report output path")
    args = parser.parse_args(argv)

    train_root = Path(args.image_root)
    eval_root = Path(args.eval_image_root) if args.eval_image_root else train_root
    eval_rows: list[dict[str, Any]] = []
    for path in args.eval:
        eval_rows.extend(_load_jsonl(Path(path)))

    reports: dict[str, Any] = {}
    ok = True
    for path in args.train:
        rows = _load_jsonl(Path(path))
        report = audit_isolation(
            rows,
            eval_rows,
            resolve_image=lambda row, root=train_root: _resolve_row_image(row, root),
            resolve_eval_image=lambda row, root=eval_root: _resolve_row_image(row, root),
        )
        # Eval images resolve under eval_root; rebuild manifest per train root is
        # unnecessary because SHA-256 is root-independent once paths resolve.
        reports[path] = report
        ok = ok and report["ok"]
        print(
            f"{'OK' if report['ok'] else 'LEAK'} {path}: "
            f"overlaps={report['overlap_counts']} eval_missing={len(report['eval_missing_images'])}"
        )
    # Verify eval images resolve using eval_root too (reported by audit only when
    # the default root is used).
    if args.eval_image_root and args.eval_image_root != args.image_root:
        eval_missing = [
            str(p)
            for row in eval_rows
            if (p := _resolve_row_image(row, eval_root)) is not None and file_sha256(p) is None
        ]
        if eval_missing:
            ok = False
            print(f"ERROR eval images missing: {eval_missing[:5]}", file=sys.stderr)
            reports["eval_missing_images"] = sorted(set(eval_missing))[:100]
    if args.report:
        Path(args.report).write_text(json.dumps({"ok": ok, "files": reports}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
