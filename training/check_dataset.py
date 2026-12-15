"""Validate an OpenSkydive trajectory dataset directory (train.jsonl / eval.jsonl).

Checks schema, media existence/decodability, action targets (single and chunked),
coordinate bounds, label presence, task-id disjointness between splits, and
prints a compact quality report.

    python training/check_dataset.py training/data/virtual training/data/virtual_v2
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import wave
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.actions import normalize_action  # noqa: E402


def validate_target(target: Any, width: int, height: int) -> list[str]:
    errs: list[str] = []
    if not isinstance(target, dict):
        return ["target is not an object"]
    actions: list[Any]
    if isinstance(target.get("actions"), list):
        actions = target["actions"]
        if not actions:
            errs.append("empty actions chunk")
    elif isinstance(target.get("action"), dict):
        actions = [target["action"]]
    else:
        return ["target has neither action nor actions"]
    for raw in actions:
        try:
            act = normalize_action(raw, width=width, height=height)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"invalid action {raw!r}: {exc}")
            continue
        if act.type in {"click", "double_click", "right_click"} and not act.label:
            errs.append(f"{act.type} missing label")
        if act.type == "click":
            if not (0 <= (act.x or 0) < width and 0 <= (act.y or 0) < height):
                errs.append(f"click out of bounds: {act.x},{act.y}")
    return errs


def check_split(records: list[dict[str, Any]], data_dir: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    ids = set()
    kinds: collections.Counter = collections.Counter()
    categories: collections.Counter = collections.Counter()
    modalities: collections.Counter = collections.Counter()
    langs: collections.Counter = collections.Counter()
    actions: collections.Counter = collections.Counter()
    check_images = False
    check_audio = False
    for rec in records:
        rid = rec.get("id")
        if not rid:
            errors.append("record missing id")
        elif rid in ids:
            errors.append(f"duplicate id {rid}")
        ids.add(rid)
        for key in ("task", "image", "target"):
            if key not in rec:
                errors.append(f"{rid}: missing {key}")
        kinds[rec.get("target_kind", "single")] += 1
        categories[rec.get("category", "?")] += 1
        modalities[rec.get("modality", "?")] += 1
        langs[rec.get("lang", "?")] += 1
        img = data_dir / str(rec.get("image", ""))
        if not img.exists():
            errors.append(f"{rid}: missing image {rec.get('image')}")
        elif not check_images:
            try:
                with Image.open(img) as im:
                    im.verify()
                check_images = True
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{rid}: bad image: {exc}")
        prev = rec.get("prev_image")
        if prev and not (data_dir / prev).exists():
            errors.append(f"{rid}: missing prev_image {prev}")
        audio = rec.get("audio")
        if audio:
            ap = data_dir / audio
            if not ap.exists():
                errors.append(f"{rid}: missing audio {audio}")
            elif not check_audio:
                try:
                    with wave.open(str(ap)) as w:
                        if w.getnframes() <= 0:
                            errors.append(f"{rid}: empty audio {audio}")
                    check_audio = True
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{rid}: bad wav: {exc}")
        w, h = rec.get("screen_size", [1280, 800])
        target = rec.get("target") or {}
        errors.extend(f"{rid}: {e}" for e in validate_target(target, int(w), int(h)))
        acts = target.get("actions") if isinstance(target.get("actions"), list) else [target.get("action") or {}]
        for a in acts:
            if isinstance(a, dict):
                actions[str(a.get("type", "?"))] += 1
    report = {
        "records": len(records),
        "unique_ids": len(ids),
        "target_kinds": dict(kinds),
        "categories": dict(categories),
        "modalities": dict(modalities),
        "langs": dict(langs),
        "action_types": dict(actions),
        "with_prev_image": sum(1 for r in records if r.get("prev_image")),
        "with_audio": sum(1 for r in records if r.get("audio")),
    }
    return report, errors


def check_dataset(path: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    out: dict[str, Any] = {"path": str(path)}
    task_sets: dict[str, set[str]] = {}
    for split in ("train", "eval"):
        f = path / f"{split}.jsonl"
        if not f.exists():
            errors.append(f"missing {f}")
            continue
        records = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        report, errs = check_split(records, path)
        out[split] = report
        errors.extend(f"{split}: {e}" for e in errs)
        task_sets[split] = {r.get("task_id") or r.get("id") for r in records}
    if "train" in task_sets and "eval" in task_sets:
        overlap = task_sets["train"] & task_sets["eval"]
        out["task_id_overlap"] = sorted(overlap)
        if overlap:
            errors.append(f"train/eval task_id overlap: {len(overlap)} task(s): {sorted(overlap)[:5]}")
    images = list((path / "images").glob("*")) if (path / "images").exists() else []
    audios = list((path / "audio").glob("*.wav")) if (path / "audio").exists() else []
    out["image_files"] = len(images)
    out["audio_files"] = len(audios)
    out["image_mb"] = round(sum(p.stat().st_size for p in images) / 1e6, 2)
    out["audio_mb"] = round(sum(p.stat().st_size for p in audios) / 1e6, 2)
    return out, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", help="Dataset directories")
    args = parser.parse_args()
    ok = True
    for d in args.datasets:
        report, errors = check_dataset(Path(d))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if errors:
            ok = False
            print(f"  ✗ {len(errors)} error(s):")
            for e in errors[:20]:
                print("   -", e)
        else:
            print("  ✓ dataset valid")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
