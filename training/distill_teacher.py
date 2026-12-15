"""Distill action labels from a stronger vision teacher into OpenSkydive's JSONL format.

Supports any OpenSkydive provider as the teacher:
  --teacher openai     OpenAI-compatible /chat/completions (OpenAI, proxies, vLLM, ...)
  --teacher anthropic  Anthropic Messages API
  --teacher gemini     Google Gemini generateContent

Examples:
  export TEACHER_API_KEY=...          # or provider default env (OPENAI_API_KEY, ...)
  python training/distill_teacher.py --teacher openai --model gpt-6.3-astra \\
      --tasks training/data/virtual/eval.jsonl --out training/data/distilled

  python training/distill_teacher.py --teacher gemini --model gemini-2.5-flash \\
      --tasks training/data/virtual/eval.jsonl --out training/data/distilled

Input JSONL rows need at least {"task", "image"} and may contain "history",
"category", "lang", "split". Output rows use the same schema as
training/generate_virtual_dataset.py so train_lora.py can mix them directly.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image

from openskydive.actions import ActionError
from openskydive.config import PROVIDER_DEFAULTS, Settings
from openskydive.providers.base import PlanContext
from openskydive.providers.factory import create_provider


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_rows(path: Path, fallback_name: str | None = None) -> list[dict[str, Any]]:
    candidates: list[Path] = []
    if path.is_dir():
        for name in ("tasks.jsonl", "train.jsonl", "eval.jsonl"):
            candidates.append(path / name)
        rows: list[dict[str, Any]] = []
        base = path
    else:
        candidates = [path]
        base = path.parent
    rows = []
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            # Remember where relative media paths came from.
            row.setdefault("_base", str(base))
            rows.append(row)
    if not rows and fallback_name:
        raise SystemExit(f"no rows found in {path} (expected {fallback_name})")
    return rows


async def distill(args: argparse.Namespace) -> int:
    teacher = args.teacher
    defaults = PROVIDER_DEFAULTS[teacher]
    model = args.model or os.environ.get("TEACHER_MODEL") or defaults["model"]
    base_url = args.base_url or os.environ.get("TEACHER_BASE_URL") or ""
    api_key = args.api_key or os.environ.get("TEACHER_API_KEY") or os.environ.get(defaults["api_key_env"], "")
    if not api_key and teacher != "mock":
        raise SystemExit(f"missing teacher API key: set TEACHER_API_KEY or {defaults['api_key_env']}")
    settings = Settings(provider=teacher, model=model, base_url=base_url, api_key=api_key, policy="balanced")
    provider = create_provider(settings)
    log(f"teacher: {teacher} · {model} · {settings.effective_base_url or 'default'}")

    rows = load_rows(Path(args.tasks))
    if not args.relabel:
        rows = [r for r in rows if not r.get("target")]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        log("nothing to label (all rows already have targets; pass --relabel to overwrite)")
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_out = out_dir / "images"
    images_out.mkdir(exist_ok=True)
    records: list[dict[str, Any]] = []
    failures = 0
    t0 = time.time()
    for i, row in enumerate(rows):
        base = Path(row.get("_base", "."))
        img_path = Path(row["image"])
        if not img_path.is_absolute():
            img_path = base / img_path
        if not img_path.exists():
            failures += 1
            log(f"  [{i + 1}/{len(rows)}] {row.get('id', '?')}: missing image {img_path}")
            continue
        try:
            with Image.open(img_path) as im:
                screen = im.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            log(f"  [{i + 1}/{len(rows)}] {row.get('id', '?')}: unreadable image ({exc})")
            continue
        task_text = row["task"]
        history = row.get("history") or []
        if history:
            task_text += "\n\nPrevious steps:\n" + "\n".join(f"- {h}" for h in history)
        ctx = PlanContext(
            task=task_text,
            step=int(row.get("step", 1)),
            screen=screen,
            screen_size=screen.size,
            metadata={"mode": "real"},
            action_speed="balanced",
        )
        started = time.perf_counter()
        try:
            plan = await provider.plan(ctx)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            log(f"  [{i + 1}/{len(rows)}] {row.get('id', '?')}: teacher error: {type(exc).__name__}: {exc}")
            continue
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        # Copy/dedupe the frame into the output directory.
        raw_bytes = img_path.read_bytes()
        digest = hashlib.sha1(raw_bytes).hexdigest()[:16]
        img_rel = f"images/{digest}{img_path.suffix.lower() or '.jpg'}"
        target_path = out_dir / img_rel
        if not target_path.exists():
            try:
                shutil.copyfile(img_path, target_path)
            except Exception:
                screen.save(target_path, format="JPEG", quality=90)
        rec = {
            "id": row.get("id") or f"teacher-{i:04d}",
            "task_id": row.get("task_id") or row.get("id") or f"teacher-{i:04d}",
            "split": row.get("split") or "distilled",
            "category": row.get("category", "unknown"),
            "lang": row.get("lang", "en"),
            "modality": "text",
            "task": row["task"],
            "instruction": row["task"],
            "image": img_rel,
            "audio": None,
            "history": history,
            "target": plan.to_dict(),
            "step": row.get("step", 1),
            "screen_size": list(screen.size),
            "teacher": {"provider": teacher, "model": model, "latency_ms": latency_ms},
        }
        records.append(rec)
        if (i + 1) % 5 == 0 or i + 1 == len(rows):
            log(f"  labelled {i + 1}/{len(rows)} · ok={len(records)} failed={failures} · {latency_ms:.0f} ms last")
    out_path = out_dir / "distilled.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""), encoding="utf-8")
    meta = {
        "teacher": teacher,
        "model": model,
        "requests": len(rows),
        "labelled": len(records),
        "failed": failures,
        "input": str(args.tasks),
        "latency_s": round(time.time() - t0, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(meta, ensure_ascii=False))
    await provider.aclose()
    return 0 if records else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", choices=["openai", "anthropic", "gemini"], default="openai")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--tasks", required=True, help="JSONL file or dataset directory")
    parser.add_argument("--out", default="training/data/distilled")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--relabel", action="store_true", help="Re-label rows that already have targets")
    return asyncio.run(distill(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
