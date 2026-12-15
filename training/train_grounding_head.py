"""Train and evaluate a real-backbone grounding head with intra-cell offsets.

Pipeline:
1. Optionally extract frozen Qwen2.5-Omni Thinker last-layer hidden states for
   each screenshot+instruction prompt (prompt only; no answer tokens) and cache
   ``query`` (last prompt token), current-frame visual patch states, grid shape,
   and normalized target box in shards.
2. Train a small ``GroundingHead`` (region classification + continuous offset
   inside the selected visual cell) on GroundCUA train records.
3. Validate on a screenshot-grouped train split and test on a held-out
   evaluation JSONL (e.g. GroundCUA strat120) with bbox-hit / center-hit /
   center-error metrics and the grid-center geometric upper bound for context.

Example::

    python training/train_grounding_head.py \
      --model training/cache/Qwen2.5-Omni-3B \
      --data /path/to/groundcua_v3 \
      --train-file train.jsonl \
      --test-file /path/to/groundcua_eval_strat120.jsonl \
      --cache-dir /tmp/grounding_head_cache \
      --output /tmp/grounding_head_v1.pt \
      --results /tmp/grounding_head_v1.json \
      --image-max-pixels 262144 --epochs 12 --batch-size 64 --lr 2e-3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, TRAINING_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from grounding_head import (  # noqa: E402
    GroundingHead,
    GroundingHeadV2,
    bbox_to_normalized,
    cells,
    current_frame,
    decode,
    make_head,
    point_hit,
    spatial_loss,
)
from omni_common import build_messages  # noqa: E402
from openskydive.omni_images import configure_image_pixels  # noqa: E402

try:
    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
except Exception as _exc:  # noqa: BLE001
    torch = None  # type: ignore[assignment]
    _IMPORT_ERROR = _exc
else:
    _IMPORT_ERROR = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ProgressMonitor(threading.Thread):
    """Daemon monitor for extraction/training progress and stalled/finite checks."""

    def __init__(self, status_path: Path, alerts_path: Path, *, interval: float = 5.0, stale_s: float = 300.0):
        super().__init__(name="grounding-head-monitor", daemon=True)
        self.status_path = status_path
        self.alerts_path = alerts_path
        self.interval = interval
        self.stale_s = stale_s
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"stage": "init", "updated_at": time.time()}
        self._stop = threading.Event()
        self._keys: set[str] = set()
        status_path.parent.mkdir(parents=True, exist_ok=True)
        alerts_path.write_text("", encoding="utf-8")
        self._write()

    def update(self, **fields: Any) -> None:
        with self._lock:
            self._state.update(fields)
            self._state["updated_at"] = time.time()
            payload = dict(self._state)
        self._write_payload(payload)
        self._check(payload)

    def _write_payload(self, payload: dict[str, Any]) -> None:
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def _write(self) -> None:
        with self._lock:
            payload = dict(self._state)
        self._write_payload(payload)

    def _alert(self, code: str, message: str, key: str) -> None:
        if key in self._keys:
            return
        self._keys.add(key)
        row = {"code": code, "message": message, "time": time.time()}
        with self.alerts_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _check(self, payload: dict[str, Any]) -> None:
        loss = payload.get("loss")
        try:
            if loss is not None and not math.isfinite(float(loss)):
                self._alert("nonfinite_loss", f"non-finite loss at {payload.get('stage')}", f"loss:{payload.get('stage')}:{payload.get('step')}")
        except (TypeError, ValueError):
            self._alert("nonfinite_loss", f"invalid loss {loss!r}", f"loss-invalid:{payload.get('stage')}")

    def run(self) -> None:
        while not self._stop.wait(self.interval):
            with self._lock:
                payload = dict(self._state)
            now = time.time()
            updated = float(payload.get("updated_at") or now)
            if payload.get("done"):
                self._write_payload({**payload, "heartbeat_at": now})
                continue
            if now - updated > self.stale_s:
                self._alert("stalled", f"no progress for {round(now - updated)}s at {payload.get('stage')}", f"stalled:{payload.get('stage')}:{payload.get('done')}")
                payload["stalled_s"] = round(now - updated)
            payload["heartbeat_at"] = now
            self._write_payload(payload)

    def stop(self) -> None:
        self._stop.set()


# ----------------------------------------------------------------- extraction
def _split_features(records: list[dict[str, Any]], data_dir: Path, cache_dir: Path, *, model: Any,
                    processor: Any, image_max_pixels: int, device: Any, monitor: ProgressMonitor,
                    split_name: str, shard_size: int = 100) -> dict[str, Any]:
    """Extract features for one split into resumable shards."""
    features_dir = cache_dir / split_name
    features_dir.mkdir(parents=True, exist_ok=True)
    valid: list[dict[str, Any]] = []
    for rec in records:
        try:
            sw, sh = (int(v) for v in rec["screen_size"])
            box = bbox_to_normalized(rec.get("bbox"), sw, sh)
            if not (rec.get("image") and rec.get("instruction") and rec.get("id")):
                raise ValueError("missing fields")
            valid.append({**rec, "_box_norm": box, "_screen": [sw, sh]})
        except Exception as exc:  # noqa: BLE001
            log(f"skip invalid {split_name} record {rec.get('id')}: {exc}")
    total = len(valid)
    merge_size = int(model.config.vision_config.spatial_merge_size)
    image_id = int(processor.image_token_id)
    t0 = time.time()
    monitor.update(stage=f"extract:{split_name}", split=split_name, done=0, total=total,
                   shards=0, error=None, done_flag=False, elapsed_s=0.0, eta_min=None)
    written = 0
    for start in range(0, total, shard_size):
        shard_path = features_dir / f"shard_{start:05d}.pt"
        if shard_path.exists():
            written += 1
            monitor.update(stage=f"extract:{split_name}", split=split_name, done=min(total, start + shard_size),
                           total=total, shards=written, elapsed_s=round(time.time() - t0, 1),
                           eta_min=round((time.time() - t0) / max(1, min(total, start + shard_size)) * (total - min(total, start + shard_size)) / 60.0, 1))
            continue
        shard = []
        for rec in valid[start:start + shard_size]:
            data_dir_path = data_dir
            msgs = build_messages(rec, data_dir_path, include_target=False, compact=True)
            enc = processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
            enc.pop("token_type_ids", None)
            enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            for k, v in list(enc.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    enc[k] = v.to(torch.bfloat16)
            with torch.inference_mode():
                out = model(**enc, output_hidden_states=True, use_cache=False)
            hidden = out.hidden_states[-1]
            query, patches, shape = current_frame(
                hidden, enc["input_ids"], enc["image_grid_thw"], image_id, merge_size
            )
            shard.append(
                {
                    "id": rec["id"],
                    "query": query[0].detach().to("cpu", dtype=torch.float16),
                    "patches": patches[0].detach().to("cpu", dtype=torch.float16),
                    "shape": list(shape),
                    "box": rec["_box_norm"],
                    "box_px": rec.get("bbox"),
                    "screen_size": rec["_screen"],
                    "image": rec.get("image"),
                    "platform": rec.get("platform"),
                    "instruction": rec.get("instruction") or rec.get("task"),
                }
            )
            del enc, out, hidden, query, patches
        tmp = shard_path.with_suffix(".tmp")
        torch.save(shard, tmp)
        os.replace(tmp, shard_path)
        written += 1
        done = min(total, start + len(shard))
        elapsed = time.time() - t0
        monitor.update(
            stage=f"extract:{split_name}", split=split_name, done=done, total=total,
            shards=written, elapsed_s=round(elapsed, 1),
            eta_min=round(elapsed / max(1, done) * (total - done) / 60.0, 1) if done else None,
            heartbeat_at=time.time(),
        )
        log(f"extract {split_name} {done}/{total} shards={written} elapsed={elapsed:.1f}s")
    return {"split": split_name, "total": total, "dir": str(features_dir), "shards": written}


def _load_split_features(cache_dir: Path, split_name: str) -> list[dict[str, Any]]:
    features: list[dict[str, Any]] = []
    for shard in sorted((cache_dir / split_name).glob("shard_*.pt")):
        features.extend(torch.load(shard, map_location="cpu", weights_only=False))
    return features


def _val_test_split(train_features: list[dict[str, Any]], val_fraction: float, seed: int):
    """Screenshot-grouped train/val split (deterministic)."""
    if val_fraction <= 0:
        return train_features, []
    by_image: dict[str, list[int]] = {}
    for i, item in enumerate(train_features):
        by_image.setdefault(str(item.get("image") or item["id"]), []).append(i)
    images = sorted(by_image)
    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * val_fraction))) if len(images) > 1 else 0
    val_images = set(images[:n_val])
    train_idx = [i for i, item in enumerate(train_features) if str(item.get("image") or item["id"]) not in val_images]
    val_idx = [i for i, item in enumerate(train_features) if str(item.get("image") or item["id"]) in val_images]
    return [train_features[i] for i in train_idx], [train_features[i] for i in val_idx]


def _head_metrics(head: GroundingHead, features: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    head.eval()
    hits = center_hits = 0
    errs: list[float] = []
    cell_center_hits = 0
    oracle_offset_hits = 0
    samples: list[dict[str, Any]] = []
    groups: dict[tuple[int, int], list[int]] = {}
    for i, item in enumerate(features):
        groups.setdefault(tuple(item["shape"]), []).append(i)
    with torch.inference_mode():
        for shape, indices in groups.items():
            rows, cols = shape
            origin_cells = cells(rows, cols, device)
            scale = torch.tensor([cols, rows], device=device, dtype=torch.float32)
            for start in range(0, len(indices), 32):
                batch = indices[start:start + 32]
                q = torch.stack([features[i]["query"].to(device=device, dtype=torch.float32) for i in batch])
                p = torch.stack([features[i]["patches"].to(device=device, dtype=torch.float32) for i in batch])
                boxes = torch.tensor([features[i]["box"] for i in batch], dtype=torch.float32, device=device)
                logits, offsets = head(q, p, shape)
                points = decode(logits, offsets, shape)
                target_center = torch.stack(
                    ((boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0), dim=-1
                )
                scaled = target_center * scale
                yi = scaled[:, 1].floor().long().clamp(0, rows - 1)
                xi = scaled[:, 0].floor().long().clamp(0, cols - 1)
                cell_idx = yi * cols + xi
                cell_centers = (origin_cells[cell_idx] + 0.5) / scale
                local = (scaled - origin_cells[cell_idx]).clamp(0, 1)
                oracle_pts = (origin_cells[cell_idx] + local) / scale
                for b, i in enumerate(batch):
                    item = features[i]
                    point = points[b]
                    eval_row = point_hit(point, item["box_px"], tuple(item["screen_size"]))
                    hits += int(eval_row["bbox_hit"])
                    center_hits += int(eval_row["center_hit"])
                    errs.append(float(eval_row["center_err_px"]))
                    cell_row = point_hit(cell_centers[b], item["box_px"], tuple(item["screen_size"]))
                    cell_center_hits += int(cell_row["bbox_hit"])
                    oracle_row = point_hit(oracle_pts[b], item["box_px"], tuple(item["screen_size"]))
                    oracle_offset_hits += int(oracle_row["bbox_hit"])
                    samples.append(
                        {
                            "id": item["id"],
                            "platform": item.get("platform"),
                            "instruction": item.get("instruction"),
                            "box_px": item["box_px"],
                            "screen_size": item["screen_size"],
                            "shape": list(shape),
                            "pred": eval_row,
                            "top1_cell_center": cell_row,
                        }
                    )
    n = max(1, len(features))
    return {
        "records": len(features),
        "bbox_hit": hits,
        "bbox_hit_rate": round(hits / n, 4),
        "center_hit": center_hits,
        "center_hit_rate": round(center_hits / n, 4),
        "mean_center_err_px": round(sum(errs) / n, 2) if errs else None,
        "median_center_err_px": round(sorted(errs)[len(errs) // 2], 2) if errs else None,
        "grid_center_oracle_bbox_hit": cell_center_hits,
        "grid_center_oracle_bbox_hit_rate": round(cell_center_hits / n, 4),
        "perfect_offset_same_cell_bbox_hit": oracle_offset_hits,
        "perfect_offset_same_cell_bbox_hit_rate": round(oracle_offset_hits / n, 4),
        "samples": samples,
    }


def train_head(args: argparse.Namespace) -> int:
    if _IMPORT_ERROR is not None:
        print(f"training dependencies missing: {_IMPORT_ERROR}", file=sys.stderr)
        return 2
    data_dir = Path(args.data).resolve()
    train_path = data_dir / args.train_file
    records = load_jsonl(train_path)
    if args.max_train and args.max_train < len(records):
        records = records[: args.max_train]
    extra_records: list[dict[str, Any]] = []
    if args.extra_train_jsonl:
        extra_records = load_jsonl(Path(args.extra_train_jsonl))
        if args.max_extra and args.max_extra < len(extra_records):
            extra_records = extra_records[: args.max_extra]
    test_record_path = Path(args.test_file) if args.test_file else None
    test_records = load_jsonl(test_record_path) if test_record_path else []
    if args.max_test and len(test_records) > args.max_test:
        test_records = test_records[: args.max_test]
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.output)
    results_path = Path(args.results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    status_path = Path(args.monitor_status) if args.monitor_status else out_path.parent / "head_monitor_status.json"
    alerts_path = Path(args.monitor_alerts) if args.monitor_alerts else out_path.parent / "head_monitor_alerts.jsonl"
    monitor = ProgressMonitor(status_path, alerts_path, interval=float(args.monitor_interval))
    monitor.start()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    try:
        # Extract/load test features even in extract-only mode.
        processor = None
        model = None
        if not args.train_only and not args.eval_only:
            def _shards_done(split: str, n_records: int) -> bool:
                expected = (n_records + 99) // 100
                return len(list((cache_dir / split).glob("shard_*.pt"))) >= expected
            need_train = not args.skip_extract and not _shards_done("train", len(records))
            need_test = bool(test_records) and not args.skip_extract and not _shards_done("test", len(test_records))
            need_extra = bool(extra_records) and not args.skip_extract and not _shards_done("extra", len(extra_records))
            if need_train or need_test or need_extra:
                log(f"loading backbone {args.model} for extraction ...")
                processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
                configure_image_pixels(processor, int(args.image_max_pixels))
                model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
                ).to(device).eval()
                if need_train:
                    _split_features(
                        records, data_dir, cache_dir, model=model, processor=processor,
                        image_max_pixels=int(args.image_max_pixels), device=device, monitor=monitor,
                        split_name="train",
                    )
                if need_test:
                    _split_features(
                        test_records, data_dir, cache_dir, model=model, processor=processor,
                        image_max_pixels=int(args.image_max_pixels), device=device, monitor=monitor,
                        split_name="test",
                    )
                if need_extra:
                    _split_features(
                        extra_records, data_dir, cache_dir, model=model, processor=processor,
                        image_max_pixels=int(args.image_max_pixels), device=device, monitor=monitor,
                        split_name="extra",
                    )
            if model is not None:
                del model
                model = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if args.extract_only:
            monitor.update(stage="done", done_flag=True, done=True, heartbeat_at=time.time())
            log("extract-only complete")
            return 0
        # Load features.
        train_features = _load_split_features(cache_dir, "train")
        if not train_features:
            raise RuntimeError(f"no train features in {cache_dir / 'train'}")
        val_features: list[dict[str, Any]] = []
        if args.val_fraction > 0:
            train_features, val_features = _val_test_split(train_features, float(args.val_fraction), int(args.seed))
        extra_features: list[dict[str, Any]] = []
        if extra_records and (cache_dir / "extra").exists():
            extra_features = _load_split_features(cache_dir, "extra")
            train_features = train_features + extra_features
        hidden_size = int(train_features[0]["query"].numel())
        head = make_head(
            str(args.arch), hidden_size, latent=int(args.latent), heads=int(args.heads), dropout=float(args.dropout)
        ).to(device)
        log(f"train features={len(train_features)} val={len(val_features)} hidden={hidden_size} latent={args.latent} device={device}")
        optimizer = torch.optim.AdamW(head.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
        best_state = None
        best_val = None
        history: list[dict[str, Any]] = []
        torch.manual_seed(args.seed)
        rng = random.Random(args.seed)
        for epoch in range(1, int(args.epochs) + 1):
            head.train()
            groups: dict[tuple[int, int], list[int]] = {}
            for idx, item in enumerate(train_features):
                groups.setdefault(tuple(item["shape"]), []).append(idx)
            batches: list[list[int]] = []
            for indices in groups.values():
                indices = list(indices)
                rng.shuffle(indices)
                for start in range(0, len(indices), int(args.batch_size)):
                    batches.append(indices[start : start + int(args.batch_size)])
            rng.shuffle(batches)
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            steps = 0
            samples_seen = 0
            t0 = time.time()
            for pos, batch_indices in enumerate(batches):
                q = torch.stack([train_features[i]["query"].to(device=device, dtype=torch.float32) for i in batch_indices])
                p = torch.stack([train_features[i]["patches"].to(device=device, dtype=torch.float32) for i in batch_indices])
                boxes = torch.tensor([train_features[i]["box"] for i in batch_indices], dtype=torch.float32, device=device)
                shape = tuple(train_features[batch_indices[0]]["shape"])
                logits, offsets = head(q, p, shape)
                loss = spatial_loss(logits, offsets, boxes, shape)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch} batch {pos}")
                loss.backward()
                epoch_loss += float(loss.detach()) * len(batch_indices)
                samples_seen += len(batch_indices)
                steps += len(batch_indices)
                if (pos + 1) % max(1, int(args.grad_batches)) == 0 or pos + 1 == len(batches):
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if (pos + 1) % 50 == 0:
                    monitor.update(stage=f"train:epoch{epoch}", epoch=epoch, epochs=int(args.epochs), step=steps,
                                   train_steps=len(train_features), loss=round(epoch_loss / max(1, samples_seen), 5),
                                   done_flag=False, heartbeat_at=time.time())
            epoch_loss = epoch_loss / max(1, samples_seen)
            steps = samples_seen
            scheduler.step()
            row: dict[str, Any] = {
                "epoch": epoch,
                "loss": round(epoch_loss, 5),
                "lr": round(optimizer.param_groups[0]["lr"], 7),
                "elapsed_s": round(time.time() - t0, 1),
            }
            if val_features:
                val_metrics = _head_metrics(head, val_features, device)
                val_clean = {k: v for k, v in val_metrics.items() if k != "samples"}
                row["val"] = val_clean
                if best_val is None or (
                    val_clean["bbox_hit"], val_clean["center_hit"], -val_clean["mean_center_err_px"]
                ) > (
                    best_val["bbox_hit"], best_val["center_hit"], -best_val["mean_center_err_px"]
                ):
                    best_val = val_clean
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                    torch.save(
                        {
                            "state_dict": best_state,
                            "hidden_size": hidden_size,
                            "arch": str(args.arch),
                            "heads": int(args.heads),
                            "latent": int(args.latent),
                            "dropout": float(args.dropout),
                            "model": args.model,
                            "image_max_pixels": int(args.image_max_pixels),
                            "epoch": epoch,
                            "val": best_val,
                        },
                        out_path,
                    )
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                torch.save(
                    {
                        "state_dict": best_state,
                        "hidden_size": hidden_size,
                        "arch": str(args.arch),
                        "heads": int(args.heads),
                        "latent": int(args.latent),
                        "dropout": float(args.dropout),
                        "model": args.model,
                        "image_max_pixels": int(args.image_max_pixels),
                        "epoch": epoch,
                        "val": None,
                    },
                    out_path,
                )
            history.append(row)
            monitor.update(stage=f"train:epoch{epoch}", epoch=epoch, epochs=int(args.epochs), step=steps,
                           train_steps=len(train_features), loss=row["loss"], val=row.get("val"), done_flag=False,
                           heartbeat_at=time.time())
            log(f"epoch {epoch}/{args.epochs} loss={row['loss']:.5f} lr={row['lr']:.2e} "
                f"val={row.get('val', {}).get('bbox_hit', '-') if val_features else '-'} elapsed={row['elapsed_s']}s")
        if best_state is not None:
            head.load_state_dict(best_state)
        results: dict[str, Any] = {
            "model": args.model,
            "image_max_pixels": int(args.image_max_pixels),
            "train_records": len(train_features),
            "extra_records": len(extra_features),
            "val_records": len(val_features),
            "hidden_size": hidden_size,
            "arch": str(args.arch),
            "heads": int(args.heads),
            "latent": int(args.latent),
            "epochs": int(args.epochs),
            "history": history,
            "best_val": best_val,
            "output": str(out_path),
        }
        if test_records and not args.train_only:
            test_features = _load_split_features(cache_dir, "test")
            monitor.update(stage="eval:test", done_flag=False, heartbeat_at=time.time())
            test_metrics = _head_metrics(head, test_features, device)
            results["test"] = test_metrics
            log(f"TEST bbox_hit={test_metrics['bbox_hit']}/{test_metrics['records']} "
                f"center_hit={test_metrics['center_hit']}/{test_metrics['records']} "
                f"mean_err={test_metrics['mean_center_err_px']} "
                f"grid_center_oracle={test_metrics['grid_center_oracle_bbox_hit']}/{test_metrics['records']}")
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        monitor.update(stage="done", done_flag=True, done=True, heartbeat_at=time.time())
        log(f"saved head -> {out_path}; results -> {results_path}")
        return 0
    except Exception as exc:  # noqa: BLE001
        monitor.update(stage="error", error=repr(exc), done_flag=True, done=True, heartbeat_at=time.time())
        raise
    finally:
        monitor.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="training/cache/Qwen2.5-Omni-3B")
    parser.add_argument("--data", required=True)
    parser.add_argument("--train-file", default="train.jsonl")
    parser.add_argument("--test-file", default="")
    parser.add_argument("--extra-train-jsonl", default="", help="Optional extra training JSONL with absolute image paths and bbox fields")
    parser.add_argument("--max-extra", type=int, default=0)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", default="grounding_head.pt")
    parser.add_argument("--results", default="grounding_head_results.json")
    parser.add_argument("--image-max-pixels", type=int, default=262144)
    parser.add_argument("--arch", choices=["v1", "v2"], default="v1")
    parser.add_argument("--latent", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-batches", type=int, default=2, help="Number of mini-batches accumulated per optimizer step")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--monitor-status", default="")
    parser.add_argument("--monitor-alerts", default="")
    parser.add_argument("--monitor-interval", type=float, default=5.0)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args(argv)
    return train_head(args)


if __name__ == "__main__":
    raise SystemExit(main())
