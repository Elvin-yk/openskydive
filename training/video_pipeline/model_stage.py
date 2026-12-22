"""GPU model stages: CLIP frame-domain filtering + segment content tags.

The rule stages are fast but cannot tell whether a frame shows the drawing
canvas, a facecam cut, a slide, or the finished artwork. A zero-shot CLIP
classifier (cached locally: ``openai/clip-vit-base-patch16``) handles that
semantic cleaning on GPU; the same embeddings then produce short content tags
used to build per-segment instructions/tasks.

Set ``model_backend="none"`` to run the CPU-only rule path (all frames treated
as the keep label, no tags).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .config import PipelineConfig, PipelineError
from .video_io import iter_rgb_frames

CLASS_PROMPTS: dict[str, list[str]] = {
    "drawing": [
        "a screenshot of a graphics editor with toolbars, panels and an illustration canvas being painted",
        "digital painting software interface showing a canvas with an artwork in progress",
    ],
    "facecam": [
        "a webcam video of a person talking to the camera",
        "a man speaking to the camera in a room",
    ],
    "slide": [
        "a presentation slide with text and a small inset picture on a dark background",
        "a chapter title card with a caption on a black screen",
        "a slide showing a picture and a caption like a numbered chapter",
    ],
    "finished_art": [
        "a finished digital illustration shown full screen without editing panels",
        "a complete artwork displayed as a picture",
    ],
    "dialog": [
        "a computer settings dialog, file browser, or desktop window",
        "a web browser or application menu screen",
    ],
}

VECTOR_CLASS_PROMPTS: dict[str, list[str]] = {
    **CLASS_PROMPTS,
    "drawing": [
        "a screenshot of Inkscape vector graphics editor with toolbars, panels and an SVG document canvas where geometric shapes, paths or annotations are being drawn",
        "a vector graphics editing application showing a document canvas with geometric shapes, circles, rectangles, lines or paths being created",
    ],
}

TAG_PROMPTS: dict[str, str] = {
    "pine trees": "a painting of snow-covered pine trees",
    "snowy landscape": "a snowy winter landscape painting with a cliff",
    "blue sky": "a painting with a blue sky and soft clouds",
    "fantasy characters": "a fantasy illustration with tiny characters on a cliff",
    "line sketch": "a rough greyscale sketch or line art drawing",
    "flat color blocking": "a painting being filled with flat colors block by block",
    "mountain scenery": "a painting of mountains, rocks and forest",
    "character portrait": "a painted portrait of a person or face",
    "abstract shapes": "an abstract painting with colorful shapes",
}


def _decode_image(arr: np.ndarray):
    from PIL import Image

    return Image.fromarray(arr)


class ClipBackend:
    """Thin lazy wrapper around a local CLIP model (GPU when available)."""

    def __init__(self, model_name: str) -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                "CLIP model stage requires torch + transformers (use --model none for the CPU-only path)"
            ) from exc
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
        self.model_name = model_name
        self._text_cache: dict[tuple[str, ...], Any] = {}

    @property
    def logit_scale(self) -> float:
        with self.torch.inference_mode():
            return float(self.model.logit_scale.exp().clamp(max=100.0))

    @staticmethod
    def _pooled(out: Any):
        for attr in ("pooler_output", "text_embeds", "image_embeds"):
            value = getattr(out, attr, None)
            if value is not None:
                return value
        if isinstance(out, (tuple, list)):
            return out[0]
        return out

    def encode_texts(self, texts: list[str]):
        key = tuple(texts)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        inputs = self.processor(text=list(texts), return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            feats = self._pooled(self.model.get_text_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
        self._text_cache[key] = feats
        return feats

    def encode_images(self, images: Iterable[Any], batch_size: int = 32):
        """Encode PIL images / RGB numpy arrays; returns normalized embeddings."""
        import torch

        chunks = []
        batch: list[Any] = []

        def flush() -> None:
            nonlocal batch
            if not batch:
                return
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                feats = self._pooled(self.model.get_image_features(**inputs))
                feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.cpu())
            batch = []

        for image in images:
            if isinstance(image, np.ndarray):
                image = _decode_image(image)
            batch.append(image)
            if len(batch) >= batch_size:
                flush()
        flush()
        if not chunks:
            return torch.zeros((0, 1))
        return torch.cat(chunks, dim=0)

    def text_embedding_map(self, prompts: dict[str, list[str]]):
        texts: list[str] = []
        slices: list[tuple[str, int, int]] = []
        for label, variants in prompts.items():
            start = len(texts)
            texts.extend(variants)
            slices.append((label, start, len(texts)))
        embeds = self.encode_texts(texts)
        out = {}
        for label, start, end in slices:
            vec = embeds[start:end].mean(dim=0)
            out[label] = vec / vec.norm()
        names = list(out.keys())
        return names, self.torch.stack([out[n] for n in names], dim=0)


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger is not None:
        logger(message)


def classify_timeline(
    cfg: PipelineConfig,
    video: Path,
    out_dir: Path,
    *,
    src_width: int,
    src_height: int,
    logger: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run the frame-domain model at ``cfg.classify_fps`` and write classify.jsonl."""
    analysis = out_dir / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    out_path = analysis / "classify.jsonl"

    if cfg.model_backend == "none":
        rows = []
        # Cheap CPU proxy: every frame is kept as the keep label.
        w, h = 640, max(1, int(round(640 * src_height / src_width)))
        for idx, t, _frame in iter_rgb_frames(video, cfg.classify_fps, w, h, max_frames=cfg.max_frames):
            rows.append({"index": idx, "t": round(t, 3), "label": cfg.keep_labels[0], "conf": 1.0, "probs": {}})
            if idx and idx % 400 == 0:
                _log(logger, f"  [classify:none] {idx} frames ({t:.0f}s)")
        with out_path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return rows

    backend = ClipBackend(cfg.clip_model)
    prompts = VECTOR_CLASS_PROMPTS if getattr(cfg, "vector_mode", False) else CLASS_PROMPTS
    names, text_matrix = backend.text_embedding_map(prompts)  # [C, D] on device
    _log(logger, f"  [classify] backend=clip device={backend.device} model={cfg.clip_model} classes={names}")

    w, h = 640, max(1, int(round(640 * src_height / src_width)))
    batch_images: list[Any] = []
    batch_meta: list[tuple[int, float]] = []
    rows: list[dict[str, Any]] = []
    t0 = time.time()

    def flush() -> None:
        nonlocal batch_images, batch_meta
        if not batch_images:
            return
        import torch

        imgs = backend.encode_images(batch_images, cfg.clip_batch_size).to(backend.device)
        with torch.inference_mode():
            sims = (backend.logit_scale * (imgs @ text_matrix.T)).softmax(dim=-1).cpu().numpy()
        for (idx, ts), probs in zip(batch_meta, sims):
            best = int(probs.argmax())
            rows.append({
                "index": idx,
                "t": round(ts, 3),
                "label": names[best],
                "conf": round(float(probs[best]), 4),
                "probs": {names[i]: round(float(probs[i]), 4) for i in range(len(names))},
            })
        batch_images = []
        batch_meta = []

    for idx, ts, frame in iter_rgb_frames(video, cfg.classify_fps, w, h, max_frames=cfg.max_frames):
        batch_images.append(frame)
        batch_meta.append((idx, ts))
        if len(batch_images) >= cfg.clip_batch_size:
            flush()
            if len(rows) % 400 < cfg.clip_batch_size:
                _log(logger, f"  [classify] {len(rows)} frames ({ts:.0f}s, {time.time()-t0:.1f}s)")
    flush()
    _log(logger, f"  [classify] {len(rows)} frames classified in {time.time()-t0:.1f}s")
    with out_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def smooth_segments(
    rows: list[dict[str, Any]],
    cfg: PipelineConfig,
    *,
    duration_s: float,
    logger: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Temporal label smoothing + contiguous segment list.

    Rows flagged ``hard_block`` (VLM-verified dialog/artwork/other) are never
    relabelled or absorbed by smoothing/merging. Returns ``(segments,
    labels_by_time)``; rows get ``segment_id`` / ``keep`` fields in place.
    """
    if not rows:
        return [], {}
    dt = 1.0 / max(cfg.classify_fps, 1e-6)
    labels = [str(r["label"]) for r in rows]
    hard = [bool(r.get("hard_block") or r.get("vlm_block")) for r in rows]

    # 1) 3-sample majority smoothing ignoring hard-blocked neighbours.
    smoothed = list(labels)
    for i in range(len(labels)):
        if hard[i]:
            smoothed[i] = labels[i]
            continue
        window = [labels[j] for j in range(max(0, i - 1), min(len(labels), i + 2)) if not hard[j]]
        counts = Counter(window)
        best, best_n = counts.most_common(1)[0]
        if best_n > counts[labels[i]] or best == labels[i]:
            smoothed[i] = best
    for row, label in zip(rows, smoothed):
        row["label"] = label

    def _build() -> list[dict[str, Any]]:
        segs: list[dict[str, Any]] = []
        for i, row in enumerate(rows):
            label = smoothed[i]
            t0 = float(row["t"])
            t1 = min(duration_s, t0 + dt)
            if segs and segs[-1]["label"] == label and segs[-1]["hard"] == hard[i]:
                segs[-1]["t1"] = t1
                segs[-1]["end_index"] = i
            else:
                segs.append({
                    "label": label, "t0": t0, "t1": t1,
                    "start_index": i, "end_index": i, "hard": hard[i],
                })
        return segs

    keep_set = set(cfg.keep_labels)

    # 2) Merge short non-hard non-keep gaps between two keep segments.
    for _ in range(3):
        segs = _build()
        changed = False
        for i, seg in enumerate(segs):
            if seg.get("hard") or seg["t1"] - seg["t0"] > cfg.merge_gap_s or seg["label"] in keep_set:
                continue
            prev_keep = i > 0 and segs[i - 1]["label"] in keep_set and not segs[i - 1].get("hard")
            next_keep = i + 1 < len(segs) and segs[i + 1]["label"] in keep_set and not segs[i + 1].get("hard")
            if prev_keep and next_keep:
                fill_label = segs[i - 1]["label"]
                for j in range(seg["start_index"], seg["end_index"] + 1):
                    smoothed[j] = fill_label
                changed = True
        if not changed:
            break

    # 3) Absorb tiny non-hard segments (< min_segment_s) into the longer neighbour.
    for _ in range(4):
        segs = _build()
        changed = False
        for i, seg in enumerate(segs):
            if seg.get("hard") or seg["t1"] - seg["t0"] >= cfg.min_segment_s or len(segs) == 1:
                continue
            prev_len = (segs[i - 1]["t1"] - segs[i - 1]["t0"]) if i > 0 and not segs[i - 1].get("hard") else -1.0
            next_len = (segs[i + 1]["t1"] - segs[i + 1]["t0"]) if i + 1 < len(segs) and not segs[i + 1].get("hard") else -1.0
            if prev_len < 0 and next_len < 0:
                # Short usable island sandwiched between hard blocks: drop it
                # (cannot merge into a hard block; keeps isolated VLM leaks out).
                for j in range(seg["start_index"], seg["end_index"] + 1):
                    hard[j] = True
                changed = True
                continue
            fill_label = segs[i - 1]["label"] if prev_len >= next_len else segs[i + 1]["label"]
            for j in range(seg["start_index"], seg["end_index"] + 1):
                smoothed[j] = fill_label
            changed = True
        if not changed:
            break

    for row, label in zip(rows, smoothed):
        row["label"] = label

    # 4) Final segments + stable ids for kept (non-hard) segments.
    segs = _build()
    keep_idx = 0
    out: list[dict[str, Any]] = []
    labels_by_time: dict[str, list[str]] = {}
    for seg in segs:
        seg["keep"] = bool(seg["label"] in keep_set and not seg.get("hard"))
        seg["id"] = f"seg{keep_idx:03d}" if seg["keep"] else None
        seg["duration_s"] = round(seg["t1"] - seg["t0"], 3)
        if seg["keep"]:
            keep_idx += 1
        out.append(seg)
    for row in rows:
        for seg in out:
            if seg["start_index"] <= row["index"] <= seg["end_index"]:
                row["segment_id"] = seg["id"]
                row["keep"] = bool(seg["keep"])
                break
    counts = Counter(seg["label"] for seg in out)
    _log(logger, f"  [segments] {len(out)} segments, kept={sum(1 for s in out if s['keep'])} "
                 f"hard_blocks={sum(1 for s in out if s.get('hard'))} ({dict(counts)})")
    return out, labels_by_time


def find_segment(segments: list[dict[str, Any]], t: float) -> dict[str, Any] | None:
    for seg in segments:
        if seg["t0"] <= t < seg["t1"] + 1e-6:
            return seg
    return None


def lookup_label(rows: list[dict[str, Any]], t: float) -> dict[str, Any] | None:
    """Return the classify row closest to timestamp ``t``."""
    if not rows:
        return None
    # rows are uniformly spaced at classify_fps; binary search is overkill at <10k rows.
    best = min(rows, key=lambda r: abs(float(r["t"]) - t))
    return best


def tag_segments(
    cfg: PipelineConfig,
    segments: list[dict[str, Any]],
    observations: dict[str, list[str]],
    out_dir: Path,
    *,
    logger: Callable[[str], None] | None = None,
) -> dict[str, list[str]]:
    """Zero-shot CLIP content tags per kept segment from saved observation frames."""
    kept = [seg for seg in segments if seg["keep"] and observations.get(seg["id"])]
    if not kept or cfg.model_backend == "none":
        return {}
    from PIL import Image

    backend = ClipBackend(cfg.clip_model)
    tag_names = list(TAG_PROMPTS.keys())
    tag_texts = [TAG_PROMPTS[k] for k in tag_names]
    text = backend.encode_texts(tag_texts)
    tags: dict[str, list[str]] = {}
    for seg in kept:
        paths = observations.get(seg["id"], [])[:4]
        images = []
        for rel in paths:
            path = out_dir / rel
            if path.is_file():
                images.append(Image.open(path).convert("RGB"))
        if not images:
            continue
        emb = backend.encode_images(images, cfg.clip_batch_size).to(backend.device).mean(dim=0)
        emb = emb / emb.norm()
        import torch

        with torch.inference_mode():
            probs = (backend.logit_scale * (emb @ text.T)).softmax(dim=-1).cpu().tolist()
        ranked = sorted(zip(tag_names, probs), key=lambda kv: kv[1], reverse=True)
        chosen = [name for name, p in ranked[:2] if p >= 0.22] or [ranked[0][0]]
        tags[seg["id"]] = chosen
    _log(logger, f"  [tags] {len(tags)} segments tagged: " + ", ".join(f"{k}={v}" for k, v in list(tags.items())[:6]))
    return tags
