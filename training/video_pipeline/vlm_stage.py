"""GPU model stage 2: local VLM frame verification + instruction generation.

Uses a local Qwen2.5-VL-7B-Instruct (4-bit NF4, cached) to second-pass filter
frames that CLIP's global embeddings let through (intro montage of finished
artwork, file choosers/settings dialogs, thumbnail grids, popups) and to write
concise per-segment task instructions + tags.

Temporal filtering prompt (deterministic, one line):
    VIEW=<single_canvas|dialog_open|artwork_only|other>; GRID=<yes|no>

Frames are sampled at ``cfg.vlm_fps`` (default 0.5 fps = every 2 s). A non-usable
sample becomes a hard block on the nearest CLIP timeline rows and gates action
extraction; VLM overrides are saved to ``analysis/vlm_frames.jsonl``.
"""

from __future__ import annotations

import bisect
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .config import PipelineConfig, PipelineError
from .video_io import iter_rgb_frames

VERIFY_PROMPT = (
    "Look at this screenshot of a painting application. Is one single painting canvas the main workspace, "
    "or is a dialog/window/grid/panel open? Reply one line: VIEW=<single_canvas|dialog_open|artwork_only|other>; "
    "GRID=<yes|no> if a grid of multiple thumbnails/images is shown."
)

VECTOR_VERIFY_PROMPT = (
    "Look at this screenshot of a vector graphics or annotation application. Decide whether it shows an active "
    "editor document canvas where a geometric shape, path, or annotation is being created or edited, rather than "
    "a desktop, file open/import/export/save dialog, PDF or image preview with thumbnail sidebar, open menu, "
    "slideshow, chat/browser page, or only tool/property panels. Reply one line "
    "exactly: VIEW=<single_canvas|dialog_open|artwork_only|other>; DRAWING=<yes|no>. "
    "VIEW=single_canvas means one editor document canvas is the main workspace (toolbars/panels or a zoomed page are OK); "
    "VIEW=dialog_open means a modal/file dialog or menu dominates; VIEW=slideshow for a presentation slide; "
    "VIEW=other for desktop or unrelated app. DRAWING=yes if a shape/path/annotation is being drawn, edited, resized, "
    "moved, or combined on the canvas; DRAWING=no if it is only a static slide, desktop, menu, or unrelated screen."
)

INSTRUCTION_PROMPT = (
    "These images are frames from a screen recording of a drawing session in a graphics app. "
    "The artist is painting or drawing shapes. Reply with ONE JSON object only, no markdown: "
    '{"task": "<short imperative English sentence describing the activity, max 14 words>", '
    '"tags": ["<up to 3 short tags>"]}'
)

VECTOR_INSTRUCTION_PROMPT = (
    "These images are frames from a screen recording of a vector graphics or annotation session. "
    "The user is drawing shapes or annotation lines on a document canvas. Reply with ONE JSON object only, no markdown: "
    '{"task": "<short imperative English sentence describing the activity, max 14 words>", '
    '"tags": ["<up to 3 short tags>"]}'
)

_VIEW_RE = re.compile(r"VIEW\s*=\s*([a-zA-Z_]+)", re.IGNORECASE)
_GRID_RE = re.compile(r"GRID\s*=\s*(yes|no|true|false)", re.IGNORECASE)
_DRAWING_RE = re.compile(r"DRAWING\s*=\s*(yes|no|true|false|unclear)", re.IGNORECASE)

SCENE_BY_VIEW = {
    "single_canvas": "drawing_canvas",
    "dialog_open": "dialog",
    "artwork_only": "finished_art",
    "other": "other",
}
NON_KEEP_LABEL = {
    "dialog_open": "dialog",
    "artwork_only": "finished_art",
    "other": "other",
}


def parse_view_response(raw: str) -> dict[str, Any]:
    """Parse the one-line VIEW/GRID reply into a verification record."""
    text = str(raw or "").strip()
    low = text.lower()
    view_match = _VIEW_RE.search(low)
    if view_match:
        view = view_match.group(1)
    elif "single_canvas" in low:
        view = "single_canvas"
    elif "dialog_open" in low:
        view = "dialog_open"
    elif "artwork_only" in low:
        view = "artwork_only"
    else:
        view = "other"
    if view not in SCENE_BY_VIEW:
        view = "other"
    grid_match = _GRID_RE.search(low)
    grid = bool(grid_match and grid_match.group(1) in {"yes", "true"})
    usable = bool(view == "single_canvas" and not grid)
    scene = SCENE_BY_VIEW["dialog_open"] if grid and view == "single_canvas" else SCENE_BY_VIEW[view]
    return {
        "view": view,
        "grid": grid,
        "usable": usable,
        "scene": scene,
        "parse_ok": bool(view_match or grid_match),
    }


_VECTOR_VIEW_ALIASES = {
    "single_canvas": "single_canvas",
    "active_document": "single_canvas",
    "active_canvas": "single_canvas",
    "canvas": "single_canvas",
    "document": "single_canvas",
    "drawing_canvas": "single_canvas",
    "vector_canvas": "single_canvas",
    "dialog_open": "dialog_open",
    "dialog": "dialog_open",
    "modal": "dialog_open",
    "slideshow": "other",
    "slide": "other",
    "artwork_only": "artwork_only",
    "other": "other",
}


def parse_vector_response(raw: str) -> dict[str, Any]:
    """Parse VIEW/DRAWING for the vector/annotation profile.

    Vector precision is conservative: a frame is usable only when the model
    identifies one editor document canvas (accepting common synonyms like
    active_document/canvas) and explicitly says DRAWING=yes.  GRID was dropped
    from the vector schema because editor icon palettes are not image grids.
    """
    text = str(raw or "")
    base = parse_view_response(text)
    m_view = _VIEW_RE.search(text)
    view_raw = m_view.group(1).strip().lower() if m_view else ""
    view = _VECTOR_VIEW_ALIASES.get(view_raw, base["view"])
    m = _DRAWING_RE.search(text.lower())
    drawing = bool(m and m.group(1) in {"yes", "true"})
    usable = bool(view == "single_canvas" and drawing)
    base.update({
        "view": view,
        "grid": bool(base["grid"]) if view != "single_canvas" else False,
        "drawing": drawing,
        "drawing_explicit": bool(m),
        "usable": usable,
        "scene": "vector_canvas" if usable else SCENE_BY_VIEW.get(view, "other"),
        "parse_ok": bool(base["parse_ok"] or m_view or m),
    })
    return base


def parse_instruction_response(raw: str) -> tuple[str | None, list[str]]:
    """Extract ``{"task": ..., "tags": [...]}`` from a VLM instruction reply."""
    text = str(raw or "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            task = data.get("task")
            tags = data.get("tags") or []
            task = str(task).strip() if task is not None else None
            if isinstance(tags, str):
                tags = [tags]
            tags = [str(t).strip() for t in tags if str(t).strip()][:3]
            return task or None, tags
        except Exception:
            pass
    return None, []


class VlmClient:
    """Local Qwen-VL inference. The drawing pipeline retains its NF4 loader."""

    @classmethod
    def for_descriptions(cls, directory: Path, device: str) -> VlmClient:
        """Only load operator-selected local Transformers weights and built-in code."""
        if not directory.is_dir():
            raise PipelineError("--vlm-model needs an existing local Qwen-VL directory")
        try:
            import torch
            import transformers
        except ImportError as exc:
            raise PipelineError("Local descriptions need torch and transformers") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise PipelineError("CUDA unavailable for local descriptions")
        options = dict(local_files_only=True, trust_remote_code=False)
        config = transformers.AutoConfig.from_pretrained(directory, **options)
        kind = {"qwen2_5_vl": "Qwen2_5_VLForConditionalGeneration",
                "qwen3_vl": "Qwen3VLForConditionalGeneration"}.get(config.model_type)
        if not kind or not hasattr(transformers, kind):
            raise PipelineError("Use a supported Qwen2.5-VL or Qwen3-VL checkpoint and Transformers version")
        self = cls.__new__(cls)
        self.torch, self.device = torch, device
        self.model_name = config.model_type
        try:
            self.processor = transformers.AutoProcessor.from_pretrained(directory, **options)
        except ImportError as exc:
            raise PipelineError("Local Qwen-VL descriptions need compatible torch, torchvision and transformers") from exc
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = getattr(transformers, kind).from_pretrained(
            directory, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
        ).to(device).eval()
        return self

    def __init__(self, cfg: PipelineConfig) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                "VLM stage needs torch + transformers (use --vlm none for CLIP-only/CPU runs)"
            ) from exc
        if not torch.cuda.is_available():
            raise PipelineError("VLM stage requires a CUDA GPU (use --vlm none on CPU)")
        self.torch = torch
        self.device = "cuda"
        kwargs: dict[str, Any] = {
            "device_map": "cuda",
            "local_files_only": True,
            "use_kernels": False,
            "torch_dtype": torch.float16,
        }
        if cfg.vlm_load_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        t0 = time.time()
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(cfg.vlm_model, **kwargs)
        self.processor = AutoProcessor.from_pretrained(cfg.vlm_model, local_files_only=True)
        self.processor.image_processor.max_pixels = int(cfg.vlm_max_pixels)
        self.processor.image_processor.min_pixels = int(cfg.vlm_min_pixels)
        self.model_name = cfg.vlm_model
        self.load_time_s = round(time.time() - t0, 2)

    def generate(self, images: list[Image.Image], prompt: str, max_new_tokens: int, batch_size: int = 4) -> list[str]:
        """Run one independent single-image prompt per image in ``images``."""
        self.torch.cuda.empty_cache()
        outputs: list[str] = []
        for start in range(0, len(images), max(1, batch_size)):
            batch = images[start:start + max(1, batch_size)]
            texts = []
            for _ in batch:
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            inputs = self.processor(text=texts, images=batch, return_tensors="pt", padding=True)
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with self.torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
            prompt_len = inputs["input_ids"].shape[1]
            for row in out:
                outputs.append(self.processor.tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip())
        return outputs

    def generate_multi(self, images: list[Image.Image], prompt: str, max_new_tokens: int) -> str:
        """Run ONE multi-image conversation turn where all ``images`` are seen together."""
        if not images:
            raise ValueError("generate_multi requires at least one image")
        self.torch.cuda.empty_cache()
        content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt})
        msgs = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=list(images), return_tensors="pt", padding=True)
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        return self.processor.tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()

    def close(self) -> None:
        try:
            del self.model
            del self.processor
            self.torch.cuda.empty_cache()
        except Exception:
            pass


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger is not None:
        logger(message)


def verify_timeline(
    cfg: PipelineConfig,
    video: Path,
    out_dir: Path,
    client: VlmClient,
    *,
    logger: Callable[[str], None] | None = None,
    reuse: bool = False,
) -> list[dict[str, Any]]:
    """Sample frames at ``cfg.vlm_fps`` and verify each with the VLM."""
    analysis = out_dir / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    path = analysis / "vlm_frames.jsonl"
    if reuse and path.is_file():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        _log(logger, f"  [vlm] reused {len(rows)} rows from {path}")
        return rows

    rows: list[dict[str, Any]] = []
    batch_imgs: list[Image.Image] = []
    batch_meta: list[tuple[int, float]] = []
    t0 = time.time()

    vector_mode = bool(getattr(cfg, "vector_mode", False))
    verify_prompt = VECTOR_VERIFY_PROMPT if vector_mode else VERIFY_PROMPT

    def flush() -> None:
        nonlocal batch_imgs, batch_meta
        if not batch_imgs:
            return
        answers = client.generate(batch_imgs, verify_prompt, cfg.vlm_max_new_tokens, batch_size=4)
        for (idx, ts), ans in zip(batch_meta, answers):
            parsed = parse_vector_response(ans) if vector_mode else parse_view_response(ans)
            row = {
                "index": idx,
                "t": round(ts, 3),
                "view": parsed["view"],
                "grid": parsed["grid"],
                "usable": parsed["usable"],
                "scene": parsed["scene"],
                "parse_ok": parsed["parse_ok"],
                "raw": ans.replace("\n", " ")[:200],
            }
            if vector_mode:
                row["drawing"] = bool(parsed.get("drawing"))
                row["drawing_explicit"] = bool(parsed.get("drawing_explicit"))
            rows.append(row)
        batch_imgs = []
        batch_meta = []

    for idx, ts, rgb in iter_rgb_frames(video, cfg.vlm_fps, cfg.vlm_width, cfg.vlm_height, max_frames=cfg.max_frames):
        batch_imgs.append(Image.fromarray(rgb))
        batch_meta.append((idx, ts))
        if len(batch_imgs) >= 4:
            flush()
            if len(rows) % 40 == 0:
                elapsed = time.time() - t0
                avg = elapsed / max(1, len(rows))
                _log(logger, f"  [vlm] {len(rows)} frames verified ({ts:.0f}s, {avg:.2f}s/frame, {elapsed:.0f}s)")
    flush()
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    usable = sum(1 for r in rows if r["usable"])
    scenes: dict[str, int] = {}
    for r in rows:
        scenes[r["scene"]] = scenes.get(r["scene"], 0) + 1
    _log(logger, f"  [vlm] verified {len(rows)} frames in {time.time()-t0:.1f}s: usable={usable} scenes={scenes}")
    return rows


def _nearest(rows: list[dict[str, Any]], ts: list[float], t: float) -> dict[str, Any] | None:
    if not rows:
        return None
    idx = bisect.bisect_left(ts, t)
    if idx <= 0:
        return rows[0]
    if idx >= len(rows):
        return rows[-1]
    before, after = rows[idx - 1], rows[idx]
    return before if (t - ts[idx - 1]) <= (ts[idx] - t) else after


def apply_vlm_to_rows(
    classify_rows: list[dict[str, Any]],
    vlm_rows: list[dict[str, Any]],
    cfg: PipelineConfig,
) -> dict[str, Any]:
    """Merge VLM verification into the CLIP timeline (in place) with hard blocks."""
    summary = {"applied": 0, "blocked": 0, "rescued": 0, "hard_block_segments": 0}
    if not vlm_rows:
        for row in classify_rows:
            row.setdefault("vlm_block", False)
            row.setdefault("hard_block", False)
        return summary
    vlm_rows = sorted(vlm_rows, key=lambda r: float(r["t"]))
    ts_list = [float(r["t"]) for r in vlm_rows]
    keep_label = cfg.keep_labels[0]
    for row in classify_rows:
        v = _nearest(vlm_rows, ts_list, float(row["t"]))
        if v is None:
            row.setdefault("vlm_block", False)
            row.setdefault("hard_block", False)
            continue
        summary["applied"] += 1
        row["vlm_scene"] = v["scene"]
        row["vlm_usable"] = bool(v["usable"])
        row["vlm_t"] = v["t"]
        if "drawing" in v:
            row["vlm_drawing"] = bool(v.get("drawing"))
        if not v["usable"]:
            row["vlm_block"] = True
            row["hard_block"] = True
            row["label"] = NON_KEEP_LABEL.get(v["view"], "other")
            row["label_source"] = "vlm"
            summary["blocked"] += 1
        else:
            row["vlm_block"] = False
            row["hard_block"] = False
            # VLM only vetoes (second-pass filter); by default it does not rescue
            # a non-keep CLIP label (avoids leaking finished-artwork intros).
    return summary


def generate_instructions(
    cfg: PipelineConfig,
    segments: list[dict[str, Any]],
    observations: dict[str, list[str]],
    out_dir: Path,
    client: VlmClient,
    *,
    audio_utterances: list[dict[str, Any]] | None = None,
    episode_title: str = "",
    logger: Callable[[str], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Create per-segment leak-free task instructions + tags via multimodal Hindsight VLM."""
    from .intent import (
        check_intent_leakage,
        infer_window_intent,
        query_audio_context,
    )

    analysis = out_dir / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    rows_out: list[dict[str, Any]] = []
    utterances = audio_utterances or []
    domain = "vector" if getattr(cfg, "vector_mode", False) else str(getattr(cfg, "domain", "drawing") or "drawing")
    t0 = time.time()
    for seg in segments:
        if not seg.get("keep"):
            continue
        seg_id = seg["id"]
        paths = observations.get(seg_id) or []
        loaded: list[Image.Image] = []
        for rel in ([paths[0], paths[-1]] if len(paths) >= 2 else paths[:1]):
            p = out_dir / rel
            if p.is_file():
                try:
                    loaded.append(Image.open(p).convert("RGB"))
                except Exception:
                    continue
        if not loaded:
            continue

        before_img = loaded[0]
        after_img = loaded[-1]
        audio_ctx = query_audio_context(
            utterances,
            float(seg.get("t0", 0.0)),
            float(seg.get("t1", seg.get("t0", 0.0))),
        )
        intent_res = infer_window_intent(
            before_img=before_img,
            after_img=after_img,
            client=client,
            domain=domain,
            platform=str(getattr(cfg, "platform", "") or ""),
            episode_title=episode_title,
            audio_context=audio_ctx,
            fallback_intent="",
            verify_consistency=bool(getattr(cfg, "intent_verify_consistency", True)),
            vlm_size=(int(cfg.vlm_width), int(cfg.vlm_height)),
        )
        task = intent_res.get("model_input_task") or None
        if task:
            chk = check_intent_leakage(task, reject_generic=False)
            if not chk["ok"]:
                task = None
        tags = list((intent_res.get("hindsight") or {}).get("tags") or [])
        raw_last = str((intent_res.get("hindsight") or {}).get("raw_last") or "")
        results[seg_id] = {
            "task": task,
            "tags": tags,
            "intent": intent_res,
            "raw": raw_last[:240],
        }
        rows_out.append({
            "segment_id": seg_id,
            "task": task,
            "tags": tags,
            "status": intent_res.get("status"),
            "audio_used": (intent_res.get("hindsight") or {}).get("audio_used", False),
            "audio_matches_visual": (intent_res.get("hindsight") or {}).get("audio_matches_visual", False),
            "intent": intent_res,
            "raw": raw_last,
        })
    (analysis / "vlm_instructions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out), encoding="utf-8"
    )
    _log(logger, f"  [vlm] generated {len(results)} multimodal segment intents in {time.time()-t0:.1f}s: "
                 + "; ".join(f"{k}=>{(v['task'] or '')[:60]}" for k, v in list(results.items())[:4]))
    return results
