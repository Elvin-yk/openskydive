"""CLI orchestrator for the video -> protocol-v2 dataset pipeline.

Example:
    python -m training.video_pipeline.run \
        --video raw/krita_workflow/krita_workflow.mp4 \
        --provenance raw/krita_workflow/provenance.json \
        --out out/krita_workflow \
        --domain drawing --platform Krita \
        --sample-fps 5 --model clip --vlm qwen25vl \
        --eval-fraction 0.15
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.video_pipeline.clean import estimate_canvas_roi
from training.video_pipeline.config import PipelineConfig, PipelineError, merge_keep_labels
from training.video_pipeline.dataset import build_dataset, slugify, validate_dataset
from training.video_pipeline.ingest import ingest_source
from training.video_pipeline.model_stage import (
    classify_timeline,
    smooth_segments,
    tag_segments,
)
from training.video_pipeline.preview import render_contact_sheet, render_preview_video
from training.video_pipeline.extract import extract_actions
from training.video_pipeline.vlm_stage import (
    VlmClient,
    apply_vlm_to_rows,
    generate_instructions,
    verify_timeline,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="raw input video (mp4/webm/...)")
    p.add_argument("--out", required=True, help="output dataset directory")
    p.add_argument("--domain", default="drawing", help="source adapter/domain (drawing)")
    p.add_argument("--provenance", default=None, help="JSON sidecar with title/creator/source_url/license/platform")
    p.add_argument("--sample-fps", type=float, default=5.0)
    p.add_argument("--classify-fps", type=float, default=2.0)
    p.add_argument("--width", type=int, default=0, help="export/analysis width; 0 keeps native up to --max-width")
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--max-width", type=int, default=1920)
    p.add_argument("--frame-quality", type=int, default=90)
    p.add_argument("--max-frames", type=int, default=None, help="debug: cap decoded frames")
    p.add_argument("--model", choices=("clip", "none"), default="clip", dest="model_backend")
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    p.add_argument("--clip-batch-size", type=int, default=32)
    p.add_argument("--min-clip-conf", type=float, default=0.35)
    p.add_argument("--keep-labels", default="drawing")
    p.add_argument("--min-segment-s", type=float, default=2.5)
    p.add_argument("--merge-gap-s", type=float, default=0.8)
    # VLM second-pass verification + instruction generation
    p.add_argument("--vlm", choices=("qwen25vl", "none"), default="qwen25vl", dest="vlm_backend")
    p.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--vlm-fps", type=float, default=0.5)
    p.add_argument("--vlm-max-pixels", type=int, default=512 * 28 * 28)
    p.add_argument("--no-vlm-instruction", action="store_true")
    p.add_argument("--no-vlm-4bit", action="store_true")
    # Rule gates
    p.add_argument("--diff-threshold", type=int, default=18)
    p.add_argument("--persist-frames", type=int, default=2)
    p.add_argument("--min-change-frac", type=float, default=0.00012)
    p.add_argument("--max-change-frac", type=float, default=0.08)
    p.add_argument("--max-shift-px", type=float, default=4.0)
    p.add_argument("--min-stroke-area", type=int, default=80)
    p.add_argument("--max-stroke-area-frac", type=float, default=0.05)
    p.add_argument("--min-stroke-length", type=float, default=12.0)
    p.add_argument("--min-color-delta", type=float, default=16.0)
    p.add_argument("--overlay-max-tiny-components", type=int, default=20)
    p.add_argument("--max-points", type=int, default=16)
    p.add_argument("--max-actions-per-frame", type=int, default=1)
    p.add_argument("--no-shape-fit", action="store_true")
    p.add_argument("--line-max-thickness", type=float, default=3.2)
    p.add_argument("--line-straightness", type=float, default=0.03)
    p.add_argument("--min-shape-size", type=float, default=22.0)
    p.add_argument("--box-max-fill", type=float, default=0.30)
    p.add_argument("--box-filled-min-fill", type=float, default=0.82)
    p.add_argument("--circle-min-circularity", type=float, default=0.80)
    p.add_argument("--circle-filled-min-circularity", type=float, default=0.85)
    p.add_argument("--circle-max-fill", type=float, default=0.72)
    p.add_argument("--circle-filled-min-fill", type=float, default=0.72)
    p.add_argument("--circle-min-thickness", type=float, default=2.0)
    p.add_argument("--circle-max-thickness", type=float, default=40.0)
    p.add_argument("--box-max-thickness", type=float, default=4.0)
    p.add_argument("--no-filled-shapes", action="store_true")
    p.add_argument("--no-relaxed-filled-shapes", action="store_true")
    p.add_argument("--color-core-shapes", action="store_true")
    p.add_argument("--color-core-tolerance", type=float, default=36.0)
    p.add_argument("--max-stroke-bbox-frac", type=float, default=0.5)
    p.add_argument("--circle-filled-min-disk-fill", type=float, default=0.85)
    p.add_argument("--no-eraser", action="store_true")
    p.add_argument("--eraser-bg-tolerance", type=float, default=12.0)
    p.add_argument("--eraser-min-margin", type=float, default=30.0)
    p.add_argument("--no-style", action="store_true")
    p.add_argument("--no-roi", action="store_true")
    p.add_argument("--no-canvas-filter", action="store_true")
    # Dataset / chunks
    p.add_argument("--history-len", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=3)
    p.add_argument("--chunk-max-dt-s", type=float, default=0.8)
    p.add_argument("--chunk-max-frame-gap", type=int, default=2)
    p.add_argument("--chunk-max-shift-frac", type=float, default=0.45)
    p.add_argument("--low-level-min-points", type=int, default=3)
    p.add_argument("--no-low-level-ink", action="store_true")
    p.add_argument("--session-gap-s", type=float, default=6.0)
    p.add_argument("--session-max-s", type=float, default=90.0)
    p.add_argument("--eval-fraction", type=float, default=0.0)
    p.add_argument("--platform", default="the graphics editor")
    p.add_argument("--instruction", default=None)
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--reuse", action="store_true", help="reuse existing analysis/classify.jsonl + vlm_frames.jsonl")
    # Log-driven game adapter + quality audit / isolation
    p.add_argument("--game-log", default=None, help="timestamped input log (VideoCUA JSON, OpenSkydive cap JSON, JSONL)")
    p.add_argument("--game-log-format", default="auto", choices=("auto", "videocua", "jsonl", "openskydive_cap", "generic", "markov", "d2e_mcap"))
    p.add_argument("--obs-lead-s", type=float, default=0.05)
    p.add_argument("--max-obs-gap-s", type=float, default=1.0)
    p.add_argument("--game-log-t0", type=float, default=None)
    p.add_argument("--game-log-offset-s", type=float, default=0.0)
    p.add_argument("--game-decode-fps", type=float, default=0.0, help="frame sampling rate for game observation images (0=native fps)")
    p.add_argument("--no-game-clock-check", action="store_true", help="disable event/video clock calibration gate")
    p.add_argument("--no-quality-audit", action="store_true")
    p.add_argument("--audit-fps", type=float, default=5.0)
    p.add_argument("--audit-width", type=int, default=480)
    p.add_argument("--isolation-gap-s", type=float, default=3.0)
    p.add_argument("--no-ambiguous-eraser-drop", action="store_true")
    p.add_argument("--no-direction-drop", action="store_true")
    p.add_argument("--no-layer-visibility-drop", action="store_true")
    p.add_argument("--layer-change-min-frac", type=float, default=0.03)
    p.add_argument("--vector-mode", action="store_true",
                   help="vector/annotation profile: stricter canvas containment + vector VLM prompt + 0.6s shape persistence")
    p.add_argument("--vector-shape-min-persist-s", type=float, default=0.6)
    p.add_argument("--no-intent-asr", action="store_true", help="disable local CPU SenseVoice audio ASR for intent analysis")
    p.add_argument("--no-intent-consistency", action="store_true", help="disable second-pass visual consistency check on generated intents")
    return p


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    vector_mode = bool(getattr(args, "vector_mode", False) or args.domain in {"vector", "vector_annotation", "vector-shapes", "annotation"})
    persist_frames = int(args.persist_frames)
    if vector_mode:
        persist_frames = max(persist_frames, int(__import__("math").ceil(0.6 * float(args.sample_fps))))
    return PipelineConfig(
        video=Path(args.video),
        out_dir=Path(args.out),
        domain=args.domain,
        provenance=Path(args.provenance) if args.provenance else None,
        sample_fps=args.sample_fps,
        classify_fps=args.classify_fps,
        width=args.width,
        height=args.height,
        max_width=args.max_width,
        frame_quality=args.frame_quality,
        max_frames=args.max_frames,
        model_backend=args.model_backend,
        clip_model=args.clip_model,
        clip_batch_size=args.clip_batch_size,
        min_clip_conf=args.min_clip_conf,
        keep_labels=merge_keep_labels(args.keep_labels),
        min_segment_s=args.min_segment_s,
        merge_gap_s=args.merge_gap_s,
        vlm_backend=args.vlm_backend,
        vlm_model=args.vlm_model,
        vlm_fps=args.vlm_fps,
        vlm_max_pixels=args.vlm_max_pixels,
        vlm_instruction=not args.no_vlm_instruction,
        vlm_load_4bit=not args.no_vlm_4bit,
        diff_threshold=args.diff_threshold,
        persist_frames=persist_frames,
        min_change_frac=args.min_change_frac,
        max_change_frac=args.max_change_frac,
        max_shift_px=args.max_shift_px,
        min_stroke_area=args.min_stroke_area,
        max_stroke_area_frac=args.max_stroke_area_frac,
        min_stroke_length=args.min_stroke_length,
        min_color_delta=args.min_color_delta,
        overlay_max_tiny_components=args.overlay_max_tiny_components,
        max_points=args.max_points,
        max_actions_per_frame=args.max_actions_per_frame,
        shape_fit=not args.no_shape_fit,
        line_max_thickness=args.line_max_thickness,
        line_straightness=args.line_straightness,
        min_shape_size=args.min_shape_size,
        box_max_fill=args.box_max_fill,
        box_filled_min_fill=args.box_filled_min_fill,
        circle_min_circularity=args.circle_min_circularity,
        circle_filled_min_circularity=args.circle_filled_min_circularity,
        circle_max_fill=args.circle_max_fill,
        circle_filled_min_fill=args.circle_filled_min_fill,
        circle_min_thickness=args.circle_min_thickness,
        circle_max_thickness=args.circle_max_thickness,
        box_max_thickness=args.box_max_thickness,
        filled_shapes=not args.no_filled_shapes,
        relaxed_filled_shapes=not args.no_relaxed_filled_shapes,
        color_core_shapes=bool(args.color_core_shapes),
        color_core_tolerance=args.color_core_tolerance,
        circle_filled_min_disk_fill=args.circle_filled_min_disk_fill,
        max_stroke_bbox_frac=args.max_stroke_bbox_frac,
        eraser_detection=not args.no_eraser,
        eraser_bg_tolerance=args.eraser_bg_tolerance,
        eraser_min_margin=args.eraser_min_margin,
        include_style=not args.no_style,
        history_len=args.history_len,
        chunk_size=args.chunk_size,
        chunk_max_dt_s=args.chunk_max_dt_s,
        chunk_max_frame_gap=args.chunk_max_frame_gap,
        chunk_max_shift_frac=args.chunk_max_shift_frac,
        low_level_ink_chunks=not args.no_low_level_ink,
        low_level_min_points=args.low_level_min_points,
        session_gap_s=args.session_gap_s,
        session_max_s=args.session_max_s,
        eval_fraction=args.eval_fraction,
        platform=args.platform,
        instruction=args.instruction,
        render_preview=not args.no_preview,
        reuse=bool(args.reuse),
        roi_enabled=not args.no_roi,
        per_frame_canvas_filter=not args.no_canvas_filter,
        game_log=Path(args.game_log) if args.game_log else None,
        game_log_format=args.game_log_format,
        obs_lead_s=args.obs_lead_s,
        max_obs_gap_s=args.max_obs_gap_s,
        game_log_t0=args.game_log_t0,
        game_log_offset_s=args.game_log_offset_s,
        game_decode_fps=float(getattr(args, "game_decode_fps", 0.0) or 0.0),
        game_clock_check=not bool(getattr(args, "no_game_clock_check", False)),
        quality_audit=not args.no_quality_audit,
        audit_fps=args.audit_fps,
        audit_width=args.audit_width,
        isolation_gap_s=args.isolation_gap_s,
        drop_ambiguous_eraser=not args.no_ambiguous_eraser_drop,
        drop_unobserved_direction=not args.no_direction_drop,
        drop_layer_visibility_change=not args.no_layer_visibility_drop,
        layer_change_min_frac=args.layer_change_min_frac,
        vector_mode=vector_mode,
        vector_shape_min_persist_s=float(getattr(args, "vector_shape_min_persist_s", 0.6)),
        intent_asr=not bool(getattr(args, "no_intent_asr", False)),
        intent_verify_consistency=not bool(getattr(args, "no_intent_consistency", False)),
    )


class _Logger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._stream = path.open("a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        self._stream.write(line + "\n")
        self._stream.flush()

    def close(self) -> None:
        try:
            self._stream.close()
        except Exception:
            pass


def run(cfg: PipelineConfig) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = _Logger(out_dir / "pipeline.log")
    stage_times: dict[str, float] = {}
    vlm_client: VlmClient | None = None

    def stage(name: str) -> float:
        start = time.time()
        log(f"== stage: {name}")
        return start

    def done(name: str, start: float) -> None:
        elapsed = round(time.time() - start, 2)
        stage_times[name] = elapsed
        log(f"== {name} done in {elapsed}s")

    try:
        log(f"video_pipeline v0.3 start: video={cfg.video} out={out_dir} domain={cfg.domain} "
            f"sample_fps={cfg.sample_fps} model={cfg.model_backend} vlm={cfg.vlm_backend}")
        if cfg.domain == "game":
            from training.video_pipeline.game import run_game_domain

            return run_game_domain(cfg, logger=log)

        t = stage("ingest")
        source = ingest_source(cfg, out_dir, logger=log)
        probe = source["probe"]
        width, height = cfg.analysis_resolution(probe["width"], probe["height"])
        log(f"  [ingest] analysis/export resolution: {width}x{height} "
            f"(source {probe['width']}x{probe['height']})")
        done("ingest", t)

        t = stage("classify")
        classify_path = out_dir / "analysis" / "classify.jsonl"
        if cfg.reuse and classify_path.is_file():
            rows = [json.loads(line) for line in classify_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            log(f"  [classify] reused {len(rows)} rows from {classify_path}")
        else:
            rows = classify_timeline(cfg, cfg.video, out_dir, src_width=probe["width"],
                                     src_height=probe["height"], logger=log)
        done("classify", t)

        vlm_summary: dict[str, Any] = {}
        if cfg.vlm_backend != "none":
            t = stage("vlm_verify")
            vlm_client = VlmClient(cfg)
            log(f"  [vlm] client ready model={cfg.vlm_model} 4bit={cfg.vlm_load_4bit} "
                f"load={vlm_client.load_time_s}s")
            vlm_rows = verify_timeline(cfg, cfg.video, out_dir, vlm_client, logger=log, reuse=cfg.reuse)
            vlm_summary = apply_vlm_to_rows(rows, vlm_rows, cfg)
            log(f"  [vlm] applied={vlm_summary['applied']} blocked={vlm_summary['blocked']} "
                f"rescued={vlm_summary['rescued']}")
            done("vlm_verify", t)
        else:
            apply_vlm_to_rows(rows, [], cfg)

        t_segments = time.time()
        log("== stage: segments")
        segments, _ = smooth_segments(rows, cfg, duration_s=float(probe["duration_s"]), logger=log)
        merged_path = out_dir / "analysis" / "timeline.jsonl"
        merged_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        (out_dir / "analysis" / "segments.json").write_text(
            json.dumps({"segments": segments, "classify_fps": cfg.classify_fps}, indent=2), encoding="utf-8"
        )
        done("segments", t_segments)

        t = stage("roi")
        roi = estimate_canvas_roi(cfg, cfg.video, rows, out_dir, src_width=probe["width"],
                                  src_height=probe["height"], src_fps=float(probe["fps"]), logger=log)
        done("roi", t)

        episode_id = f"{slugify(source['id'])}-{source['sha256'][:8]}"

        t = stage("extract")
        events, extract_stats = extract_actions(
            cfg, cfg.video, rows, segments, roi, out_dir,
            episode_id=episode_id, width=width, height=height, logger=log,
        )
        done("extract", t)

        t = stage("tag")
        observations: dict[str, list[str]] = {}
        for seg in segments:
            if not seg.get("keep"):
                continue
            seg_events = [e for e in events if e.get("segment_id") == seg["id"]]
            if seg_events:
                n = len(seg_events)
                picks = [seg_events[int(i)]["obs_image"] for i in [0, n * 0.33, n * 0.66, n - 1]]
                observations[seg["id"]] = list(dict.fromkeys(picks))
        segment_tags = tag_segments(cfg, segments, observations, out_dir, logger=log)
        audio_utterances: list[dict[str, Any]] = []
        if cfg.intent_asr and vlm_client is not None and cfg.vlm_instruction:
            from training.video_pipeline.intent import transcribe_video_audio

            audio_utterances = transcribe_video_audio(cfg.video, out_dir, reuse=cfg.reuse, logger=log)
        segment_instructions: dict[str, dict[str, Any]] = {}
        if vlm_client is not None and cfg.vlm_instruction:
            prov_title = str((source.get("provenance") or {}).get("title") or source.get("id") or "")
            segment_instructions = generate_instructions(
                cfg,
                segments,
                observations,
                out_dir,
                vlm_client,
                audio_utterances=audio_utterances,
                episode_title=prov_title,
                logger=log,
            )
        done("tag", t)
        if vlm_client is not None:
            vlm_client.close()
            vlm_client = None

        t = stage("dataset")
        meta = build_dataset(
            cfg, source, segments, events, out_dir,
            episode_id=episode_id, segment_tags=segment_tags,
            segment_instructions=segment_instructions, logger=log,
        )
        done("dataset", t)

        t = stage("validate")
        val_report, errors = validate_dataset(out_dir)
        log(f"  [validate] records={meta['counts']['records']} errors={len(errors)}")
        for err in errors[:10]:
            log(f"  [validate] ERROR {err}")
        if errors:
            raise PipelineError(f"dataset validation failed with {len(errors)} error(s): {errors[:3]}")
        done("validate", t)

        quality_summary = None
        if cfg.quality_audit:
            t = stage("quality")
            from training.video_pipeline.quality import (
                audit_dataset_quality, prune_records, write_pruned_dataset,
            )

            all_rows: list[dict[str, Any]] = []
            for fn in ("train.jsonl", "eval.jsonl"):
                pth = out_dir / fn
                if pth.is_file():
                    all_rows.extend(json.loads(line) for line in pth.read_text(encoding="utf-8").splitlines() if line.strip())
            audit = audit_dataset_quality(out_dir, cfg, logger=log)
            kept_rows, removals, prune_report = prune_records(
                all_rows, audit["flags"], cfg, details=audit["details"],
            )
            write_pruned_dataset(out_dir, kept_rows, removals, audit["report"], prune_report, out_dir)
            quality_summary = {"audit": audit["report"], "prune": prune_report}
            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            log(f"  [quality] kept {prune_report['kept_records']}/{prune_report['input_records']} records; "
                f"removed {prune_report['removed_records']} ({prune_report['by_reason']})")
            val_report, errors = validate_dataset(out_dir)
            if errors:
                raise PipelineError(f"post-quality validation failed: {errors[:3]}")
            done("quality", t)

        if cfg.render_preview:
            t = stage("preview")
            render_contact_sheet(out_dir, events, logger=log)
            render_preview_video(cfg, cfg.video, rows, events, out_dir,
                                 src_width=probe["width"], src_height=probe["height"], logger=log)
            done("preview", t)

        report = {
            "pipeline": "openskydive.video_pipeline",
            "pipeline_version": "0.2.0",
            "stage_times_s": stage_times,
            "source": {
                "id": source["id"],
                "sha256": source["sha256"],
                "probe": probe,
                "provenance": source.get("provenance") or {},
            },
            "analysis_resolution": [width, height],
            "vlm": {
                "backend": cfg.vlm_backend,
                "model": cfg.vlm_model if cfg.vlm_backend != "none" else None,
                "vlm_fps": cfg.vlm_fps,
                **vlm_summary,
            },
            "roi": roi,
            "segments": {
                "total": len(segments),
                "kept": sum(1 for s in segments if s.get("keep")),
                "hard_blocks": sum(1 for s in segments if s.get("hard")),
                "labels": {lbl: sum(1 for s in segments if s["label"] == lbl) for lbl in sorted({s["label"] for s in segments})},
            },
            "extract": extract_stats,
            "quality": quality_summary,
            "segment_tags": segment_tags,
            "segment_instructions": segment_instructions,
            "dataset": meta["counts"],
            "validation": val_report,
            "outputs": {
                "train": "train.jsonl",
                "eval": "eval.jsonl",
                "meta": "meta.json",
                "actions": "actions/actions.jsonl",
                "classify": "analysis/classify.jsonl",
                "timeline": "analysis/timeline.jsonl",
                "vlm_frames": "analysis/vlm_frames.jsonl" if cfg.vlm_backend != "none" else None,
                "vlm_instructions": "analysis/vlm_instructions.jsonl" if segment_instructions else None,
                "segments": "analysis/segments.json",
                "preview_video": "preview/preview.mp4" if cfg.render_preview else None,
                "preview_contact": "preview/contact.jpg" if cfg.render_preview else None,
            },
            "config": cfg.to_dict(),
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"video_pipeline complete: {meta['counts']['records']} records, "
            f"{meta['counts']['by_shape_kind']} tools={meta['counts']['by_tool']}, "
            f"chunks={meta['counts']['chunks']} ({meta['counts']['chunks_next_actions']} next + "
            f"{meta['counts']['chunks_low_level_ink']} low_level), stages={stage_times}")
        sample_rows = [r for r in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()[:3] if r.strip()]
        for line in sample_rows:
            row = json.loads(line)
            log(f"  sample: {row['id']} compact={row['target']['compact']!r} history={row['history']!r}")
        return report
    finally:
        if vlm_client is not None:
            vlm_client.close()
        log.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    try:
        run(cfg)
    except PipelineError as exc:
        print(f"pipeline error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
