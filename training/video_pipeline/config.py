"""Configuration for the video -> protocol-v2 dataset pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class PipelineError(RuntimeError):
    """Raised when a pipeline stage cannot proceed."""


@dataclass
class PipelineConfig:
    video: Path
    out_dir: Path
    domain: str = "drawing"

    # Provenance sidecar (title/creator/source_url/license/platform/...).
    provenance: Path | None = None

    # Sampling / frame export. width=0 keeps native resolution up to max_width
    # (1080p sources stay 1920x1080 for exported observation frames).
    sample_fps: float = 5.0
    classify_fps: float = 2.0
    width: int = 0
    height: int | None = None
    max_width: int = 1920
    frame_quality: int = 90
    max_frames: int | None = None

    # Model stage 1: CLIP frame-domain pre-filter (GPU when available).
    model_backend: str = "clip"  # "clip" | "none"
    clip_model: str = "openai/clip-vit-base-patch16"
    clip_batch_size: int = 32
    min_clip_conf: float = 0.35
    keep_labels: tuple[str, ...] = ("drawing",)
    min_segment_s: float = 2.5
    merge_gap_s: float = 0.8

    # Model stage 2: local VLM frame verification + instruction generation.
    vlm_backend: str = "qwen25vl"  # "qwen25vl" | "none"
    vlm_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    vlm_fps: float = 0.5
    vlm_width: int = 896
    vlm_height: int = 504
    vlm_max_pixels: int = 512 * 28 * 28
    vlm_min_pixels: int = 64 * 28 * 28
    vlm_max_new_tokens: int = 24
    vlm_instruction: bool = True
    vlm_load_4bit: bool = True
    intent_asr: bool = True
    intent_verify_consistency: bool = True

    # Vector/annotation mode: stricter canvas containment, VLM vector prompt,
    # and persistence of fitted shapes (box/circle/line/polyline) >= 0.6s.
    vector_mode: bool = False
    vector_shape_min_persist_s: float = 0.6

    # Rule stage: frame / motion gates.
    diff_threshold: int = 18
    persist_frames: int = 2
    min_change_frac: float = 0.00012
    max_change_frac: float = 0.08
    max_shift_px: float = 4.0
    phase_response_min: float = 0.15
    min_blur: float = 5.0
    min_std: float = 6.0
    min_color_delta: float = 16.0
    overlay_max_tiny_components: int = 20

    # Rule stage: canvas ROI estimation.
    roi_enabled: bool = True
    roi_margin: float = 0.01
    roi_min_area_frac: float = 0.18
    per_frame_canvas_filter: bool = True
    canvas_margin: float = 0.0

    # Rule stage: stroke / primitive extraction. Pixel thresholds are defined
    # at a 1280-wide reference frame and scaled by frame_width / 1280.
    min_stroke_area: int = 80
    max_stroke_area_frac: float = 0.05
    max_stroke_bbox_frac: float = 0.5
    min_stroke_length: float = 12.0
    max_points: int = 16
    max_actions_per_frame: int = 1
    shape_fit: bool = True
    line_max_thickness: float = 3.2
    line_straightness: float = 0.03
    min_shape_size: float = 22.0
    box_max_fill: float = 0.30
    box_filled_min_fill: float = 0.82
    box_align_tol: float = 0.18
    circle_min_circularity: float = 0.80
    circle_filled_min_circularity: float = 0.85
    circle_max_fill: float = 0.72
    circle_filled_min_fill: float = 0.72
    circle_filled_min_disk_fill: float = 0.85
    filled_shapes: bool = True
    relaxed_filled_shapes: bool = True
    color_core_shapes: bool = False
    color_core_tolerance: float = 36.0
    circle_min_thickness: float = 2.0
    circle_max_thickness: float = 40.0
    box_max_thickness: float = 4.0

    # Eraser detection: changed pixels returning to early canvas background.
    eraser_detection: bool = True
    eraser_bg_tolerance: float = 12.0
    eraser_min_margin: float = 30.0
    eraser_ratio: float = 0.4
    background_palette_frames: int = 4
    background_palette_k: int = 4

    # Generic quality audit / remediation (video-derived events).
    quality_audit: bool = True
    audit_fps: float = 5.0
    audit_width: int = 480
    audit_max_scale_dev: float = 0.015
    audit_max_shift_px: float = 2.0
    audit_max_ui_change_frac: float = 0.01
    audit_rect_min_iou: float = 0.85
    audit_rect_max_edge_shift: float = 0.01  # normalized canvas edge jump (>0.01 ~= 19px at 1920w)
    audit_min_confidence: float = 50.0
    drop_ambiguous_eraser: bool = True
    drop_unobserved_direction: bool = True
    drop_layer_visibility_change: bool = True
    layer_change_min_frac: float = 0.03
    isolation_gap_s: float = 3.0
    min_actions_per_split: int = 1

    # Game / log-driven adapter.
    game_log: Path | None = None
    game_log_format: str = "auto"  # auto | videocua | jsonl | openskydive_cap | markov | d2e_mcap
    obs_lead_s: float = 0.05
    max_obs_gap_s: float = 1.0
    game_log_t0: float | None = None
    game_log_offset_s: float = 0.0
    game_decode_fps: float = 0.0  # 0 keeps native video fps for frame sampling
    game_clock_check: bool = True

    # Labels / dataset.
    include_style: bool = True
    history_len: int = 3
    chunk_size: int = 3
    chunk_max_dt_s: float = 0.8
    chunk_max_frame_gap: int = 2
    chunk_max_shift_frac: float = 0.45
    low_level_ink_chunks: bool = True
    low_level_min_points: int = 3
    session_gap_s: float = 6.0
    session_max_s: float = 90.0
    eval_fraction: float = 0.0
    platform: str = "the graphics editor"
    instruction: str | None = None

    # Outputs / execution.
    render_preview: bool = True
    reuse: bool = False

    def export_width(self, src_w: int) -> int:
        if self.width and self.width > 0:
            return max(1, int(self.width))
        return max(1, min(int(src_w), int(self.max_width) if self.max_width else int(src_w)))

    def resolved_height(self, src_w: int, src_h: int) -> int:
        """Return the analysis/export height keeping the source aspect ratio."""
        if self.height is not None:
            return int(self.height)
        w = self.export_width(src_w)
        return max(1, int(round(w * float(src_h) / float(src_w))))

    def analysis_resolution(self, src_w: int, src_h: int) -> tuple[int, int]:
        return self.export_width(src_w), self.resolved_height(src_w, src_h)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["video"] = str(self.video)
        data["out_dir"] = str(self.out_dir)
        data["provenance"] = str(self.provenance) if self.provenance else None
        data["game_log"] = str(self.game_log) if self.game_log else None
        return data


def merge_keep_labels(value: str | None) -> tuple[str, ...]:
    if not value:
        return ("drawing",)
    return tuple(part.strip() for part in value.split(",") if part.strip())
