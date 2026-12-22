"""Tests for the video -> protocol-v2 dataset pipeline (rules + schema)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
from PIL import Image  # noqa: E402

from openskydive.compact_v2 import parse_compact_commands_v2, parse_compact_plans_v2  # noqa: E402
from openskydive.protocol.actions_v3 import validate_v3_action  # noqa: E402
from training.video_pipeline.clean import (  # noqa: E402
    detect_canvas_rect,
    estimate_background_palette,
    is_erase_colors,
)
from training.video_pipeline.config import PipelineConfig  # noqa: E402
from training.video_pipeline.dataset import (  # noqa: E402
    _low_level_ink_actions,
    build_dataset,
    validate_dataset,
)
from training.video_pipeline.labels import (  # noqa: E402
    compact_line,
    compact_with_confidence,
    compute_confidence,
    pixel_to_norm1000,
    primitive_to_action,
    validate_chunk_roundtrip,
    validate_compact_roundtrip,
)
from training.video_pipeline.model_stage import smooth_segments  # noqa: E402
from training.video_pipeline.shapes import fit_primitive  # noqa: E402
from training.video_pipeline.vlm_stage import (  # noqa: E402
    apply_vlm_to_rows,
    parse_instruction_response,
    parse_view_response,
)


def _cfg(tmp_path: Path, **kwargs) -> PipelineConfig:
    return PipelineConfig(video=Path("video.mp4"), out_dir=tmp_path, **kwargs)


def test_pixel_to_norm1000_endpoints_and_midpoints():
    assert pixel_to_norm1000(0, 1280) == 0
    assert pixel_to_norm1000(1279, 1280) == 1000
    assert pixel_to_norm1000(720, 720) == 1000
    assert pixel_to_norm1000(639.5, 1280) == 500
    assert pixel_to_norm1000(9999, 1280) == 1000  # clamped after rounding
    assert pixel_to_norm1000(1919, 1920) == 1000


def test_shape_fitting_emits_protocol_primitives(tmp_path):
    cfg = _cfg(tmp_path)
    cv2 = pytest.importorskip("cv2")

    line_mask = np.zeros((120, 200), np.uint8)
    cv2.line(line_mask, (10, 20), (180, 100), 1, 2)
    line = fit_primitive(line_mask, 10, 20, cfg)
    assert line is not None and line.kind == "line"
    action = primitive_to_action(line, 1280, 720, color="#ff0000", cfg=cfg)
    compact = compact_line(action)
    assert compact.startswith("line ")
    validate_compact_roundtrip(action, compact)

    box_mask = np.zeros((160, 220), np.uint8)
    cv2.rectangle(box_mask, (20, 25), (190, 130), 1, 2)
    box = fit_primitive(box_mask, 10, 20, cfg)
    assert box is not None and box.kind == "box" and not box.filled
    box_action = primitive_to_action(box, 1280, 720, color="#00ff00", cfg=cfg)
    assert box_action.get("fill") is None and box_action.get("color") == "#00ff00"
    validate_compact_roundtrip(box_action, compact_line(box_action))

    # Solid filled rectangle (vector editor shape) -> box with fill colour.
    filled_box_mask = np.zeros((160, 220), np.uint8)
    cv2.rectangle(filled_box_mask, (30, 30), (180, 120), 1, -1)
    filled_box = fit_primitive(filled_box_mask, 5, 6, cfg)
    assert filled_box is not None and filled_box.kind == "box" and filled_box.filled
    fb_action = primitive_to_action(filled_box, 1280, 720, color="#7fbf7f", cfg=cfg)
    assert fb_action.get("fill") == "#7fbf7f"
    validate_compact_roundtrip(fb_action, compact_line(fb_action))

    circle_mask = np.zeros((160, 160), np.uint8)
    cv2.circle(circle_mask, (80, 80), 50, 1, 2)
    circle = fit_primitive(circle_mask, 10, 20, cfg)
    assert circle is not None and circle.kind == "circle" and not circle.filled
    validate_compact_roundtrip(
        primitive_to_action(circle, 1280, 720, color="#0000ff", cfg=cfg),
        compact_line(primitive_to_action(circle, 1280, 720, color="#0000ff", cfg=cfg)),
    )

    # Solid filled disk -> circle with fill colour.
    disk_mask = np.zeros((160, 160), np.uint8)
    cv2.circle(disk_mask, (80, 80), 45, 1, -1)
    disk = fit_primitive(disk_mask, 10, 20, cfg)
    assert disk is not None and disk.kind == "circle" and disk.filled
    disk_action = primitive_to_action(disk, 1280, 720, color="#ff00ff", cfg=cfg)
    assert disk_action.get("fill") == "#ff00ff"
    validate_compact_roundtrip(disk_action, compact_line(disk_action))

    # Thick curved brush stroke stays a freehand pen stroke, not a line.
    stroke_mask = np.zeros((160, 240), np.uint8)
    pts = np.array([[20, 120], [60, 50], [120, 40], [180, 90], [220, 140]], np.int32)
    cv2.polylines(stroke_mask, [pts], False, 1, 12)
    stroke = fit_primitive(stroke_mask, 10, 20, cfg)
    assert stroke is not None and stroke.kind == "stroke"
    assert 2 <= len(stroke.points) <= cfg.max_points
    stroke_action = primitive_to_action(stroke, 1280, 720, cfg=cfg)
    stroke_compact = compact_line(stroke_action)
    assert stroke_compact.startswith("pen ")
    validate_compact_roundtrip(stroke_action, stroke_compact)

    noise = np.zeros((40, 40), np.uint8)
    noise[10:15, 10:15] = 1
    assert fit_primitive(noise, 0, 0, cfg) is None


@pytest.mark.parametrize("hint", ["growth", "prev_end"])
@pytest.mark.parametrize("pca", [False, True])
def test_stroke_direction_is_translation_invariant(tmp_path, monkeypatch, hint, pca):
    from training.video_pipeline import shapes

    if pca:
        monkeypatch.setattr(shapes, "_try_skeletonize", lambda mask: None)
    cfg = _cfg(tmp_path)
    cv2 = pytest.importorskip("cv2")
    mask = np.zeros((19, 101), dtype=np.uint8)
    points = np.array([[0, 2], [35, 16], [87, 7], [100, 11]], dtype=np.int32)
    cv2.polylines(mask, [points], False, 1, 4)

    def fit(x, y):
        cue = (x - 2, y + 2)
        growth = np.array([cue], dtype=np.float64)
        kwargs = {"growth_points": growth} if hint == "growth" else {"prev_end": cue}
        stroke = shapes.fit_primitive(mask, x, y, cfg, frame_width=1920, **kwargs)
        assert stroke is not None and stroke.direction_source == hint
        np.testing.assert_array_equal(growth, [cue])
        return [(px - x, py - y) for px, py in stroke.points]

    baseline = fit(10, 10)
    assert (baseline[0][0] > baseline[-1][0]) == (hint == "growth")
    assert fit(500, 300) == fit(1200, 600) == baseline


def test_stroke_direction_uses_growth_and_is_deterministic(tmp_path):
    cfg = _cfg(tmp_path)
    cv2 = pytest.importorskip("cv2")
    mask = np.zeros((120, 240), np.uint8)
    cv2.line(mask, (20, 60), (200, 60), 1, 12)  # thick straight stroke
    # Future growth appears to the right of the stroke -> left-to-right order.
    right_growth = np.array([[215.0, 60.0], [220.0, 62.0]])
    shape_r = fit_primitive(mask, 0, 0, cfg, growth_points=right_growth)
    assert shape_r is not None and shape_r.kind == "stroke"
    assert shape_r.points[0][0] < shape_r.points[-1][0]
    assert shape_r.direction_source == "growth"
    # Growth to the left -> reversed order.
    left_growth = np.array([[5.0, 60.0], [2.0, 62.0]])
    shape_l = fit_primitive(mask, 0, 0, cfg, growth_points=left_growth)
    assert shape_l is not None and shape_l.points[0][0] > shape_l.points[-1][0]
    # No temporal hint: deterministic lexicographic order across repeated calls.
    a = fit_primitive(mask, 0, 0, cfg)
    b = fit_primitive(mask, 0, 0, cfg)
    assert a is not None and b is not None and a.points == b.points
    assert a.direction_source == "lexicographic"
    # Previous-stroke hint: start near the previous end.
    c = fit_primitive(mask, 0, 0, cfg, prev_end=(195.0, 60.0))
    assert c is not None and c.points[0][0] > c.points[-1][0]
    assert c.direction_source == "prev_end"

    # Thin straight line direction follows the same cue: (x,y) -> (to_x,to_y).
    line_mask = np.zeros((120, 240), np.uint8)
    cv2.line(line_mask, (20, 30), (200, 90), 1, 2)
    line = fit_primitive(line_mask, 0, 0, cfg, growth_points=np.array([[210.0, 95.0]]))
    assert line is not None and line.kind == "line"
    line_action = primitive_to_action(line, 1280, 720, cfg=cfg)
    assert line_action["x"] < line_action["to_x"]


def test_compact_roundtrip_with_confidence_filled_eraser_and_low_level(tmp_path):
    cfg = _cfg(tmp_path)
    actions = [
        validate_v3_action({"type": "annotate", "shape": "rect", "x": 10, "y": 20, "to_x": 300, "to_y": 200, "fill": "#00ff00"}),
        validate_v3_action({"type": "annotate", "shape": "circle", "x": 500, "y": 500, "radius": 80, "fill": "#ff00ff"}),
        validate_v3_action({"type": "annotate", "shape": "line", "x": 10, "y": 20, "to_x": 90, "to_y": 80, "color": "#ff0000", "width": 2}),
        validate_v3_action({"type": "ink", "tool": "pen", "points": [[10, 20], [40, 80]], "color": "#ffffff", "width": 3}),
        validate_v3_action({"type": "ink", "tool": "eraser", "points": [[10, 20], [40, 80]], "width": 5}),
    ]
    for action in actions:
        compact = compact_line(action)
        validate_compact_roundtrip(action, compact)
        with_conf = compact_with_confidence(compact, 87.5)
        validate_compact_roundtrip(action, with_conf, confidence=87.5)
        assert parse_compact_plans_v2(with_conf, 1001, 1001)[0].confidence == 87.5
    assert compact_line(actions[3]).startswith("pen color=#ffffff width=3")
    assert compact_line(actions[4]).startswith("eraser width=5")
    assert "fill=#00ff00" in compact_line(actions[0])
    assert "fill=#ff00ff" in compact_line(actions[1])

    # Low-level streaming-ink actions from one atomic pen stroke.
    stroke = validate_v3_action({
        "type": "ink", "tool": "pen",
        "points": [[10, 20], [30, 40], [50, 60], [70, 80]],
        "color": "#ffffff", "width": 4,
    })
    ll = _low_level_ink_actions(stroke)
    assert ll is not None and [a["type"] for a in ll] == ["ink_down", "append", "ink_up"]
    lines = [compact_line(a) for a in ll]
    assert lines[0].startswith("ink_down 10 20 tool=pen color=#ffffff width=4")
    assert lines[1] == "append 30,40 50,60"
    assert lines[2] == "ink_up 70 80"
    chunk_compact = compact_with_confidence("\n".join(lines), 77.5)
    validate_chunk_roundtrip(ll, chunk_compact, confidence=77.5)
    plans = parse_compact_plans_v2(chunk_compact, 1001, 1001)
    assert len(plans) == 3
    assert 0.0 <= compute_confidence(0.6, 30.0, 0.9) <= 100.0


def test_eraser_color_heuristic_and_palette():
    palette = [(190, 190, 190), (54, 54, 54), (120, 150, 180)]
    # Painted blue pixel returning toward early grey background -> erase.
    assert is_erase_colors((90, 120, 160), (188, 189, 190), palette)
    # Painting white over blue when background is grey is NOT erase (too far from palette).
    assert not is_erase_colors((90, 120, 160), (250, 250, 250), palette)
    # Painting away from background -> not erase.
    assert not is_erase_colors((190, 190, 190), (90, 120, 160), palette)
    assert not is_erase_colors((90, 120, 160), (188, 189, 190), [])
    img = np.full((180, 320, 3), 52, np.uint8)
    img[30:150, 40:240] = (120, 140, 160)
    pal = estimate_background_palette(img, (40 / 320, 30 / 180, 240 / 320, 150 / 180), k=2)
    assert pal and all(len(c) == 3 for c in pal)


def test_extraction_reviews_the_unpadded_observation_canvas(tmp_path, monkeypatch):
    from training.video_pipeline import extract
    from training.video_pipeline.clean import full_frame_roi
    from training.video_pipeline.dataset import _event_meta

    cfg = _cfg(tmp_path, keep_labels=("drawing",), persist_frames=1, canvas_margin=0.05)
    before = np.full((180, 320, 3), 52, np.uint8)
    before[30:150, 40:240] = (120, 140, 160)
    after = before.copy()
    after[80:84, 28:100] = 255
    frames = [(0, 0.0, before), (1, 0.2, after), (2, 0.4, after)]
    monkeypatch.setattr(extract, "iter_rgb_frames", lambda *args, **kwargs: iter(frames))
    events, stats = extract.extract_actions(
        cfg, cfg.video, [{"t": 0.0, "label": "drawing", "conf": 1.0}], [],
        full_frame_roi(), tmp_path, episode_id="demo", width=320, height=180,
    )
    assert len(events) == 1, stats
    meta = _event_meta(events[0], {})
    assert meta["canvas_box_px"] == [40, 30, 240, 150]
    assert meta["canvas_filter_box_px"][0] < 28
    assert meta["outside_canvas_point_indices"]
    for index in meta["outside_canvas_point_indices"]:
        assert meta["pixel"]["points"][index][0] < 40


@pytest.mark.parametrize("rotation", range(4))
def test_canvas_recovers_contiguous_dark_art_but_stops_before_tool_panel(rotation):
    frame = np.full((180, 320, 3), 52, np.uint8)
    frame[30:150, 40:190] = 185
    # A dark tree separates a smaller piece of the same document.
    frame[30:150, 190:206] = (55, 73, 76)
    frame[30:150, 206:230] = (132, 118, 90)
    frame[15:160, 236:290] = 160
    source = np.rot90(frame, rotation)
    rect = detect_canvas_rect(source, margin=0)
    h, w = source.shape[:2]
    bounds = [round(v * n) for v, n in zip(rect, (w, h, w, h))]
    assert bounds == ([40, 30, 230, 150], [30, 90, 150, 280],
                      [90, 30, 280, 150], [30, 40, 150, 230])[rotation]


def test_canvas_ignores_adjoining_sidebar_and_isolated_marks():
    frame = np.full((180, 320, 3), 52, np.uint8)
    frame[30:150, 40:190] = 185
    frame[10:165, 190:206] = 72
    frame[10:165, 206:230] = 140
    assert detect_canvas_rect(frame, margin=0)[2] == pytest.approx(190 / 320)
    frame[:, 190:] = 52
    frame[90:93, 190:224] = 180
    assert detect_canvas_rect(frame, margin=0)[2] == pytest.approx(190 / 320)


def test_extraction_reports_competing_components_before_budget(tmp_path, monkeypatch):
    from training.video_pipeline import extract
    from training.video_pipeline.clean import full_frame_roi
    from training.video_pipeline.dataset import _event_meta

    cfg = _cfg(tmp_path, persist_frames=1, max_actions_per_frame=1)
    before = np.full((180, 320, 3), 52, np.uint8)
    before[30:150, 40:240] = 145
    after = before.copy()
    after[65:69, 60:160] = 255
    after[95:99, 60:110] = 255
    frames = [(0, 0.0, before), (1, 0.2, after), (2, 0.4, after)]
    monkeypatch.setattr(extract, "iter_rgb_frames", lambda *a, **kw: iter(frames))
    events, stats = extract.extract_actions(
        cfg, cfg.video, [{"t": 0.0, "label": "drawing", "conf": 1.0}], [],
        full_frame_roi(), tmp_path, episode_id="demo", width=320, height=180,
    )
    assert len(events) == stats["intervals_with_candidates"] == stats["intervals_with_competing_candidates"] == 1
    meta = _event_meta(events[0], {})
    assert meta["interval_candidates"] == 2
    assert meta["candidate_area_share"] == pytest.approx(2 / 3, abs=0.001)


def test_detect_canvas_rect_finds_canvas_and_ignores_ui_strip():
    img = np.full((180, 320, 3), 52, np.uint8)
    img[30:150, 40:240] = (120, 140, 160)  # canvas rect
    img[20:160, 280:310] = (200, 60, 60)  # bright narrow UI panel on the right
    rect = detect_canvas_rect(img, work_width=320)
    assert rect is not None
    x0, y0, x1, y1 = rect
    assert abs(x0 - 40 / 320) < 0.04 and abs(x1 - 240 / 320) < 0.04
    assert abs(y0 - 30 / 180) < 0.05 and abs(y1 - 150 / 180) < 0.05
    assert detect_canvas_rect(np.full((180, 320, 3), 52, np.uint8), work_width=320) is None


def test_smooth_segments_merges_gap_and_respects_hard_vlm_blocks(tmp_path):
    cfg = _cfg(tmp_path, keep_labels=("drawing",), min_segment_s=1.0, merge_gap_s=0.8)
    labels = ["facecam"] * 2 + ["drawing"] * 4 + ["finished_art"] * 1 + ["drawing"] * 4 + ["slide"] * 4
    rows = [{"index": i, "t": i * 0.5, "label": lab, "conf": 0.9} for i, lab in enumerate(labels)]
    segments, _ = smooth_segments(rows, cfg, duration_s=len(labels) * 0.5)
    kept = [s for s in segments if s["keep"]]
    assert len(kept) == 1
    assert kept[0]["t0"] == 1.0 and kept[0]["t1"] == 5.5

    # A VLM hard block (dialog) inside a drawing run must never be absorbed.
    rows2 = [{"index": i, "t": i * 0.5, "label": "drawing", "conf": 0.9} for i in range(10)]
    for i in (3, 4):
        rows2[i].update({"label": "dialog", "hard_block": True, "vlm_block": True, "vlm_usable": False})
    segments2, _ = smooth_segments(rows2, cfg, duration_s=5.0)
    kept2 = [s for s in segments2 if s["keep"]]
    hard2 = [s for s in segments2 if s.get("hard")]
    assert len(kept2) == 2 and len(hard2) == 1
    assert hard2[0]["label"] == "dialog" and hard2[0]["t0"] == 1.5 and hard2[0]["t1"] == 2.5
    assert all(not s["keep"] for s in hard2)


def test_vlm_response_parsing_and_hard_block_merge(tmp_path):
    ok = parse_view_response("VIEW=single_canvas; GRID=no")
    assert ok["usable"] and ok["scene"] == "drawing_canvas" and ok["parse_ok"]
    dlg = parse_view_response("VIEW=dialog_open; GRID=no")
    assert not dlg["usable"] and dlg["scene"] == "dialog"
    grid = parse_view_response("VIEW=single_canvas; GRID=yes")
    assert not grid["usable"] and grid["scene"] == "dialog"
    art = parse_view_response("VIEW=artwork_only; GRID=no")
    assert not art["usable"] and art["scene"] == "finished_art"
    assert parse_view_response("nonsense")["usable"] is False
    task, tags = parse_instruction_response('```json\n{"task": "Paint pine trees", "tags": ["trees", "sky", "x", "y"]}\n```')
    assert task == "Paint pine trees" and tags == ["trees", "sky", "x"]

    cfg = _cfg(tmp_path)
    rows = [{"index": i, "t": i * 0.5, "label": "drawing", "conf": 0.99} for i in range(8)]
    vlm_rows = [
        {"t": 0.0, "view": "artwork_only", "usable": False, "scene": "finished_art"},
        {"t": 1.0, "view": "single_canvas", "usable": True, "scene": "drawing_canvas"},
        {"t": 2.5, "view": "dialog_open", "usable": False, "scene": "dialog"},
        {"t": 3.5, "view": "single_canvas", "usable": True, "scene": "drawing_canvas"},
    ]
    summary = apply_vlm_to_rows(rows, vlm_rows, cfg)
    assert summary["applied"] == 8 and summary["blocked"] > 0
    blocked = [r for r in rows if r.get("hard_block")]
    assert blocked and all(r["label"] in {"dialog", "finished_art"} for r in blocked)
    assert any(r["label"] == "drawing" and not r.get("hard_block") for r in rows)


def _write_obs(cfg: PipelineConfig, idx: int) -> str:
    name = f"ep_obs_{idx:06d}.jpg"
    path = cfg.out_dir / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (40, 80, 120)).save(path, format="JPEG")
    return f"images/{name}"


def _fake_event(obs_rel: str, t: float, obs_idx: int, action: dict, confidence: float = 72.5) -> dict:
    return {
        "event_id": f"ev-{obs_idx}",
        "frame_index": obs_idx + 1,
        "obs_frame_index": obs_idx,
        "t": t,
        "obs_t": max(0.0, t - 0.2),
        "obs_image": obs_rel,
        "shape_kind": "stroke",
        "tool": "pen",
        "pixel": {"kind": "stroke", "area": 200 + obs_idx, "points": [[10, 10], [30, 20], [50, 30], [70, 40]]},
        "color": "#ffffff",
        "color_delta": 40.0,
        "width": 3,
        "fit_score": 0.7,
        "confidence": confidence,
        "action": action,
        "compact": compact_line(action),
        "coord_space": "norm1000",
        "frame_size": [64, 48],
        "clip_label": "drawing",
        "clip_conf": 0.99,
        "segment_id": "seg000",
    }


def test_build_dataset_history_causality_chunks_confidence_and_validators(tmp_path):
    from training.check_dataset import check_dataset

    cfg = _cfg(
        tmp_path / "ds", keep_labels=("drawing",), chunk_size=3, eval_fraction=0.34,
        session_gap_s=3.0, session_max_s=30.0, platform="Krita",
        history_len=2, chunk_max_dt_s=0.8, chunk_max_frame_gap=2,
        chunk_max_shift_frac=0.45, low_level_ink_chunks=True, low_level_min_points=3,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    action = validate_v3_action({
        "type": "ink", "tool": "pen",
        "points": [[10, 20], [30, 40], [50, 60], [70, 80]],
        "color": "#ffffff", "width": 3,
    })
    events = []
    # Session A: 6 actions in two 3-action runs separated by a 1.2 s gap > chunk_max_dt_s.
    for i, (t, idx) in enumerate(zip([0.0, 0.2, 0.4, 1.6, 1.8, 2.0], [10, 11, 12, 20, 21, 22])):
        events.append(_fake_event(_write_obs(cfg, idx), t, idx, dict(action)))
    # The first sample has points on the left/top and right/bottom boundaries.
    events[0]["canvas_box_px"] = [10, 10, 50, 40]
    events[1]["canvas_box_px"] = [0, 0, 80, 50]
    # Duplicate observation interval (smaller area) must be dropped, never a second single.
    dup = _fake_event(_write_obs(cfg, 20), 1.6, 20, dict(action))
    dup["pixel"] = {"kind": "stroke", "area": 50, "points": [[1, 1], [2, 2]]}
    events.append(dup)
    # Session B (gap 2.0 -> 10.0 > session_gap_s, tail -> eval): 3 consecutive actions.
    for t, idx in zip([10.0, 10.2, 10.4], [40, 41, 42]):
        events.append(_fake_event(_write_obs(cfg, idx), t, idx, dict(action)))
    segments = [{"id": "seg000", "label": "drawing", "t0": 0.0, "t1": 30.0, "duration_s": 30.0, "keep": True}]
    source = {"id": "demo", "sha256": "0" * 64, "video": "video.mp4", "provenance": {"license": "CC-BY-4.0"}}

    meta = build_dataset(
        cfg, source, segments, events, cfg.out_dir, episode_id="ep",
        segment_tags={"seg000": ["painting"]},
        segment_instructions={"seg000": {"task": "Paint snow-covered trees.", "tags": ["trees"]}},
    )
    assert meta["counts"]["tasks"] == 2
    assert meta["counts"]["singles"] == 9
    assert meta["counts"]["dropped_same_obs"] == 1
    assert meta["counts"]["chunks_next_actions"] == 3  # 2 in session A runs + 1 in session B
    assert meta["counts"]["chunks_low_level_ink"] == 9  # one per pen single (4 points)
    assert meta["tasks"][1]["split"] == "eval"
    assert meta["tasks"][0]["instruction"] == "Paint snow-covered trees."

    rows_train = [json.loads(l) for l in (cfg.out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows_eval = [json.loads(l) for l in (cfg.out_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    singles = [r for r in rows_train if r["target_kind"] == "single"]
    assert len(singles) == 6
    assert all(row["meta"]["chunk_policy_applied"] for row in singles)
    assert singles[3]["meta"]["history_ids"] == [s["id"] for s in singles[1:3]]
    sequences = [r for r in rows_train if r.get("chunk_kind") == "next_actions"]
    assert sequences[1]["meta"]["member_single_ids"] == [s["id"] for s in singles[3:]]
    assert sequences[1]["meta"]["history_ids"] == singles[3]["meta"]["history_ids"]
    from training.video_pipeline.quality import prune_records

    assert prune_records(rows_train, {}, cfg)[1] == []
    assert singles[0]["meta"]["canvas_box_px"] == [10, 10, 50, 40]
    assert singles[0]["meta"]["outside_canvas_point_indices"] == [2, 3]
    assert singles[1]["meta"]["outside_canvas_point_indices"] == []
    assert singles[2]["meta"]["outside_canvas_point_indices"] is None
    # Distinct observation progression, distinct prev_image, no duplicate inputs.
    assert len({r["image"] for r in singles}) == 6
    assert all(r["prev_image"] != r["image"] for r in singles)
    assert singles[1]["prev_image"] == singles[0]["image"]
    assert singles[0]["prev_image"] is None
    assert singles[0]["history"] == []
    assert singles[1]["history"] == [singles[0]["meta"]["compact"]]
    assert singles[2]["history"] == [singles[0]["meta"]["compact"], singles[1]["meta"]["compact"]]
    assert singles[3]["history"] == [singles[1]["meta"]["compact"], singles[2]["meta"]["compact"]]
    keys = {(r["image"], r["task"], tuple(r["history"])) for r in singles}
    assert len(keys) == len(singles)

    # Response-level confidence: one scalar in the JSON, conf= once at final compact line.
    for r in singles:
        assert 0.0 <= r["target"]["confidence"] <= 100.0
        lines = r["target"]["compact"].splitlines()
        assert len(lines) == 1 and lines[0].endswith(f"conf={r['target']['confidence']:.1f}")
        assert r["target"]["compact"].count("conf=") == 1

    next_chunks = [r for r in rows_train if r.get("chunk_kind") == "next_actions"]
    assert len(next_chunks) == 2
    for ch in next_chunks:
        assert ch["chunk_len"] == 3
        lines = ch["target"]["compact"].splitlines()
        assert len(lines) == 3 and lines[-1].count("conf=") == 1 and all("conf=" not in x for x in lines[:-1])
        assert len(parse_compact_plans_v2(ch["target"]["compact"], 1001, 1001)) == 3
        ts = ch["meta"]["timestamps_s"]
        assert max(b - a for a, b in zip(ts, ts[1:])) <= cfg.chunk_max_dt_s + 1e-9
        assert max(ch["meta"]["frame_gaps"]) <= cfg.chunk_max_frame_gap

    ll_chunks = [r for r in rows_train if r.get("chunk_kind") == "low_level_ink"]
    assert len(ll_chunks) == 6
    for ch in ll_chunks:
        assert ch["chunk_len"] == 3
        assert [a["type"] for a in ch["target"]["actions"]] == ["ink_down", "append", "ink_up"]
        assert ch["target"]["compact"].splitlines()[0].startswith("ink_down 10 20 tool=pen")
        assert len(parse_compact_plans_v2(ch["target"]["compact"], 1001, 1001)) == 3

    assert rows_eval and all(r["split"] == "eval" for r in rows_eval)
    assert not ({r["task_id"] for r in rows_train} & {r["task_id"] for r in rows_eval})

    report, errors = validate_dataset(cfg.out_dir)
    assert errors == [], errors
    assert report["train"]["chunk_kinds"] == {"next_actions": 2, "low_level_ink": 6}

    report2, errors2 = check_dataset(cfg.out_dir)
    assert errors2 == [], errors2
    assert report2["train"]["records"] == len(rows_train)
    assert report2["image_files"] == 9


def test_relaxed_filled_shapes_survive_selection_chrome(tmp_path):
    cfg = _cfg(tmp_path)
    cv2 = pytest.importorskip("cv2")
    # Filled disk + 1px selection box + 8 handle squares -> still a filled circle.
    disk = np.zeros((360, 360), np.uint8)
    cv2.circle(disk, (180, 180), 120, 1, -1)
    cv2.rectangle(disk, (55, 55), (305, 305), 1, 1)
    for x, y in [(55, 55), (305, 55), (55, 305), (305, 305), (180, 55), (55, 180), (305, 180), (180, 305)]:
        cv2.rectangle(disk, (x - 4, y - 4), (x + 4, y + 4), 1, -1)
    circle = fit_primitive(disk, 0, 0, cfg, frame_width=854)
    assert circle is not None and circle.kind == "circle" and circle.filled
    assert abs(circle.circle[2] - 120) <= 3
    action = primitive_to_action(circle, 854, 480, color="#d0e4f2", cfg=cfg)
    assert action.get("fill") == "#d0e4f2"
    validate_compact_roundtrip(action, compact_line(action))

    # Filled rectangle with a corner bite + thin selection border + palette dots.
    rect = np.zeros((240, 320), np.uint8)
    cv2.rectangle(rect, (60, 50), (240, 170), 1, -1)
    rect[50:90, 60:100] = 0
    for i in range(5):
        cv2.circle(rect, (70 + i * 14, 120), 5, 1, -1)
    cv2.rectangle(rect, (55, 45), (245, 175), 1, 1)
    box = fit_primitive(rect, 0, 0, cfg, frame_width=854)
    assert box is not None and box.kind == "box" and box.filled
    box_action = primitive_to_action(box, 854, 480, color="#b7e0a9", cfg=cfg)
    assert box_action.get("fill") == "#b7e0a9"
    validate_compact_roundtrip(box_action, compact_line(box_action))


def test_vlm_never_rescues_non_keep_clip_labels(tmp_path):
    cfg = _cfg(tmp_path)
    rows = [
        {"index": 0, "t": 0.0, "label": "finished_art", "conf": 0.99},
        {"index": 1, "t": 0.5, "label": "drawing", "conf": 0.99},
        {"index": 2, "t": 1.0, "label": "facecam", "conf": 0.99},
    ]
    vlm_rows = [
        {"t": 0.0, "view": "single_canvas", "usable": True, "scene": "drawing_canvas"},
        {"t": 0.5, "view": "single_canvas", "usable": True, "scene": "drawing_canvas"},
        {"t": 1.0, "view": "single_canvas", "usable": True, "scene": "drawing_canvas"},
    ]
    summary = apply_vlm_to_rows(rows, vlm_rows, cfg)
    assert summary["rescued"] == 0
    assert rows[0]["label"] == "finished_art" and not rows[0].get("hard_block")
    assert rows[1]["label"] == "drawing"
    assert rows[2]["label"] == "facecam"


def test_smooth_segments_drops_short_island_between_hard_blocks(tmp_path):
    cfg = _cfg(tmp_path, keep_labels=("drawing",), min_segment_s=1.5, merge_gap_s=0.8)
    labels = ["drawing"] * 6 + ["dialog", "dialog"] + ["drawing"] + ["dialog", "dialog"] + ["drawing"] * 6
    rows = [{"index": i, "t": i * 0.5, "label": lab, "conf": 0.9} for i, lab in enumerate(labels)]
    for i in (6, 7, 9, 10):
        rows[i].update({"label": "dialog", "hard_block": True, "vlm_block": True, "vlm_usable": False})
    segments, _ = smooth_segments(rows, cfg, duration_s=len(labels) * 0.5)
    kept = [s for s in segments if s["keep"]]
    assert len(kept) == 2
    # The single-sample drawing island at index 8 is never kept.
    assert not any(s["keep"] and s["start_index"] <= 8 <= s["end_index"] for s in segments)
