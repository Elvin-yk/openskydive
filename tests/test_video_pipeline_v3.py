"""Regression tests for video_pipeline v0.3 (quality audit, game adapter, corpus_v2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from training.video_pipeline import quality
from training.video_pipeline.config import PipelineConfig
from training.video_pipeline.corpus import (
    compute_isolation,
    dataset_stats,
    task_text_key,
    finalize_dataset_splits,
    license_is_trainable,
    normalize_license,
    split_by_contiguous_gap,
)
from training.video_pipeline.game import (
    _convert_action_pixels,
    _parse_videocua,
    _postprocess_events,
    load_game_events,
    run_game_domain,
)
from training.video_pipeline.labels import compact_line, compact_with_confidence, pixel_to_norm1000, validate_compact_roundtrip
from training.video_pipeline.quality import (
    audit_dataset_quality,
    detect_caption_box,
    detect_tutorial_graphic,
    estimate_global_motion,
    prune_records,
    rect_iou,
    ui_change_frac,
    write_pruned_dataset,
)


# ---------------------------------------------------------------------------
# synthetic image helpers
# ---------------------------------------------------------------------------


def _textured(h: int = 180, w: int = 320, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 220, size=(h // 6, w // 6, 3), dtype=np.uint8)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)


def _canvas_frame(h: int = 270, w: int = 480, *, caption: bool = False, tutorial: bool = False) -> np.ndarray:
    rgb = np.full((h, w, 3), (58, 58, 58), dtype=np.uint8)  # UI dark gray (not near-black)
    rgb[30:h - 25, 35:w - 35] = (232, 232, 232)  # light canvas
    rgb[30:h - 25, 35:w - 35][40:120, 60:260] = (120, 150, 180)
    if caption:
        cv2.rectangle(rgb, (0, int(0.78 * h)), (int(0.42 * w), int(0.92 * h)), (12, 12, 12), -1)
        cv2.putText(rgb, "3. Silhouette", (12, int(0.87 * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
    if tutorial:
        x0, y0 = int(0.30 * w), int(0.22 * h)
        cv2.rectangle(rgb, (x0, y0), (x0 + 18, y0 + 120), (10, 10, 10), -1)
        cv2.ellipse(rgb, (x0 + 20, y0 + 100), (14, 9), -30, 0, 360, (240, 120, 20), -1)
    return rgb


# ---------------------------------------------------------------------------
# quality detectors
# ---------------------------------------------------------------------------


def test_caption_box_and_tutorial_graphic_detectors():
    clean = _canvas_frame()
    assert detect_caption_box(clean) == []
    assert detect_tutorial_graphic(clean, (0.07, 0.11, 0.93, 0.91)) == []
    cap = _canvas_frame(caption=True)
    issues = detect_caption_box(cap)
    assert issues and any(i["type"] == "caption_box" for i in issues)
    tut = _canvas_frame(tutorial=True)
    issues = detect_tutorial_graphic(tut, (0.07, 0.11, 0.93, 0.91))
    assert issues and issues[0]["type"] == "tutorial_graphic"


def test_global_motion_and_ui_change():
    base = _textured(180, 320, seed=1)
    g0 = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    same = estimate_global_motion(g0, g0)
    assert not same["flagged"], same
    # 5% zoomed-in viewport of the textured content
    ch, cw = int(180 / 1.05), int(320 / 1.05)
    y0, x0 = (180 - ch) // 2, (320 - cw) // 2
    zoom_view = cv2.resize(base[y0:y0 + ch, x0:x0 + cw], (320, 180))
    zoomed = estimate_global_motion(g0, cv2.cvtColor(zoom_view, cv2.COLOR_RGB2GRAY))
    assert zoomed["flagged"], zoomed
    # translation
    shifted = np.roll(base, 18, axis=1)
    moved = estimate_global_motion(g0, cv2.cvtColor(shifted, cv2.COLOR_RGB2GRAY))
    assert moved["flagged"], moved
    # UI change outside the canvas is flagged; change inside canvas is not
    a = _canvas_frame()
    b = a.copy()
    b[0:24, 0:60] = (245, 245, 245)
    assert ui_change_frac(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY),
                          (0.1, 0.12, 0.9, 0.88)) > 0.0
    c = a.copy()
    c[80:150, 100:220] = (20, 40, 200)
    inside = ui_change_frac(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(c, cv2.COLOR_RGB2GRAY),
                            (0.1, 0.12, 0.9, 0.88))
    assert inside == 0.0
    assert rect_iou((0.1, 0.1, 0.9, 0.9), (0.1, 0.1, 0.9, 0.9)) == pytest.approx(1.0)


def test_audit_dataset_quality_flags_overlay_motion_ui_direction_and_eraser(tmp_path, monkeypatch):
    ds = tmp_path / "ds"
    ds.mkdir()
    for name in ("obs0.jpg", "obs1.jpg", "obs2.jpg"):
        cv2.imwrite(str(ds / name), cv2.cvtColor(_canvas_frame(), cv2.COLOR_RGB2BGR))
    (ds / "source.json").write_text(json.dumps({"video": str(tmp_path / "v.mp4")}), encoding="utf-8")
    rows = []
    for i, (tool, direction, conf) in enumerate([("pen", "growth", 95.0), ("eraser", "growth", 95.0), ("pen", "lexicographic", 95.0)]):
        rows.append({
            "id": f"s{i}", "task_id": "t", "target_kind": "single", "image": f"obs{i}.jpg",
            "prev_image": None, "meta": {"timestamp_s": 1.0 + i * 0.2, "obs_timestamp_s": 0.8 + i * 0.2,
                                         "tool": tool, "direction_source": direction, "shape_kind": "stroke",
                                         "compact": "move 10 20"},
            "target": {"compact": "move 10 20 conf=95.0", "confidence": conf, "action": {"type": "move", "x": 10, "y": 20}},
        })
    (ds / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (ds / "eval.jsonl").write_text("", encoding="utf-8")

    frames = {}

    def fake_probe(_path):
        return {"width": 480, "height": 270, "fps": 5.0, "duration_s": 5.0}

    def fake_iter(_video, fps, width, height, max_frames=None):
        for idx in range(30):
            t = idx / fps
            if abs(t - 1.0) < 1e-6:  # s0 observation: caption overlay
                rgb = _canvas_frame(caption=True)
            elif abs(t - 1.2) < 1e-6:  # s0 action / s1 obs: tutorial graphic
                rgb = _canvas_frame(tutorial=True)
            else:
                rgb = _canvas_frame()
            yield idx, t, rgb

    monkeypatch.setattr(quality, "probe_video", fake_probe)
    monkeypatch.setattr(quality, "iter_rgb_frames", fake_iter)
    cfg = PipelineConfig(video=tmp_path / "v.mp4", out_dir=ds, domain="drawing")
    audit = audit_dataset_quality(ds, cfg)
    flags = audit["flags"]
    assert any("observed_overlay" in x for x in flags.get("s0", []))
    assert any("ambiguous_eraser" in x for x in flags.get("s1", []))
    assert any("unobserved_stroke_direction" in x for x in flags.get("s2", []))
    kept, removals, report = prune_records(rows, flags, cfg)
    assert kept == []
    assert report["removed_records"] == 3
    assert report["input_singles"] == 3 and report["kept_singles"] == 0
    assert report["removed_singles_by_layer"] == {"flagged_single": 3}
    assert len(removals) == 3


# ---------------------------------------------------------------------------
# quality pruning
# ---------------------------------------------------------------------------


def _single(sid: str, image: str, *, task: str = "t", step: int = 1, ts: float = 1.0,
            prev: str | None = None, history: list[str] | None = None, compact: str | None = None,
            split: str = "train") -> dict[str, Any]:
    compact = compact or f"move {10 * step} 20"
    return {
        "id": sid, "task_id": task, "episode_id": "ep", "split": split, "step": step,
        "image": image, "prev_image": prev, "history": list(history or []),
        "target_kind": "single", "task": "do it", "instruction": "do it",
        "target": {"compact": compact_with_confidence(compact, 90.0), "confidence": 90.0,
                   "action": {"type": "move", "x": 10 * step, "y": 20}},
        "meta": {"compact": compact, "timestamp_s": ts, "obs_timestamp_s": max(0.0, ts - 0.2),
                 "tool": "pen", "direction_source": "growth"},
    }


def _chunk(cid: str, member_ids: list[str], lines: list[str], images: list[str], *,
           task: str = "t", split: str = "train", prefix: str = "c", chunk_kind: str = "next_actions",
           source_single_id: str | None = None, ts: float = 1.0) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "compacts": lines, "obs_images": images, "timestamps_s": [ts], "source_single_id": source_single_id,
        "member_single_ids": member_ids, "chunk_kind": chunk_kind,
    }
    return {
        "id": cid, "task_id": task, "episode_id": "ep", "split": split, "step": 1,
        "image": images[0], "prev_image": None, "history": [], "target_kind": "chunk",
        "chunk_kind": chunk_kind, "task": "do it", "instruction": "do it",
        "target": {"compact": compact_with_confidence("\n".join(lines), 90.0), "compact_lines": lines,
                   "confidence": 90.0, "actions": []},
        "meta": meta,
    }


def test_quality_separates_moving_border_outside_and_edge_paint(tmp_path, monkeypatch):
    (tmp_path / "source.json").write_text("{}", encoding="utf-8")
    frames = [_canvas_frame() for _ in range(6)]
    # Isolate edge evidence from the existing feature-flow detector.
    monkeypatch.setattr(quality, "estimate_global_motion", lambda *a, **kw: {"flagged": False})
    for frame in frames[1:]:
        frame[30:-25, 22:35] = 232
    monkeypatch.setattr(quality, "probe_video", lambda _: {"width": 1920, "height": 1080})
    monkeypatch.setattr(quality, "iter_rgb_frames", lambda *a, **kw: (
        (i, i / 5, rgb) for i, rgb in enumerate(frames)
    ))
    rows = []
    for sid, t, points in (
        ("moving", 0.2, [[70, 35], [35, 35], [34, 190]]),
        ("inside", 0.2, [[85, 35], [85, 190]]),
        ("edge", 0.6, [[24, 35], [24, 190]]),
        ("tip", 0.6, [[350, 35], [450, 190]]),
        ("outside", 0.6, [[441, 35], [465, 100], [470, 200]]),
    ):
        row = _single(sid, sid + ".png", ts=t)
        row["screen_size"] = [480, 270]  # extraction was downscaled from 1080p
        row["meta"]["pixel"] = {"points": points}
        row["target"]["action"] = {"type": "ink", "tool": "pen", "points": [
            [round(x * 1000 / 479), round(y * 1000 / 269)] for x, y in points
        ]}
        rows.append(row)
    del rows[-1]["meta"]["pixel"]  # old exports may have only norm1000 points
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # Isolate path/border evidence from the newer rect-edge-jump stability
    # rule: the painted strip changes the coarse canvas bbox between frames.
    cfg = PipelineConfig(
        video=tmp_path / "fake.mp4", out_dir=tmp_path,
        audit_rect_max_edge_shift=1.0,
    )
    result = audit_dataset_quality(tmp_path, cfg)
    assert result["flags"] == {
        "moving": ["stroke_tracks_moving_canvas_border"],
        "outside": ["stroke_outside_canvas"],
    }
    assert result["details"]["moving"]["canvas"]["moving_edge"] == "left"
    kept, removed, _ = prune_records(rows, result["flags"], cfg, details=result["details"])
    assert {r["id"] for r in kept} == {"inside", "edge", "tip"}
    assert all("canvas" in r["details"] for r in removed)


def test_history_resolves_nearest_repeated_action_and_validates_ids(tmp_path):
    cfg = PipelineConfig(video=tmp_path / "fake.mp4", out_dir=tmp_path)
    cmd = "move 10 20"
    old = _single("old", "1.jpg", step=1, ts=1, compact=cmd)
    new = _single("new", "2.jpg", step=2, ts=2, compact=cmd)
    after = _single("after", "3.jpg", step=3, ts=3, history=[cmd])
    for ids in (None, ["new"], ["old"], ["after"], []):
        if ids is not None:
            after["meta"]["history_ids"] = ids
        kept, _, _ = prune_records([old, new, after], {"old": ["bad"]}, cfg)
        assert (after in kept) == (ids is None or ids == ["new"])


def test_prune_records_dependency_layers_and_shared_prev():
    c1 = "move 10 20"
    c2 = "click 30 40"
    c3 = "key a"
    c4 = "type hi"
    s1 = _single("s1", "img1.jpg", step=1, ts=1.0, compact=c1)
    s2 = _single("s2", "img2.jpg", step=2, ts=1.2, prev="img1.jpg", history=[], compact=c2)
    s3 = _single("s3", "img3.jpg", step=3, ts=1.4, prev="img2.jpg", history=[c1, c2], compact=c3)
    s4 = _single("s4", "img4.jpg", step=4, ts=1.6, prev="img3.jpg", history=[c2, c3], compact=c4)
    s5 = _single("s5", "img5.jpg", step=5, ts=1.8, prev="img4.jpg", history=[c3, c4], compact="move 50 60")
    # chunk next_actions over s2,s3,s4; low-level chunk of s2; chunk sharing s1 image
    n_chunk = _chunk("n1", ["s2", "s3", "s4"], [c2, c3, c4], ["img2.jpg", "img3.jpg", "img4.jpg"])
    l_chunk = _chunk("l1", ["s2"], ["append 1,2"], ["img2.jpg"], chunk_kind="low_level_ink", source_single_id="s2")
    rows = [s1, s2, s3, s4, s5, n_chunk, l_chunk]
    cfg = PipelineConfig(video=Path("v.mp4"), out_dir=Path("out"))
    # s1 flagged: s2 shares s1.image as prev_image -> removed; n_chunk/l_chunk contain s2 -> removed.
    kept, removals, report = prune_records(rows, {"s1": ["observed_overlay:caption_box"]}, cfg)
    kept_ids = {r["id"] for r in kept}
    assert "s1" not in kept_ids
    assert "s2" not in kept_ids and "n1" not in kept_ids and "l1" not in kept_ids
    reasons = {r["record_id"]: r for r in removals}
    assert reasons["s1"]["layer"] == "flagged_single"
    assert "shared_suspect_observation" in reasons["s2"]["layer"]
    assert reasons["n1"]["layer"] == "chunk_member"
    # No chunk with unresolved/removed members can remain.
    for r in kept:
        if r["target_kind"] == "chunk":
            assert all(m in kept_ids for m in r["meta"].get("member_single_ids", []))
    # history dependency: flag s3 directly with all others unflagged -> s4 and s5
    # have c3 in their sliding history window and must be removed.
    kept2, removals2, _ = prune_records(rows[2:5], {"s3": ["unobserved_stroke_direction"]}, cfg)
    ids2 = {r["id"] for r in kept2}
    assert ids2 == set()
    by_id = {x["record_id"]: x for x in removals2}
    assert by_id["s3"]["layer"] == "flagged_single"
    assert by_id["s4"]["layer"] == "history_dep" and by_id["s5"]["layer"] == "history_dep"


def test_prune_structural_prev_equals_image_and_write_pruned(tmp_path):
    ds = tmp_path / "src"
    (ds / "images").mkdir(parents=True)
    for n in ("a.jpg", "b.jpg"):
        cv2.imwrite(str(ds / "images" / n), np.full((8, 8, 3), 128, np.uint8))
    (ds / "source.json").write_text(json.dumps({"id": "x", "video": "v.mp4"}), encoding="utf-8")
    s1 = _single("s1", "images/a.jpg", step=1, compact="move 10 20")
    s1["prev_image"] = "images/a.jpg"
    s2 = _single("s2", "images/b.jpg", step=2, compact="move 30 40")
    rows = [s1, s2]
    cfg = PipelineConfig(video=Path("v.mp4"), out_dir=Path("out"))
    kept, removals, _ = prune_records(rows, {}, cfg)
    assert [r["id"] for r in kept] == ["s2"]
    assert removals[0]["reasons"] == ["prev_image_equals_image"]
    (ds / "meta.json").write_text(json.dumps({
        "pipeline": "openskydive.video_pipeline", "counts": {"records": 2, "dropped_same_obs": 3}
    }), encoding="utf-8")
    out = tmp_path / "out"
    write_pruned_dataset(ds, kept, removals, {"audit": 1}, {"prune": 1}, out)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["counts"]["records"] == meta["tasks"][0]["singles"] == 1
    assert meta["counts"]["dropped_same_obs"] == 3
    assert (out / "train.jsonl").is_file() and (out / "images" / "b.jpg").is_file()
    assert not (out / "images" / "a.jpg").exists()
    assert len((out / "quality" / "removals.jsonl").read_text(encoding="utf-8").splitlines()) == 1


# ---------------------------------------------------------------------------
# game adapter
# ---------------------------------------------------------------------------


VIDEOCUA_LOG = {
    "task_id": 999,
    "task_instruction": "Type hello and drag",
    "platform": "TestApp",
    "action_log": [
        {"action_type": "MOVE_TO", "timestamp": 1.0, "action_params": {"x": 10, "y": 20}},
        {"action_type": "CLICK", "timestamp": 1.0, "action_params": {"x": 10, "y": 20, "text": "Left", "numClicks": 1}},
        {"action_type": "TYPING", "timestamp": 1.2, "action_params": {"text": "hello"}},
        {"action_type": "PRESS", "timestamp": 1.4, "action_params": {"key": "ctrl+s"}},
        {"action_type": "MOUSE_DOWN", "timestamp": 1.6, "action_params": {"text": "Left"}},
        {"action_type": "MOVE_TO", "timestamp": 1.65, "action_params": {"x": 30, "y": 30}},
        {"action_type": "DRAG_TO", "timestamp": 1.7, "action_params": {"x": 40, "y": 45}},
        {"action_type": "CLICK", "timestamp": 1.7, "action_params": {"x": 40, "y": 45, "text": "Left", "numClicks": 1}},
        {"action_type": "CLICK", "timestamp": 2.0, "action_params": {"x": 5, "y": 5, "text": "Left", "numClicks": 5}},
        {"action_type": "AFTER_LAST_ACTION", "timestamp": 2.1, "action_params": {}},
        {"action_type": "CLICK", "timestamp": 2.2, "action_params": {"x": 999, "y": 5, "text": "Left", "numClicks": 1}},
        {"action_type": "SCROLL", "timestamp": 3.0, "action_params": {"scrollY": 240}},
    ],
}


def test_videocua_log_parse_and_postprocess():
    events, meta, skipped = _parse_videocua(VIDEOCUA_LOG, offset_s=0.0)
    events = _postprocess_events(events, skipped)
    types = [e.action_px["type"] for e in events]
    assert types == ["click", "type", "key", "drag", "click", "scroll"]
    assert events[0].action_px == {"type": "click", "x": 10, "y": 20}
    # pyautogui positive scrollY=240 -> two notches up -> protocol amount=-2 at last cursor (999,5)
    assert events[-1].action_px == {"type": "scroll", "amount": -2, "x": 999, "y": 5}
    assert events[2].action_px == {"type": "key", "keys": "ctrl+s"}
    drag = events[3]
    assert drag.action_px == {"type": "drag", "x": 10, "y": 20, "to_x": 40, "to_y": 45}
    # drag starts at MOUSE_DOWN (1.6), not at DRAG_TO (1.7)
    assert drag.t == pytest.approx(1.6) and drag.end_t == pytest.approx(1.7)
    reasons = [s["reason"] for s in skipped]
    assert "move_merged_into_click" in reasons
    assert "move_inside_drag" in reasons
    assert "click_merged_into_drag" in reasons
    assert any(r.startswith("unsupported_click_count:5") for r in reasons)
    assert meta["instruction"] == "Type hello and drag"


def test_load_game_events_jsonl_and_generic(tmp_path):
    p = tmp_path / "log.jsonl"
    lines = [
        {"t": 0.5, "type": "click", "x": 12, "y": 34},
        {"t": 0.6, "type": "key", "keys": "left"},
        {"t": 0.7, "type": "mouse_down"},
        {"t": 0.8, "type": "move", "dx": 1},
        {"t": 0.9, "type": "bogus"},
        {"t": 1.0, "type": "click", "x": 1, "y": 2, "ok": False},
    ]
    p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    events, meta, skipped = load_game_events(p)
    assert meta["format"] == "generic"
    assert [e.action_px["type"] for e in events] == ["click", "key", "mouse_down"]
    assert any(s["reason"] == "unsupported_log_action:bogus" for s in skipped)
    assert any(s["reason"] == "log_action_not_ok" for s in skipped)


def test_convert_action_pixels_strict_norm1000_and_roundtrip():
    a = _convert_action_pixels({"type": "click", "x": 10, "y": 24}, 101, 49)
    assert a == {"type": "click", "x": 100, "y": 500, "label": "ui element"}
    with pytest.raises(ValueError, match="coordinate_out_of_bounds"):
        _convert_action_pixels({"type": "click", "x": 101, "y": 0}, 101, 49)
    with pytest.raises(ValueError, match="coordinate_out_of_bounds"):
        _convert_action_pixels({"type": "click", "x": 0, "y": -1}, 101, 49)
    for raw in (
        {"type": "move", "x": 100, "y": 200},
        {"type": "click", "x": 100, "y": 200, "label": "ui element"},
        {"type": "double_click", "x": 100, "y": 200, "label": "ui element"},
        {"type": "right_click", "x": 100, "y": 200, "label": "ui element"},
        {"type": "middle_click", "x": 100, "y": 200, "label": "ui element"},
        {"type": "key", "keys": "ctrl+s"},
        {"type": "key_down", "keys": "left"},
        {"type": "type", "text": "hello world"},
        {"type": "drag", "x": 10, "y": 20, "to_x": 300, "to_y": 400},
        {"type": "scroll", "amount": -3, "x": 100, "y": 200},
        {"type": "scroll", "dx": 10, "dy": -20},
    ):
        compact = compact_line(raw)
        validate_compact_roundtrip(raw, compact)
        assert " conf=" not in compact


def test_run_game_domain_real_log_alignment_obs_before_action_and_chunks(tmp_path, monkeypatch):
    from training.video_pipeline import game as game_mod

    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video bytes")
    log = tmp_path / "action_log.json"
    log.write_text(json.dumps({
        "task_id": 1,
        "task_instruction": "click and press keys",
        "platform": "TestGame",
        "action_log": [
            {"action_type": "CLICK", "timestamp": 1.0, "action_params": {"x": 10, "y": 20, "text": "Left", "numClicks": 1}},
            {"action_type": "PRESS", "timestamp": 1.1, "action_params": {"key": "left"}},
            {"action_type": "PRESS", "timestamp": 1.2, "action_params": {"key": "right"}},
            {"action_type": "TYPING", "timestamp": 1.3, "action_params": {"text": "ab"}},
            {"action_type": "CLICK", "timestamp": 1.4, "action_params": {"x": 64, "y": 10, "text": "Left", "numClicks": 1}},
            {"action_type": "WAIT", "timestamp": 1.45, "action_params": {}},
            {"action_type": "CLICK", "timestamp": 1.5, "action_params": {"x": 30, "y": 15, "text": "Left", "numClicks": 1}},
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(
        game_mod, "probe_video",
        lambda _p: {"width": 64, "height": 48, "fps": 10.0, "duration_s": 4.0, "nb_frames": 40},
    )

    def fake_frames(_video, fps, width, height, max_frames=None):
        for idx in range(40):
            rgb = np.full((height, width, 3), (idx * 5) % 255, dtype=np.uint8)
            yield idx, idx / fps, rgb

    monkeypatch.setattr(game_mod, "iter_rgb_frames", fake_frames)
    out = tmp_path / "out"
    cfg = PipelineConfig(
        video=video, out_dir=out, domain="game", game_log=log, game_log_format="videocua",
        platform="TestGame", instruction="click and press keys", obs_lead_s=0.05, max_obs_gap_s=1.0,
        chunk_size=3, chunk_max_dt_s=0.8, history_len=3,
    )
    rep = run_game_domain(cfg)
    assert rep["errors"] == []
    singles = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # 5 valid actions; the out-of-bounds click (x=64) is rejected with protocol reason.
    s = [r for r in singles if r["target_kind"] == "single"]
    chunks = [r for r in singles if r["target_kind"] == "chunk"]
    assert len(s) == 5
    assert len(chunks) >= 1
    for r in s:
        m = r["meta"]
        assert m["obs_before_action"] is True
        assert m["action_source"] == "input_log"
        assert m["obs_timestamp_s"] < m["timestamp_s"]
        assert r["history"] == [] or len(r["history"]) <= 3
        assert r["prev_image"] != r["image"]
        compact = r["target"]["compact"]
        assert compact.count(" conf=") == 1 and compact.rstrip().splitlines()[-1].endswith(f"conf={r['target']['confidence']:.1f}")
    assert s[0]["target"]["action"] == {"type": "click", "x": pixel_to_norm1000(10, 64), "y": pixel_to_norm1000(20, 48), "label": "ui element"}
    assert s[1]["meta"]["key_verified_from_log"] is True
    assert s[1]["target"]["action"] == {"type": "key", "keys": "left"}
    assert len({r["image"] for r in s}) == len(s)
    assert all(m["obs_images"] == [s[i]["image"] for i in range(3)] for m in [chunks[0]["meta"]])
    # Out-of-range log click recorded in removals, not guessed or clamped.
    removal_reasons = [
        x for x in (json.loads(l) for l in (out / "quality" / "removals.jsonl").read_text(encoding="utf-8").splitlines())
    ]
    assert any("invalid_log_action" in r["reasons"][0] and "coordinate_out_of_bounds" in r["reasons"][0] for r in removal_reasons)
    # Chunk confidence = min of members; compact has exactly one trailing conf.
    c = chunks[0]
    member_ids = c["meta"]["member_single_ids"]
    by_id = {r["id"]: r for r in s}
    assert c["target"]["confidence"] == min(by_id[m]["target"]["confidence"] for m in member_ids)
    assert c["target"]["compact"].count(" conf=") == 1


# ---------------------------------------------------------------------------
# corpus_v2: split, isolation, disambiguation, stats
# ---------------------------------------------------------------------------


def test_license_whitelist():
    assert normalize_license("CC-BY-4.0") == "cc-by-4.0"
    assert license_is_trainable("CC-BY-4.0")
    assert license_is_trainable("CC0-1.0")
    assert license_is_trainable("MIT")
    assert not license_is_trainable("not-declared")
    assert not license_is_trainable(None)
    assert not license_is_trainable("YouTube Standard")


def test_split_by_contiguous_gap_requires_real_gap():
    compacts = ["move 10 20", "move 20 30", "move 30 40", "move 40 50"]
    singles = [_single(f"s{i}", f"img{i}.jpg", step=i + 1, ts=t, compact=compacts[i])
               for i, t in enumerate([1.0, 1.2, 10.0, 10.2])]
    tr, ev = split_by_contiguous_gap(singles, 0.25, 3.0)
    assert len(tr) == 2 and len(ev) == 2
    assert ev[0]["meta"]["timestamp_s"] == 10.0
    # No 3s gap -> no eval split (never silently split adjacent frames).
    tight = [_single(f"s{i}", f"img{i}.jpg", step=i + 1, ts=1.0 + i * 0.2, compact=compacts[i]) for i in range(4)]
    _tr, ev2 = split_by_contiguous_gap(tight, 0.25, 3.0)
    assert ev2 == []


def _write_img(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((8, 8, 3), value, np.uint8))


def test_finalize_independent_tasks_contiguous_split_chunks_and_isolation(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    for i in range(6):
        _write_img(ds / "images" / f"i{i}.png", 10 + i * 10)
    singles = [
        _single("s1", "images/i0.png", step=1, ts=1.0, compact="move 10 20"),
        _single("s2", "images/i1.png", step=2, ts=1.2, prev="images/i0.png", history=["move 10 20"], compact="move 20 30"),
        _single("s3", "images/i2.png", step=3, ts=1.4, prev="images/i1.png", history=["move 10 20", "move 20 30"], compact="move 30 40"),
        _single("s4", "images/i3.png", step=4, ts=10.0, prev="images/i2.png", history=["move 20 30", "move 30 40"], compact="move 40 50"),
        _single("s5", "images/i4.png", step=5, ts=10.2, prev="images/i3.png", history=["move 30 40", "move 40 50"], compact="move 50 60"),
        _single("s6", "images/i5.png", step=6, ts=10.4, prev="images/i4.png", history=["move 40 50", "move 50 60"], compact="move 60 70"),
    ]
    n_chunk_train = _chunk("c1", ["s1", "s2", "s3"], ["move 10 20", "move 20 30", "move 30 40"],
                           ["images/i0.png", "images/i1.png", "images/i2.png"])
    n_chunk_eval = _chunk("c2", ["s4", "s5", "s6"], ["move 40 50", "move 50 60", "move 60 70"],
                          ["images/i3.png", "images/i4.png", "images/i5.png"], ts=10.0)
    l_chunk_eval = _chunk("l2", ["s5"], ["append 1,2"], ["images/i4.png"],
                          chunk_kind="low_level_ink", source_single_id="s5", ts=10.2)
    # Use two independent tasks. One task split by time cannot be a clean holdout.
    singles[3]["prev_image"] = None
    for row in singles[3:] + [n_chunk_eval, l_chunk_eval]:
        row["task_id"] = "second"
        row["task"] = row["instruction"] = "Move to the second control"
        row["history"] = []
    all_rows = singles + [n_chunk_train, n_chunk_eval, l_chunk_eval]
    (ds / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    (ds / "eval.jsonl").write_text("", encoding="utf-8")
    cfg = PipelineConfig(video=Path("v.mp4"), out_dir=ds, domain="drawing", isolation_gap_s=3.0)
    iso = finalize_dataset_splits(ds, cfg, eval_fraction=0.15)
    train_rows = [json.loads(l) for l in (ds / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in (ds / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_ids = {r["id"] for r in train_rows}
    eval_ids = {r["id"] for r in eval_rows}
    assert train_ids == {"s1", "s2", "s3", "c1"}
    assert eval_ids == {"s4", "s5", "s6", "c2", "l2"}
    assert all(r["task_id"] == "second" for r in eval_rows)
    assert all(r["task_id"] == "t" for r in train_rows)
    assert iso["valid"]
    assert iso["image_hash_overlap"] == 0 and iso["task_text_overlap"] == 0 and iso["id_overlap"] == 0
    assert iso["gap_seconds"] >= 3.0
    assert {r["task"] for r in train_rows}.isdisjoint({r["task"] for r in eval_rows})
    # every chunk has all members in the same split
    single_split = {r["id"]: r["split"] for r in train_rows + eval_rows if r["target_kind"] == "single"}
    for r in train_rows + eval_rows:
        if r["target_kind"] == "chunk":
            for m in r["meta"].get("member_single_ids", []):
                assert single_split[m] == r["split"]


def test_finalize_multi_task_and_cross_split_hash_drop(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    for i in range(4):
        _write_img(ds / "images" / f"i{i}.png", 20 + i * 10)
    # s4 uses a byte-identical copy of s1's image under another filename -> must be dropped from eval.
    _write_img(ds / "images" / "dup.png", 20)
    singles = [
        _single("s1", "images/i0.png", task="t1", step=1, ts=1.0, compact="move 10 20"),
        _single("s2", "images/i1.png", task="t1", step=2, ts=1.2, prev="images/i0.png", compact="move 20 30"),
        _single("s3", "images/i2.png", task="t2", step=1, ts=10.0, compact="move 10 20"),
        _single("s4", "images/dup.png", task="t2", step=2, ts=10.2, prev="images/i2.png", compact="move 20 30"),
        _single("s5", "images/i3.png", task="t2", step=3, ts=10.4, prev="images/dup.png", compact="move 30 40"),
    ]
    chunk_eval = _chunk("c1", ["s4", "s5"], ["move 20 30", "move 30 40"], ["images/dup.png", "images/i3.png"], task="t2", ts=10.2)
    rows = singles + [chunk_eval]
    for r in rows:
        r["task"] = r["instruction"] = "move left" if r["task_id"] == "t1" else "move right"
    (ds / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (ds / "eval.jsonl").write_text("", encoding="utf-8")
    cfg = PipelineConfig(video=Path("v.mp4"), out_dir=ds, domain="drawing", isolation_gap_s=3.0)
    iso = finalize_dataset_splits(ds, cfg, eval_fraction=0.4)
    train_rows = [json.loads(l) for l in (ds / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in (ds / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert iso["valid"]
    assert iso["image_hash_overlap"] == 0 and iso["task_id_overlap"] == 0 and iso["task_text_overlap"] == 0
    assert {r["task"] for r in train_rows}.isdisjoint({r["task"] for r in eval_rows})
    # duplicate-image eval single s4 and its dependent chunk c1 are dropped, recorded.
    assert "s4" not in {r["id"] for r in eval_rows}
    assert "c1" not in {r["id"] for r in eval_rows}
    split_rem = ds / "quality" / "removals_splits.jsonl"
    assert split_rem.is_file()
    reasons = [json.loads(l)["reasons"][0] for l in split_rem.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert "cross_split_image_hash_overlap" in reasons


def test_finalize_prefers_text_disjoint_task_boundary(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    for i in range(3):
        _write_img(ds / "images" / f"i{i}.png", 15 + i * 10)
    rows = [
        _single("s1", "images/i0.png", task="t1", step=1, ts=1.0, compact="move 10 20"),
        _single("s2", "images/i1.png", task="t2", step=1, ts=1.2, compact="move 20 30"),
        _single("s3", "images/i2.png", task="t3", step=1, ts=10.0, compact="move 30 40"),
    ]
    for r, text in zip(rows, ("same instruction", "same instruction", "different instruction")):
        r["task"] = r["instruction"] = text
    (ds / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (ds / "eval.jsonl").write_text("", encoding="utf-8")
    cfg = PipelineConfig(video=Path("v.mp4"), out_dir=ds, domain="drawing", isolation_gap_s=3.0)
    iso = finalize_dataset_splits(ds, cfg, eval_fraction=0.2)
    train_ids = {json.loads(l)["id"] for l in (ds / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    eval_ids = {json.loads(l)["id"] for l in (ds / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    assert train_ids == {"s1", "s2"} and eval_ids == {"s3"}
    assert iso["valid"] and iso["task_text_overlap"] == 0 and iso["gap_seconds"] >= 3.0


def test_game_adapter_rejects_placeholder_task_instruction(tmp_path, monkeypatch):
    from training.video_pipeline import game as game_mod

    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake")
    log = tmp_path / "log.json"
    log.write_text(json.dumps({
        "task_id": 1, "task_instruction": "[object Object]", "platform": "App",
        "action_log": [{"action_type": "PRESS", "timestamp": 1.0, "action_params": {"key": "a"}}],
    }), encoding="utf-8")
    monkeypatch.setattr(
        game_mod, "probe_video",
        lambda _p: {"width": 64, "height": 48, "fps": 10.0, "duration_s": 3.0, "nb_frames": 30},
    )
    cfg = PipelineConfig(video=video, out_dir=tmp_path / "out", domain="game", game_log=log)
    with pytest.raises(Exception, match="placeholder|invalid"):
        run_game_domain(cfg)


def test_task_text_comparison_preserves_evidence_and_dataset_stats(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    _write_img(ds / "images" / "i0.png", 30)
    _write_img(ds / "images" / "i1.png", 40)
    rows = [
        _single("s1", "images/i0.png", task="t1", split="train", compact="move 10 20"),
        _single("s2", "images/i1.png", task="t2", split="eval", compact="move 20 30"),
    ]
    for r in rows:
        r["task"] = r["instruction"] = "same instruction"
    rows[1]["task"] = "Same   INSTRUCTION\nPrevious actions: move"
    assert task_text_key(rows[0]) == task_text_key(rows[1])
    from training.video_pipeline.corpus import compute_isolation
    report = compute_isolation(rows[:1], rows[1:], ds, split_mode="episode")
    assert report["task_text_overlap"] == 1 and not report["valid"]
    assert rows[0]["task"] == "same instruction"
    stats = dataset_stats(rows + [_chunk("c1", ["s1"], ["move 10 20"], ["images/i0.png"], task="t1")], ds)
    assert stats["singles"] == 2 and stats["chunks"] == 1
    assert stats["unique_image_hashes"] == 2
    assert stats["action_types"] == {"move": 2}



# ---------------------------------------------------------------------------
# 2026-12-23: vector profile, markov/D2E game adapters, clock calibration
# ---------------------------------------------------------------------------


def test_vector_response_parser_and_persistence_helpers():
    from training.video_pipeline.quality import vector_bbox_in_canvas, vector_persistence_metrics
    from training.video_pipeline.vlm_stage import parse_vector_response

    ok = parse_vector_response("VIEW=single_canvas; GRID=no; DRAWING=yes")
    assert ok["usable"] is True and ok["drawing"] is True
    no_draw = parse_vector_response("VIEW=single_canvas; GRID=no; DRAWING=no")
    assert no_draw["usable"] is False and no_draw["drawing_explicit"] is True
    dialog = parse_vector_response("VIEW=dialog_open; GRID=yes; DRAWING=yes")
    assert dialog["usable"] is False

    rect = (0.1, 0.1, 0.9, 0.9)
    assert vector_bbox_in_canvas((0.2, 0.2, 0.5, 0.5), rect)[0] is True
    assert vector_bbox_in_canvas((0.01, 0.01, 0.05, 0.05), rect)[0] is False
    assert vector_bbox_in_canvas((0.2, 0.2, 0.5, 0.5), None)[0] is False

    obs = np.zeros((60, 80, 3), dtype=np.uint8)
    act = obs.copy()
    act[20:35, 25:55] = 220
    persist = act.copy()
    bbox = (20 / 80, 20 / 60, 55 / 80, 35 / 60)
    m_ok = vector_persistence_metrics(obs, act, persist, bbox)
    assert m_ok["ok"] is True and m_ok["ratio"] == pytest.approx(1.0)
    transient = vector_persistence_metrics(obs, act, obs, bbox)
    assert transient["ok"] is False and transient["changed_px"] > 0


def test_vector_quality_audit_canvas_containment_and_transient_selection(tmp_path, monkeypatch):
    ds = tmp_path / "vds"
    ds.mkdir()
    (ds / "source.json").write_text(json.dumps({"video": str(tmp_path / "v.mp4")}), encoding="utf-8")
    canvas = _canvas_frame()
    inside_action = {"type": "annotate", "shape": "rect", "x": 250, "y": 250, "to_x": 500, "to_y": 500}
    outside_action = {"type": "annotate", "shape": "rect", "x": 5, "y": 5, "to_x": 80, "to_y": 80}
    rows = [
        {
            "id": "v_persist", "task_id": "vt", "target_kind": "single", "image": "i.jpg",
            "prev_image": None,
            "meta": {"timestamp_s": 2.0, "obs_timestamp_s": 1.8, "shape_kind": "box",
                     "tool": "pen", "direction_source": "growth"},
            "target": {"compact": "box 250 250 500 500 conf=95.0", "confidence": 95.0,
                       "action": inside_action},
        },
        {
            "id": "v_outside", "task_id": "vt", "target_kind": "single", "image": "i.jpg",
            "prev_image": None,
            "meta": {"timestamp_s": 3.0, "obs_timestamp_s": 2.8, "shape_kind": "box",
                     "tool": "pen", "direction_source": "growth"},
            "target": {"compact": "box 5 5 80 80 conf=95.0", "confidence": 95.0,
                       "action": outside_action},
        },
    ]
    (ds / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (ds / "eval.jsonl").write_text("", encoding="utf-8")

    def boxed_frame(box: bool) -> np.ndarray:
        rgb = canvas.copy()
        if box:
            cv2.rectangle(rgb, (120, 67), (240, 135), (20, 20, 20), 2)
        return rgb

    def fake_probe(_path):
        return {"width": 480, "height": 270, "fps": 5.0, "duration_s": 5.0}

    def fake_iter(_video, fps, width, height, max_frames=None):
        for idx in range(24):
            if idx in (10, 11, 13):
                rgb = boxed_frame(True)
            elif idx in (15, 16, 18):
                rgb = boxed_frame(True)
            else:
                rgb = canvas
            yield idx, idx / fps, rgb

    monkeypatch.setattr(quality, "probe_video", fake_probe)
    monkeypatch.setattr(quality, "iter_rgb_frames", fake_iter)
    monkeypatch.setattr(quality, "detect_canvas_rect", lambda _rgb, work_width=320, margin=0.0: (0.15, 0.15, 0.85, 0.85))
    monkeypatch.setattr(quality, "detect_vector_canvas_rect", lambda _rgb, work_width=320, margin=0.0: (0.15, 0.15, 0.85, 0.85))
    cfg = PipelineConfig(
        video=tmp_path / "v.mp4", out_dir=ds, domain="vector", vector_mode=True,
        vector_shape_min_persist_s=0.6, audit_fps=5.0, drop_layer_visibility_change=False,
        drop_ambiguous_eraser=False, drop_unobserved_direction=False,
    )
    audit = audit_dataset_quality(ds, cfg)
    flags = audit["flags"]
    assert "vector_shape_outside_canvas" in flags.get("v_outside", [])
    assert not any("vector_shape_not_persistent" in x for x in flags.get("v_persist", []))
    assert not any("vector_shape_outside_canvas" in x for x in flags.get("v_persist", []))

    def fake_iter_transient(_video, fps, width, height, max_frames=None):
        for idx in range(24):
            rgb = boxed_frame(True) if idx in (10, 11) else canvas
            yield idx, idx / fps, rgb

    monkeypatch.setattr(quality, "iter_rgb_frames", fake_iter_transient)
    audit2 = audit_dataset_quality(ds, cfg)
    assert "vector_shape_not_persistent" in audit2["flags"].get("v_persist", [])


def test_convert_action_pixels_relative_move_and_clock_lag():
    from training.video_pipeline.game_clock import estimate_lag_frames

    a = _convert_action_pixels({"type": "move", "dx": 10, "dy": -5}, 101, 49)
    assert a == {"type": "move", "dx": 100, "dy": -104}
    c = compact_with_confidence(compact_line(a), 90.0)
    validate_compact_roundtrip(a, c, confidence=90.0)
    with pytest.raises(ValueError, match="relative_move_too_small"):
        _convert_action_pixels({"type": "move", "dx": 0, "dy": 0}, 101, 49)
    with pytest.raises(ValueError, match="move_cannot_mix"):
        _convert_action_pixels({"type": "move", "x": 1, "y": 2, "dx": 3, "dy": 4}, 101, 49)
    ku = _convert_action_pixels({"type": "key_up", "keys": "w"}, 101, 49)
    assert ku == {"type": "key_up", "keys": "w"}
    validate_compact_roundtrip(ku, compact_line(ku))

    act = np.zeros(120)
    act[[20, 50, 80]] = 3.0
    aligned = estimate_lag_frames(np.roll(act, 1), act, max_lag_frames=8)
    assert aligned["best_lag_frames"] == 1 and aligned["ok"] is True
    shifted = estimate_lag_frames(np.roll(act, 6), act, max_lag_frames=8)
    assert shifted["best_lag_frames"] == 6 and shifted["ok"] is False


def test_markov_parser_drag_gesture_foreground_privacy_and_click(tmp_path):
    t0 = 1_000_000_000.0
    raw = [
        {"type": "active_app", "name": "Browser", "windowTitle": "Docs", "timestamp": t0},
        {"type": "click", "x": 10, "y": 10, "button": "left", "isDown": True, "clickCount": 1, "timestamp": t0 + 100},
        {"type": "click", "x": 10, "y": 10, "button": "left", "isDown": False, "clickCount": 1, "timestamp": t0 + 150},
        {"type": "active_app", "name": "Application Frame Host", "windowTitle": "Solitaire", "timestamp": t0 + 500},
        {"type": "appearance_change", "timestamp": t0 + 520},
        {"type": "click", "x": 300, "y": 400, "button": "left", "isDown": True, "clickCount": 1, "timestamp": t0 + 1100},
        {"type": "drag", "x": 310, "y": 405, "button": "left", "timestamp": t0 + 1200},
        {"type": "drag", "x": 450, "y": 410, "button": "left", "timestamp": t0 + 1250},
        {"type": "click", "x": 500, "y": 412, "button": "left", "isDown": False, "clickCount": 1, "timestamp": t0 + 1400},
        {"type": "privacy_mask_start", "timestamp": t0 + 1500},
        {"type": "click", "x": 600, "y": 600, "button": "left", "isDown": True, "clickCount": 1, "timestamp": t0 + 1600},
        {"type": "click", "x": 600, "y": 600, "button": "left", "isDown": False, "clickCount": 1, "timestamp": t0 + 1650},
        {"type": "privacy_mask_end", "timestamp": t0 + 1700},
        {"type": "click", "x": 200, "y": 300, "button": "left", "isDown": True, "clickCount": 1, "timestamp": t0 + 1800},
        {"type": "click", "x": 200, "y": 300, "button": "left", "isDown": False, "clickCount": 1, "timestamp": t0 + 1850},
        {"type": "active_app", "name": "Explorer", "windowTitle": "Downloads", "timestamp": t0 + 2000},
        {"type": "click", "x": 5, "y": 5, "button": "left", "isDown": True, "clickCount": 1, "timestamp": t0 + 2100},
        {"type": "click", "x": 5, "y": 5, "button": "left", "isDown": False, "clickCount": 1, "timestamp": t0 + 2150},
    ]
    log = tmp_path / "events.json"
    log.write_text("\n".join(json.dumps(x) for x in raw), encoding="utf-8")
    (tmp_path / "metadata.json").write_text(json.dumps({"game": "Solitaire", "title": "Play Microsoft Solitaire"}), encoding="utf-8")
    events, meta, skipped = load_game_events(log, fmt="auto")
    assert meta["format"] == "markov"
    assert meta["game_keywords"] == ["solitaire"]
    types = [e.action_px["type"] for e in events]
    assert types == ["drag", "click"]
    drag = events[0]
    assert drag.t == pytest.approx(1.1) and drag.end_t == pytest.approx(1.4)
    assert drag.action_px == {"type": "drag", "x": 300, "y": 400, "to_x": 500, "to_y": 412}
    assert drag.raw["gesture"] == "press_drag_release"
    assert drag.raw["path_px"][0] == [300, 400] and drag.raw["path_px"][-1] == [500, 412]
    assert events[1].t == pytest.approx(1.8)
    assert events[1].action_px == {"type": "click", "x": 200, "y": 300}
    reasons = [s["reason"] for s in skipped]
    assert any(r.startswith("non_game_foreground:") for r in reasons)
    assert any(r == "privacy_masked" for r in reasons)
    assert sum(1 for r in reasons if "click" in r) == 0


def test_d2e_mcap_parser_with_fake_reader(monkeypatch, tmp_path):
    from training.video_pipeline import game as game_mod

    class FakeMsg:
        def __init__(self, topic, timestamp, decoded):
            self.topic = topic
            self.timestamp = timestamp
            self.decoded = decoded

    base = 10_000_000_000
    msgs = [
        FakeMsg("window", base, {"title": "Apex Legends", "rect": [0, 0, 1920, 1080]}),
        FakeMsg("screen", base, {"media_ref": {"pts_ns": base}, "shape": [1920, 1080]}),
        FakeMsg("screen", base + 100_000_000, {"media_ref": {"pts_ns": base + 100_000_000}, "shape": [1920, 1080]}),
        FakeMsg("screen", base + 200_000_000, {"media_ref": {"pts_ns": base + 200_000_000}, "shape": [1920, 1080]}),
        FakeMsg("screen", base + 300_000_000, {"media_ref": {"pts_ns": base + 300_000_000}, "shape": [1920, 1080]}),
        FakeMsg("mouse/raw", base + 10_000_000, {"last_x": 10, "last_y": -4, "us_flags": 0, "button_flags": 0}),
        FakeMsg("mouse/raw", base + 15_000_000, {"last_x": 5, "last_y": 2, "us_flags": 0, "button_flags": 0}),
        FakeMsg("mouse/raw", base + 25_000_000, {"last_x": 0, "last_y": 0, "us_flags": 0, "button_flags": 1}),
        FakeMsg("mouse/raw", base + 40_000_000, {"last_x": 0, "last_y": 0, "us_flags": 0, "button_flags": 2}),
        FakeMsg("keyboard", base + 120_000_000, {"event_type": "press", "vk": 87}),
        FakeMsg("keyboard", base + 130_000_000, {"event_type": "press", "vk": 87}),
        FakeMsg("keyboard", base + 180_000_000, {"event_type": "release", "vk": 87}),
        FakeMsg("mouse", base + 125_000_000, {"event_type": "click", "x": 960, "y": 540, "button": "left", "pressed": True}),
        FakeMsg("mouse", base + 150_000_000, {"event_type": "click", "x": 961, "y": 540, "button": "left", "pressed": False}),
        FakeMsg("mouse", base + 210_000_000, {"event_type": "scroll", "x": 960, "y": 540, "dx": 0, "dy": -1}),
        FakeMsg("mouse/raw", base + 220_000_000, {"last_x": 0, "last_y": 0, "us_flags": 0, "button_flags": 1024}),
        FakeMsg("mouse", base + 230_000_000, {"event_type": "click", "x": 960, "y": 540, "button": "right", "pressed": True}),
        FakeMsg("mouse", base + 850_000_000, {"event_type": "click", "x": 960, "y": 540, "button": "right", "pressed": False}),
    ]

    class FakeReader:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_messages(self):
            yield from msgs

    monkeypatch.setattr(game_mod, "_d2e_import_reader", lambda: FakeReader)
    mcap = tmp_path / "0102_00.mcap"
    mcap.write_bytes(b"fake")
    events, meta, skipped = load_game_events(mcap, fmt="auto")
    assert meta["format"] == "d2e_mcap"
    assert meta["primary_window_title"] == "Apex Legends"
    assert meta["raw_move_bins"] == 1
    assert meta["mouse_click_pairs"] == 2
    assert meta["scroll_events"] == 1
    assert meta["keyboard_repeat_presses_suppressed"] == 1
    assert meta["media_ref_clock_summary"]["pairs"] == 4
    assert meta["media_ref_clock_summary"]["max_abs_pts_log_delta_ms"] == 0.0
    types = [e.action_px["type"] for e in events]
    assert types.count("move") == 1 and types.count("key_down") == 1 and types.count("key_up") == 1
    assert types.count("click") == 1 and types.count("scroll") == 1
    assert types.count("mouse_down") == 1 and types.count("mouse_up") == 1
    move = next(e for e in events if e.action_px["type"] == "move")
    assert move.action_px == {"type": "move", "dx": 15, "dy": -2}
    assert move.raw["raw_event_count"] == 2 and move.raw["raw_hid_relative"] is True
    click = next(e for e in events if e.action_px["type"] == "click")
    assert click.action_px == {"type": "click", "x": 960, "y": 540}
    assert click.t == pytest.approx(10.125)
    assert click.obs_t == pytest.approx(10.1)
    assert any(s["reason"] == "key_repeat_while_down" for s in skipped)
    from training.video_pipeline.game_clock import verify_media_ref_clock_summary

    cr = verify_media_ref_clock_summary(meta["media_ref_clock_summary"], video_fps=60.0, video_duration_s=12.0)
    assert cr["ok"] is True and cr["within_one_video_frame"] is True

def test_detect_vector_canvas_rect_excludes_light_ui_chrome():
    from training.video_pipeline.clean import detect_vector_canvas_rect

    rgb = np.full((360, 640, 3), (238, 240, 242), dtype=np.uint8)  # light Inkscape UI
    rgb[:70, :] = (226, 232, 244)      # menu + rulers
    rgb[:, :35] = (188, 187, 201)      # left toolbar
    rgb[:, -90:] = (213, 218, 237)     # right property panel
    rgb[-45:, :] = (235, 235, 235)     # bottom palette
    rgb[90:300, 50:520] = (255, 255, 255)  # white document page
    cv2.circle(rgb, (280, 190), 55, (220, 30, 30), 8)  # shape inside page
    rect = detect_vector_canvas_rect(rgb, work_width=320, margin=0.0)
    assert rect is not None
    x0, y0, x1, y1 = rect
    assert 0.06 <= x0 <= 0.12 and 0.20 <= y0 <= 0.28
    assert 0.78 <= x1 <= 0.84 and 0.80 <= y1 <= 0.88
    # Desktop-like dark frame with light context menu (no large white page) -> None
    desk = np.zeros((360, 640, 3), dtype=np.uint8)
    desk[:, :] = (20, 30, 50)
    desk[120:200, 40:260] = (238, 238, 238)
    assert detect_vector_canvas_rect(desk, work_width=320) is None
