"""Offline CPU unit tests for the multimodal intent analysis operator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from training.video_pipeline.config import PipelineConfig
from training.video_pipeline.intent import (
    INTENT_SCHEMA,
    build_diff_overlay_image,
    build_intent_prompt,
    check_intent_leakage,
    group_records_into_windows,
    infer_window_intent,
    parse_consistency_response,
    parse_hindsight_response,
    query_audio_context,
    relabel_dataset_intents,
)
from training.video_pipeline.vlm_stage import generate_instructions


def _make_canvas_pair() -> tuple[Image.Image, Image.Image]:
    before = Image.new("RGB", (320, 180), (220, 225, 230))
    after = before.copy()
    draw = ImageDraw.Draw(after)
    draw.line([(80, 50), (210, 130)], fill=(35, 70, 120), width=6)
    return before, after


class _FakeMultiVlm:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_multi(self, images: list[Image.Image], prompt: str, max_new_tokens: int) -> str:
        self.calls.append({"n_images": len(images), "prompt": prompt, "max_new_tokens": max_new_tokens})
        if not self.responses:
            raise AssertionError("Unexpected extra VLM call")
        return self.responses.pop(0)


def test_anti_leakage_blocks_coords_colors_keys_meta_and_boilerplate() -> None:
    leaked_cases = [
        ("Paint a stroke at (552, 643) on the figure.", "leak:coord_pair"),
        ("Click x=311 y=588 to fill the triangle.", "leak:coord_axis"),
        ("Draw a line with #f7fbfd on the roof.", "leak:hex_color"),
        ("Draw a stroke with width=26 along the skirt.", "leak:raw_style_kv"),
        ("Execute ink_down and drag across the cloak.", "leak:protocol_verb"),
        ("Hold W key to sprint forward into cover.", "leak:raw_key_leak"),
        ("Paint inside the magenta box shown in image 2.", "leak:meta_frame_ref"),
        ("Continue adding details to the snowy landscape.", "generic_low_specificity"),
        ("Play the game.", "generic_low_specificity"),
        ("Paint.", "too_short:1_words"),
    ]
    for text, expected_reason in leaked_cases:
        res = check_intent_leakage(text)
        assert not res["ok"], f"Expected rejection for {text!r}, got {res}"
        assert expected_reason in res["reasons"], f"{text!r} -> {res['reasons']} missing {expected_reason}"

    clean_cases = [
        "Paint dark shadow strokes along the lower edge of the character cloak.",
        "Draw a light green filled rectangle on the upper canvas.",
        "Move the red six onto the black seven column in Solitaire.",
        "Peek around the left doorway and aim down the corridor.",
    ]
    for text in clean_cases:
        res = check_intent_leakage(text)
        assert res["ok"], f"Expected clean acceptance for {text!r}, got {res}"


def test_query_audio_context_aligns_pre_post_window() -> None:
    utterances = [
        {"t0": 10.0, "t1": 14.0, "text": "Earlier intro remark."},
        {"t0": 95.0, "t1": 102.5, "text": "Now I am painting the silhouette of the cloak."},
        {"t0": 104.0, "t1": 108.0, "text": "Keep the shadow edges crisp."},
        {"t0": 130.0, "t1": 135.0, "text": "Unrelated later commentary."},
    ]
    ctx = query_audio_context(utterances, t_start=103.0, t_end=105.0, pre_window_s=10.0, post_window_s=2.0)
    assert ctx["speech_present"] is True
    assert "silhouette of the cloak" in ctx["text"]
    assert "shadow edges crisp" in ctx["text"]
    assert "Earlier intro" not in ctx["text"]
    assert "Unrelated later" not in ctx["text"]

    empty = query_audio_context(utterances, t_start=200.0, t_end=205.0)
    assert empty["speech_present"] is False and empty["text"] == ""


def test_build_diff_overlay_image_detects_change_without_mutating_inputs() -> None:
    before, after = _make_canvas_pair()
    before_bytes = before.tobytes()
    b_vlm, a_vlm, overlay, stats = build_diff_overlay_image(before, after, resize=(160, 90))
    assert before.tobytes() == before_bytes
    assert b_vlm.size == (160, 90) and a_vlm.size == (160, 90) and overlay.size == (160, 90)
    assert stats["changed_px"] > 0 and stats["changed_frac"] > 0.0
    assert stats["change_bbox_norm"] is not None
    x0, y0, x1, y1 = stats["change_bbox_norm"]
    assert 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000
    assert np.any(np.asarray(overlay) != np.asarray(a_vlm))


def test_parsers_handle_fenced_json_and_consistency_lines() -> None:
    parsed = parse_hindsight_response(
        '```json\n{"task": "shade the foreground pine tree trunk", "phase_intent": "refine foreground foliage", '
        '"visible_change": "dark strokes added on tree", "audio_matches_visual": true, "tags": ["foliage", "shading"]}\n```'
    )
    assert parsed["parse_ok"] is True
    assert parsed["task"] == "Shade the foreground pine tree trunk."
    assert parsed["audio_matches_visual"] is True
    assert parsed["tags"] == ["foliage", "shading"]

    c_yes = parse_consistency_response("MATCH=yes; REASON=New dark strokes appear directly on the trunk")
    assert c_yes["ok"] and c_yes["strict_ok"] and c_yes["match"] == "yes"
    c_no = parse_consistency_response("MATCH=no; REASON=Layer panel did not change")
    assert not c_no["ok"] and not c_no["strict_ok"] and c_no["match"] == "no"


def test_infer_window_intent_multiframe_audio_and_leak_retry() -> None:
    before, after = _make_canvas_pair()
    # Attempt 1 leaks coordinates + hex color -> triggers strict retry -> Attempt 2 clean -> Consistency YES
    vlm = _FakeMultiVlm([
        json.dumps({
            "task": "Paint a #234678 stroke at (120, 80) across the center.",
            "phase_intent": "Sketch diagonal silhouette line.",
            "visible_change": "diagonal dark blue stroke added",
            "audio_matches_visual": True,
            "tags": ["sketch", "silhouette"],
        }),
        json.dumps({
            "task": "Sketch a dark blue diagonal silhouette stroke across the canvas center.",
            "phase_intent": "Block in main figure silhouette lines.",
            "visible_change": "diagonal dark stroke added",
            "audio_matches_visual": True,
            "tags": ["sketch", "silhouette"],
        }),
        "MATCH=yes; REASON=A dark diagonal stroke is clearly painted across the center.",
    ])
    res = infer_window_intent(
        before_img=before,
        after_img=after,
        client=vlm,
        domain="drawing",
        platform="Krita",
        episode_title="Landscape painting workflow",
        audio_context={"speech_present": True, "text": "Here I sketch the main silhouette line.", "window_s": [10.0, 22.0]},
        verify_consistency=True,
        vlm_size=(160, 90),
    )
    assert res["schema"] == INTENT_SCHEMA
    assert res["status"] == "vlm_audio_visual_verified"
    assert res["model_input_task"] == "Sketch a dark blue diagonal silhouette stroke across the canvas center."
    assert res["hindsight"]["attempts"] == 2
    assert res["hindsight"]["leakage_check"]["ok"] is True
    assert res["hindsight"]["consistency_check"]["strict_ok"] is True
    # Confirm true multi-image calls: 3 images for hindsight attempts, 2 images for consistency check.
    assert [c["n_images"] for c in vlm.calls] == [3, 3, 2]
    assert "PREVIOUS ATTEMPT WAS REJECTED" in vlm.calls[1]["prompt"]
    assert "silhouette line" in vlm.calls[0]["prompt"]


def test_infer_window_intent_rejects_hallucinated_intent_via_consistency_check() -> None:
    before, after = _make_canvas_pair()
    vlm = _FakeMultiVlm([
        json.dumps({
            "task": "Adjust layer blending settings in the right panel.",
            "phase_intent": "Organize artwork layers.",
            "visible_change": "layer settings changed",
            "audio_matches_visual": False,
            "tags": ["layers"],
        }),
        "MATCH=no; REASON=Only a canvas brush stroke changed; no layer panel edit occurred.",
    ])
    res = infer_window_intent(
        before_img=before,
        after_img=after,
        client=vlm,
        domain="drawing",
        platform="Krita",
        fallback_intent="Paint the foreground illustration on the canvas.",
        verify_consistency=True,
        vlm_size=(160, 90),
    )
    assert res["status"].startswith("consistency_rejected")
    assert res["model_input_task"] == "Paint the foreground illustration on the canvas."


def test_relabel_dataset_intents_and_vlm_stage_integration(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "images").mkdir(parents=True)
    before, after = _make_canvas_pair()
    before.save(ds_dir / "images" / "obs_001.jpg")
    after.save(ds_dir / "images" / "obs_002.jpg")
    (ds_dir / "source.json").write_text(
        json.dumps({"id": "demo_clip", "provenance": {"title": "Demo painting clip", "platform": "Krita"}}),
        encoding="utf-8",
    )
    train_rows = [
        {
            "id": "demo-s1",
            "task_id": "demo-t0",
            "split": "train",
            "domain": "drawing",
            "platform": "Krita",
            "segment_id": "seg000",
            "task": "Continue adding details to the snowy landscape.",
            "instruction": "Continue adding details to the snowy landscape.",
            "image": "images/obs_001.jpg",
            "target_kind": "single",
            "target": {"action": {"type": "ink", "tool": "pen", "points": [[100, 100], [200, 200]]}},
            "target_structured": {"instruction": "Continue adding details to the snowy landscape."},
            "meta": {"timestamp_s": 10.0, "obs_timestamp_s": 9.8},
        },
        {
            "id": "demo-s2",
            "task_id": "demo-t0",
            "split": "train",
            "domain": "drawing",
            "platform": "Krita",
            "segment_id": "seg000",
            "task": "Continue adding details to the snowy landscape.",
            "instruction": "Continue adding details to the snowy landscape.",
            "image": "images/obs_002.jpg",
            "target_kind": "single",
            "target": {"action": {"type": "ink", "tool": "pen", "points": [[200, 200], [250, 250]]}},
            "target_structured": {"instruction": "Continue adding details to the snowy landscape."},
            "meta": {"timestamp_s": 11.2, "obs_timestamp_s": 11.0},
        },
        {
            "id": "demo-c1",
            "task_id": "demo-t0",
            "split": "train",
            "domain": "drawing",
            "platform": "Krita",
            "segment_id": "seg000",
            "task": "Continue adding details to the snowy landscape.",
            "instruction": "Continue adding details to the snowy landscape.",
            "image": "images/obs_001.jpg",
            "target_kind": "chunk",
            "chunk_kind": "low_level_ink",
            "target": {"actions": []},
            "meta": {"source_single_id": "demo-s1"},
        },
    ]
    (ds_dir / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
    (ds_dir / "eval.jsonl").write_text("", encoding="utf-8")

    # 1. Test standalone dataset relabeling
    vlm = _FakeMultiVlm([
        json.dumps({
            "task": "Paint a diagonal dark blue contour across the canvas.",
            "phase_intent": "Sketch primary structural lines.",
            "visible_change": "dark diagonal brush stroke",
            "audio_matches_visual": False,
            "tags": ["contour", "sketch"],
        }),
        "MATCH=yes; REASON=Diagonal dark stroke matches the target goal.",
    ])
    out_dir = tmp_path / "relabeled"
    rep = relabel_dataset_intents(ds_dir, out_dir=out_dir, client=vlm, window_s=5.0)
    assert rep["windows_processed"] == 1
    assert rep["records_relabeled"] == 3
    relabeled = [json.loads(line) for line in (out_dir / "train.relabeled.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(relabeled) == 3
    for r in relabeled:
        assert r["task"] == "Paint a diagonal dark blue contour across the canvas."
        assert r["meta"]["legacy_task"] == "Continue adding details to the snowy landscape."
        assert r["meta"]["intent"]["schema"] == INTENT_SCHEMA
        assert r["image"] in {"images/obs_001.jpg", "images/obs_002.jpg"}

    # 2. Test vlm_stage.generate_instructions integration
    vlm2 = _FakeMultiVlm([
        json.dumps({
            "task": "Outline the diagonal branch silhouette on the blank canvas.",
            "phase_intent": "Draw main silhouettes.",
            "visible_change": "dark branch stroke",
            "audio_matches_visual": True,
            "tags": ["silhouette"],
        }),
        "MATCH=yes; REASON=Visible diagonal stroke matches.",
    ])
    cfg = PipelineConfig(video=Path("dummy.mp4"), out_dir=ds_dir, domain="drawing", platform="Krita", vlm_width=160, vlm_height=90)
    seg_out = generate_instructions(
        cfg,
        [{"id": "seg000", "keep": True, "t0": 9.8, "t1": 11.2}],
        {"seg000": ["images/obs_001.jpg", "images/obs_002.jpg"]},
        ds_dir,
        vlm2,
        audio_utterances=[{"t0": 8.0, "t1": 10.5, "text": "Let us outline the main branch silhouette."}],
        episode_title="Demo painting clip",
    )
    assert seg_out["seg000"]["task"] == "Outline the diagonal branch silhouette on the blank canvas."
    assert seg_out["seg000"]["intent"]["status"] == "vlm_audio_visual_verified"
    assert [c["n_images"] for c in vlm2.calls] == [3, 2]
