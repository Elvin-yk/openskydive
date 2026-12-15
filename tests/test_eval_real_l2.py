"""Tests for real/grounding evaluation metrics."""

from __future__ import annotations

import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_real_l2  # noqa: E402


def test_click_metrics_tolerance_and_bbox():
    target = {"type": "click", "x": 100, "y": 100, "label": "Save"}
    inside = eval_real_l2.click_metrics({"type": "click", "x": 110, "y": 95}, target, bbox=[90, 85, 130, 120], tolerance_px=24)
    assert inside == {"click_parsed": True, "hit_tol": True, "bbox_hit": True}
    far = eval_real_l2.click_metrics({"type": "click", "x": 300, "y": 300}, target, bbox=[90, 85, 130, 120], tolerance_px=24)
    assert far["hit_tol"] is False and far["bbox_hit"] is False
    wrong_type = eval_real_l2.click_metrics({"type": "type", "text": "x"}, target, tolerance_px=24)
    assert wrong_type["click_parsed"] is False


def test_norm_action_comparison_ignores_label():
    assert eval_real_l2.norm({"type": "click", "x": 10.4, "y": 20, "label": "A"}) == eval_real_l2.norm(
        {"type": "click", "x": 10, "y": 20, "label": "B"}
    )
