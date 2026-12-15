"""Torch tests for the intra-cell continuous grounding head."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))


def test_grounding_head_targets_decode_and_loss_are_geometrically_consistent():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    rows, cols = 4, 6
    origin = gh.cells(rows, cols, torch.device("cpu"))
    assert origin[0].tolist() == [0.0, 0.0]
    assert origin[1].tolist() == [1.0, 0.0]
    assert origin[cols].tolist() == [0.0, 1.0]

    boxes = torch.tensor([[.063, .324, .091, .356], [0., 0., 1., 1.], [.39, .1, .5, .77]])
    mass, target = gh.box_targets(boxes, (rows, cols))
    torch.testing.assert_close(mass.sum(-1), torch.ones(3))
    # Decoding target mass as logits + target offsets puts points inside each box.
    points = gh.decode(mass.clamp_min(1e-8).log(), target, (rows, cols))
    assert ((boxes[:, :2] <= points) & (points <= boxes[:, 2:])).all()

    head = gh.GroundingHead(hidden_size=16, latent=8)
    query = torch.randn(1, 16)
    patches = torch.randn(1, rows * cols, 16)
    logits, offsets = head(query, patches)
    assert logits.shape == (1, rows * cols)
    assert offsets.shape == (1, rows * cols, 2)
    assert (offsets >= 0).all() and (offsets <= 1).all()
    loss = gh.spatial_loss(logits, offsets, boxes[:1], (rows, cols))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

    # Normalized box conversion and continuous-offset decode hit pixel boxes.
    bbox_norm = gh.bbox_to_normalized([1162, 5, 1182, 15], 1280, 675)
    assert bbox_norm == pytest.approx([1162 / 1280, 5 / 675, 1182 / 1280, 15 / 675])
    center = torch.tensor([(bbox_norm[0] + bbox_norm[2]) / 2, (bbox_norm[1] + bbox_norm[3]) / 2])
    hit = gh.point_hit(center, [1162, 5, 1182, 15], (1280, 675))
    assert hit["bbox_hit"] and hit["center_hit"] and hit["center_err_px"] == 0.0
    miss = gh.point_hit(torch.tensor([0.1, 0.1]), [1162, 5, 1182, 15], (1280, 675))
    assert not miss["bbox_hit"] and not miss["center_hit"]


def test_current_frame_extracts_latest_lookalike_frame():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    # Two 2x2 merged images (each 4 placeholders: grid 4x4 merge 2 => 4).
    input_ids = torch.tensor([[1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3]])
    hidden = torch.arange(input_ids.numel(), dtype=torch.float32).view(1, -1, 1).expand(1, -1, 4).clone()
    query, patches, shape = gh.current_frame(
        hidden, input_ids, torch.tensor([[1, 4, 4], [1, 4, 4]]), image_id=9, merge_size=2
    )
    assert shape == (2, 2)
    assert query.shape == (1, 4)
    # Latest image occupies the last 4 placeholder positions (indices 6..9).
    assert patches[0, :, 0].tolist() == [6.0, 7.0, 8.0, 9.0]
    assert query[0, 0].item() == 10.0

def test_v2_head_is_position_aware_and_supports_extra_data_contract():
    torch = pytest.importorskip("torch")
    import grounding_head as gh

    head = gh.GroundingHeadV2(hidden_size=16, latent=8, heads=4)
    query = torch.randn(1, 16)
    patches = torch.randn(1, 24, 16)
    logits, offsets = head(query, patches, (4, 6))
    assert logits.shape == (1, 24) and offsets.shape == (1, 24, 2)
    loss = gh.spatial_loss(logits, offsets, torch.tensor([[.1, .2, .3, .4]]), (4, 6))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    pos = gh.cell_position_features((4, 6), torch.device("cpu"), torch.float32)
    assert pos.shape == (24, 2) and pos.min() >= -1.0 and pos.max() <= 1.0
    assert isinstance(gh.make_head("v2", 16, latent=8, heads=4), gh.GroundingHeadV2)
    with pytest.raises(ValueError, match="shape"):
        head(query, patches, None)
