"""Regression checks for visual audit and action lineage."""
from pathlib import Path

import pytest

pytest.importorskip("cv2")

from training.video_pipeline.config import PipelineConfig
from training.video_pipeline.quality import _has_text_line, prune_records


def test_palette_icons_are_not_a_line_of_text():
    palette = [(x, y, 4, 4, 16) for x in (420, 430, 440) for y in (20, 30, 40)]
    assert not _has_text_line(palette, 480)
    assert _has_text_line([(10 + 7*i, 210, 4, 6, 14) for i in range(9)], 480)


def test_reject_chunks_with_missing_or_indirectly_rejected_members(tmp_path: Path):
    cfg = PipelineConfig(video=tmp_path/"video.mp4", out_dir=tmp_path)
    first = dict(id="a", task_id="t", image="1.jpg", step=1, meta={"compact":"click 1 1"})
    second = dict(id="b", task_id="t", image="2.jpg", step=2,
                  history=["click 1 1"], meta={"compact":"click 2 2"})
    clean = dict(id="c", task_id="t", image="3.jpg", step=3, meta={"compact":"click 3 3"})
    chunk = dict(id="bc", task_id="t", image="2.jpg", target_kind="chunk",
                 meta={"compacts":["click 2 2","click 3 3"], "obs_images":["2.jpg","3.jpg"]})
    missing = dict(chunk, id="cd", image="3.jpg",
                   meta={"compacts":["click 3 3","click 4 4"],"obs_images":["3.jpg","4.jpg"]})
    orphan = dict(chunk, id="orphan", image="3.jpg", meta={"source_single_id":"missing"})
    kept, _, _ = prune_records([first,second,clean,chunk,missing,orphan], {"a":["overlay"]}, cfg)
    assert [r["id"] for r in kept] == ["c"]
