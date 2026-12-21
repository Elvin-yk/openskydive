from __future__ import annotations

import json
from pathlib import Path

from training.check_eval_isolation import audit_isolation, base_task_id, normalize_task_text


def test_normalize_and_base_id():
    assert normalize_task_text("Open Settings\nPrevious actions: click (1,2)") == "Open Settings"
    assert normalize_task_text("  Open   Settings  ") == "Open Settings"
    assert base_task_id("videocua_7-ZIP_63824-s3") == "videocua_7-ZIP_63824"
    assert base_task_id("x-s1-chunk2") == "x"


def test_audit_isolation_detects_all_four_leak_dimensions(tmp_path: Path):
    (tmp_path / "a.png").write_bytes(b"same image bytes")
    (tmp_path / "b.png").write_bytes(b"different bytes")
    eval_rows = [{"id": "task_1", "task_id": "task_1", "image": "a.png", "task": "Click Save\nPrevious actions: x"}]
    train_rows = [
        {"id": "other", "image": "b.png", "task": "Clean task"},  # no overlap
    ]

    def resolve(row):
        return tmp_path / row["image"]

    report = audit_isolation(train_rows, eval_rows, resolve_image=resolve)
    assert report["ok"] is True
    assert report["overlap_counts"] == {"image": 0, "id": 0, "base_task_id": 0, "task_text": 0}

    leak = audit_isolation(
        [
            {"id": "task_1", "image": "b.png", "task": "Other"},
            {"id": "other2", "image": "a.png", "task": "Other"},
            {"id": "task_1-s2", "image": "b.png", "task": "Other"},
            {"id": "x", "image": "b.png", "task": "Click Save"},
        ],
        eval_rows,
        resolve_image=resolve,
    )
    assert not leak["ok"]
    assert all(v >= 1 for v in leak["overlap_counts"].values())
    assert "task_1" in leak["overlap_ids"]["id"]
