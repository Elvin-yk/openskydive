"""CPU tests for protocol-v2 multi-domain evaluation and per-length calibration.

Run:
    CUDA_VISIBLE_DEVICES="" training/.venv-train/Scripts/python.exe \
        -m pytest tests/test_eval_omni_v2.py -q
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from PIL import Image

from openskydive.confidence import CalibrationSample, LengthCalibrator
from training.eval_omni_v2 import (
    GEOMETRY_KEYS,
    MissingImageError,
    RowError,
    aggregate_v2_items,
    build_calibration_report,
    build_v2_eval_item,
    build_v2_metrics,
    evaluate_gui_prediction,
    extract_gold_actions,
    extract_explicit_success,
    fit_and_export_calibrator,
    geometry_metrics_for_pair,
    main,
    mtp_layer_logits_acceptance,
    normalize_generate_result,
    normalize_gui_row,
    precomputed_calibration_sample,
    resolve_image_reference,
    resolve_v2_record,
    summarize_geometry,
    summarize_gui_records,
)


def _make_image(path: Path, size: tuple[int, int] = (101, 101)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (240, 240, 240)).save(path)
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _click_norm(x: int, y: int, *, action_type: str = "click", label: str = "x") -> dict:
    return {"type": action_type, "x": x, "y": y, "label": label}


def _generate_result(
    actions: list[dict] | None,
    *,
    parse_ok: bool | None = None,
    raw_confidence: float | None = 80.0,
    confidence: float | None = None,
    text: str = "",
    parse_error: str = "",
) -> dict:
    if parse_ok is None:
        parse_ok = bool(actions)
    return {
        "format": "compact",
        "text": text,
        "token_strings": [],
        "token_ids": [],
        "raw_confidence": raw_confidence,
        "confidence": raw_confidence if confidence is None else confidence,
        "parse_ok": parse_ok,
        "parse_error": parse_error,
        "actions": list(actions or []),
        "thought": "",
    }


class FakeBundle:
    """Minimal in-process bundle implementing the generate contract."""

    def __init__(self, handler, output_format: str = "compact", mtp_stack=None):
        self._handler = handler
        self.output_format = output_format
        self.mtp_stack = mtp_stack
        self.device = "cpu"
        self.calls: list[dict] = []

    def generate(self, record, image_root=None, max_new_tokens=128):
        self.calls.append(record)
        return self._handler(record)


# ---------------------------------------------------------------------------
# GUI normalization and scoring


def test_normalize_gui_raw_schemas_and_image_resolution(tmp_path: Path, monkeypatch):
    images = tmp_path / "bench" / "images"
    image_path = _make_image(images / "a.png", (101, 101))
    manifest = tmp_path / "bench" / "gc73.jsonl"

    gc_row = {
        "id": "g1",
        "image": "images/a.png",
        "prompt": "Click the button",
        "screen_size": [101, 101],
        "bbox": [20, 20, 40, 40],
        "point": [30, 30],
        "target_label": "button",
        "platform": "Test",
    }
    normalized = normalize_gui_row(
        gc_row, manifest_path=manifest, benchmark="gc73", index=0
    )
    record = normalized["record"]
    meta = normalized["meta"]
    assert record["task"] == "Click the button"
    assert Path(record["image"]) == image_path.resolve()
    assert record["screen_size"] == [101, 101]
    assert record["target_kind"] == "single"
    assert record["target"]["action"]["type"] == "click"
    assert meta["bbox"] == pytest.approx([20.0, 20.0, 40.0, 40.0])
    assert meta["point"] == pytest.approx([30.0, 30.0])
    assert meta["reference_point"] == pytest.approx([30.0, 30.0])
    assert meta["expected_action_type"] == "click"

    # VideoCUA-120 schema: point-only, history/history_text, no bbox.
    video_norm = normalize_gui_row(
        {
            "id": "v1",
            "image": str(images / "a.png"),
            "task": "Open app",
            "history": ["click (1, 2)", "type hi"],
            "history_text": "click (1, 2); type hi",
            "screen_size": [101, 101],
            "point": [50, 50],
            "target_label": "app",
            "platform": "7-ZIP",
        },
        manifest_path=manifest,
        benchmark="videocua120",
    )
    assert video_norm["meta"]["bbox"] is None
    assert video_norm["meta"]["has_point"] is True
    assert video_norm["record"]["history"] == ["click (1, 2)", "type hi"]
    assert video_norm["meta"]["reference_point"] == pytest.approx([50.0, 50.0])

    # OSWorld-G schema: xywh box_coordinates -> xyxy + center, prompt/instruction.
    os_norm = normalize_gui_row(
        {
            "id": "o1",
            "image": str(images / "a.png"),
            "prompt": "Expand options",
            "instruction": "Expand options",
            "image_size": [101, 101],
            "box_type": "bbox",
            "box_coordinates": [20, 30, 20, 10],
            "GUI_types": ["Button"],
        },
        manifest_path=manifest,
        benchmark="osworldg",
    )
    assert os_norm["record"]["task"] == "Expand options"
    assert os_norm["meta"]["bbox"] == pytest.approx([20.0, 30.0, 40.0, 40.0])
    assert os_norm["meta"]["center"] == pytest.approx([30.0, 35.0])
    assert os_norm["meta"]["point"] is None
    assert os_norm["meta"]["reference_point"] == pytest.approx([30.0, 35.0])

    # Canonical custom row with target.action pixel point and bbox.
    custom_norm = normalize_gui_row(
        {
            "id": "c1",
            "image": str(images / "a.png"),
            "task": "Double click item",
            "screen_size": [101, 101],
            "bbox": [10, 10, 30, 30],
            "target": {
                "thought": "",
                "message": "",
                "action": {"type": "double_click", "x": 20, "y": 20, "label": "item"},
            },
        },
        manifest_path=manifest,
        benchmark="custom",
    )
    assert custom_norm["meta"]["expected_action_type"] == "double_click"
    assert custom_norm["meta"]["point"] == pytest.approx([20.0, 20.0])
    assert custom_norm["record"]["target"]["action"]["type"] == "double_click"

    # Explicit --image-root resolves relative images outside the manifest tree.
    other_root = tmp_path / "external_root"
    _make_image(other_root / "nested" / "b.png")
    manifest_far = tmp_path / "other" / "manifest.jsonl"
    resolved = resolve_image_reference(
        "nested/b.png", manifest_path=manifest_far, image_roots=[other_root]
    )
    assert resolved is not None and resolved.is_file()
    assert resolve_image_reference("nested/missing.png", manifest_path=manifest_far) is None

    # Missing image and malformed rows raise typed row errors.
    with pytest.raises(MissingImageError):
        normalize_gui_row(
            {
                "id": "m1",
                "image": "images/missing.png",
                "task": "Click",
                "screen_size": [101, 101],
                "point": [1, 1],
            },
            manifest_path=manifest,
        )
    with pytest.raises(RowError):
        normalize_gui_row(
            {
                "id": "bad",
                "image": str(images / "a.png"),
                "task": "Click",
                "screen_size": [101, 101],
                "bbox": [1, 2, 3],
            },
            manifest_path=manifest,
        )
    with pytest.raises(RowError):
        normalize_gui_row(
            {
                "id": "notask",
                "image": str(images / "a.png"),
                "screen_size": [101, 101],
                "point": [1, 1],
            },
            manifest_path=manifest,
        )


def test_gui_prediction_scoring_hit_distance_and_parse_failures():
    meta_bbox = {
        "screen_size": [101, 101],
        "expected_action_type": "click",
        "bbox": [20.0, 20.0, 40.0, 40.0],
        "point": [30.0, 30.0],
        "center": [30.0, 30.0],
        "reference_point": [30.0, 30.0],
    }
    # norm 300 -> pixel round(300*100/1000)=30.
    hit = evaluate_gui_prediction(
        meta_bbox,
        _generate_result([_click_norm(300, 300)], raw_confidence=77.0),
    )
    assert hit["parse_ok"] is True
    assert hit["pred_point"] == [30, 30]
    assert hit["action_type_ok"] is True
    assert hit["bbox_hit"] is True
    assert hit["point_hit_24"] is True
    assert hit["center24"] is True
    assert hit["px_error"] == pytest.approx(0.0)

    # norm 500 -> pixel 50,50: outside bbox, >24 px from center.
    miss = evaluate_gui_prediction(meta_bbox, _generate_result([_click_norm(500, 500)]))
    assert miss["bbox_hit"] is False
    assert miss["point_hit_24"] is False
    assert miss["center24"] is False
    assert miss["px_error"] == pytest.approx(math.hypot(20, 20))

    # Wrong action type still yields a point for geometry/hit metrics.
    wrong_type = evaluate_gui_prediction(
        meta_bbox, _generate_result([_click_norm(300, 300, action_type="double_click")])
    )
    assert wrong_type["pred_action_type"] == "double_click"
    assert wrong_type["action_type_ok"] is False
    assert wrong_type["bbox_hit"] is True

    # Parse failure: no point, counted as miss.
    failed = evaluate_gui_prediction(
        meta_bbox,
        _generate_result([], parse_ok=False, parse_error="bad"),
        output_format="compact",
    )
    assert failed["parse_ok"] is False
    assert failed["pred_point"] is None
    assert failed["bbox_hit"] is False
    assert failed["px_error"] is None

    # Invalid canonical action rejects the whole response (fail closed).
    invalid = evaluate_gui_prediction(
        meta_bbox,
        _generate_result([{"type": "click", "x": 1001, "y": 50}], parse_ok=True),
    )
    assert invalid["parse_ok"] is False
    assert invalid["pred_point"] is None
    assert "invalid predicted action" in invalid["parse_error"]

    # Point-only benchmark: bbox_hit uses <= 24 px point tolerance.
    meta_point = {
        "screen_size": [101, 101],
        "expected_action_type": "click",
        "bbox": None,
        "point": [50.0, 50.0],
        "center": None,
        "reference_point": [50.0, 50.0],
    }
    point_hit = evaluate_gui_prediction(
        meta_point, _generate_result([_click_norm(500, 500)])
    )
    assert point_hit["bbox_hit"] is True
    assert point_hit["point_hit_24"] is True
    assert point_hit["center24"] is True

    far = evaluate_gui_prediction(
        meta_point, _generate_result([_click_norm(800, 500)])
    )
    # pixel 80,50: 30 px away => miss at 24 px tolerance.
    assert far["bbox_hit"] is False
    assert far["point_hit_24"] is False
    assert far["px_error"] == pytest.approx(30.0)


def test_gui_cli_benchmarks_metrics_missing_image_and_predictions_dump(
    tmp_path: Path, capsys
):
    bench_dir = tmp_path / "ombench"
    images = bench_dir / "images"
    _make_image(images / "g1.png")
    _make_image(images / "g2.png")
    _make_image(images / "v1.png")
    _make_image(images / "v2.png")
    _make_image(images / "o1.png")
    _make_image(images / "o2.png")

    gc73_path = _write_jsonl(
        bench_dir / "gc73.jsonl",
        [
            {
                "id": "g1",
                "image": "images/g1.png",
                "prompt": "Click A",
                "screen_size": [101, 101],
                "bbox": [20, 20, 40, 40],
                "point": [30, 30],
                "target_label": "A",
                "platform": "Test",
            },
            {
                "id": "g2",
                "image": "images/g2.png",
                "prompt": "Click B",
                "screen_size": [101, 101],
                "bbox": [60, 60, 80, 80],
                "point": [70, 70],
                "target_label": "B",
                "platform": "Test",
            },
            {
                "id": "g3",
                "image": "images/missing.png",
                "prompt": "Missing",
                "screen_size": [101, 101],
                "bbox": [0, 0, 10, 10],
                "point": [5, 5],
            },
        ],
    )
    videocua_path = _write_jsonl(
        bench_dir / "videocua120.jsonl",
        [
            {
                "id": "v1",
                "image": "images/v1.png",
                "task": "Click V1",
                "history": ["click (1, 2)"],
                "history_text": "click (1, 2)",
                "screen_size": [101, 101],
                "point": [50, 50],
                "target_label": "V1",
                "platform": "Test",
            },
            {
                "id": "v2",
                "image": "images/v2.png",
                "task": "Click V2",
                "history": [],
                "screen_size": [101, 101],
                "point": [50, 50],
                "platform": "Test",
            },
        ],
    )
    osworldg_path = _write_jsonl(
        bench_dir / "osworldg100.jsonl",
        [
            {
                "id": "o1",
                "image": "images/o1.png",
                "prompt": "Click O1",
                "instruction": "Click O1",
                "image_size": [101, 101],
                "box_type": "bbox",
                "box_coordinates": [20, 30, 20, 10],
                "GUI_types": ["Button"],
            },
            {
                "id": "o2",
                "image": "images/o2.png",
                "prompt": "Click O2",
                "instruction": "Click O2",
                "image_size": [101, 101],
                "box_type": "bbox",
                "box_coordinates": [0, 0, 10, 10],
                "GUI_types": ["Button"],
            },
        ],
    )

    def handler(record):
        rid = record["id"]
        if rid == "g1":
            return _generate_result([_click_norm(300, 300)], raw_confidence=82.0)
        if rid == "v1":
            return _generate_result([_click_norm(500, 500)], raw_confidence=82.0)
        if rid == "g2":
            return _generate_result([_click_norm(500, 500)], raw_confidence=61.0)
        if rid == "v2":
            return _generate_result([], parse_ok=False, parse_error="bad syntax", raw_confidence=None)
        if rid == "o1":
            return _generate_result([_click_norm(300, 350)], raw_confidence=90.0)
        if rid == "o2":
            return _generate_result(
                [_click_norm(500, 500, action_type="double_click")], raw_confidence=55.0
            )
        raise AssertionError(f"unexpected record id {rid}")

    bundle = FakeBundle(handler)
    report_path = tmp_path / "report.json"
    predictions_path = tmp_path / "predictions.jsonl"
    code = main(
        [
            "--model",
            "fake",
            "--gc73",
            str(gc73_path),
            "--videocua120",
            str(videocua_path),
            "--osworldg",
            str(osworldg_path),
            "--output",
            str(report_path),
            "--dump-predictions",
            str(predictions_path),
        ],
        bundle=bundle,
    )
    assert code == 0
    stdout_report = json.loads(capsys.readouterr().out)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["benchmarks"] == report["gui"]["benchmarks"]
    assert report["model"] == "fake"

    gc73 = report["benchmarks"]["gc73"]
    assert gc73["n"] == 2
    assert gc73["missing_images"] == 1
    assert gc73["row_errors"] == 0
    assert gc73["parse_rate"] == pytest.approx(1.0)
    assert gc73["action_type_acc"] == pytest.approx(1.0)
    assert gc73["bbox_hit"] == pytest.approx(0.5)
    assert gc73["bbox_hit_count"] == 1
    assert gc73["bbox_hit_rate"] == pytest.approx(0.5)
    assert gc73["center24"] == pytest.approx(0.5)
    assert gc73["point_hit_24"] == pytest.approx(0.5)
    assert gc73["px_error_n"] == 2
    assert gc73["median_px_error"] == pytest.approx(math.hypot(20, 20) / 2)
    assert gc73["mean_px_error"] == pytest.approx(math.hypot(20, 20) / 2)

    videocua = report["benchmarks"]["videocua120"]
    assert videocua["n"] == 2
    assert videocua["parse_rate"] == pytest.approx(0.5)
    assert videocua["action_type_acc"] == pytest.approx(0.5)
    assert videocua["bbox_hit"] == pytest.approx(0.5)
    assert videocua["bbox_hit_count"] == 1
    assert videocua["bbox_hit_rate"] == pytest.approx(0.5)
    assert videocua["point_hit_24"] == pytest.approx(0.5)
    assert videocua["median_px_error"] == pytest.approx(0.0)
    assert videocua["px_error_n"] == 1

    osworldg = report["benchmarks"]["osworldg"]
    assert osworldg["n"] == 2
    assert osworldg["parse_rate"] == pytest.approx(1.0)
    assert osworldg["action_type_acc"] == pytest.approx(0.5)
    assert osworldg["bbox_hit"] == pytest.approx(0.5)
    assert osworldg["bbox_hit_count"] == 1
    assert osworldg["bbox_hit_rate"] == pytest.approx(0.5)
    assert osworldg["center24"] == pytest.approx(0.5)
    assert osworldg["point_hit_24"] == pytest.approx(0.5)
    assert osworldg["median_px_error"] == pytest.approx(
        math.hypot(45, 45) / 2
    )

    overall = report["benchmarks_overall"]
    assert overall["n"] == 6
    assert overall["missing_images"] == 1
    assert overall["parse_rate"] == pytest.approx(5 / 6)
    assert overall["action_type_acc"] == pytest.approx(4 / 6)
    assert overall["bbox_hit"] == pytest.approx(0.5)
    assert overall["bbox_hit_count"] == 3
    assert overall["bbox_hit_rate"] == pytest.approx(0.5)
    assert overall["center24"] == pytest.approx(0.5)
    assert overall["point_hit_24"] == pytest.approx(0.5)
    assert overall["px_error_n"] == 5
    assert overall["median_px_error"] == pytest.approx(0.0)
    assert report["overall_gui"]["n"] == 6
    assert report["overall"]["gui"]["n"] == 6
    assert report["missing_images"] == 1
    assert report["row_errors"] == []
    assert stdout_report["benchmarks"]["gc73"]["n"] == 2

    # --max-records is per benchmark set: keep only the first row everywhere.
    # (Not run here; covered by direct helper tests.)

    dumped = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(dumped) == 6
    by_id = {row["id"]: row for row in dumped}
    assert by_id["g1"]["benchmark"] == "gc73"
    assert by_id["g1"]["pred_point"] == [30, 30]
    assert by_id["g1"]["bbox_hit"] is True
    assert by_id["v2"]["parse_ok"] is False
    assert by_id["v2"]["pred_point"] is None
    assert by_id["o2"]["pred_action_type"] == "double_click"
    assert report["v2"]["overall"]["n"] == 0
    assert report["mtp"]["loaded"] is False


def test_gui_cli_custom_benchmark_with_image_root(tmp_path: Path, capsys):
    root = tmp_path / "shared_images"
    _make_image(root / "sub" / "c1.png")
    manifest = tmp_path / "custom_dir" / "custom.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "id": "c1",
                "image": "sub/c1.png",
                "task": "Click custom",
                "screen_size": [101, 101],
                "bbox": [20, 20, 40, 40],
                "target": {
                    "thought": "",
                    "message": "",
                    "action": {"type": "click", "x": 30, "y": 30, "label": "item"},
                },
            }
        ],
    )

    def handler(record):
        assert record["id"] == "c1"
        return _generate_result([_click_norm(300, 300)], raw_confidence=88.0)

    report_path = tmp_path / "custom_report.json"
    main(
        [
            "--model",
            "fake",
            "--benchmark",
            f"custom={manifest}",
            "--image-root",
            str(root),
            "--output",
            str(report_path),
        ],
        bundle=FakeBundle(handler),
    )
    capsys.readouterr()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    custom = report["benchmarks"]["custom"]
    assert custom["n"] == 1
    assert custom["missing_images"] == 0
    assert custom["parse_rate"] == pytest.approx(1.0)
    assert custom["bbox_hit_rate"] == pytest.approx(1.0)
    assert custom["action_type_acc"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Canonical v2 action comparison and geometry metrics


def _canonical_row(
    actions: list[dict],
    *,
    row_id: str,
    domain: str = "d1",
    source_dataset: str = "s1",
    screen_size: tuple[int, int] = (1001, 1001),
    target_kind: str | None = None,
    **extra,
) -> dict:
    kind = target_kind or ("chunk" if len(actions) > 1 else "single")
    target: dict = {"thought": "", "message": ""}
    if kind == "chunk" or len(actions) > 1:
        target["actions"] = actions
    else:
        target["action"] = actions[0]
    row = {
        "id": row_id,
        "task": "do task",
        "image": "unused.png",
        "screen_size": list(screen_size),
        "target_kind": kind,
        "domain": domain,
        "source_dataset": source_dataset,
        "target": target,
    }
    if kind == "chunk":
        row["chunk_len"] = len(actions)
    row.update(extra)
    return row


def _v2_result(actions: list[dict] | None, *, parse_ok: bool = True, raw_confidence: float | None = 80.0):
    return {
        "format": "compact",
        "text": "",
        "token_strings": [],
        "token_ids": [],
        "raw_confidence": raw_confidence,
        "confidence": raw_confidence,
        "parse_ok": parse_ok,
        "parse_error": "" if parse_ok else "bad",
        "actions": list(actions or []),
        "thought": "",
    }


def test_v2_metrics_exact_match_prefix_and_groupings():
    click_a = _click_norm(100, 100)
    click_b = _click_norm(200, 200)
    drag_gold = {"type": "drag", "x": 100, "y": 100, "to_x": 200, "to_y": 200}
    drag_pred = {"type": "drag", "x": 100, "y": 100, "to_x": 250, "to_y": 200}
    click_c = _click_norm(10, 10)

    row_a = _canonical_row([click_a], row_id="a", domain="d1", source_dataset="s1")
    item_a = build_v2_eval_item(row_a, _v2_result([click_a]))
    assert item_a["parse_ok"] is True
    assert item_a["first_action_match"] is True
    assert item_a["full_chunk_match"] is True
    assert item_a["accepted_prefix_len"] == 1

    row_b = _canonical_row(
        [click_b, drag_gold], row_id="b", domain="d1", source_dataset="s2"
    )
    item_b = build_v2_eval_item(row_b, _v2_result([click_b, drag_pred]))
    assert item_b["length_match"] is True
    assert item_b["first_action_match"] is True
    assert item_b["full_chunk_match"] is False
    assert item_b["position_matches"] == [True, False]
    assert item_b["accepted_prefix_len"] == 1
    assert item_b["geometry"]["drag_endpoint_px"] == pytest.approx([25.0])

    row_c = _canonical_row(
        [click_c, click_b, drag_gold],
        row_id="c",
        domain="d2",
        source_dataset="s1",
    )
    item_c = build_v2_eval_item(row_c, _v2_result([click_c]))
    assert item_c["length_match"] is False
    assert item_c["first_action_match"] is True
    assert item_c["full_chunk_match"] is False
    assert item_c["accepted_prefix_len"] == 1

    row_d = _canonical_row(
        [click_c, click_b, drag_gold],
        row_id="d",
        domain="d2",
        source_dataset="s2",
    )
    item_d = build_v2_eval_item(row_d, _v2_result([], parse_ok=False))
    assert item_d["parse_ok"] is False
    assert item_d["accepted_prefix_len"] == 0
    assert item_d["first_action_match"] is False

    items = [item_a, item_b, item_c, item_d]
    overall = aggregate_v2_items(items)
    assert overall["n"] == 4
    assert overall["parse_rate"] == pytest.approx(0.75)
    assert overall["length_match_rate"] == pytest.approx(0.5)
    assert overall["first_action_acc"] == pytest.approx(0.75)
    assert overall["full_chunk_acc"] == pytest.approx(0.25)
    assert overall["accepted_prefix_len"] == pytest.approx(0.75)
    assert overall["accepted_prefix_rate"] == pytest.approx(
        (1.0 + 0.5 + 1 / 3 + 0.0) / 4
    )
    assert overall["per_position_acc"]["1"] == pytest.approx(0.75)
    assert overall["per_position_acc"]["2"] == pytest.approx(0.0)
    assert overall["per_position_acc"]["3"] == pytest.approx(0.0)
    assert overall["per_position_n"] == {"1": 4, "2": 3, "3": 2}
    assert overall["first_action_type_acc"] == pytest.approx(0.75)
    assert overall["aligned_pairs"] == 4
    assert overall["action_type_acc"] == pytest.approx(1.0)
    assert overall["geometry"]["drag_endpoint_px"]["mean"] == pytest.approx(25.0)
    assert overall["geometry"]["drag_endpoint_px"]["median"] == pytest.approx(25.0)
    assert overall["geometry"]["drag_endpoint_px"]["n"] == 1
    assert overall["geometry"]["click_endpoint_px"]["n"] == 3
    assert overall["geometry"]["click_endpoint_px"]["mean"] == pytest.approx(0.0)
    assert overall["geometry"]["box_iou"] == {"mean": None, "median": None, "n": 0}

    metrics = build_v2_metrics(items)
    assert metrics["by_domain"]["d1"]["n"] == 2
    assert metrics["by_domain"]["d1"]["parse_rate"] == pytest.approx(1.0)
    assert metrics["by_domain"]["d1"]["full_chunk_acc"] == pytest.approx(0.5)
    assert metrics["by_domain"]["d2"]["n"] == 2
    assert metrics["by_domain"]["d2"]["parse_rate"] == pytest.approx(0.5)
    assert metrics["by_domain"]["d2"]["first_action_acc"] == pytest.approx(0.5)

    assert metrics["by_source_dataset"]["s1"]["n"] == 2
    assert metrics["by_source_dataset"]["s1"]["parse_rate"] == pytest.approx(1.0)
    assert metrics["by_source_dataset"]["s2"]["n"] == 2
    assert metrics["by_source_dataset"]["s2"]["first_action_acc"] == pytest.approx(0.5)

    assert set(metrics["by_chunk_len"]) >= {"1", "2", "3"}
    assert metrics["by_chunk_len"]["1"]["n"] == 1
    assert metrics["by_chunk_len"]["1"]["parse_rate"] == pytest.approx(1.0)
    assert metrics["by_chunk_len"]["1"]["first_action_acc"] == pytest.approx(1.0)
    assert metrics["by_chunk_len"]["1"]["full_chunk_acc"] == pytest.approx(1.0)
    assert metrics["by_chunk_len"]["2"]["n"] == 1
    assert metrics["by_chunk_len"]["2"]["first_action_acc"] == pytest.approx(1.0)
    assert metrics["by_chunk_len"]["2"]["full_chunk_acc"] == pytest.approx(0.0)
    assert metrics["by_chunk_len"]["3"]["n"] == 2
    assert metrics["by_chunk_len"]["3"]["parse_rate"] == pytest.approx(0.5)
    assert metrics["by_chunk_len"]["3"]["first_action_acc"] == pytest.approx(0.5)
    assert metrics["by_chunk_len"]["3"]["full_chunk_acc"] == pytest.approx(0.0)


def test_v2_geometry_box_circle_line_click_drag_and_trajectory():
    width = height = 1001

    # Box IoU and corner error on norm1000 == pixel coords for 1001x1001.
    gold_box = {"type": "annotate", "shape": "rect", "x": 100, "y": 100, "to_x": 300, "to_y": 300}
    pred_box = {"type": "annotate", "shape": "rect", "x": 200, "y": 100, "to_x": 400, "to_y": 300}
    samples = geometry_metrics_for_pair(pred_box, gold_box, width, height)
    assert samples["box_iou"] == pytest.approx([1 / 3])
    assert samples["box_corner_px"] == pytest.approx([100.0])

    # Circle center and radius error (radius is norm1000 x-units).
    gold_circle = {"type": "annotate", "shape": "circle", "x": 500, "y": 500, "radius": 100}
    pred_circle = {"type": "annotate", "shape": "circle", "x": 510, "y": 500, "radius": 120}
    circle_samples = geometry_metrics_for_pair(pred_circle, gold_circle, width, height)
    assert circle_samples["circle_center_px"] == pytest.approx([10.0])
    assert circle_samples["circle_radius_px"] == pytest.approx([20.0])

    # Line endpoint error averages start/end pixel errors.
    gold_line = {"type": "annotate", "shape": "line", "x": 100, "y": 100, "to_x": 200, "to_y": 200}
    pred_line = {"type": "annotate", "shape": "line", "x": 100, "y": 100, "to_x": 250, "to_y": 200}
    line_samples = geometry_metrics_for_pair(pred_line, gold_line, width, height)
    assert line_samples["line_endpoint_px"] == pytest.approx([25.0])

    # Click/pointer endpoint error.
    click_samples = geometry_metrics_for_pair(
        {"type": "click", "x": 110, "y": 100},
        {"type": "click", "x": 100, "y": 100},
        width,
        height,
    )
    assert click_samples["click_endpoint_px"] == pytest.approx([10.0])

    # Drag start+end endpoint error.
    drag_samples = geometry_metrics_for_pair(
        {"type": "drag", "x": 100, "y": 100, "to_x": 250, "to_y": 200},
        {"type": "drag", "x": 100, "y": 100, "to_x": 200, "to_y": 200},
        width,
        height,
    )
    assert drag_samples["drag_endpoint_px"] == pytest.approx([25.0])

    # Pen trajectory Chamfer distance: A->B nearest-neighbor mean 70.7107.
    gold_pen = {
        "type": "ink",
        "tool": "pen",
        "points": [[100, 100], [200, 200]],
    }
    pred_pen = {
        "type": "ink",
        "tool": "pen",
        "points": [[100, 100], [300, 300]],
    }
    pen_samples = geometry_metrics_for_pair(pred_pen, gold_pen, width, height)
    expected_chamfer = 0.5 * (math.hypot(100, 100) / 2 + math.hypot(100, 100) / 2)
    assert pen_samples["trajectory_px"] == pytest.approx([expected_chamfer])
    reversed_pen = dict(gold_pen, points=gold_pen["points"][::-1])
    reversed_samples = geometry_metrics_for_pair(reversed_pen, gold_pen, width, height)
    assert reversed_samples["trajectory_px"] == pytest.approx([0.0])
    assert reversed_samples["trajectory_endpoint_px"] == pytest.approx(
        [math.dist(*gold_pen["points"])]
    )

    # Polyline annotation uses the same trajectory metric; identical => 0.
    gold_poly = {
        "type": "annotate",
        "shape": "polyline",
        "points": [[100, 100], [200, 200], [300, 200]],
    }
    assert geometry_metrics_for_pair(gold_poly, gold_poly, width, height)[
        "trajectory_px"
    ] == pytest.approx([0.0])

    # Type mismatch is not paired for geometry.
    mismatched = geometry_metrics_for_pair(
        {"type": "move", "x": 110, "y": 100},
        {"type": "click", "x": 100, "y": 100},
        width,
        height,
    )
    assert all(not values for values in mismatched.values())

    # Matching type but different annotation families also skip geometry.
    shape_mismatch = geometry_metrics_for_pair(
        gold_box, gold_circle, width, height
    )
    assert all(not values for values in shape_mismatch.values())

    empty = summarize_geometry({})
    for key in GEOMETRY_KEYS:
        assert empty[key] == {"mean": None, "median": None, "n": 0}
    assert empty["box_corner_px_error"] == {"mean": None, "median": None, "n": 0}


def test_v2_geometry_screen_scaling_non_square():
    # Screen 101x51: norm500 -> x=50, y=25.
    width, height = 101, 51
    samples = geometry_metrics_for_pair(
        {"type": "click", "x": 500, "y": 500},
        {"type": "click", "x": 0, "y": 500},
        width,
        height,
    )
    assert samples["click_endpoint_px"] == pytest.approx([50.0])


def test_extract_gold_actions_and_result_validation():
    row = _canonical_row([_click_norm(100, 100)], row_id="r")
    gold = extract_gold_actions(row)
    assert gold == [{"type": "click", "x": 100, "y": 100, "label": "x"}]

    chunk_row = _canonical_row(
        [_click_norm(100, 100), {"type": "drag", "x": 1, "y": 1, "to_x": 2, "to_y": 2}],
        row_id="chunk",
        target_kind="chunk",
    )
    assert len(extract_gold_actions(chunk_row)) == 2

    invalid_row = {
        "id": "bad",
        "task": "x",
        "image": "x.png",
        "screen_size": [101, 101],
        "target": {"action": {"type": "click", "x": 5000, "y": 1}},
    }
    with pytest.raises(RowError):
        extract_gold_actions(invalid_row)

    normalized = normalize_generate_result(
        _generate_result([_click_norm(100, 100)], parse_ok=True)
    )
    assert normalized["parse_ok"] is True
    assert normalized["actions"] == [{"type": "click", "x": 100, "y": 100, "label": "x"}]

    fallback = normalize_generate_result(
        {
            "format": "compact",
            "text": "click 300 400 conf=77.5",
            "parse_ok": None,
            "actions": None,
        },
        output_format="compact",
    )
    assert fallback["parse_ok"] is True
    assert fallback["actions"][0]["type"] == "click"
    assert fallback["actions"][0]["x"] == 300
    assert fallback["actions"][0]["y"] == 400

    invalid_hidden = normalize_generate_result(
        _generate_result([{"type": "click", "x": 9999, "y": 10}], parse_ok=False)
    )
    assert invalid_hidden["parse_ok"] is False
    assert invalid_hidden["actions"] == []

    empty_ok = normalize_generate_result(_generate_result([], parse_ok=True))
    assert empty_ok["parse_ok"] is False
    assert empty_ok["actions"] == []


def test_resolve_v2_record_resolves_images_and_validates_target(tmp_path: Path):
    images = tmp_path / "data" / "images"
    image_path = _make_image(images / "r1.png")
    manifest = tmp_path / "data" / "eval.jsonl"
    row = _canonical_row([_click_norm(100, 100)], row_id="r1")
    row["image"] = "images/r1.png"
    resolved = resolve_v2_record(
        row, manifest_path=manifest, image_roots=(), dataset_name="data"
    )
    assert Path(resolved["record"]["image"]) == image_path.resolve()
    assert resolved["gold_actions"] == [{"type": "click", "x": 100, "y": 100, "label": "x"}]

    missing = dict(row)
    missing["image"] = "images/nope.png"
    with pytest.raises(MissingImageError):
        resolve_v2_record(missing, manifest_path=manifest)


# ---------------------------------------------------------------------------
# Calibration and per-length routing


def _synthetic_calibration_samples() -> list[CalibrationSample]:
    samples: list[CalibrationSample] = []
    samples.extend(CalibrationSample(60.0, 1, False) for _ in range(10))
    samples.extend(CalibrationSample(90.0, 1, True) for _ in range(10))
    samples.extend(CalibrationSample(50.0, 3, False) for _ in range(10))
    samples.extend(CalibrationSample(80.0, 3, True) for _ in range(10))
    return samples


def test_calibration_detects_shared_task_and_middle_frame(tmp_path):
    from training.eval_omni_v2 import _split_keys

    def keys(row):
        return _split_keys(row, tmp_path / "input.jsonl", [], {})

    frame = tmp_path / "second.png"
    frame.write_bytes(b"shared frame content")
    held_out = keys({"id": "drawing-s0010", "task": "Draw it", "image": str(frame)})
    assert ("task_text", "Draw it") in held_out & keys({"instruction": "Draw  it\nPrevious actions: click"})
    assert ("base_task_id", "drawing") in held_out & keys({"id": "drawing-c0001"})
    assert held_out & keys({"meta": {"obs_images": ["other.png", str(frame)]}})
    assert not held_out & keys({"id": "other-s0010", "task": "Save it"})


def test_fit_export_calibrator_and_report_per_length_metrics(tmp_path: Path):
    samples = _synthetic_calibration_samples()
    path = tmp_path / "length_calibrator.json"
    calibrator = fit_and_export_calibrator(samples, path)
    assert path.is_file()

    raw_json = json.loads(path.read_text(encoding="utf-8"))
    assert raw_json["version"] == 2
    assert raw_json["raw_semantics"] == "joint"
    assert raw_json["counts"] == {"1": 20, "3": 20}
    assert set(raw_json["breakpoints"]) == {"1", "3"}

    loaded = LengthCalibrator.load(path)
    assert loaded == calibrator
    assert loaded.calibrate(90.0, 1) == pytest.approx(1.0)
    assert loaded.calibrate(50.0, 3) == pytest.approx(0.0)

    report = build_calibration_report(
        samples,
        calibrator,
        target_per_step=0.90,
        calibrator_path=str(path),
        calibrator_saved=True,
        calibrator_fitted=True,
    )
    assert report["raw_semantics"] == "joint"
    assert report["target_per_step"] == pytest.approx(0.90)
    assert report["samples_count"] == 40
    assert report["samples_by_n_actions"]["1"] == 20
    assert report["samples_by_n_actions"]["2"] == 0
    assert report["samples_by_n_actions"]["3"] == 20
    assert report["calibrator_path"] == str(path)
    assert report["calibrator_saved"] is True
    assert report["calibrator_fitted"] is True

    per_length = report["per_length"]
    assert set(per_length) == {"1", "2", "3"}
    assert per_length["1"]["n"] == 20
    assert per_length["1"]["brier"] == pytest.approx(per_length["1"]["mean_brier"])
    assert per_length["1"]["calibrated_brier"] is not None
    assert per_length["1"]["ece"] is not None
    assert per_length["1"]["raw_ece"] is not None
    assert per_length["1"]["mean_success"] == pytest.approx(0.5)
    assert per_length["1"]["mean_raw"] == pytest.approx(75.0)
    assert per_length["1"]["calibrated_brier"] < per_length["1"]["mean_brier"]
    assert per_length["2"] == {
        "n": 0,
        "mean_brier": None,
        "brier": None,
        "calibrated_brier": None,
        "mean_raw": None,
        "mean_success": None,
        "ece": None,
        "raw_ece": None,
    }
    assert per_length["3"]["n"] == 20
    assert per_length["3"]["calibrated_brier"] < per_length["3"]["mean_brier"]

    # Independent per-length thresholds under joint semantics.
    thresholds = report["thresholds_raw"]
    assert set(thresholds) == {"1", "2", "3"}
    assert thresholds["1"] == pytest.approx(87.0, abs=1e-3)
    assert thresholds["2"] == pytest.approx(84.3, abs=1e-3)
    assert thresholds["3"] == pytest.approx(71.87, abs=1e-3)
    assert len({round(value, 4) for value in thresholds.values()}) == 3
    assert report["target_joint_by_length"] == pytest.approx(
        {"1": 0.9, "2": 0.81, "3": 0.729}
    )
    assert report["calibrated_joint_at_threshold"]["1"] >= 0.9 - 1e-6
    assert report["calibrated_joint_at_threshold"]["3"] >= 0.729 - 1e-6

    routing = report["routing_simulation"]
    assert set(routing) == {"1", "2", "3"}
    for length in ("1", "2", "3"):
        assert routing[length]["threshold_raw"] == thresholds[length]
        assert routing[length]["routed_l1"] + routing[length]["routed_l2"] == routing[length]["n"]
    assert routing["1"]["routed_l1"] == 10
    assert routing["1"]["routed_l2"] == 10
    assert routing["1"]["l1_success_rate"] == pytest.approx(1.0)
    assert routing["1"]["l2_success_rate"] == pytest.approx(0.0)
    assert routing["3"]["routed_l1"] == 10
    assert routing["3"]["routed_l2"] == 10
    assert routing["3"]["l1_success_rate"] == pytest.approx(1.0)
    assert routing["3"]["l2_success_rate"] == pytest.approx(0.0)
    assert routing["2"]["n"] == 0
    assert routing["2"]["routed_l1"] == 0
    assert routing["2"]["routed_l2"] == 0
    assert routing["2"]["l1_success_rate"] is None


def test_calibration_report_default_thresholds_and_empty_samples(tmp_path: Path):
    report = build_calibration_report([])
    assert report["samples_count"] == 0
    assert set(report["per_length"]) == {"1", "2", "3"}
    assert all(report["per_length"][key]["n"] == 0 for key in ("1", "2", "3"))
    assert all(report["per_length"][key]["mean_brier"] is None for key in ("1", "2", "3"))
    assert report["thresholds_raw"]["1"] == pytest.approx(90.0, abs=1e-6)
    assert report["thresholds_raw"]["2"] == pytest.approx(81.0, abs=1e-6)
    assert report["thresholds_raw"]["3"] == pytest.approx(72.9, abs=1e-6)
    assert report["routing_simulation"]["1"]["n"] == 0
    assert report["routing_simulation"]["1"]["l1_success_rate"] is None


def test_precomputed_calibration_sample_and_explicit_success_parsing():
    sample, meta = precomputed_calibration_sample(
        {"raw_confidence": 80.0, "n_actions": 3, "rollout_success": 1}
    )
    assert sample == CalibrationSample(80.0, 3, True)
    assert meta["success_source"] == "explicit:rollout_success"

    sample2, _ = precomputed_calibration_sample(
        {"confidence": 20.0, "n_actions": 1, "success": False}
    )
    assert sample2 == CalibrationSample(20.0, 1, False)

    sample3, meta3 = precomputed_calibration_sample(
        {"raw_confidence": None, "n_actions": 2, "verifier_success": True}
    )
    assert sample3.raw_confidence == 50.0
    assert meta3["raw_confidence_fallback"] is True
    with pytest.raises(RowError, match="proxy score"):
        precomputed_calibration_sample(
            {"confidence": 99, "n_actions": 1, "success": True, "meta": {"fit_score": 0.99}}
        )
    with pytest.raises(RowError, match="finite number"):
        precomputed_calibration_sample({"raw_confidence": 101, "n_actions": 1, "success": True})

    with pytest.raises(RowError):
        precomputed_calibration_sample({"raw_confidence": 50, "n_actions": 1})
    with pytest.raises(RowError):
        precomputed_calibration_sample(
            {"raw_confidence": 50, "n_actions": 0, "success": True}
        )

    assert extract_explicit_success({"rollout_success": 0}) == (False, "rollout_success")
    assert extract_explicit_success({"verifier_success": "true"}) == (
        True,
        "verifier_success",
    )
    assert extract_explicit_success({"success": 1}) == (True, "success")
    assert extract_explicit_success({"success": None}) == (None, None)
    assert extract_explicit_success({}) == (None, None)


def test_calibration_sample_from_v2_item_defaults_and_n_actions_fallback():
    row = _canonical_row([_click_norm(100, 100)], row_id="r")
    item = build_v2_eval_item(
        row, _v2_result([_click_norm(100, 100)], raw_confidence=70.0)
    )
    from training.eval_omni_v2 import calibration_sample_from_item

    sample, meta = calibration_sample_from_item(item, row)
    assert sample == CalibrationSample(70.0, 1, True)
    assert meta["n_actions_source"] == "response_len"
    assert meta["success_source"] == "exact_match_full_response"
    extra = build_v2_eval_item(
        row, _v2_result([_click_norm(100, 100)] * 3, raw_confidence=90.0)
    )
    assert extra["first_action_match"] and not extra["full_chunk_match"]
    assert calibration_sample_from_item(extra, row)[0] == CalibrationSample(90.0, 3, False)

    # Parse failure falls back to gold chunk length and raw confidence 50.
    chunk_row = _canonical_row(
        [_click_norm(100, 100), _click_norm(200, 200)],
        row_id="c",
        target_kind="chunk",
    )
    failed_item = build_v2_eval_item(chunk_row, _v2_result([], parse_ok=False, raw_confidence=None))
    failed_sample, failed_meta = calibration_sample_from_item(failed_item, chunk_row)
    assert failed_sample.n_actions == 2
    assert failed_sample.raw_confidence == 50.0
    assert failed_sample.success is False
    assert failed_meta["n_actions_source"] == "gold_chunk_len"
    assert failed_meta["raw_confidence_fallback"] is True
    assert failed_meta["success_source"] == "exact_match_full_response"

    # Explicit label overrides exact-match default for chunk rows.
    labeled_row = dict(chunk_row)
    labeled_row["rollout_success"] = True
    labeled_item = build_v2_eval_item(
        labeled_row, _v2_result([_click_norm(100, 100)], raw_confidence=55.0)
    )
    labeled_sample, labeled_meta = calibration_sample_from_item(labeled_item, labeled_row)
    assert labeled_sample == CalibrationSample(55.0, 1, True)
    assert labeled_sample.n_actions == 1  # parsed response length wins in 1..3
    assert labeled_meta["n_actions_source"] == "response_len"
    assert labeled_meta["success_source"] == "explicit:rollout_success"


def _write_rollouts(tmp_path: Path, lengths=(1, 3)) -> Path:
    return _write_jsonl(tmp_path / "rollouts.jsonl", [
        {"n_actions": n, "raw_confidence": score, "success": success}
        for n in lengths
        for score, success in ((65 - 5 * n, False), (95 - 5 * n, True))
    ])


@pytest.mark.parametrize("overlap", ["missing", "manifest", "id", "frame", "invalid"])
def test_fit_rejects_missing_or_overlapping_holdout(tmp_path: Path, capsys, overlap):
    image = _make_image(tmp_path / "eval.png")
    row = _canonical_row([_click_norm(100, 100)], row_id="held-out")
    row["image"] = str(image)
    manifest = _write_jsonl(tmp_path / "eval.jsonl", [row])
    target = tmp_path / "table.json"
    args = ["--model", "fake", "--eval-domains", str(manifest), "--calibrator-out", str(target),
            "--output", str(tmp_path / "report.json")]
    if overlap != "missing":
        cal = {"success": True, "n_actions": 1, "raw_confidence": 82.0}
        if overlap == "id":
            cal["id"] = row["id"]
        if overlap == "frame":
            duplicate = tmp_path / "copy.png"
            duplicate.write_bytes(image.read_bytes())
            cal["prev_image"] = str(duplicate)
        if overlap == "invalid":
            del cal["raw_confidence"]
        path = manifest if overlap == "manifest" else _write_jsonl(tmp_path / "cal.jsonl", [cal])
        args.extend(["--calibration-data", str(path)])
    bundle = FakeBundle(lambda _: _generate_result([_click_norm(100, 100)], raw_confidence=99))
    assert main(args, bundle=bundle) == 2
    assert not target.exists()
    assert "calibration" in capsys.readouterr().err


def test_generated_calibration_ignores_exact_match_and_missing_scores(tmp_path: Path, capsys):
    rows = []
    for i in range(3):
        row = _canonical_row([_click_norm(100, 100)], row_id=f"cal-{i}")
        row["image"] = str(_make_image(tmp_path / f"{i}.png"))
        if i != 0:
            row["verifier_success"] = False
        rows.append(row)
    manifest = _write_jsonl(tmp_path / "generated.jsonl", rows)
    output = tmp_path / "report.json"
    bundle = FakeBundle(lambda row: _generate_result(
        [_click_norm(100, 100)], raw_confidence=None if row["id"] == "cal-1" else 92
    ))
    assert main(["--model", "fake", "--calibration-data", str(manifest),
                 "--fit-calibrator", "--output", str(output)], bundle=bundle) == 0
    capsys.readouterr()
    report = json.loads(output.read_text(encoding="utf-8"))["calibration"]
    assert report["fit_samples_count"] == 1 and report["fit_excluded_count"] == 2
    assert report["samples_count"] == 0
    assert LengthCalibrator.load(report["calibrator_path"]).calibrate(92, 1) == 0


def test_cli_v2_eval_fit_calibrator_and_mtp_none(tmp_path: Path, capsys):
    eval_dir = tmp_path / "v2eval"
    images = eval_dir / "images"
    for idx in range(1, 6):
        _make_image(images / f"r{idx}.png")
    rows = []
    specs = [
        ("r1", [_click_norm(300, 300)], "single", "dom_a", "ds1", 66.0, False),
        ("r2", [_click_norm(300, 300)], "single", "dom_a", "ds2", 97.0, True),
        (
            "r3",
            [_click_norm(100, 100), _click_norm(200, 200), _click_norm(300, 300)],
            "chunk",
            "dom_b",
            "ds1",
            50.0,
            False,
        ),
        (
            "r4",
            [_click_norm(100, 100), _click_norm(200, 200), _click_norm(300, 300)],
            "chunk",
            "dom_b",
            "ds2",
            80.0,
            True,
        ),
        ("r5", [_click_norm(300, 300)], "single", "dom_a", "ds1", None, None),
    ]
    for idx, (rid, actions, kind, domain, source, _raw, _succ) in enumerate(specs, start=1):
        row = _canonical_row(
            actions,
            row_id=rid,
            domain=domain,
            source_dataset=source,
            screen_size=(101, 101),
            target_kind=kind,
        )
        row["image"] = f"images/r{idx}.png"
        if kind == "chunk":
            row["chunk_len"] = len(actions)
        spec = specs[idx - 1]
        if spec[6] is not None:
            row["rollout_success"] = spec[6]
        rows.append(row)
    eval_path = _write_jsonl(eval_dir / "eval.jsonl", rows)

    by_id = {rid: (actions, raw, success) for rid, actions, _kind, _d, _s, raw, success in specs}

    def handler(record):
        rid = record["id"]
        if rid == "r5":
            return _generate_result([], parse_ok=False, raw_confidence=None, parse_error="bad")
        actions, raw, _success = by_id[rid]
        return _generate_result(actions, raw_confidence=raw)

    bundle = FakeBundle(handler)
    report_path = tmp_path / "v2_report.json"
    calibrator_path = tmp_path / "cal.json"
    predictions_path = tmp_path / "v2_predictions.jsonl"
    code = main(
        [
            "--model",
            "fake",
            "--eval-domains",
            str(eval_dir),
            "--calibration-jsonl",
            str(_write_rollouts(tmp_path)),
            "--fit-calibrator",
            str(calibrator_path),
            "--output",
            str(report_path),
            "--dump-predictions",
            str(predictions_path),
        ],
        bundle=bundle,
    )
    assert code == 0
    stdout_report = json.loads(capsys.readouterr().out)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert stdout_report["v2"]["overall"]["n"] == 5
    assert eval_path.is_file()
    v2 = report["v2"]
    assert v2["overall"]["n"] == 5
    assert v2["overall"]["parse_rate"] == pytest.approx(0.8)
    assert v2["overall"]["length_match_rate"] == pytest.approx(0.8)
    assert v2["overall"]["first_action_acc"] == pytest.approx(0.8)
    assert v2["overall"]["full_chunk_acc"] == pytest.approx(0.8)
    assert v2["overall"]["accepted_prefix_len"] == pytest.approx(8 / 5)
    assert v2["overall"]["per_position_acc"]["1"] == pytest.approx(0.8)
    assert v2["overall"]["per_position_acc"]["2"] == pytest.approx(1.0)
    assert v2["overall"]["per_position_acc"]["3"] == pytest.approx(1.0)
    assert v2["overall"]["first_action_type_acc"] == pytest.approx(0.8)
    assert v2["overall"]["action_type_acc"] == pytest.approx(1.0)
    assert v2["overall"]["aligned_pairs"] == 8

    geometry = v2["overall"]["geometry"]
    assert report["geometry"] == geometry
    for key in GEOMETRY_KEYS:
        assert key in geometry
        assert {"mean", "median", "n"} <= set(geometry[key])
    assert geometry["click_endpoint_px"]["n"] == 8
    assert geometry["click_endpoint_px"]["mean"] == pytest.approx(0.0)
    assert geometry["box_iou"] == {"mean": None, "median": None, "n": 0}

    assert v2["by_domain"]["dom_a"]["n"] == 3
    assert v2["by_domain"]["dom_b"]["n"] == 2
    assert v2["by_source_dataset"]["ds1"]["n"] == 3
    assert v2["by_source_dataset"]["ds2"]["n"] == 2
    assert v2["by_chunk_len"]["1"]["n"] == 3
    assert v2["by_chunk_len"]["2"]["n"] == 0
    assert v2["by_chunk_len"]["3"]["n"] == 2
    assert v2["by_chunk_len"]["3"]["full_chunk_acc"] == pytest.approx(1.0)
    assert report["eval_domains"] == v2
    assert report["v2_overall"] == v2["overall"]
    assert report["overall"]["v2"]["n"] == 5
    assert report["mtp"]["loaded"] is False

    # Calibration file is pure calibrator JSON loadable by LengthCalibrator.
    assert calibrator_path.is_file()
    raw_cal = json.loads(calibrator_path.read_text(encoding="utf-8"))
    assert raw_cal["version"] == 2
    assert raw_cal["raw_semantics"] == "joint"
    loaded = LengthCalibrator.load(calibrator_path)
    assert set(loaded.tables) == {1, 3}

    calibration = report["calibration"]
    assert calibration["raw_semantics"] == "joint"
    assert calibration["samples_count"] == 5
    assert "complete response" in calibration["success_semantics"]
    assert calibration["fit_samples_count"] == 4
    assert calibration["fit_samples_by_source"] == {"calibration:rollouts.jsonl": 4}
    assert calibration["samples_by_source"] == {"eval:v2eval": 5}
    assert calibration["calibrator_path"] == str(calibrator_path)
    assert calibration["calibrator_saved"] is True
    assert calibration["calibrator_fitted"] is True
    assert calibration["n_actions_source_counts"] == {
        "gold_chunk_len": 1,
        "response_len": 4,
    }
    assert calibration["success_source_counts"] == {
        "exact_match_full_response": 1,
        "explicit:rollout_success": 4,
    }
    assert calibration["raw_confidence_fallback_count"] == 1
    assert calibration["per_length"]["1"]["n"] == 3
    assert calibration["per_length"]["2"]["n"] == 0
    assert calibration["per_length"]["3"]["n"] == 2
    thresholds = calibration["thresholds_raw"]
    assert thresholds["1"] == pytest.approx(87.0, abs=1e-3)
    assert thresholds["2"] == pytest.approx(84.3, abs=1e-3)
    assert thresholds["3"] == pytest.approx(71.87, abs=1e-3)
    assert len({round(v, 4) for v in thresholds.values()}) == 3
    routing = calibration["routing_simulation"]
    assert routing["1"]["routed_l1"] == 1
    assert routing["1"]["routed_l2"] == 2
    assert routing["1"]["l1_success_rate"] == pytest.approx(1.0)
    assert routing["1"]["l2_success_rate"] == pytest.approx(0.0)
    assert routing["3"]["routed_l1"] == 1
    assert routing["3"]["routed_l2"] == 1
    assert routing["3"]["l1_success_rate"] == pytest.approx(1.0)
    assert routing["3"]["l2_success_rate"] == pytest.approx(0.0)
    assert routing["2"]["l1_success_rate"] is None

    dumped = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(dumped) == 5
    assert {row["kind"] for row in dumped} == {"v2"}


def test_cli_precomputed_calibration_data_without_generation(tmp_path: Path, capsys):
    cal_file = _write_jsonl(
        tmp_path / "precomputed.jsonl",
        [
            {"raw_confidence": 60, "n_actions": 1, "success": False},
            {"raw_confidence": 90, "n_actions": 1, "success": True},
            {"raw_confidence": 50, "n_actions": 3, "success": False},
            {"raw_confidence": 80, "n_actions": 3, "success": True},
            {"raw_confidence": None, "n_actions": 2, "success": True},
            {"raw_confidence": 50, "success": False},
        ],
    )
    called: list[dict] = []

    def handler(record):
        called.append(record)
        raise AssertionError("precomputed calibration rows must not call generate")

    report_path = tmp_path / "report.json"
    calibrator_path = tmp_path / "cal_pre.json"
    main(
        [
            "--model",
            "fake",
            "--calibration-jsonl",
            str(cal_file),
            "--fit-calibrator",
            str(calibrator_path),
            "--output",
            str(report_path),
        ],
        bundle=FakeBundle(handler),
    )
    capsys.readouterr()
    assert called == []
    report = json.loads(report_path.read_text(encoding="utf-8"))
    calibration = report["calibration"]
    assert calibration["fit_samples_count"] == 4
    assert calibration["fit_samples_by_source"] == {"calibration:precomputed.jsonl": 4}
    assert calibration["fit_excluded_count"] == 2
    assert calibration["samples_count"] == 0
    assert calibration["samples_by_source"] == {}
    assert calibration["per_length"]["1"]["n"] == 0
    assert calibration["per_length"]["3"]["n"] == 0
    assert calibrator_path.is_file()
    assert set(LengthCalibrator.load(calibrator_path).tables) == {1, 3}
    assert report["v2"]["overall"]["n"] == 0


# ---------------------------------------------------------------------------
# MTP acceptance synthetic unit test


def test_mtp_layer_acceptance_top1_top3_counts():
    torch = pytest.importorskip("torch")
    labels = torch.tensor([[-100, -100, 1, 2, 3, 4, -100, 0]], dtype=torch.long)
    # Depth 1 logits cover 6 aligned positions (T - 1 - 1 = 6).
    logits = torch.full((1, 6, 5), -10.0)
    logits[0, 0, 1] = 10.0  # target 1 -> top1
    logits[0, 1, 0] = 10.0
    logits[0, 1, 2] = 9.0  # target 2 -> top2 (top3)
    logits[0, 2, 0] = 10.0
    logits[0, 2, 1] = 9.0
    logits[0, 2, 3] = 8.0  # target 3 -> top3
    logits[0, 3, 0] = 10.0
    logits[0, 3, 1] = 9.0
    logits[0, 3, 2] = 8.0
    logits[0, 3, 4] = 7.0  # target 4 -> rank 4 (miss)
    logits[0, 5, 0] = 10.0  # target 0 -> top1

    result = mtp_layer_logits_acceptance(logits, labels, depth=1)
    assert result == {"n_positions": 5, "top1_correct": 2, "top3_correct": 4}

    # Depth 2: valid_len = T - 2 - 1 = 5; targets labels[:, 3:8] = [2,3,4,-100,0].
    depth2_logits = torch.full((1, 5, 5), -1.0)
    depth2_logits[0, 0, 2] = 5.0
    depth2_logits[0, 1, 0] = 5.0
    depth2_logits[0, 1, 3] = 4.0
    depth2_logits[0, 2, 4] = 5.0
    depth2_logits[0, 4, 0] = 5.0
    result2 = mtp_layer_logits_acceptance(depth2_logits, labels, depth=2)
    assert result2 == {"n_positions": 4, "top1_correct": 3, "top3_correct": 4}

    # No supervised positions.
    empty_labels = torch.full((1, 8), -100, dtype=torch.long)
    empty = mtp_layer_logits_acceptance(logits, empty_labels, depth=1)
    assert empty == {"n_positions": 0, "top1_correct": 0, "top3_correct": 0}


def test_resolve_output_format_infers_from_checkpoint_meta(tmp_path: Path):
    from training.eval_omni_v2 import resolve_output_format

    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "model_meta.json").write_text(
        json.dumps({"output_format": "action_tokens"}), encoding="utf-8"
    )
    args = SimpleNamespace(output_format=None, checkpoint=str(checkpoint), model="mock-tiny")
    assert resolve_output_format(args) == "action_tokens"
    explicit = SimpleNamespace(
        output_format="compact", checkpoint=str(checkpoint), model="mock-tiny"
    )
    assert resolve_output_format(explicit) == "compact"
    default = SimpleNamespace(output_format=None, checkpoint=None, model="mock-tiny")
    assert resolve_output_format(default) == "compact"


# ---------------------------------------------------------------------------
# End-to-end test with the mock-tiny trainer bundle + MTP checkpoint


def _run_trainer_stage(args: list[str], capsys, label: str) -> None:
    from training import train_omni_v2 as trainer

    code = trainer.main(args)
    captured = capsys.readouterr()
    assert code == 0, f"{label} failed: {captured.out}\n{captured.err}"


def test_mock_tiny_bundle_end_to_end_with_mtp_and_calibrator(tmp_path: Path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    trainer = pytest.importorskip("training.train_omni_v2")
    assert hasattr(trainer, "load_v2_bundle")

    # Tiny training/eval image and canonical training row.
    train_dir = tmp_path / "train_data"
    train_dir.mkdir()
    _make_image(train_dir / "screen.png", (32, 32))
    train_row = {
        "id": "train-1",
        "task": "Click the button",
        "image": str(train_dir / "screen.png"),
        "screen_size": [32, 32],
        "target_kind": "single",
        "domain": "fixture",
        "source_dataset": "fixture",
        "target": {
            "thought": "",
            "message": "",
            "action": {"type": "click", "x": 300, "y": 400, "label": "button"},
        },
        "confidence": 80.0,
    }
    train_jsonl = _write_jsonl(train_dir / "train.jsonl", [train_row])

    sft_dir = tmp_path / "ckpt" / "sft"
    _run_trainer_stage(
        [
            "--data",
            str(train_jsonl),
            "--model",
            "mock-tiny",
            "--output",
            str(sft_dir),
            "--stage",
            "sft",
            "--output-format",
            "compact",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--seed",
            "42",
        ],
        capsys,
        "sft",
    )

    stage_dirs = {"sft": sft_dir}
    for stage in ("mtp1", "mtp2", "mtp3"):
        if stage == "mtp1":
            init_from = stage_dirs["sft"]
        elif stage == "mtp2":
            init_from = stage_dirs["mtp1"]
        else:
            init_from = stage_dirs["mtp2"]
        out_dir = tmp_path / "ckpt" / stage
        _run_trainer_stage(
            [
                "--data",
                str(train_jsonl),
                "--model",
                "mock-tiny",
                "--output",
                str(out_dir),
                "--stage",
                stage,
                "--init-from",
                str(init_from),
                "--output-format",
                "compact",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--epochs",
                "1",
                "--max-steps",
                "1",
                "--seed",
                "42",
            ],
            capsys,
            stage,
        )
        stage_dirs[stage] = out_dir
    checkpoint = stage_dirs["mtp3"]

    # Canonical v2 eval file: images via PIL, alternating rollout_success labels
    # across chunk lengths 1/2/3.
    eval_dir = tmp_path / "v2eval"
    eval_images = eval_dir / "images"
    _make_image(eval_images / "eval.png", (32, 32))
    actions_by_len = {
        1: [{"type": "click", "x": 300, "y": 400, "label": "button"}],
        2: [
            {"type": "click", "x": 100, "y": 200, "label": "a"},
            {"type": "click", "x": 500, "y": 600, "label": "b"},
        ],
        3: [
            {"type": "click", "x": 100, "y": 200, "label": "a"},
            {"type": "click", "x": 300, "y": 400, "label": "b"},
            {"type": "click", "x": 500, "y": 600, "label": "c"},
        ],
    }
    eval_rows = []
    for chunk_len in (1, 2, 3):
        for index, success in enumerate((True, False)):
            actions = actions_by_len[chunk_len]
            target = {"thought": "", "message": ""}
            if chunk_len == 1:
                target["action"] = actions[0]
            else:
                target["actions"] = actions
            eval_rows.append(
                {
                    "id": f"eval-{chunk_len}-{index}",
                    "task": f"Click task {chunk_len}",
                    "image": "images/eval.png",
                    "screen_size": [32, 32],
                    "target_kind": "single" if chunk_len == 1 else "chunk",
                    "chunk_len": chunk_len,
                    "domain": "fixture",
                    "source_dataset": "fixture",
                    "target": target,
                    "confidence": 75.0,
                    "rollout_success": success,
                }
            )
    _write_jsonl(eval_dir / "eval.jsonl", eval_rows)

    report_path = tmp_path / "eval_report.json"
    calibrator_path = tmp_path / "length_calibrator.json"
    code = main(
        [
            "--model",
            "mock-tiny",
            "--checkpoint",
            str(checkpoint),
            "--eval-domains",
            str(eval_dir),
            "--calibration-jsonl",
            str(_write_rollouts(tmp_path, (1, 2, 3))),
            "--fit-calibrator",
            str(calibrator_path),
            "--output",
            str(report_path),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--max-new-tokens",
            "8",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    stdout_report = json.loads(captured.out)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert stdout_report["v2"]["overall"]["n"] == 6
    assert report["output_format"] == "compact"

    v2 = report["v2"]
    overall = v2["overall"]
    assert overall["n"] == 6
    assert 0.0 <= overall["parse_rate"] <= 1.0
    assert "first_action_acc" in overall
    assert "full_chunk_acc" in overall
    assert "per_position_acc" in overall
    assert {"1", "2", "3"} <= set(overall["per_position_acc"])
    assert "accepted_prefix_len" in overall
    assert {"fixture"} <= set(v2["by_domain"])
    assert {"fixture"} <= set(v2["by_source_dataset"])
    assert {"1", "2", "3"} <= set(v2["by_chunk_len"])
    assert v2["by_chunk_len"]["3"]["n"] == 2
    for key in GEOMETRY_KEYS:
        assert key in overall["geometry"]
        assert {"mean", "median", "n"} <= set(overall["geometry"][key])
    assert report["geometry"] == overall["geometry"]

    # MTP draft-layer acceptance across all three loaded layers.
    mtp = report["mtp"]
    assert mtp["loaded"] is True
    assert mtp["enabled"] is True
    assert mtp["num_layers"] == 3
    assert mtp["rows_evaluated"] == 6
    assert mtp["rows_skipped"] == 0
    assert len(mtp["layers"]) == 3
    for index, layer in enumerate(mtp["layers"], start=1):
        assert layer["layer"] == index
        assert layer["n_positions"] > 0
        assert 0.0 <= layer["top1"] <= 1.0
        assert 0.0 <= layer["top3"] <= 1.0
        assert layer["top3"] >= layer["top1"] - 1e-12
        assert str(index) in mtp["top1_accept_rate"]
        assert str(index) in mtp["top3_accept_rate"]

    # Pure calibrator JSON written and reloadable; report has per-length routing.
    assert calibrator_path.is_file()
    raw_cal = json.loads(calibrator_path.read_text(encoding="utf-8"))
    assert raw_cal["version"] == 2
    assert raw_cal["raw_semantics"] == "joint"
    loaded_calibrator = LengthCalibrator.load(calibrator_path)
    assert set(loaded_calibrator.tables) == {1, 2, 3}
    calibration = report["calibration"]
    assert calibration["samples_count"] == 6
    assert calibration["samples_by_n_actions"] == {"1": 2, "2": 2, "3": 2}
    assert calibration["calibrator_path"] == str(calibrator_path)
    assert set(calibration["thresholds_raw"]) == {"1", "2", "3"}
    assert calibration["target_joint_by_length"]["3"] == pytest.approx(0.729)
    for length in ("1", "2", "3"):
        assert 0.0 <= calibration["thresholds_raw"][length] <= 100.0
        assert calibration["per_length"][length]["n"] == 2
        assert "mean_brier" in calibration["per_length"][length]
        assert "calibrated_brier" in calibration["per_length"][length]
        routing = calibration["routing_simulation"][length]
        assert routing["n"] == 2
        assert routing["routed_l1"] + routing["routed_l2"] == 2
    assert report["row_errors"] == []


# ---------------------------------------------------------------------------
# TLive loader flag forwarding / report metadata


def test_eval_cli_forwards_tlive_trust_remote_code_and_image_max_pixels(
    tmp_path: Path, monkeypatch
):
    from training import eval_omni_v2 as evaluator
    from training import train_omni_v2 as trainer_mod

    parser = evaluator.build_arg_parser()
    default_args = parser.parse_args(["--model", str(tmp_path / "tlive_model")])
    assert default_args.trust_remote_code is False
    assert default_args.image_max_pixels == 0
    args = parser.parse_args(
        [
            "--model",
            str(tmp_path / "tlive_model"),
            "--trust-remote-code",
            "--image-max-pixels",
            "2048",
            "--dtype",
            "fp16",
        ]
    )
    assert args.trust_remote_code is True
    assert args.image_max_pixels == 2048

    captured: dict = {}

    def fake_load(model_name, **kwargs):
        captured["model"] = model_name
        captured.update(kwargs)
        return FakeBundle(
            lambda record: _generate_result([_click_norm(100, 100)]),
            output_format="compact",
        )

    monkeypatch.setattr(trainer_mod, "load_v2_bundle", fake_load)
    output_format = evaluator.resolve_output_format(args)
    bundle = evaluator._load_bundle_for_args(args, output_format)
    assert bundle is not None
    assert captured["model"] == str(tmp_path / "tlive_model")
    assert captured["trust_remote_code"] is True
    assert captured["image_max_pixels"] == 2048
    assert captured["output_format"] == "compact"
    assert captured["dtype"] == "fp16"


def test_eval_report_records_model_family(tmp_path: Path, capsys):
    cal_file = _write_jsonl(
        tmp_path / "cal.jsonl",
        [
            {"raw_confidence": 90, "n_actions": 1, "success": True},
            {"raw_confidence": 40, "n_actions": 1, "success": False},
        ],
    )
    report_path = tmp_path / "report.json"
    bundle = FakeBundle(
        lambda record: _generate_result([_click_norm(100, 100)]),
        output_format="compact",
    )
    bundle.model_family = "tlive_omni"
    code = main(
        [
            "--model",
            "fake",
            "--calibration-jsonl",
            str(cal_file),
            "--output",
            str(report_path),
        ],
        bundle=bundle,
    )
    assert code == 0
    capsys.readouterr()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["model_family"] == "tlive_omni"


def test_osworldg_polygon_normalization_and_point_in_polygon_hit(tmp_path: Path):
    images = tmp_path / "bench" / "images"
    image_path = _make_image(images / "poly.png", (101, 101))
    manifest = tmp_path / "bench" / "osworldg100.jsonl"
    row = {
        "id": "poly-triangle",
        "image": "images/poly.png",
        "prompt": "Click inside the triangle",
        "instruction": "Click inside the triangle",
        "image_size": [101, 101],
        "box_type": "polygon",
        "box_coordinates": [10, 10, 90, 10, 10, 90],
        "GUI_types": ["Button"],
    }
    normalized = normalize_gui_row(
        row, manifest_path=manifest, benchmark="osworldg", index=0
    )
    meta = normalized["meta"]
    assert Path(normalized["record"]["image"]) == image_path.resolve()
    assert meta["bbox"] == pytest.approx([10.0, 10.0, 90.0, 90.0])
    assert meta["polygon"] == [[10.0, 10.0], [90.0, 10.0], [10.0, 90.0]]
    assert meta["has_polygon"] is True
    # Pixel (30, 30) is inside the triangle; pixel (80, 80) is inside the bbox
    # but outside the triangle and must not count as a polygon hit.
    inside = evaluate_gui_prediction(meta, _generate_result([_click_norm(303, 303)]))
    outside = evaluate_gui_prediction(meta, _generate_result([_click_norm(808, 808)]))
    assert inside["bbox_hit"] is True
    assert outside["bbox_hit"] is False
    with pytest.raises(RowError):
        normalize_gui_row(
            {
                **row,
                "box_coordinates": [1, 2, 3, 4, 5],
            },
            manifest_path=manifest,
            benchmark="osworldg",
        )
