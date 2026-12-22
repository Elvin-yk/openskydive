"""Tests for the protocol-v2 multi-source data mixer (stage 3)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.action_codec_v2 import decode_chunk_v2  # noqa: E402
from openskydive.compact_v2 import parse_compact_plans_v2  # noqa: E402
from openskydive.protocol.actions_v3 import (  # noqa: E402
    CANONICAL_ACTION_TYPES,
    validate_v3_action,
)
from training import v2_data_mixer as mixer  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_image(
    path: Path,
    size: tuple[int, int] = (101, 51),
    color: tuple[int, int, int] = (10, 20, 30),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _unrelated_frozen(tmp_path: Path) -> Path:
    path = tmp_path / "reserved.json"
    image = _make_image(tmp_path / "reserved.png", size=(19, 23), color=(133, 89, 72))
    path.write_text(json.dumps([{"id": "reserved-external", "task": "Reserved external task", "image": str(image)}]), encoding="utf-8")
    return path


def _run(tmp_path: Path, *args: object) -> int:
    return mixer.main([str(arg) for arg in args])


def _canonical_row_from_payload(
    payload: dict,
    *,
    confidence: float | None,
    instruction: str = "test instruction",
) -> dict:
    actions = payload["actions"]
    target = {
        "thought": "",
        "message": "",
        "action": actions[0],
        "compact": payload["compact"],
        "confidence": confidence,
        "coord_space": "norm1000",
    }
    structured = {
        "instruction": instruction,
        "thought": "",
        "message": "",
        "action": actions[0],
        "compact": payload["compact"],
        "confidence": confidence,
        "coord_space": "norm1000",
    }
    return {
        "id": "test-row",
        "task_id": "test-task",
        "episode_id": None,
        "split": "train",
        "domain": "grounding",
        "source_dataset": "test",
        "source_id": "test-row",
        "task": instruction,
        "instruction": instruction,
        "platform": "Desktop",
        "lang": "en",
        "image": "unused.png",
        "prev_image": None,
        "history": [],
        "screen_size": [100, 100],
        "coord_space": "norm1000",
        "target_kind": "single",
        "chunk_len": 1,
        "chunk_kind": "single",
        "target": target,
        "target_structured": structured,
        "compact_v2": payload["compact_v2"],
        "action_tokens": payload["action_tokens"],
        "confidence": confidence,
        "reward": 1.0,
        "is_positive": True,
        "quality": 1.0 if confidence is None else confidence / 100.0,
        "rlcd_negatives": [],
        "meta": {},
    }


# ---------------------------------------------------------------------------
# Canonical action codec roundtrips (all 40 action types)
# ---------------------------------------------------------------------------


def _action_samples() -> dict[str, dict]:
    return {
        "open_app": {"type": "open_app", "text": "notepad"},
        "click": {"type": "click", "x": 10, "y": 20, "label": "ok", "button": "right", "click_count": 2},
        "double_click": {"type": "double_click", "x": 10, "y": 20, "label": "x"},
        "right_click": {"type": "right_click", "x": 10, "y": 20, "label": "x"},
        "middle_click": {"type": "middle_click", "x": 10, "y": 20, "label": "x"},
        "move": {"type": "move", "x": 10, "y": 20, "speed": 1.5},
        "drag": {"type": "drag", "x": 10, "y": 20, "to_x": 30, "to_y": 40, "label": "file", "button": "left", "speed": 2.0},
        "mouse_down": {"type": "mouse_down", "x": 10, "y": 20, "button": "left"},
        "mouse_up": {"type": "mouse_up", "button": "left"},
        "release": {"type": "release"},
        "scroll": {"type": "scroll", "amount": 3, "axis": "horizontal", "fingers": 2, "x": 10, "y": 20},
        "type": {"type": "type", "text": "hello world", "mode": "keystrokes", "interval_ms": 20},
        "key": {"type": "key", "keys": "ctrl+alt+a", "hold_ms": 20},
        "key_down": {"type": "key_down", "keys": "ctrl+a"},
        "key_up": {"type": "key_up", "keys": "ctrl+a"},
        "wait": {"type": "wait", "duration_ms": 100},
        "annotate": {"type": "annotate", "shape": "rect", "x": 10, "y": 20, "to_x": 30, "to_y": 40, "fill": "#00ff00", "width": 2.5, "text": "hi"},
        "ink": {"type": "ink", "tool": "pen", "points": [[1, 2], [3, 4], [5, 6]], "color": "#ff0000", "width": 3.0, "speed": 100, "id": "abc"},
        "ink_move": {"type": "ink_move", "x": 10, "y": 20, "speed": 50},
        "ink_down": {"type": "ink_down", "x": 10, "y": 20, "tool": "pen", "color": "#ff0000", "width": 2.0, "speed": 100, "id": "abc"},
        "ink_up": {"type": "ink_up", "x": 10, "y": 20, "speed": 50},
        "stroke": {"type": "stroke", "tool": "pen", "color": "#ff0000", "width": 2.0, "size": 12.0, "speed": 100, "id": "abc"},
        "hold": {"type": "hold", "x": 10, "y": 20, "duration_ms": 500, "speed": 100},
        "append": {"type": "append", "points": [[1, 2], [3, 4]], "speed": 100},
        "fill": {"type": "fill", "color": "#ff0000", "id": "abc", "canvas_id": "c1"},
        "canvas": {"type": "canvas", "op": "create", "id": "c1", "title": "My Canvas"},
        "canvas_list": {"type": "canvas_list"},
        "clear": {"type": "clear"},
        "inspect": {"type": "inspect"},
        "review": {"type": "review", "x": 10, "y": 20, "duration_ms": 1000},
        "confirm": {"type": "confirm", "x": 10, "y": 20, "duration_ms": 1000, "label": "yes"},
        "confirm_cancel": {"type": "confirm_cancel"},
        "stop": {"type": "stop"},
        "hangup": {"type": "hangup"},
        "task_activate": {"type": "task_activate", "task_id": 7},
        "task_dismiss": {"type": "task_dismiss", "task_id": 7},
        "task_finish": {"type": "task_finish", "task_id": 7, "text": "done"},
        "ask": {"type": "ask", "text": "which?"},
        "done": {"type": "done", "text": "finished"},
        "noop": {"type": "noop", "text": "nothing"},
    }


def test_all_40_canonical_action_types_compact_and_token_roundtrip():
    samples = _action_samples()
    assert set(samples) == set(CANONICAL_ACTION_TYPES)
    for atype in CANONICAL_ACTION_TYPES:
        action = validate_v3_action(samples[atype])
        for confidence in (None, 87.5):
            payload = mixer.build_compact_and_tokens([action], confidence)
            assert payload["actions"] == [action]
            row = _canonical_row_from_payload(payload, confidence=confidence)
            assert mixer.validate_roundtrips(row) is True
            plans = parse_compact_plans_v2(payload["compact"], 1001, 1001)
            assert len(plans) == 1
            parsed = validate_v3_action(plans[0].action.to_dict())
            assert parsed == action
            if confidence is not None:
                assert plans[0].confidence == confidence
            else:
                assert plans[0].confidence is None
            decoded = decode_chunk_v2(payload["action_tokens"], 1001, 1001)
            assert len(decoded) == 1
            assert validate_v3_action(decoded[0].to_dict()) == action
            # compact_v2 has no conf suffix
            assert "conf=" not in payload["compact_v2"]


def test_compact_json_line_fallback_preserves_unrepresentable_optional_fields():
    actions = [
        {"type": "drag", "x": 10, "y": 20, "to_x": 30, "to_y": 40, "path": [[10, 20], [20, 30], [30, 40]], "label": "file", "button": "left", "speed": 2.0},
        {"type": "scroll", "amount": 3, "axis": "horizontal", "fingers": 2, "x": 10, "y": 20},
        {"type": "canvas", "op": "create", "id": "c1", "title": "My Canvas"},
        {"type": "annotate", "shape": "platter", "x": 10, "y": 20, "to_x": 30, "to_y": 40, "text": "hi"},
        {"type": "annotate", "shape": "polyline", "points": [[1, 2], [3, 4]], "text": "hi"},
    ]
    for raw in actions:
        action = validate_v3_action(raw)
        payload = mixer.build_compact_and_tokens([action], 90.0)
        assert payload["actions"] == [action]
        assert "json" in payload["formats"]
        row = _canonical_row_from_payload(payload, confidence=90.0)
        assert mixer.validate_roundtrips(row) is True
        plans = parse_compact_plans_v2(payload["compact_v2"], 1001, 1001)
        assert validate_v3_action(plans[0].action.to_dict()) == action
        assert plans[0].confidence is None


def test_validate_roundtrips_rejects_invalid_cases():
    action = validate_v3_action({"type": "click", "x": 10, "y": 20})
    payload = mixer.build_compact_and_tokens([action], 80.0)
    row = _canonical_row_from_payload(payload, confidence=80.0)
    assert mixer.validate_roundtrips(row) is True
    row_bad = json.loads(json.dumps(row))
    row_bad["target"]["compact"] = row_bad["target"]["compact"].replace("conf=80", "conf=70")
    with pytest.raises(ValueError):
        mixer.validate_roundtrips(row_bad)
    row_bad = json.loads(json.dumps(row))
    row_bad["action_tokens"] = ["<|chunk_bos|>", "<|act_done|>", "<|empty|>", "<|chunk_eos|>"]
    with pytest.raises(ValueError):
        mixer.validate_roundtrips(row_bad)
    with pytest.raises(Exception):
        mixer.canonical_action_to_action({"type": "click", "x": 1001, "y": 0})


# ---------------------------------------------------------------------------
# Legacy pixel conversion and filtering
# ---------------------------------------------------------------------------


def _legacy_pixel_record(
    *,
    rid: str,
    image: str,
    task: str,
    action: dict | None,
    screen_size=(101, 51),
    **extra,
) -> dict:
    row = {
        "id": rid,
        "task_id": f"task-{rid}",
        "split": "train",
        "domain": "grounding",
        "platform": "Desktop",
        "lang": "en",
        "task": task,
        "instruction": task,
        "image": image,
        "history": [],
        "screen_size": list(screen_size),
        "target_kind": "single",
        "target": {"thought": "", "message": "", "action": action},
    }
    row.update(extra)
    return row


def test_legacy_pixel_conversion_diverse_actions(tmp_path):
    dataset = tmp_path / "legacy"
    rows = []
    specs = [
        ("click", {"type": "click", "x": 10, "y": 20, "label": "OK"}),
        ("drag", {"type": "drag", "x": 10, "y": 5, "to_x": 90, "to_y": 45, "label": "file"}),
        ("move-rel", {"type": "move", "dx": 10, "dy": -5}),
        ("circle", {"type": "annotate", "shape": "circle", "x": 50, "y": 25, "radius": 10}),
        ("rect", {"type": "annotate", "shape": "rect", "x": 10, "y": 5, "to_x": 90, "to_y": 45, "text": "box"}),
        ("ink", {"type": "ink", "tool": "pen", "points": [[10, 5], [20, 15]], "color": "#ff0000"}),
        ("scroll", {"type": "scroll", "amount": 3, "x": 10, "y": 20}),
        ("key", {"type": "key", "keys": "Ctrl+C"}),
        ("type", {"type": "type", "text": "hello"}),
        ("wait", {"type": "wait", "duration_ms": 250}),
        ("done", {"type": "done", "text": "finished"}),
        ("right_click", {"type": "right_click", "x": 10, "y": 20, "label": "menu"}),
    ]
    for index, (name, action) in enumerate(specs):
        _make_image(dataset / f"img{index}.png", size=(101, 51), color=(index, 20, 40))
        rows.append(
            _legacy_pixel_record(
                rid=f"legacy-{index}",
                image=f"img{index}.png",
                task=f"Do action {name}",
                action=action,
            )
        )
    legacy_file = _write_jsonl(dataset / "legacy.jsonl", rows)
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out"
    assert _run(tmp_path, "--legacy-dataset", legacy_file, "--frozen-eval", frozen, "--out", out) == 0
    out_rows = _read_jsonl(out / "train.jsonl")
    singles = [row for row in out_rows if row["target_kind"] == "single"]
    chunks = [row for row in out_rows if row["target_kind"] == "chunk"]
    assert len(singles) == len(specs)
    # The one-step terminal done row also emits a short_terminal chunk.
    assert len(chunks) == 1
    assert chunks[0]["chunk_len"] == 1
    assert chunks[0]["chunk_kind"] == "short_terminal"
    assert chunks[0]["target"]["actions"][0]["type"] == "done"
    assert mixer.validate_roundtrips(chunks[0]) is True
    by_source = {row["source_id"]: row for row in singles}
    expected = {
        "legacy-0": {"type": "click", "x": 100, "y": 400, "label": "OK"},
        "legacy-1": {"type": "drag", "x": 100, "y": 100, "to_x": 900, "to_y": 900, "label": "file"},
        "legacy-2": {"type": "move", "dx": 100, "dy": -100},
        "legacy-3": {"type": "annotate", "shape": "circle", "x": 500, "y": 500, "radius": 100},
        "legacy-4": {"type": "annotate", "shape": "rect", "x": 100, "y": 100, "to_x": 900, "to_y": 900, "text": "box"},
        "legacy-5": {"type": "ink", "tool": "pen", "points": [[100, 100], [200, 300]], "color": "#ff0000"},
        "legacy-6": {"type": "scroll", "amount": 3, "x": 100, "y": 400},
        "legacy-7": {"type": "key", "keys": "ctrl+c"},
        "legacy-8": {"type": "type", "text": "hello"},
        "legacy-9": {"type": "wait", "duration_ms": 250},
        "legacy-10": {"type": "done", "text": "finished"},
        "legacy-11": {"type": "right_click", "x": 100, "y": 400, "label": "menu"},
    }
    for source_id, expected_action in expected.items():
        row = by_source[source_id]
        assert row["target"]["action"] == expected_action
        assert row["target_structured"]["action"] == expected_action
        assert row["coord_space"] == "norm1000"
        assert row["target_kind"] == "single"
        assert row["chunk_len"] == 1
        assert row["chunk_kind"] == "single"
        assert row["screen_size"] == [101, 51]
        assert row["target"]["confidence"] is None
        assert "conf=" not in row["target"]["compact"]
        assert Path(row["image"]).is_file()
        assert Path(row["image"]).is_absolute()
        assert row["confidence"] is None
        assert row["quality"] == 1.0
        assert row["reward"] == 1.0
        assert row["is_positive"] is True
        assert isinstance(row["rlcd_negatives"], list)
        assert mixer.validate_roundtrips(row) is True
        decoded = decode_chunk_v2(row["action_tokens"], 1001, 1001)
        assert [validate_v3_action(a.to_dict()) for a in decoded] == [expected_action]


def test_legacy_filtering_drops_reasons(tmp_path):
    dataset = tmp_path / "legacy_drops"
    _make_image(dataset / "ok.png", size=(101, 51), color=(1, 2, 3))
    _make_image(dataset / "prev.png", size=(101, 51), color=(4, 5, 6))
    _make_image(dataset / "other.png", size=(101, 51), color=(7, 8, 9))
    (dataset / "bad.png").write_bytes(b"this is not a png")

    click_action = {"type": "click", "x": 10, "y": 5, "label": "ok"}
    rows = [
        _legacy_pixel_record(rid="ok", image="ok.png", task="Valid row", action=click_action),
        _legacy_pixel_record(rid="size-mismatch", image="ok.png", task="Bad screen size", action=click_action, screen_size=(100, 51)),
        _legacy_pixel_record(rid="missing-image", image="nope.png", task="Missing image", action=click_action),
        _legacy_pixel_record(rid="bad-image", image="bad.png", task="Bad image", action=click_action),
        _legacy_pixel_record(rid="neg-px", image="ok.png", task="Negative pixel", action={"type": "click", "x": -1, "y": 5}),
        _legacy_pixel_record(rid="oob-px", image="ok.png", task="Pixel too big", action={"type": "click", "x": 101, "y": 5}),
        _legacy_pixel_record(
            rid="oob-norm",
            image="ok.png",
            task="Norm too big",
            action={"type": "click", "x": 1001, "y": 5},
            coord_space="norm1000",
        ),
        _legacy_pixel_record(rid="prev-missing", image="other.png", task="Prev missing", action=click_action, prev_image="missing_prev.png"),
        _legacy_pixel_record(rid="prev-equal", image="other.png", task="Prev equal", action=click_action, prev_image="other.png"),
        _legacy_pixel_record(rid="empty", image="ok.png", task="Empty actions", action=None, target={"thought": "", "message": "", "actions": []}, target_kind="chunk"),
        _legacy_pixel_record(
            rid="too-long",
            image="ok.png",
            task="Too long chunk",
            action=None,
            target={
                "thought": "",
                "message": "",
                "actions": [{"type": "click", "x": i * 10, "y": 10} for i in range(4)],
            },
            coord_space="norm1000",
            target_kind="chunk",
        ),
        _legacy_pixel_record(rid="no-task", image="ok.png", task="", instruction="", action=click_action),
        {
            "id": "bad-conf",
            "task_id": "bad-conf",
            "domain": "grounding",
            "task": "Bad confidence",
            "instruction": "Bad confidence",
            "image": "ok.png",
            "screen_size": [101, 51],
            "coord_space": "norm1000",
            "target_kind": "single",
            "target": {"action": {"type": "click", "x": 10, "y": 10}, "confidence": 150},
        },
    ]
    legacy_file = _write_jsonl(dataset / "legacy.jsonl", rows)
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out"
    assert _run(tmp_path, "--legacy-dataset", legacy_file, "--frozen-eval", frozen, "--out", out) == 0
    out_rows = _read_jsonl(out / "train.jsonl")
    assert [row["source_id"] for row in out_rows] == ["ok"]
    report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    dropped = report["dropped"]
    assert dropped.get("screen_size_mismatch") == 1
    assert dropped.get("missing_image") == 1
    assert dropped.get("bad_image") == 1
    assert dropped.get("out_of_range") == 3
    assert dropped.get("prev_image_missing") == 1
    assert dropped.get("prev_image_equals_image") == 1
    assert dropped.get("empty_actions") == 1
    assert dropped.get("chunk_too_long") == 1
    assert dropped.get("missing_task_text") == 1
    assert dropped.get("invalid_confidence") == 1
    assert "source_stats" in report
    assert "valid_counts" in report
    assert "warnings" in report


def test_domain_classification_v6_mopd_and_overrides(tmp_path):
    click = [{"type": "click", "x": 10, "y": 10}]
    annotate = [{"type": "annotate", "shape": "rect", "x": 1, "y": 1, "to_x": 2, "to_y": 2}]
    ink = [{"type": "ink", "tool": "pen", "points": [[1, 1]]}]
    assert mixer.classify_domain({"category": "groundcua", "source_dataset": "groundcua_clean"}, click) == "grounding"
    assert mixer.classify_domain({"category": "videocua", "source_dataset": "videocua_full"}, click) == "multistep_gui"
    assert mixer.classify_domain({"category": "browser_game", "source_dataset": "desktop_game_v2"}, click) == "game_action"
    assert mixer.classify_domain({"category": "open_app", "source_dataset": "desktop_game_v2"}, click) == "game_action"
    assert mixer.classify_domain({"category": "message", "source_dataset": "virtual_v2"}, click) == "multistep_gui"
    assert mixer.classify_domain({"domain": "multistep", "category": "message"}, click) == "multistep_gui"
    assert mixer.classify_domain({"domain": "vector_annotation"}, annotate) == "vector_annotation"
    assert mixer.classify_domain({"domain": "drawing"}, annotate) == "drawing_ink"
    assert mixer.classify_domain({}, annotate) == "vector_annotation"
    assert mixer.classify_domain({}, ink) == "drawing_ink"
    assert mixer.classify_domain({"domain": "videocua"}, click, override="grounding") == "grounding"

    # PATH:DOMAIN suffix and --source-domain substring overrides.
    dataset = tmp_path / "domain_cli"
    _make_image(dataset / "a.png", size=(101, 51), color=(1, 1, 1))
    _make_image(dataset / "b.png", size=(101, 51), color=(2, 2, 2))
    rows = [
        _norm_legacy_row(
            rid="dom-videocua",
            image="a.png",
            task="Domain video task",
            action={"type": "click", "x": 10, "y": 10},
            category="videocua",
            source_dataset="videocua_full",
        ),
        _norm_legacy_row(
            rid="dom-game",
            image="b.png",
            task="Domain game task",
            action={"type": "click", "x": 20, "y": 20},
            category="browser_game",
            source_dataset="desktop_game_v2",
        ),
    ]
    legacy_file = _write_jsonl(dataset / "legacy.jsonl", rows)
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out_override"
    assert (
        _run(
            tmp_path,
            "--legacy-dataset",
            f"{legacy_file}:grounding",
            "--source-domain",
            "browser_game=drawing_ink",
            "--frozen-eval",
            frozen,
            "--domain-targets",
            "grounding=1,drawing_ink=1",
            "--mixture-size",
            2,
            "--out",
            out,
        )
        == 0
    )
    out_rows = {row["source_id"]: row for row in _read_jsonl(out / "train.jsonl")}
    assert out_rows["dom-videocua"]["domain"] == "grounding"
    assert out_rows["dom-game"]["domain"] == "drawing_ink"

    # Legacy dataset directory with train.jsonl/eval.jsonl normalizes eval too.
    legacy_dir = tmp_path / "legacy_dir"
    _make_image(legacy_dir / "images" / "t.png", size=(101, 51), color=(3, 3, 3))
    _make_image(legacy_dir / "images" / "e.png", size=(101, 51), color=(4, 4, 4))
    train_row = _norm_legacy_row(
        rid="ld-train",
        image="images/t.png",
        task="Legacy train task",
        action={"type": "click", "x": 10, "y": 10},
    )
    eval_row = _norm_legacy_row(
        rid="ld-eval",
        image="images/e.png",
        task="Legacy eval task",
        action={"type": "click", "x": 20, "y": 20},
        split="eval",
    )
    _write_jsonl(legacy_dir / "train.jsonl", [train_row])
    _write_jsonl(legacy_dir / "eval.jsonl", [eval_row])
    out_dir = tmp_path / "out_legacy_dir"
    assert _run(tmp_path, "--legacy-dataset", legacy_dir, "--out", out_dir) == 0
    train_out = _read_jsonl(out_dir / "train.jsonl")
    eval_out = _read_jsonl(out_dir / "eval.jsonl")
    assert [row["source_id"] for row in train_out] == ["ld-train"]
    assert [row["source_id"] for row in eval_out] == ["ld-eval"]
    assert eval_out[0]["split"] == "eval"
    assert mixer.validate_roundtrips(train_out[0]) is True
    assert mixer.validate_roundtrips(eval_out[0]) is True
    isolation = json.loads((out_dir / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is True
    assert any(entry["kind"] == "legacy_eval" and entry["rows"] == 1 for entry in isolation["eval_sets"])


# ---------------------------------------------------------------------------
# OSWorld-G raw conversion
# ---------------------------------------------------------------------------


def test_osworld_raw_xywh_click_center_and_size_mismatch(tmp_path):
    root = tmp_path / "images_root"
    _make_image(root / "shots" / "a.png", size=(201, 101), color=(11, 22, 33))
    _make_image(root / "shots" / "b.png", size=(201, 101), color=(44, 55, 66))
    rows = [
        {
            "id": "os-1",
            "image_path": "shots/a.png",
            "image_size": [201, 101],
            "instruction": "Click the button",
            "box_type": "bbox",
            "box_coordinates": [20, 10, 40, 20],
            "GUI_types": ["Button", "Icon"],
        },
        {
            "id": "os-2",
            "image_path": "shots/b.png",
            "image_size": [200, 101],
            "instruction": "Size mismatch",
            "box_type": "bbox",
            "box_coordinates": [10, 10, 20, 20],
            "GUI_types": ["Button"],
        },
        {
            "id": "os-3",
            "image_path": "shots/b.png",
            "image_size": [201, 101],
            "instruction": "Refusal",
            "box_type": "refusal",
            "box_coordinates": [0, 0, 0, 0],
            "GUI_types": ["Label"],
        },
    ]
    legacy_file = _write_jsonl(tmp_path / "dataset" / "osworld.jsonl", rows)
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out"
    assert (
        _run(
            tmp_path,
            "--legacy-dataset",
            legacy_file,
            "--image-root",
            root,
            "--frozen-eval",
            frozen,
            "--out",
            out,
        )
        == 0
    )
    out_rows = _read_jsonl(out / "train.jsonl")
    assert len(out_rows) == 1
    row = out_rows[0]
    assert row["source_id"] == "os-1"
    assert row["domain"] == "grounding"
    assert row["target_kind"] == "single"
    assert row["chunk_kind"] == "single"
    assert row["task"] == "Click the button"
    assert row["instruction"] == "Click the button"
    assert row["screen_size"] == [201, 101]
    assert row["target"]["action"] == {"type": "click", "x": 200, "y": 200, "label": "Button, Icon"}
    assert Path(row["image"]).is_file() and Path(row["image"]).is_absolute()
    assert mixer.validate_roundtrips(row) is True
    report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    assert report["dropped"].get("screen_size_mismatch") == 1
    assert report["dropped"].get("unsupported_box_type") == 1


# ---------------------------------------------------------------------------
# Video dataset norm1000 passthrough + domain classification
# ---------------------------------------------------------------------------


def test_video_dataset_norm1000_passthrough_and_domains(tmp_path):
    dataset = tmp_path / "video_ds"
    images = dataset / "images"
    for name, color in (
        ("g0.png", (1, 0, 0)),
        ("d0.png", (2, 0, 0)),
        ("v0.png", (3, 0, 0)),
        ("m0.png", (4, 0, 0)),
        ("a0.png", (5, 0, 0)),
        ("e0.png", (6, 0, 0)),
    ):
        _make_image(images / name, size=(120, 80), color=color)
    base = {
        "platform": "Desktop",
        "lang": "en",
        "history": [],
        "screen_size": [120, 80],
        "target_kind": "single",
        "prev_image": None,
    }
    train_rows = [
        {
            **base,
            "id": "vg-1",
            "task_id": "tri-1",
            "episode_id": "ep-1",
            "domain": "grounding",
            "task": "Click A",
            "instruction": "Click A",
            "image": "images/g0.png",
            "target": {
                "thought": "",
                "message": "",
                "action": {"type": "click", "x": 123, "y": 456, "label": "A"},
                "compact": "stale line that must be regenerated",
                "confidence": 90.0,
            },
        },
        {
            **base,
            "id": "vd-1",
            "task_id": "tri-2",
            "domain": "drawing",
            "task": "Ink stroke",
            "instruction": "Ink stroke",
            "image": "images/d0.png",
            "meta": {"fit_score": 0.8, "confidence": 80.0},
            "target": {
                "thought": "",
                "message": "",
                "action": {"type": "ink", "tool": "pen", "points": [[10, 20], [30, 40]], "color": "#ff0000"},
                "confidence": 80.0,
            },
        },
        {
            **base,
            "id": "vv-1",
            "task_id": "tri-3",
            "task": "Annotate rect",
            "instruction": "Annotate rect",
            "image": "images/v0.png",
            "target": {
                "thought": "",
                "message": "",
                "action": {"type": "annotate", "shape": "rect", "x": 10, "y": 20, "to_x": 300, "to_y": 400},
            },
        },
        {
            **base,
            "id": "vm-1",
            "task_id": "tri-4",
            "domain": "game",
            "task": "Game click",
            "instruction": "Game click",
            "image": "images/m0.png",
            "target": {
                "thought": "",
                "message": "",
                "action": {"type": "click", "x": 700, "y": 800, "label": "Game"},
            },
        },
        {
            **base,
            "id": "va-1",
            "task_id": "tri-5",
            "domain": "videocua",
            "task": "Policy click",
            "instruction": "Policy click",
            "image": "images/a0.png",
            "target": {
                "thought": "",
                "message": "",
                "action": {"type": "click", "x": 500, "y": 600, "label": "Policy"},
            },
        },
    ]
    eval_row = {
        **base,
        "id": "ve-1",
        "task_id": "tri-eval-1",
        "domain": "grounding",
        "split": "eval",
        "task": "Eval click",
        "instruction": "Eval click",
        "image": "images/e0.png",
        "target": {
            "thought": "",
            "message": "",
            "action": {"type": "click", "x": 111, "y": 222, "label": "E"},
        },
    }
    _write_jsonl(dataset / "train.jsonl", train_rows)
    _write_jsonl(dataset / "eval.jsonl", [eval_row])
    out = tmp_path / "out"
    assert (
        _run(
            tmp_path,
            "--video-dataset",
            dataset,
            "--domain-targets",
            "grounding=1,multistep_gui=1,drawing_ink=1,vector_annotation=1,game_action=1",
            "--out",
            out,
        )
        == 0
    )
    train_out = _read_jsonl(out / "train.jsonl")
    eval_out = _read_jsonl(out / "eval.jsonl")
    assert len(train_out) == 5
    assert len(eval_out) == 1
    by_source = {row["source_id"]: row for row in train_out}
    assert by_source["vg-1"]["domain"] == "grounding"
    assert by_source["vg-1"]["target"]["action"] == {"type": "click", "x": 123, "y": 456, "label": "A"}
    assert by_source["vg-1"]["target"]["confidence"] == 90.0
    assert by_source["vg-1"]["target"]["compact"].endswith("conf=90")
    assert by_source["vg-1"]["quality"] == pytest.approx(0.9)
    assert by_source["vg-1"]["meta"]["source_type"] == "video_dataset"
    assert by_source["vd-1"]["domain"] == "drawing_ink"
    assert by_source["vd-1"]["meta"]["proxy_confidence"] == 80.0
    assert by_source["vd-1"]["confidence"] is None
    assert by_source["vd-1"]["target"]["confidence"] is None
    assert "conf=" not in by_source["vd-1"]["target"]["compact"]
    assert by_source["vd-1"]["target"]["action"]["points"] == [[10, 20], [30, 40]]
    assert by_source["vv-1"]["domain"] == "vector_annotation"
    assert by_source["vm-1"]["domain"] == "game_action"
    assert by_source["va-1"]["domain"] == "multistep_gui"
    for row in [*train_out, *eval_out]:
        assert row["coord_space"] == "norm1000"
        assert Path(row["image"]).is_file() and Path(row["image"]).is_absolute()
        assert row["screen_size"] == [120, 80]
        assert mixer.validate_roundtrips(row) is True
    assert eval_out[0]["split"] == "eval"
    assert eval_out[0]["source_id"] == "ve-1"
    isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is True
    assert any(
        entry["kind"] == "video_eval" and str(entry["path"]).endswith("eval.jsonl") and entry["rows"] == 1
        for entry in isolation["eval_sets"]
    )


# ---------------------------------------------------------------------------
# Deduplication / conflict resolution
# ---------------------------------------------------------------------------


def _norm_legacy_row(
    *,
    rid: str,
    image: str,
    task: str,
    action: dict | None = None,
    actions: list[dict] | None = None,
    screen_size=(101, 51),
    **extra,
) -> dict:
    target: dict = {"thought": "", "message": ""}
    if actions is not None:
        target["actions"] = actions
    else:
        target["action"] = action
    row = {
        "id": rid,
        "task_id": extra.pop("task_id", rid),
        "split": "train",
        "domain": "grounding",
        "platform": "Desktop",
        "lang": "en",
        "task": task,
        "instruction": task,
        "image": image,
        "history": [],
        "screen_size": list(screen_size),
        "coord_space": "norm1000",
        "target_kind": "chunk" if actions is not None else "single",
        "target": target,
    }
    if actions is not None:
        row["chunk_len"] = len(actions)
        row["chunk_kind"] = extra.pop("chunk_kind", "next_actions")
    row.update(extra)
    return row


@pytest.mark.parametrize("kind", ["single", "chunk"])
def test_dedup_uses_both_observed_frames(tmp_path, kind):
    for name, color in (("a", 10), ("copy", 10), ("b", 20)):
        _make_image(tmp_path / f"{name}.png", size=(101, 51), color=(color, 0, 0))
    row = {"image": "current.png", "task": "Draw", "target_kind": kind, "chunk_len": 3}
    keys = [mixer.effective_dedup_key(dict(row, prev_image=tmp_path / f"{name}.png"))
            for name in ("a", "copy", "b")]
    assert keys[0] == keys[1]
    assert len({*keys, mixer.effective_dedup_key(row)}) == 3


def test_dedup_conflicts_quality_and_intentional_variants(tmp_path):
    dataset = tmp_path / "dedup"
    _make_image(dataset / "red_a.png", size=(101, 51), color=(255, 0, 0))
    _make_image(dataset / "red_b.png", size=(101, 51), color=(255, 0, 0))  # same bytes/SHA as red_a
    _make_image(dataset / "exact_a.png", size=(101, 51), color=(0, 255, 0))
    _make_image(dataset / "exact_b.png", size=(101, 51), color=(0, 255, 0))
    _make_image(dataset / "variant.png", size=(101, 51), color=(0, 0, 255))
    _make_image(dataset / "chunk_conf.png", size=(101, 51), color=(50, 50, 50))

    rows = [
        _norm_legacy_row(
            rid="conflict-low",
            image="red_a.png",
            task="Conflict task",
            action={"type": "click", "x": 100, "y": 100, "label": "first"},
            target={"thought": "", "message": "", "action": {"type": "click", "x": 100, "y": 100, "label": "first"}, "confidence": 50.0},
        ),
        _norm_legacy_row(
            rid="conflict-high",
            image="red_b.png",
            task="Conflict task",
            action={"type": "click", "x": 200, "y": 200, "label": "second"},
            target={"thought": "", "message": "", "action": {"type": "click", "x": 200, "y": 200, "label": "second"}, "confidence": 95.0},
        ),
        _norm_legacy_row(
            rid="exact-a",
            image="exact_a.png",
            task="Exact dup task",
            action={"type": "click", "x": 300, "y": 300, "label": "same"},
            target={"thought": "", "message": "", "action": {"type": "click", "x": 300, "y": 300, "label": "same"}, "confidence": 80.0},
        ),
        _norm_legacy_row(
            rid="exact-b",
            image="exact_b.png",
            task="Exact dup task",
            action={"type": "click", "x": 300, "y": 300, "label": "same"},
            target={"thought": "", "message": "", "action": {"type": "click", "x": 300, "y": 300, "label": "same"}, "confidence": 80.0},
        ),
        _norm_legacy_row(
            rid="variant-single",
            image="variant.png",
            task="Variant task",
            action={"type": "click", "x": 400, "y": 400, "label": "x"},
            target={"thought": "", "message": "", "action": {"type": "click", "x": 400, "y": 400, "label": "x"}},
        ),
        _norm_legacy_row(
            rid="variant-next",
            image="variant.png",
            task="Variant task",
            actions=[{"type": "click", "x": 400, "y": 400, "label": "x"}, {"type": "done", "text": "done"}],
            chunk_kind="next_actions",
        ),
        _norm_legacy_row(
            rid="variant-ink",
            image="variant.png",
            task="Variant task",
            actions=[
                {"type": "ink_down", "x": 100, "y": 100, "tool": "pen"},
                {"type": "append", "points": [[200, 200], [300, 300]]},
                {"type": "ink_up", "x": 400, "y": 400},
            ],
            chunk_kind="low_level_ink",
        ),
        _norm_legacy_row(
            rid="chunk-low",
            image="chunk_conf.png",
            task="Chunk conflict",
            actions=[{"type": "click", "x": 10, "y": 10, "label": "a"}, {"type": "done", "text": "a"}],
            target={"thought": "", "message": "", "actions": [{"type": "click", "x": 10, "y": 10, "label": "a"}, {"type": "done", "text": "a"}], "confidence": 40.0},
        ),
        _norm_legacy_row(
            rid="chunk-high",
            image="chunk_conf.png",
            task="Chunk conflict",
            actions=[{"type": "click", "x": 20, "y": 20, "label": "b"}, {"type": "done", "text": "b"}],
            target={"thought": "", "message": "", "actions": [{"type": "click", "x": 20, "y": 20, "label": "b"}, {"type": "done", "text": "b"}], "confidence": 90.0},
        ),
    ]
    legacy_file = _write_jsonl(dataset / "legacy.jsonl", rows)
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out"
    assert _run(tmp_path, "--legacy-dataset", legacy_file, "--frozen-eval", frozen, "--out", out) == 0
    out_rows = _read_jsonl(out / "train.jsonl")
    by_source = {row["source_id"]: row for row in out_rows}
    assert len(out_rows) == 6
    exact_keys = {"exact-a", "exact-b"} & set(by_source)
    assert len(exact_keys) == 1
    assert {
        "conflict-high",
        "variant-single",
        "variant-next",
        "variant-ink",
        "chunk-high",
    } <= set(by_source)
    assert by_source["conflict-high"]["target"]["action"]["label"] == "second"
    assert "conflict-low" not in by_source
    assert by_source["variant-single"]["target_kind"] == "single"
    assert by_source["variant-next"]["target_kind"] == "chunk"
    assert by_source["variant-next"]["chunk_kind"] == "next_actions"
    assert by_source["variant-ink"]["target_kind"] == "chunk"
    assert by_source["variant-ink"]["chunk_kind"] == "low_level_ink"
    assert by_source["chunk-high"]["target"]["actions"][0]["label"] == "b"
    assert "chunk-low" not in by_source

    report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    dedup = report["dedup"]
    assert dedup["raw"] == 9
    assert dedup["kept"] == 6
    assert dedup["duplicates_dropped"] == 1
    assert dedup["conflicts_resolved"] == 2
    assert dedup["conflict_samples"]
    # No kept row has the same effective key with a different label.
    keys = {}
    for row in out_rows:
        sha = row["meta"]["image_sha256"]
        key = (sha, mixer.normalize_task_text(row["task"]), tuple(row["history"]), row["target_kind"], row["chunk_len"], row["chunk_kind"])
        sig = mixer._action_signature(mixer._row_actions(row))
        assert key not in keys or keys[key] == sig
        keys[key] = sig
    for row in out_rows:
        assert mixer.validate_roundtrips(row) is True


# ---------------------------------------------------------------------------
# MTP chunk alignment
# ---------------------------------------------------------------------------


def _trajectory_rows(
    dataset: Path,
    *,
    task_id: str,
    task: str,
    steps: list[int | None],
    action_factory,
    color_base: int,
    episode_id: str | None = None,
    confidences: list[float | None] | None = None,
) -> list[dict]:
    rows = []
    for index, step in enumerate(steps):
        _make_image(
            dataset / f"{task_id}_{index}.png",
            size=(101, 51),
            color=(color_base + index * 7 % 250, 30, 40),
        )
        action = action_factory(index)
        record = _norm_legacy_row(
            rid=f"{task_id}-s{index + 1}",
            image=f"{task_id}_{index}.png",
            task=task,
            action=action,
            task_id=task_id,
            domain="multistep_gui",
            actions=None,
        )
        record["episode_id"] = episode_id
        if step is not None:
            record["step"] = step
        if confidences is not None:
            record["target"]["confidence"] = confidences[index]
        rows.append(record)
    return rows


def test_mtp_chunk_generation_trajectory_and_short_terminal(tmp_path):
    dataset = tmp_path / "mtp"
    rows: list[dict] = []
    rows.extend(
        _trajectory_rows(
            dataset,
            task_id="traj-a",
            task="Do sequence A",
            steps=[1, 2, 3, 4, 5, 6],
            action_factory=lambda i: {"type": "click", "x": 100 + i * 10, "y": 200, "label": f"step{i}"},
            color_base=10,
            episode_id="ep-a",
            confidences=[90.0, 80.0, 95.0, 70.0, 60.0, 85.0],
        )
    )
    rows[0]["label_source"] = "human_verified"
    rows[0]["rollout_success"] = False
    rows[0]["meta"] = {"verifier_success": False, "confidence_source": "human_verified"}
    rows.extend(
        _trajectory_rows(
            dataset,
            task_id="traj-b",
            task="Two step",
            steps=[1, 2],
            action_factory=lambda i: {"type": "click", "x": 300 + i, "y": 400, "label": f"b{i}"},
            color_base=60,
        )
    )
    rows.extend(
        _trajectory_rows(
            dataset,
            task_id="traj-c",
            task="One terminal",
            steps=[1],
            action_factory=lambda i: {"type": "done", "text": "finished"},
            color_base=90,
        )
    )
    rows.extend(
        _trajectory_rows(
            dataset,
            task_id="traj-d",
            task="One nonterminal",
            steps=[1],
            action_factory=lambda i: {"type": "click", "x": 500, "y": 500, "label": "d"},
            color_base=110,
        )
    )
    rows.extend(
        _trajectory_rows(
            dataset,
            task_id="traj-e",
            task="Non consecutive",
            steps=[1, 3],
            action_factory=lambda i: {"type": "click", "x": 600 + i, "y": 500, "label": f"e{i}"},
            color_base=130,
        )
    )
    rows.extend(
        _trajectory_rows(
            dataset,
            task_id="traj-f",
            task="Missing step",
            steps=[None, None],
            action_factory=lambda i: {"type": "click", "x": 700 + i, "y": 500, "label": f"f{i}"},
            color_base=150,
        )
    )
    rows.extend(
        _trajectory_rows(
            dataset,
            task_id="traj-g",
            task="Four steps terminal",
            steps=[1, 2, 3, 4],
            action_factory=lambda i: (
                {"type": "done", "text": "finished"}
                if i == 3
                else {"type": "click", "x": 800 + i, "y": 600, "label": f"g{i}"}
            ),
            color_base=170,
        )
    )
    # An existing chunk row must be preserved as a chunk and not lose its kind.
    _make_image(dataset / "existing_chunk.png", size=(101, 51), color=(200, 10, 10))
    existing_chunk = _norm_legacy_row(
        rid="existing-chunk",
        image="existing_chunk.png",
        task="Existing chunk task",
        task_id="existing-task",
        domain="multistep_gui",
        actions=[{"type": "click", "x": 10, "y": 10, "label": "x"}, {"type": "done", "text": "ok"}],
        chunk_kind="next_actions",
    )
    rows.append(existing_chunk)
    legacy_file = _write_jsonl(dataset / "legacy.jsonl", rows)
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out"
    assert _run(tmp_path, "--legacy-dataset", legacy_file, "--frozen-eval", frozen, "--out", out) == 0
    out_rows = _read_jsonl(out / "train.jsonl")
    by_source = {row["source_id"]: row for row in out_rows}
    for row in out_rows:
        assert mixer.validate_roundtrips(row) is True

    chunks = [row for row in out_rows if row["target_kind"] == "chunk"]
    generated = [row for row in chunks if row["meta"].get("generated_chunk")]
    assert len(generated) == 6
    # A generated three-action window has no independently observed outcome.
    a_chunks = sorted(
        [row for row in generated if str(row["task_id"]) == "traj-a"],
        key=lambda row: row["id"],
    )
    assert len(a_chunks) == 2
    assert all(row["chunk_len"] == 3 and row["chunk_kind"] == "next_actions" for row in a_chunks)
    assert [action["label"] for action in a_chunks[0]["target"]["actions"]] == ["step0", "step1", "step2"]
    assert [action["label"] for action in a_chunks[1]["target"]["actions"]] == ["step3", "step4", "step5"]
    first = next(r for r in out_rows if r["source_id"] == "traj-a-s1" and r["target_kind"] == "single")
    assert first["label_source"] == "human_verified"
    assert first["rollout_success"] is False
    assert [c["meta"]["min_step_confidence"] for c in a_chunks] == [80.0, 60.0]
    assert all(c["confidence"] is None and c["target"]["confidence"] is None for c in a_chunks)
    assert "verifier_success" not in a_chunks[0]["meta"]
    assert "confidence_source" not in a_chunks[0]["meta"]
    assert "rollout_success" not in a_chunks[0]
    assert parse_compact_plans_v2(a_chunks[0]["target"]["compact"], 1001, 1001)[0].confidence is None
    assert a_chunks[0]["image"] == str((dataset / "traj-a_0.png").resolve())
    assert a_chunks[1]["image"] == str((dataset / "traj-a_3.png").resolve())
    assert len(a_chunks[0]["target"]["actions"]) == 3
    assert "-c0001" in a_chunks[0]["id"] and "-c0002" in a_chunks[1]["id"]

    b_chunks = [row for row in generated if str(row["task_id"]) == "traj-b"]
    assert len(b_chunks) == 1
    assert b_chunks[0]["chunk_len"] == 2 and b_chunks[0]["chunk_kind"] == "short_terminal"
    assert b_chunks[0]["confidence"] is None
    assert "conf=" not in b_chunks[0]["target"]["compact"]

    c_chunks = [row for row in generated if str(row["task_id"]) == "traj-c"]
    assert len(c_chunks) == 1
    assert c_chunks[0]["chunk_len"] == 1 and c_chunks[0]["chunk_kind"] == "short_terminal"
    assert c_chunks[0]["target"]["actions"][0]["type"] == "done"

    assert not [row for row in generated if str(row["task_id"]) == "traj-d"]
    assert not [row for row in generated if str(row["task_id"]) == "traj-e"]
    assert not [row for row in generated if str(row["task_id"]) == "traj-f"]
    g_chunks = sorted(
        [row for row in generated if str(row["task_id"]) == "traj-g"],
        key=lambda row: row["id"],
    )
    assert len(g_chunks) == 2
    assert g_chunks[0]["chunk_len"] == 3 and g_chunks[0]["chunk_kind"] == "next_actions"
    assert g_chunks[1]["chunk_len"] == 1 and g_chunks[1]["chunk_kind"] == "short_terminal"
    assert g_chunks[1]["target"]["actions"][0]["type"] == "done"

    assert by_source["existing-chunk"]["target_kind"] == "chunk"
    assert by_source["existing-chunk"]["chunk_len"] == 2
    assert by_source["existing-chunk"]["chunk_kind"] == "next_actions"
    for row in out_rows:
        if row["target_kind"] == "chunk":
            assert row["chunk_len"] == len(row["target"]["actions"])

    report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    cstats = report["chunk_stats"]
    assert cstats["target_kind_counts"]["chunk"] == 7
    assert cstats["target_kind_counts"]["single"] == 18
    assert cstats["chunk_len_counts"]["3"] >= 3
    assert cstats["three_action_rows"] >= 3
    assert cstats["three_action_share"] > 0.0
    assert cstats["chunk_share"] > 0.0
    assert report["mtp_stats"]["generated_chunks"] == 6
    assert report["mtp_stats"]["generated_by_len"]["3"] == 3


def test_video_review_exclusions_and_held_out_middle_frame(tmp_path):
    root = tmp_path / "video"
    images = [_make_image(root / f"{i}.png", color=(i * 30, 10, 20)) for i in range(6)]
    action = {"type": "click", "x": 100, "y": 200}
    def single(i, **fields):
        return _norm_legacy_row(rid=f"r{i}", task=f"Task {i}", image=f"{i}.png", action=action, **fields)

    chunk = _norm_legacy_row(
        rid="chunk", image="0.png", task="Next three", actions=[action] * 3,
        meta={"obs_images": ["0.png", "1.png", "2.png"]},
    )
    rows = [
        chunk, single(3, meta={"review_status": "pending_human_review"}),
        single(4, meta={"history_ids": ["r3"]}), single(5),
        dict(chunk, id="dependent", meta={"member_single_ids": ["r0", "r3", "r2"]}),
    ]
    _write_jsonl(root / "train.jsonl", rows)
    _write_jsonl(root / "eval.jsonl", [])
    out = tmp_path / "out"
    assert _run(tmp_path, "--video-dataset", root, "--out", out) == 2
    frozen = _write_jsonl(tmp_path / "frozen.jsonl", [
        {"id": "holdout", "task": "Reserved", "image": str(images[1])}
    ])
    assert _run(tmp_path, "--video-dataset", root, "--frozen-eval", frozen, "--out", out) == 0
    assert {r["source_id"] for r in _read_jsonl(out / "train.jsonl")} == {"r5"}
    assert all("r3" not in r["positive_id"] for r in _read_jsonl(out / "rlcd_pairs.jsonl"))


def test_mtp_video_causal_metadata_chain(tmp_path):
    dataset = tmp_path / "video_causal"
    _make_image(dataset / "images" / "f1.png", size=(120, 80), color=(1, 2, 3))
    _make_image(dataset / "images" / "f2.png", size=(120, 80), color=(4, 5, 6))
    _make_image(dataset / "images" / "f3.png", size=(120, 80), color=(7, 8, 9))
    base = {
        "task_id": "vt-1",
        "episode_id": "vep-1",
        "domain": "multistep_gui",
        "platform": "Desktop",
        "lang": "en",
        "task": "Causal video task",
        "instruction": "Causal video task",
        "history": [],
        "screen_size": [120, 80],
        "target_kind": "single",
        "prev_image": None,
    }
    rows = []
    for index in range(3):
        rows.append(
            {
                **base,
                "id": f"vc-{index}",
                "image": f"images/f{index + 1}.png",
                "target": {
                    "thought": "",
                    "message": "",
                    "action": {"type": "click", "x": 100 + index * 50, "y": 200, "label": f"v{index}"},
                    "confidence": 88.0,
                },
                "meta": {"timestamp_s": 0.2 * (index + 1), "obs_frame_index": index + 1},
            }
        )
    _write_jsonl(dataset / "train.jsonl", rows)
    _write_jsonl(dataset / "eval.jsonl", [])
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out"
    assert _run(tmp_path, "--video-dataset", dataset, "--frozen-eval", frozen, "--out", out) == 0
    out_rows = _read_jsonl(out / "train.jsonl")
    chunks = [row for row in out_rows if row["target_kind"] == "chunk"]
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["chunk_len"] == 3
    assert chunk["chunk_kind"] == "next_actions"
    assert [a["label"] for a in chunk["target"]["actions"]] == ["v0", "v1", "v2"]
    assert chunk["confidence"] is None
    assert chunk["meta"]["min_step_confidence"] == 88.0
    assert chunk["meta"]["obs_images"] == [str((dataset / "images" / f"f{i}.png").resolve()) for i in (1, 2, 3)]
    assert mixer.validate_roundtrips(chunk) is True

    singles = sorted((r for r in out_rows if r["target_kind"] == "single"), key=mixer._row_timestamp)
    for field, value in (("timestamp_s", 2.2), ("obs_frame_index", 6)):
        changed = dict(singles[1], meta={**singles[1]["meta"], field: value})
        assert not mixer._can_chain([singles[0]], changed)
    far = dict(singles[1], target={"action": {"type": "click", "x": 999, "y": 999}})
    assert not mixer._can_chain([singles[0]], far)
    for row in singles:
        row["meta"]["chunk_policy_applied"] = True
    assert mixer.generate_mtp_chunks(singles)[0] == []


# ---------------------------------------------------------------------------
# Mixture targets / temperature / determinism
# ---------------------------------------------------------------------------


def _mixture_dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "mix_src"
    _make_image(dataset / "shared.png", size=(101, 51), color=(9, 8, 7))
    rows: list[dict] = []
    counts = {"grounding": 30, "game_action": 2, "multistep_gui": 3}
    counter = 0
    for domain, count in counts.items():
        for index in range(count):
            counter += 1
            rows.append(
                _norm_legacy_row(
                    rid=f"{domain}-{index}",
                    image="shared.png",
                    task=f"{domain} task {index}",
                    action={"type": "click", "x": (counter * 13) % 1000, "y": (counter * 29) % 1000, "label": domain},
                    domain=domain,
                )
            )
    return _write_jsonl(dataset / "rows.jsonl", rows)


def test_mixture_targets_temperature_and_determinism(tmp_path):
    source = _mixture_dataset(tmp_path)
    frozen = _unrelated_frozen(tmp_path)
    out1 = tmp_path / "out1"
    args_common = [
        "--legacy-dataset",
        source,
        "--frozen-eval",
        frozen,
        "--mixture-size",
        20,
        "--seed",
        42,
        "--domain-targets",
        "grounding=0.5,game_action=0.25,multistep_gui=0.25,drawing_ink=0,vector_annotation=0",
    ]
    assert _run(tmp_path, *args_common, "--out", out1) == 0
    rows1 = _read_jsonl(out1 / "train.jsonl")
    assert len(rows1) == 20
    domain_counts = {"grounding": 0, "game_action": 0, "multistep_gui": 0}
    ids = []
    for row in rows1:
        domain_counts[row["domain"]] += 1
        ids.append(row["id"])
        assert mixer.validate_roundtrips(row) is True
    # game_action is capped at 2x its 2 unique rows (capacity 4); the excess
    # quota is redistributed to grounding (11 rows total).
    assert domain_counts == {"grounding": 11, "game_action": 4, "multistep_gui": 5}
    assert len(ids) == len(set(ids)) == 20
    copies = [row for row in rows1 if (row.get("meta") or {}).get("upsampled")]
    assert {row["domain"] for row in copies} == {"game_action", "multistep_gui"}
    assert len(copies) == 2 + 2
    original_ids = {row["id"] for row in rows1 if not (row.get("meta") or {}).get("upsampled")}
    for row in copies:
        assert row["id"].endswith(f":r{row['meta']['repeat_index']}")
        assert row["meta"]["repeat_of"] in original_ids
        assert row["meta"]["repeat_of"] != row["id"]
        assert row["meta"]["upsampled"] is True
        assert isinstance(row["meta"]["sample_index"], int)
        assert row["source_id"] in {item["source_id"] for item in copies}
    assert sum(1 for row in rows1 if row["domain"] == "grounding" and (row.get("meta") or {}).get("upsampled")) == 0
    report = json.loads((out1 / "mix_report.json").read_text(encoding="utf-8"))
    assert report["mixture_size_requested"] == 20
    assert report["mixture_size_actual"] == 20
    stats = report["domain_stats"]
    assert stats["grounding"]["available_unique"] == 30
    assert stats["game_action"]["available_unique"] == 2
    assert stats["multistep_gui"]["available_unique"] == 3
    assert stats["grounding"]["target_weight"] == pytest.approx(0.5)
    assert stats["game_action"]["target_weight"] == pytest.approx(0.25)
    assert stats["multistep_gui"]["target_weight"] == pytest.approx(0.25)
    assert stats["grounding"]["effective_target_share"] == pytest.approx(0.55)
    assert stats["game_action"]["effective_target_share"] == pytest.approx(0.20)
    assert stats["multistep_gui"]["effective_target_share"] == pytest.approx(0.25)
    assert stats["grounding"]["sampled_count"] == 11
    assert stats["game_action"]["sampled_count"] == 4
    assert stats["multistep_gui"]["sampled_count"] == 5
    assert stats["game_action"]["upsampled_count"] == 2
    assert stats["multistep_gui"]["upsampled_count"] == 2
    assert stats["grounding"]["downsampled_count"] == 19
    assert stats["game_action"]["unique_sampled_count"] == 2
    assert stats["game_action"]["reuse_rate"] == pytest.approx(2.0)
    assert stats["game_action"]["repeated_row_share"] == pytest.approx(0.5)
    assert stats["game_action"]["allocation_capped"] is True
    assert report["domain_reuse"]["game_action"]["unique_available"] == 2
    assert report["domain_reuse"]["game_action"]["sampled_count"] == 4
    assert report["mixture"]["max_upsample_factor"] == pytest.approx(2.0)
    caps = report["mixture"]["allocation_caps"]
    assert caps["capped_domains"]["game_action"] == {"requested": 5, "capacity": 4}
    assert caps["redistributed_rows"] >= 1
    assert report["rlcd_stats"]["total_negatives"] > 0

    # Determinism: identical seed reproduces identical train output.
    out2 = tmp_path / "out2"
    assert _run(tmp_path, *args_common, "--out", out2) == 0
    assert (out1 / "train.jsonl").read_text(encoding="utf-8") == (out2 / "train.jsonl").read_text(encoding="utf-8")

    # Temperature 2.0 flattens 0.8/0.2 toward uniform (2/3 vs 1/3).
    out3 = tmp_path / "out3"
    assert (
        _run(
            tmp_path,
            "--legacy-dataset",
            source,
            "--frozen-eval",
            frozen,
            "--mixture-size",
            30,
            "--temperature",
            2.0,
            "--seed",
            42,
            "--domain-targets",
            "grounding=0.8,game_action=0.2",
            "--out",
            out3,
        )
        == 0
    )
    rows3 = _read_jsonl(out3 / "train.jsonl")
    assert len(rows3) == 30
    counts3 = {"grounding": 0, "game_action": 0, "multistep_gui": 0}
    for row in rows3:
        counts3[row["domain"]] += 1
    # game_action is capped at 4 rows; its 6-row excess goes to grounding.
    assert counts3 == {"grounding": 26, "game_action": 4, "multistep_gui": 0}
    report3 = json.loads((out3 / "mix_report.json").read_text(encoding="utf-8"))
    eff = report3["domain_stats"]
    assert eff["grounding"]["effective_weight"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert eff["game_action"]["effective_weight"] == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert eff["grounding"]["target_weight"] == pytest.approx(0.8)
    assert eff["game_action"]["target_weight"] == pytest.approx(0.2)


def test_domain_targets_validation_errors(tmp_path):
    source = _mixture_dataset(tmp_path)
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out"
    assert (
        _run(
            tmp_path,
            "--legacy-dataset",
            source,
            "--frozen-eval",
            frozen,
            "--domain-targets",
            "unknown_domain=1",
            "--out",
            out,
        )
        == 1
    )
    assert (
        _run(
            tmp_path,
            "--legacy-dataset",
            source,
            "--frozen-eval",
            frozen,
            "--domain-targets",
            "grounding=-0.5,game_action=1",
            "--out",
            out,
        )
        == 1
    )
    with pytest.raises(mixer.MixError):
        mixer.parse_domain_targets(["grounding=nan"])
    with pytest.raises(mixer.MixError):
        mixer.parse_source_domain_list(["bad"])


# ---------------------------------------------------------------------------
# RLCD-lite negatives
# ---------------------------------------------------------------------------


def test_rlcd_negatives_and_pairs(tmp_path):
    dataset = tmp_path / "rlcd"
    rows = []
    for index in range(4):
        _make_image(dataset / f"img{index}.png", size=(101, 51), color=(index * 20 + 5, 10, 10))
        rows.append(
            _norm_legacy_row(
                rid=f"pos-{index}",
                image=f"img{index}.png",
                task=f"Click target {index}",
                action={"type": "click", "x": 100 + index * 50, "y": 200 + index * 20, "label": f"target {index}"},
            )
        )
    _make_image(dataset / "chunk.png", size=(101, 51), color=(200, 20, 20))
    rows.append(
        _norm_legacy_row(
            rid="pos-chunk",
            image="chunk.png",
            task="Chunk target",
            actions=[{"type": "click", "x": 400, "y": 400, "label": "chunk click"}, {"type": "done", "text": "done"}],
            chunk_kind="next_actions",
        )
    )
    legacy_file = _write_jsonl(dataset / "legacy.jsonl", rows)
    frozen = _unrelated_frozen(tmp_path)
    out = tmp_path / "out"
    assert _run(tmp_path, "--legacy-dataset", legacy_file, "--frozen-eval", frozen, "--out", out) == 0
    out_rows = _read_jsonl(out / "train.jsonl")
    assert len(out_rows) == 5
    total_negatives = 0
    types_seen: set[str] = set()
    out_of_range_count = 0
    for row in out_rows:
        negs = row["rlcd_negatives"]
        assert len(negs) == 2
        total_negatives += len(negs)
        is_chunk = row["target_kind"] == "chunk"
        for neg in negs:
            neg_type = neg["neg_type"]
            types_seen.add(neg_type)
            assert neg_type in mixer.RLCD_NEG_TYPES
            assert neg["reward"] == 0.0
            assert neg["is_positive"] is False
            assert neg["target"]["confidence"] is None
            assert neg["target"]["coord_space"] == "norm1000"
            assert neg["target"]["compact"] == neg["compact_v2"]
            if is_chunk:
                assert "raw_actions" in neg and "raw_action" not in neg
                assert isinstance(neg["raw_actions"], list) and len(neg["raw_actions"]) == 2
                assert len(neg["target"]["actions"]) == 2
                assert neg["target"]["actions"] != row["target"]["actions"]
            else:
                assert "raw_action" in neg and "raw_actions" not in neg
                assert neg["target"]["action"] != row["target"]["action"]
            if neg_type == "out_of_range":
                out_of_range_count += 1
                assert neg["action_tokens"] is None
                raw = neg["raw_actions"] if is_chunk else [neg["raw_action"]]
                invalid = False
                for action in raw:
                    try:
                        validate_v3_action(action)
                    except Exception:
                        invalid = True
                assert invalid
                assert isinstance(neg["compact_v2"], str) and neg["compact_v2"]
            else:
                assert isinstance(neg["action_tokens"], list) and neg["action_tokens"]
                target_actions = (
                    neg["target"]["actions"] if is_chunk else [neg["target"]["action"]]
                )
                decoded = decode_chunk_v2(neg["action_tokens"], 1001, 1001)
                assert [validate_v3_action(a.to_dict()) for a in decoded] == target_actions
                parsed_plans = parse_compact_plans_v2(neg["compact_v2"], 1001, 1001)
                assert [validate_v3_action(p.action.to_dict()) for p in parsed_plans] == target_actions
                if is_chunk:
                    raw_actions = neg["raw_actions"]
                    changed = sum(1 for a, b in zip(raw_actions, row["target"]["actions"]) if a != b)
                    assert changed == 1
    assert total_negatives == 10
    assert types_seen == set(mixer.RLCD_NEG_TYPES)
    assert out_of_range_count >= 2
    pairs = _read_jsonl(out / "rlcd_pairs.jsonl")
    assert len(pairs) == total_negatives
    for pair in pairs:
        assert {"pair_id", "positive_id", "image", "task", "n_actions", "positive", "negative"} <= set(pair)
        assert pair["positive"]["reward"] == 1.0
        assert pair["positive"]["is_positive"] is True
        assert pair["negative"]["reward"] == 0.0
        assert pair["negative"]["is_positive"] is False
        assert pair["negative"]["target"]["compact"] == pair["negative"]["compact_v2"]
        assert pair["positive_id"].startswith("v2:")
        assert pair["pair_id"].startswith(pair["positive_id"])
    report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    rstats = report["rlcd_stats"]
    assert rstats["enabled"] is True
    assert rstats["negatives_per_row"] == 2
    assert rstats["total_negatives"] == 10
    assert rstats["pairs_written"] == 10
    assert rstats["by_type"] == {
        "coord_offset": 3,
        "out_of_range": 3,
        "wrong_action_type": 2,
        "wrong_element": 2,
    }

    out_disabled = tmp_path / "out_disabled"
    assert (
        _run(
            tmp_path,
            "--legacy-dataset",
            legacy_file,
            "--frozen-eval",
            frozen,
            "--rlcd-negatives",
            0,
            "--out",
            out_disabled,
        )
        == 0
    )
    disabled_rows = _read_jsonl(out_disabled / "train.jsonl")
    assert all(row["rlcd_negatives"] == [] for row in disabled_rows)
    assert (out_disabled / "rlcd_pairs.jsonl").read_text(encoding="utf-8") == ""
    disabled_report = json.loads((out_disabled / "mix_report.json").read_text(encoding="utf-8"))
    assert disabled_report["rlcd_stats"]["enabled"] is False
    assert disabled_report["rlcd_stats"]["total_negatives"] == 0


# ---------------------------------------------------------------------------
# Mandatory leak gate
# ---------------------------------------------------------------------------


def _single_row_file(tmp_path: Path, name: str, *, rid: str, task: str, image: str, color, task_id: str | None = None) -> tuple[Path, Path]:
    base = tmp_path / name
    image_path = _make_image(base / image, size=(101, 51), color=color)
    row = _legacy_pixel_record(
        rid=rid,
        image=image,
        task=task,
        action={"type": "click", "x": 10, "y": 5, "label": "ok"},
        task_id=task_id or rid,
    )
    file_path = _write_jsonl(base / "dataset.jsonl", [row])
    return file_path, image_path


def test_strict_eval_filter_removes_all_dimensions_before_mix(tmp_path):
    frozen_dir = tmp_path / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)

    def assert_filtered_reason(train_file: Path, eval_manifest: Path, out: Path, reason: str) -> dict:
        assert _run(
            tmp_path,
            "--legacy-dataset",
            train_file,
            "--frozen-eval",
            eval_manifest,
            "--out",
            out,
        ) == 0
        assert _read_jsonl(out / "train.jsonl") == []
        isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
        assert isolation["ok"] is True
        assert isolation["ignore_task_text"] is False
        assert isolation["blocking_overlap_total"] == 0
        for entry in isolation["eval_sets"]:
            assert entry["ok"] is True
            assert all(value == 0 for value in entry["overlap_counts"].values())
        report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
        assert report["eval_filter"]["strict"] is True
        assert report["eval_filter"]["removed"] == 1
        assert report["eval_filter"]["by_dimension"][reason] >= 1
        assert report["valid_counts"]["train_before_eval_filter"] == 1
        assert report["valid_counts"]["train_after_eval_filter"] == 0
        assert report["valid_counts"]["train_filtered_eval_overlap"] == 1
        source_entry = next(iter(report["eval_filter"]["by_source"].values()))
        assert source_entry["before"] == 1
        assert source_entry["after"] == 0
        assert source_entry["removed"] == 1
        assert source_entry["by_dimension"][reason] >= 1
        return report

    # 1) Shared image SHA-256 (different paths) -> filtered.
    train_file, _ = _single_row_file(tmp_path / "case_image", "t", rid="train-img", task="Train image task", image="t.png", color=(10, 20, 30))
    eval_img = _make_image(frozen_dir / "same_bytes.png", size=(101, 51), color=(10, 20, 30))
    eval_manifest = _write_jsonl(
        frozen_dir / "eval_image.jsonl",
        [{"id": "eval-img", "task_id": "eval-task-img", "task": "Eval image task", "image": str(eval_img)}],
    )
    assert_filtered_reason(train_file, eval_manifest, tmp_path / "out_image", "image")

    # 2) Shared prev_image SHA-256 only -> filtered.
    prev_dir = tmp_path / "case_prev"
    _make_image(prev_dir / "cur.png", size=(101, 51), color=(51, 61, 71))
    _make_image(prev_dir / "prev.png", size=(101, 51), color=(52, 62, 72))
    prev_row = _legacy_pixel_record(
        rid="prev-train",
        image="cur.png",
        task="Train prev task",
        action={"type": "click", "x": 10, "y": 5, "label": "ok"},
        prev_image="prev.png",
    )
    prev_file = _write_jsonl(prev_dir / "rows.jsonl", [prev_row])
    eval_main = _make_image(frozen_dir / "eval_main.png", size=(101, 51), color=(53, 63, 73))
    eval_prev = _make_image(frozen_dir / "eval_prev.png", size=(101, 51), color=(52, 62, 72))
    eval_manifest = _write_jsonl(
        frozen_dir / "eval_prev.jsonl",
        [{
            "id": "eval-prev",
            "task_id": "eval-prev-task",
            "task": "Eval prev task",
            "image": str(eval_main),
            "prev_image": str(eval_prev),
        }],
    )
    assert_filtered_reason(prev_file, eval_manifest, tmp_path / "out_prev", "prev_image")

    # 3) Shared raw original id -> filtered.
    train_file, _ = _single_row_file(tmp_path / "case_id", "t", rid="shared-id", task="Train id task", image="t.png", color=(21, 31, 41), task_id="own-task")
    eval_img = _make_image(frozen_dir / "other_id.png", size=(101, 51), color=(22, 32, 42))
    eval_manifest = _write_jsonl(
        frozen_dir / "eval_id.jsonl",
        [{"id": "shared-id", "task": "Eval id task", "image": str(eval_img)}],
    )
    assert_filtered_reason(train_file, eval_manifest, tmp_path / "out_id", "original_id")

    # 4) Shared base_task_id only -> filtered.
    train_file, _ = _single_row_file(tmp_path / "case_base", "t", rid="task-x-s1", task="Train base task", image="t.png", color=(31, 41, 51), task_id="task-x")
    eval_img = _make_image(frozen_dir / "other_base.png", size=(101, 51), color=(32, 42, 52))
    eval_manifest = _write_jsonl(
        frozen_dir / "eval_base.jsonl",
        [{"id": "task-x-s2", "task": "Eval base task", "image": str(eval_img)}],
    )
    assert_filtered_reason(train_file, eval_manifest, tmp_path / "out_base", "base_task_id")

    # 5) Normalized task text only -> filtered (strict rule 1.4).
    train_file, _ = _single_row_file(tmp_path / "case_text", "t", rid="tt-train", task="Same instruction template", image="t.png", color=(41, 51, 61))
    eval_img = _make_image(frozen_dir / "other_text.png", size=(101, 51), color=(42, 52, 62))
    eval_manifest = _write_jsonl(
        frozen_dir / "eval_text.jsonl",
        [{"id": "tt-eval", "task_id": "tt-eval-task", "task": "Same instruction template", "image": str(eval_img)}],
    )
    report = assert_filtered_reason(train_file, eval_manifest, tmp_path / "out_text", "task_text")
    assert report["eval_filter"]["samples"][0]["reasons"] == ["task_text"]

    # 6) Missing eval image fails closed.
    fresh_file, _ = _single_row_file(tmp_path / "case_missing", "t", rid="fresh-train", task="Fresh train task", image="t.png", color=(61, 71, 81))
    eval_manifest = _write_jsonl(
        frozen_dir / "eval_missing.jsonl",
        [{"id": "missing-eval", "task": "Eval missing image task", "image": "does_not_exist.png"}],
    )
    out = tmp_path / "out_missing"
    assert _run(tmp_path, "--legacy-dataset", fresh_file, "--frozen-eval", eval_manifest, "--out", out) == 2
    isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is False
    entry = isolation["eval_sets"][0]
    assert entry["ok"] is False
    assert entry["eval_missing_image_count"] >= 1

    # 7) Malformed frozen eval manifest fails closed (read error).
    malformed = frozen_dir / "malformed.jsonl"
    malformed.write_text("{not valid json\n", encoding="utf-8")
    out = tmp_path / "out_malformed"
    assert _run(tmp_path, "--legacy-dataset", fresh_file, "--frozen-eval", malformed, "--out", out) == 2
    isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is False
    assert isolation["error"] and "malformed.jsonl" in isolation["error"]

    # 8) No eval manifest at all fails closed.
    out = tmp_path / "out_no_eval"
    assert _run(tmp_path, "--legacy-dataset", fresh_file, "--out", out) == 2
    isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is False
    assert isolation["eval_sets"] == []
    assert isolation["error"]

    # 9) An explicit empty manifest supplies no isolation evidence.
    empty_manifest = tmp_path / "empty_manifest.json"
    empty_manifest.write_text("[]", encoding="utf-8")
    out = tmp_path / "out_empty_eval"
    assert _run(tmp_path, "--legacy-dataset", fresh_file, "--frozen-eval", empty_manifest, "--out", out) == 2
    isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is False
    assert len(isolation["eval_sets"]) == 1
    assert isolation["eval_sets"][0]["rows"] == 0
    assert isolation["eval_sets"][0]["ok"] is False
    assert len(_read_jsonl(out / "train.jsonl")) == 1


def test_build_isolation_report_strict_fails_on_residual_overlap_and_missing(tmp_path):
    train_img = _make_image(tmp_path / "t.png", size=(101, 51), color=(1, 2, 3))
    eval_img = _make_image(tmp_path / "e.png", size=(101, 51), color=(4, 5, 6))
    train_row = {
        "id": "t1",
        "source_id": "t1",
        "task": "Shared instruction template",
        "instruction": "Shared instruction template",
        "image": str(train_img),
    }
    eval_row = {"id": "e1", "task": "Shared instruction template", "image": str(eval_img)}
    eval_set = mixer.EvalSet(
        path_text="memory-eval",
        kind="unit",
        raw_rows=[eval_row],
        roots=[],
        source_file=tmp_path / "eval.jsonl",
    )
    report = mixer.build_isolation_report([train_row], [eval_set])
    assert report["ok"] is False
    assert report["ignore_task_text"] is False
    assert report["eval_sets"][0]["overlap_counts"]["task_text"] == 1
    assert report["blocking_overlap_total"] >= 1

    bad_set = mixer.EvalSet(
        path_text="bad-eval",
        kind="unit",
        raw_rows=[],
        roots=[],
        source_file=tmp_path / "bad.jsonl",
        load_error="boom",
    )
    report_bad = mixer.build_isolation_report([train_row], [bad_set])
    assert report_bad["ok"] is False
    assert report_bad["error"] and "boom" in report_bad["error"]

    missing_row = {
        "id": "t2",
        "source_id": "t2",
        "task": "Unique unrelated task",
        "image": str(tmp_path / "missing.png"),
    }
    good_set = mixer.EvalSet(
        path_text="good-eval",
        kind="unit",
        raw_rows=[{"id": "e2", "task": "Other task", "image": str(eval_img)}],
        roots=[],
        source_file=tmp_path / "good.jsonl",
    )
    report_missing = mixer.build_isolation_report([missing_row], [good_set])
    assert report_missing["ok"] is False
    assert report_missing["blocking_missing_total"] >= 1


def test_filtered_rows_do_not_reach_dedup_sampling_or_rlcd(tmp_path):
    dataset = tmp_path / "filter_order"
    _make_image(dataset / "shared.png", size=(101, 51), color=(20, 30, 40))
    rows = [
        _norm_legacy_row(
            rid="leak-task-s1",
            image="shared.png",
            task="Shared dedup task",
            action={"type": "click", "x": 10, "y": 10, "label": "leaked"},
            target={
                "thought": "",
                "message": "",
                "action": {"type": "click", "x": 10, "y": 10, "label": "leaked"},
                "confidence": 99.0,
            },
        ),
        _norm_legacy_row(
            rid="clean-row",
            image="shared.png",
            task="Shared dedup task",
            action={"type": "click", "x": 20, "y": 20, "label": "clean"},
            target={
                "thought": "",
                "message": "",
                "action": {"type": "click", "x": 20, "y": 20, "label": "clean"},
                "confidence": 50.0,
            },
        ),
    ]
    source = _write_jsonl(dataset / "rows.jsonl", rows)
    eval_img = _make_image(tmp_path / "eval" / "unrelated.png", size=(101, 51), color=(21, 31, 41))
    frozen = _write_jsonl(
        tmp_path / "eval" / "eval.jsonl",
        [{"id": "leak-task-s2", "task": "Eval unrelated task", "image": str(eval_img)}],
    )
    out = tmp_path / "out"
    assert _run(
        tmp_path,
        "--legacy-dataset",
        source,
        "--frozen-eval",
        frozen,
        "--mixture-size",
        1,
        "--rlcd-negatives",
        1,
        "--seed",
        7,
        "--out",
        out,
    ) == 0
    train_rows = _read_jsonl(out / "train.jsonl")
    assert [row["source_id"] for row in train_rows] == ["clean-row"]
    assert train_rows[0]["target"]["action"]["label"] == "clean"
    report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    assert report["valid_counts"]["train_before_eval_filter"] == 2
    assert report["valid_counts"]["train_after_eval_filter"] == 1
    assert report["valid_counts"]["train_filtered_eval_overlap"] == 1
    assert report["eval_filter"]["by_dimension"]["base_task_id"] == 1
    # Filtering happens before dedup: the leaked higher-confidence conflict
    # never reaches deduplication.
    assert report["dedup"]["raw"] == 1
    assert report["dedup"]["kept"] == 1
    assert report["dedup"]["duplicates_dropped"] == 0
    assert report["dedup"]["conflicts_resolved"] == 0
    pairs = _read_jsonl(out / "rlcd_pairs.jsonl")
    assert len(pairs) == 1
    assert "clean-row" in pairs[0]["positive_id"]
    assert "leak-task" not in pairs[0]["positive_id"]
    isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is True
    assert isolation["blocking_overlap_total"] == 0


def test_filtered_middle_step_breaks_chunk_chain(tmp_path):
    dataset = tmp_path / "gap"
    rows: list[dict] = []
    for index in range(5):
        _make_image(dataset / f"a_{index}.png", size=(101, 51), color=(10 + index * 10, 20, 30))
        rows.append(
            _norm_legacy_row(
                rid=f"gap-a-s{index + 1}",
                image=f"a_{index}.png",
                task="Gap task A",
                task_id="gap-a",
                step=index + 1,
                action={"type": "click", "x": 100 + index * 20, "y": 200, "label": f"a{index}"},
            )
        )
    for index in range(4):
        _make_image(dataset / f"b_{index}.png", size=(101, 51), color=(60 + index * 10, 70, 80))
        rows.append(
            _norm_legacy_row(
                rid=f"gap-b-s{index + 1}",
                image=f"b_{index}.png",
                task="Gap task B",
                task_id="gap-b",
                action={"type": "click", "x": 200 + index * 20, "y": 300, "label": f"b{index}"},
                meta={"timestamp_s": float(index + 1), "obs_frame_index": (index + 1) * 10},
            )
        )
    source = _write_jsonl(dataset / "rows.jsonl", rows)
    frozen = _write_jsonl(
        tmp_path / "frozen" / "eval.jsonl",
        [
            {
                "id": "eval-gap-a",
                "task": "Eval gap A image",
                "image": str((dataset / "a_2.png").resolve()),
            },
            {
                "id": "eval-gap-b",
                "task": "Eval gap B image",
                "image": str((dataset / "b_1.png").resolve()),
            },
        ],
    )
    out = tmp_path / "out"
    assert _run(
        tmp_path,
        "--legacy-dataset",
        source,
        "--frozen-eval",
        frozen,
        "--out",
        out,
    ) == 0
    train_rows = _read_jsonl(out / "train.jsonl")
    assert {row["source_id"] for row in train_rows} == {
        "gap-a-s1",
        "gap-a-s2",
        "gap-a-s4",
        "gap-a-s5",
        "gap-b-s1",
        "gap-b-s3",
        "gap-b-s4",
    }
    report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    assert report["eval_filter"]["removed"] == 2
    assert report["eval_filter"]["by_dimension"]["image"] == 2
    chunks = [row for row in train_rows if row.get("meta", {}).get("generated_chunk")]
    a_chunks = [row for row in chunks if row["task_id"] == "gap-a"]
    b_chunks = [row for row in chunks if row["task_id"] == "gap-b"]
    assert len(a_chunks) == 2
    a_labels = sorted(
        sorted(action["label"] for action in chunk["target"]["actions"])
        for chunk in a_chunks
    )
    assert a_labels == [["a0", "a1"], ["a3", "a4"]]
    # No chunk bridges step 2 -> step 4 across the filtered step 3.
    assert all(
        not ({"a1", "a3"} <= {action["label"] for action in chunk["target"]["actions"]})
        for chunk in a_chunks
    )
    assert len(b_chunks) == 1
    assert [action["label"] for action in b_chunks[0]["target"]["actions"]] == ["b2", "b3"]
    for chunk in chunks:
        assert mixer.validate_roundtrips(chunk) is True


def test_upsample_cap_prevents_runaway_reuse(tmp_path):
    source = _mixture_dataset(tmp_path)
    frozen = _unrelated_frozen(tmp_path)
    common = [
        "--legacy-dataset",
        source,
        "--frozen-eval",
        frozen,
        "--mixture-size",
        20,
        "--seed",
        42,
        "--domain-targets",
        "grounding=0.5,game_action=0.25,multistep_gui=0.25,drawing_ink=0,vector_annotation=0",
    ]
    out_cap = tmp_path / "out_cap"
    assert _run(tmp_path, *common, "--out", out_cap) == 0
    report = json.loads((out_cap / "mix_report.json").read_text(encoding="utf-8"))
    game = report["domain_stats"]["game_action"]
    assert game["unique_available"] == 2
    assert game["unique_sampled_count"] == 2
    assert game["sampled_count"] <= 4
    assert game["upsampled_count"] <= 2
    assert game["reuse_rate"] <= 2.0
    assert report["domain_reuse"]["game_action"]["unique_available"] == 2
    assert report["domain_reuse"]["game_action"]["reuse_rate"] <= 2.0
    assert report["mixture"]["max_upsample_factor"] == pytest.approx(2.0)
    assert report["mixture"]["allocation_caps"]["capped_domains"]["game_action"]["capacity"] == 4

    out_unlimited = tmp_path / "out_unlimited"
    assert _run(
        tmp_path,
        *common,
        "--max-upsample-factor",
        0,
        "--out",
        out_unlimited,
    ) == 0
    report_unlimited = json.loads((out_unlimited / "mix_report.json").read_text(encoding="utf-8"))
    game_unlimited = report_unlimited["domain_stats"]["game_action"]
    assert game_unlimited["sampled_count"] == 5
    assert game_unlimited["reuse_rate"] == pytest.approx(2.5)
    assert report_unlimited["mixture"]["allocation_caps"]["capped_domains"] == {}

    out_bad = tmp_path / "out_bad"
    assert (
        _run(
            tmp_path,
            *common,
            "--max-upsample-factor",
            0.5,
            "--out",
            out_bad,
        )
        == 1
    )


def test_video_eval_is_automatically_frozen_eval(tmp_path):
    dataset = tmp_path / "video_leak"
    _make_image(dataset / "images" / "t.png", size=(101, 51), color=(77, 88, 99))
    _make_image(dataset / "images" / "e.png", size=(101, 51), color=(77, 88, 99))  # same bytes
    base = {
        "platform": "Desktop",
        "lang": "en",
        "history": [],
        "screen_size": [101, 51],
        "target_kind": "single",
        "prev_image": None,
        "domain": "grounding",
        "target": {"thought": "", "message": "", "action": {"type": "click", "x": 100, "y": 200, "label": "x"}},
    }
    train_row = {
        **base,
        "id": "vt-1",
        "task_id": "vt-task-1",
        "task": "Video train task",
        "instruction": "Video train task",
        "image": "images/t.png",
    }
    eval_row = {
        **base,
        "id": "ve-1",
        "task_id": "ve-task-1",
        "task": "Video eval task",
        "instruction": "Video eval task",
        "image": "images/e.png",
    }
    _write_jsonl(dataset / "train.jsonl", [train_row])
    _write_jsonl(dataset / "eval.jsonl", [eval_row])
    out = tmp_path / "out"
    assert _run(tmp_path, "--video-dataset", dataset, "--out", out) == 0
    assert _read_jsonl(out / "train.jsonl") == []
    eval_out = _read_jsonl(out / "eval.jsonl")
    assert [row["source_id"] for row in eval_out] == ["ve-1"]
    isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is True
    assert isolation["ignore_task_text"] is False
    entries = [entry for entry in isolation["eval_sets"] if entry["kind"] == "video_eval"]
    assert len(entries) == 1
    assert entries[0]["rows"] == 1
    assert entries[0]["ok"] is True
    assert all(value == 0 for value in entries[0]["overlap_counts"].values())
    assert str(entries[0]["path"]).endswith("eval.jsonl")
    report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    assert report["eval_filter"]["removed"] == 1
    assert report["eval_filter"]["by_dimension"]["image"] == 1


# ---------------------------------------------------------------------------
# CLI end-to-end
# ---------------------------------------------------------------------------


def test_cli_end_to_end_writes_all_outputs(tmp_path):
    dataset = tmp_path / "cli_ds"
    _make_image(dataset / "a.png", size=(101, 51), color=(1, 2, 3))
    _make_image(dataset / "b.png", size=(101, 51), color=(4, 5, 6))
    frozen_img = _make_image(tmp_path / "frozen" / "eval.png", size=(101, 51), color=(7, 8, 9))
    frozen_manifest = _write_jsonl(
        tmp_path / "frozen" / "eval.jsonl",
        [{"id": "frozen-1", "task_id": "frozen-task-1", "task": "Frozen eval task", "image": str(frozen_img)}],
    )
    rows = [
        _legacy_pixel_record(rid="cli-1", image="a.png", task="CLI grounding task", action={"type": "click", "x": 10, "y": 5, "label": "A"}, domain="grounding"),
        _legacy_pixel_record(rid="cli-2", image="b.png", task="CLI multistep task", action={"type": "click", "x": 20, "y": 10, "label": "B"}, domain="multistep_gui"),
    ]
    source = _write_jsonl(dataset / "rows.jsonl", rows)
    out = tmp_path / "cli_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "training" / "v2_data_mixer.py"),
        "--legacy-dataset",
        str(source),
        "--frozen-eval",
        str(frozen_manifest),
        "--domain-targets",
        "grounding=1,multistep_gui=1",
        "--mixture-size",
        "2",
        "--seed",
        "42",
        "--rlcd-negatives",
        "1",
        "--out",
        str(out),
    ]
    completed = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    for filename in (
        "train.jsonl",
        "eval.jsonl",
        "mix_report.json",
        "isolation_report.json",
        "rlcd_pairs.jsonl",
    ):
        assert (out / filename).is_file(), filename
    train_rows = _read_jsonl(out / "train.jsonl")
    assert len(train_rows) == 2
    assert {row["domain"] for row in train_rows} == {"grounding", "multistep_gui"}
    for row in train_rows:
        required = {
            "id",
            "task_id",
            "episode_id",
            "split",
            "domain",
            "source_dataset",
            "source_id",
            "task",
            "instruction",
            "platform",
            "lang",
            "image",
            "prev_image",
            "history",
            "screen_size",
            "coord_space",
            "target_kind",
            "chunk_len",
            "chunk_kind",
            "target",
            "target_structured",
            "compact_v2",
            "action_tokens",
            "confidence",
            "reward",
            "is_positive",
            "quality",
            "rlcd_negatives",
            "meta",
        }
        assert required <= set(row)
        assert row["id"].startswith("v2:")
        assert row["coord_space"] == "norm1000"
        assert row["target"]["coord_space"] == "norm1000"
        assert mixer.validate_roundtrips(row) is True
        assert len(row["rlcd_negatives"]) == 1
    assert _read_jsonl(out / "eval.jsonl") == []
    assert len(_read_jsonl(out / "rlcd_pairs.jsonl")) == 2
    mix_report = json.loads((out / "mix_report.json").read_text(encoding="utf-8"))
    assert mix_report["protocol"] == "openskydive.model_output.v2"
    assert {"source_stats", "dropped", "valid_counts", "dedup", "chunk_stats", "domain_stats", "rlcd_stats", "warnings"} <= set(mix_report)
    isolation = json.loads((out / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is True
    assert isolation["eval_sets"] and isolation["eval_sets"][0]["rows"] == 1
