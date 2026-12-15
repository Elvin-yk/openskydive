"""Data quality checks must run before runtime coordinate clamping."""

import json
import wave

import pytest
from PIL import Image

from training.check_dataset import check_dataset, validate_target


@pytest.mark.parametrize("bad", [
    {"type": "click", "x": 320, "y": 1, "label": "OK"},
    {"type": "double_click", "x": 2, "y": 3, "label": "  "},
    {"type": "right_click", "x": -1, "y": 20, "label": "File"},
    {"type": "scroll", "x": 1, "y": -3, "amount": 2},
    {"type": "drag", "x": 1, "y": 2, "end_x": 3, "end_y": 200},
    {"type": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4, "path": [[1, 2], [320, 2]]},
    {"type": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4, "path": [[1, 2], [3]]},
    {"type": "annotate", "shape": "arrow", "x": 1, "y": 2, "to_x": -1, "to_y": 4},
])
def test_dataset_rejects_bad_targets_in_single_and_batched_records(bad):
    valid = {"type": "click", "x": 319, "y": 199, "label": "OK"}
    assert not validate_target({"action": valid}, 320, 200)
    assert validate_target({"action": bad}, 320, 200)
    assert validate_target({"actions": [valid, bad]}, 320, 200)


def test_strict_check_detects_identical_inputs_even_with_different_ids_and_actions(tmp_path):
    Image.new("RGB", (32, 24)).save(tmp_path / "one.jpg")
    (tmp_path / "two.jpg").write_bytes((tmp_path / "one.jpg").read_bytes())
    train = dict(id="a", task="Read", image="one.jpg", target={"action": {"type": "done"}})
    evaluation = dict(train, id="b", image="two.jpg", target={"action": {"type": "wait"}})
    (tmp_path / "train.jsonl").write_text(json.dumps(train), encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text(json.dumps(evaluation), encoding="utf-8")
    report, errors = check_dataset(tmp_path)
    assert not errors and report["input_overlap"] == 1
    assert "input overlap" in check_dataset(tmp_path, strict_splits=True)[1][0]
    evaluation["history"] = ["Different context"]
    (tmp_path / "eval.jsonl").write_text(json.dumps(evaluation), encoding="utf-8")
    assert not check_dataset(tmp_path, strict_splits=True)[1]


def test_dataset_checks_later_media_and_reports_bad_rows(tmp_path):
    Image.new("RGB", (32, 24)).save(tmp_path / "ok.jpg")
    with wave.open(str(tmp_path / "ok.wav"), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(b"\x00\x00" * 16)
    (tmp_path / "bad.jpg").write_bytes(b"bad")
    (tmp_path / "bad.wav").write_bytes(b"bad")
    record = dict(id="ok", task="Finish", screen_size=[32, 24], image="ok.jpg",
                  audio="ok.wav", target={"action": {"type": "done"}})
    rows = [record, dict(record, id="later", image="bad.jpg", audio="bad.wav"),
            dict(record, id="prev", prev_image="bad.jpg"),
            dict(record, id="badsize", screen_size=[32]),
            dict(record, id="badtarget", target=["bad"])]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{bad\nnull\n", encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text("", encoding="utf-8")
    report, errors = check_dataset(tmp_path)
    assert report["train"]["records"] == len(rows)
    for reason in ("later: bad image", "later: bad wav", "prev: bad prev_image", "badsize: ", "badtarget: ", "line 6", "line 7"):
        assert any(reason in err for err in errors), errors
