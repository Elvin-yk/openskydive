"""Compatibility tests for the private trajectory index. No desktop capture."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
from PIL import Image

from training.trajectory import SCHEMA, export_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from import_agent_trajectories import convert_procua, main  # noqa: E402


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def native(tmp_path, steps, **extra):
    raw = tmp_path / "source"
    home = raw / "part_1/run/task"
    home.mkdir(parents=True)
    Image.new("RGB", (400, 300), "blue").save(home / "shot.png")
    file = home / "trajectory.json"
    file.write_text(json.dumps(dict(trajectory_id="原始任务-7", goal="Open the chart",
                                    steps=steps, **extra)), encoding="utf8")
    return raw, file


def test_native_preserves_source_boundaries_without_changing_flat_data(tmp_path):
    command = "pyautogui.click(100, 50)\npyautogui.press('enter')"
    first = dict(screenshot="shot.png", action_type="pyautogui", pyautogui_command=command,
                 raw_response="private response")
    second = dict(screenshot="shot.png", pyautogui_command="pyautogui.write('figures')")
    steps = [
        {"subgoal": "Open", "subgoal_intent": "Find a sheet",
         "actions": [dict(first, screenshot="missing.png"), first]},
        {"subgoal": "Open", "actions": [second]},
        {"actions": [dict(second, pyautogui_command="terminate('success')"), second]},
    ]
    raw, file = native(tmp_path, steps, metadata={"os": "Linux", "application": "Calc", "other": "private"})
    before = file.read_bytes()
    old, new = tmp_path / "old", tmp_path / "new"
    args = dict(eval_ratio=0.0, with_chunks=True, coords="pixels", max_width=200)
    old_meta = convert_procua(raw, old, **args)
    new_meta = convert_procua(raw, new, trajectories=True, **args)
    assert old_meta == new_meta
    assert file.read_bytes() == before
    assert not list(old.glob("*.trajectories.jsonl"))
    for path in old.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (new / path.relative_to(old)).read_bytes()
    assert not read(new / "eval.trajectories.jsonl")
    item, = read(new / "train.trajectories.jsonl")
    assert item["schema"] == SCHEMA
    assert item["trajectory_id"] == "原始任务-7"
    assert item["metadata"]["source_sha256"] == hashlib.sha256(before).hexdigest()
    assert item["metadata"]["os"] == "Linux"
    assert item["metadata"]["source_action_count"] == 5
    assert item["metadata"]["indexed_source_actions"] == 3
    assert "private" not in json.dumps(item)
    a, b, c = item["steps"]
    assert a["subgoal_intent"] == "Find a sheet"
    assert a["subgoal"] == b["subgoal"]
    assert "subgoal_intent" not in b and "subgoal" not in c
    assert [s["source_step_index"] for s in item["steps"]] == [0, 1, 2]
    flat = [r for r in read(new / "train.jsonl") if r["target_kind"] == "single"]
    actions = [act for group in item["steps"] for act in group["actions"]]
    assert [act["row_id"] for act in actions] == [r["id"] for r in flat]
    assert [act["source_action_index"] for act in actions] == [1, 1, 0, 1]
    assert [act["command_index"] for act in actions] == [0, 1, 0, 0]
    click = actions[0]
    assert click["screen_size"] == [200, 150] and click["source_screen_size"] == [400, 300]
    assert click["pyautogui_command"] == command
    assert click["action"]["x"] == 251 and click["action"]["y"] == 168
    assert flat[0]["target"]["action"]["x"] == 50
    with pytest.raises(FileExistsError):
        convert_procua(raw, old, trajectories=True)


def test_long_task_and_separate_eval(tmp_path):
    action = dict(screenshot="part_1/run/task/shot.png", pyautogui_command="pyautogui.press('enter')")
    raw, _ = native(tmp_path, [{"actions": [action] * 40}])
    out = tmp_path / "new"
    main(["--format", "procua", "--raw-dir", str(raw), "--out", str(out),
          "--trajectories", "--max-actions-per-task", "0", "--eval-ratio", "1", "--coords", "pixels"])
    assert not read(out / "train.trajectories.jsonl")
    item, = read(out / "eval.trajectories.jsonl")
    step, = item["steps"]
    assert len(step["actions"]) == 40
    assert step["actions"][-1]["source_action_index"] == 39
    assert "os" not in item["metadata"] and "subgoal" not in step


def test_native_rejects_collisions_after_task_id_cleanup(tmp_path):
    action = dict(screenshot="part_1/run/task/shot.png", pyautogui_command="pyautogui.press('enter')")
    raw, path = native(tmp_path, [{"actions": [action]}])
    other = raw / "part_1/run/other/trajectory.json"
    other.parent.mkdir()
    data = json.loads(path.read_text(encoding="utf8"))
    data["trajectory_id"] = "另一个任务-7"  # Both IDs normalize to the same flat key.
    other.write_text(json.dumps(data), encoding="utf8")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="ambiguous ProCUA"):
        convert_procua(raw, out, trajectories=True)
    assert not list(out.glob("*.jsonl"))


def row(i, **fields):
    return dict(id=f"r{i}", task_id="t", task="Select", image="before.png",
                screen_size=[640, 480], target={"action": dict(type="click", x=0, y=479)}, **fields)


def test_legacy_rows_optional_fields_and_no_overwrites(tmp_path):
    src, out = tmp_path / "train.jsonl", tmp_path / "index.jsonl"
    write(src, [row(0), row(1, meta=dict(obs_timestamp_s=0.2, timestamp_s=0.3, groundcua_id="p")),
                row(2, target_kind="chunk"), row(3, pending_review=True), row(4, verifier_success=False),
                dict(record_type="general_qa"), row(5, subgoal="Next")])
    original = src.read_bytes()
    assert export_rows(src, out, label_space="pixel") == dict(
        actions=3, trajectories=1, excluded=2, skipped_chunks=1, skipped_qa=1)
    item, = read(out)
    before, after = item["steps"]
    assert before.keys() == {"actions"} and after["subgoal"] == "Next"
    first, second = before["actions"]
    assert first["action"] == {"type": "click", "x": 0, "y": 1000}
    assert "timestamp_s" not in first and "step" not in first
    assert second["groundcua_id"] == "p" and second["timestamp_s"] == 0.3
    for path in (src, out):
        with pytest.raises(FileExistsError):
            export_rows(src, path, label_space="pixel")
    assert src.read_bytes() == original


@pytest.mark.parametrize("change", [
    {"step": 1}, {"task": "different"}, {"coord_space": "norm1000"},
    {"split": "eval"}, {"meta": {"timestamp_s": 3, "obs_timestamp_s": 3}},
])
def test_conflicts_leave_no_partial_index(tmp_path, change):
    src, out = tmp_path / "train.jsonl", tmp_path / "index.jsonl"
    write(src, [row(0, episode_id="other"), row(1, step=1), dict(row(2, step=2), **change)])
    with pytest.raises(ValueError):
        export_rows(src, out, label_space="pixel")
    assert not out.exists()


def test_versioned_schema_and_real_sample(tmp_path):
    schema = json.loads((ROOT / "training/trajectory.schema.json").read_text(encoding="utf8"))
    assert schema["properties"]["schema"]["const"] == SCHEMA
    src = ROOT / "training/data/videocua_sample/train.jsonl"
    out = tmp_path / "index.jsonl"
    with pytest.raises(ValueError):
        export_rows(src, out)
    assert not out.exists()
    stats = export_rows(src, out, label_space="pixel")
    singles = [r for r in read(src) if r["target_kind"] == "single"]
    assert stats["actions"] == len(singles) and stats["skipped_chunks"] > 0
    items = read(out)
    assert stats["trajectories"] == len({row["task_id"] for row in singles})
    assert {a["row_id"] for i in items for s in i["steps"] for a in s["actions"]} == {r["id"] for r in singles}
    assert all(i["schema"] == SCHEMA for i in items)
