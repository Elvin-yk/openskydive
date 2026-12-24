"""End-to-end tests for the opt-in desktop media importer. No live desktop required."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from training import v2_data_mixer as mixer
from training.dataflow import sequences
from training.v2_labels import has_review_blocker
from training.video_pipeline.config import PipelineConfig
from training.video_pipeline.dataset import validate_dataset
from training.video_pipeline.desktop import Options, main, run
from training.video_pipeline.desktop_labels import normalize_label
from training.video_pipeline.desktop_media import Frame, Item
from training.video_pipeline.desktop_vision import ChangeMask, classify, ground, pointer, propose_change


def _jsonl(path: Path, *rows: dict) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _rows(out: Path, name="train") -> list[dict]:
    return list(map(json.loads, (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()))


def _run(source, out, **kwargs):
    return run(Options(source, out, device="cpu", ocr="off", **kwargs))


def _screen():
    return np.full((360, 640, 3), 240, dtype=np.uint8)


def _movie(path: Path, frames: list, fps=5) -> Path:
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 360))
    assert video.isOpened()
    try:
        for rgb in frames:
            video.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        video.release()
    return path


def test_labelled_screenshots_mix_and_keep_causal_context(tmp_path):
    Image.new("RGB", (201, 101), "navy").save(tmp_path / "before.png")
    label = dict(image="before.png", application="Firefox", instruction="输入名称", episode_id="one")
    click = dict(action={"type": "click", "x": 100, "y": 100}, coord_space="pixel")
    source = _jsonl(
        tmp_path / "examples.jsonl",
        dict(label, step=1, **click),
        dict(label, step=2, action={"type": "type", "text": "你好"}),
        dict(label, image="blocked.png", step=3, action={"type": "key", "keys": "enter"}, meta={"approved": False}),
        dict(label, step=4, action={"type": "key", "keys": "tab"}, instruction="New field"),
        dict(label, step=5, episode_id="two", instruction="New task", **click),
        dict(label, image="test.png", step=6, episode_id="two", split="eval", **click),
        dict(label, step=7, meta={"verifier_success": False}, **click),
    )
    out = tmp_path / "draft"
    report = _run(source, out)
    assert report["rejections"] == {"source_excluded": 1, "reserved_split": 1, "negative_outcome": 1}
    rows = _rows(out)
    assert len(rows) == 4
    assert all(mixer.validate_roundtrips(r) and not has_review_blocker(r) for r in rows)
    assert all(r["category"] == "browser" and r["target"]["confidence"] is None for r in rows)
    assert rows[0]["target"]["action"] == {"type": "click", "x": 500, "y": 1000}
    assert rows[1]["history"] == [rows[0]["compact_v2"]]
    assert rows[1]["prev_image"] is None
    assert not rows[2]["history"] and not rows[3]["history"]
    assert not validate_dataset(out)[1]
    Image.new("RGB", (30, 20), "yellow").save(tmp_path / "reserved.png")
    frozen = _jsonl(tmp_path / "reserved.jsonl", {"id": "reserved", "task": "Held out",
                                                   "image": str(tmp_path / "reserved.png")})
    mixed = tmp_path / "mixed"
    assert mixer.main(["--video-dataset", str(out), "--frozen-eval", str(frozen), "--out", str(mixed)]) == 0
    assert len(_rows(mixed)) == 4
    assert all(r["meta"]["category"] == "browser" for r in _rows(mixed))


def test_desktop_task_id_stays_isolated_after_review_and_export(tmp_path):
    from training.check_eval_isolation import audit_isolation

    Image.new("RGB", (81, 61), "green").save(tmp_path / "before.png")
    Image.new("RGB", (81, 61), "blue").save(tmp_path / "reserved.png")
    source = _jsonl(tmp_path / "labels.jsonl", dict(
        image="before.png", task_id="private-task", id="original-item-s1", instruction="Choose a cell"))
    draft = tmp_path / "draft"
    _run(source, draft)
    proposal, = _rows(draft, "review")
    choices = _jsonl(tmp_path / "choice.jsonl", dict(
        id=proposal["id"], decision="correct", coord_space="norm1000", action=dict(type="click", x=30, y=40)))
    out = tmp_path / "out"
    _run(draft / "review.jsonl", out, decisions=choices)
    row, = _rows(out)
    assert "private-task" not in str(row) and "original-item" not in str(row)
    row["image"] = str(out / row["image"])
    for held_id in ("private-task-s2", "original-item-s3"):
        held = [dict(id=held_id, task="Other", image=str(tmp_path / "reserved.png"))]
        audit = audit_isolation([row], held)
        assert not audit["ok"] and audit["overlap_counts"] == dict(image=0, id=0, base_task_id=1, task_text=0)
        assert not audit_isolation(held, [row])["ok"]
        index = mixer.build_eval_filter_index([
            mixer.EvalSet("test", "frozen_eval", held, [tmp_path], tmp_path / "held.jsonl")
        ])
        assert mixer.match_eval_filter(row, index) == ["base_task_id"]


def test_native_targets_use_explicit_units_and_count_each_step_once(tmp_path, capsys):
    for name, color in [("first", "green"), ("second", "blue")]:
        Image.new("RGB", (201, 101), color).save(tmp_path / f"{name}.png")
    base = dict(id="sheet-s1", task_id="sheet", step=1, platform="Excel", category="dataset",
                image="first.png", task="Enter a value", target_kind="single")
    click = dict(type="click", x=100, y=50)
    key = dict(type="key", keys="Tab")
    source = _jsonl(tmp_path / "train.jsonl", dict(base, target=dict(action=click)),
                    dict(base, target_kind="chunk", target=dict(actions=[click, key])),
                    dict(base, id="sheet-s2", step=2, image="second.png", target=dict(action=key)))
    assert _run(source, tmp_path / "without")["rejections"]["missing_coord_space"] == 1
    out = tmp_path / "draft"
    assert main(["--input", str(source), "--out", str(out), "--label-space", "pixel",
                 "--device", "cpu", "--ocr", "off"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["skipped_prebuilt_chunks"] == 1 and not report["rejections"]
    a, b = _rows(out)
    assert a["category"] == b["category"] == "office"
    assert a["target"]["action"] == {"type": "click", "x": 500, "y": 500}
    assert b["prev_image"] == a["image"] and b["history"] == [a["compact_v2"]]
    assert b["meta"]["history_ids"] == [a["id"]]
    assert all(mixer.validate_roundtrips(r) for r in (a, b))


def test_nested_labels_cannot_override_units_failures_or_encoded_actions(tmp_path):
    Image.new("RGB", (101, 101), "green").save(tmp_path / "frame.png")
    action = dict(type="click", x=80, y=15)
    row = dict(image="frame.png", instruction="Click", target=dict(action=action, coord_space="norm1000"))
    manifest = _jsonl(tmp_path / "test.jsonl", dict(row, coord_space="pixel"), dict(row, action=action),
                      dict(row, target=dict(action=action, success=False)), dict(row, action_tokens=[]),
                      dict(row, formal_corpus=False), dict(row, split="eval"), row)
    out = tmp_path / "draft"
    report = _run(manifest, out)
    assert report["rejections"] == {"source_excluded": 6, "reserved_split": 1}
    assert not _rows(out)
    # Exercise the field checks separately from the shared-frame exclusion.
    manifest = _jsonl(manifest, dict(row, coord_space="pixel"), dict(row, action=action),
                      dict(row, target=dict(action=action, success=False)), dict(row, action_tokens=[]), row)
    report = _run(manifest, tmp_path / "clean")
    assert report["rejections"] == {"invalid_label": 3, "negative_outcome": 1}
    assert _rows(tmp_path / "clean")[0]["target"]["action"] == action
    assert _run(_jsonl(manifest, row), tmp_path / "units", label_space="pixel")["rejections"] == {
        "invalid_label": 1}


def test_failed_trajectory_header_blocks_all_steps(tmp_path):
    Image.new("RGB", (81, 61), "green").save(tmp_path / "before.png")
    source = _jsonl(
        tmp_path / "traj.jsonl",
        dict(instruction="Save", initial_state="before.png", rollout_success=False),
        dict(step_num=1, action=dict(action_type="CLICK", parameters=dict(x=2, y=3))),
    )
    result = _run(source, tmp_path / "out")
    assert result["rejections"] == {"negative_outcome": 1}
    assert not _rows(tmp_path / "out", "review") and not _rows(tmp_path / "out")


def test_osworld_trajectory_uses_pre_action_frame_and_never_runs_code(tmp_path):
    for name, color in [("start", "red"), ("after", "blue")]:
        Image.new("RGB", (81, 61), color).save(tmp_path / f"{name}.png")
    source = _jsonl(
        tmp_path / "traj.jsonl",
        {"instruction": "Save", "initial_state": "start.png"},
        {"step_num": 1, "action": {"action_type": "CLICK", "parameters": {"x": 80, "y": 30}},
         "screenshot_file": "after.png"},
        {"step_num": 2, "action": {"action_type": "HOTKEY", "parameters": {"keys": ["ctrl", "s"]}},
         "screenshot_file": "after.png"},
        {"step_num": 3, "action": "pyautogui.click(90, 2); unknown()", "screenshot_file": "after.png"},
    )
    out = tmp_path / "review"
    _run(source, out, category="os")
    first, second = _rows(out, "review")
    assert has_review_blocker(first) and not _rows(out)
    assert first["action"] == {"type": "click", "x": 1000, "y": 500}
    assert second["action"] == {"type": "key", "keys": "ctrl+s"}
    with Image.open(out / first["image"]) as img:
        assert img.getpixel((0, 0)) == (255, 0, 0)
    with Image.open(out / second["image"]) as img:
        assert img.getpixel((0, 0)) == (0, 0, 255)
    assert _rows(out, "rejections")[0]["reason"] == "invalid_label"


@pytest.mark.parametrize(("params", "axis", "amount"), [
    ({"dy": 3}, "vertical", -3), ({"dy": -2}, "vertical", 2), ({"dx": 4, "dy": 0}, "horizontal", 4),
])
def test_osworld_wheel_axes(params, axis, amount):
    raw = {"action": {"action_type": "SCROLL", "parameters": params}}
    assert normalize_label(raw, 101, 101) == {"type": "scroll", "axis": axis, "amount": amount}


@pytest.mark.parametrize("label", [
    {"action": {"type": "click", "x": 2, "y": 3}},
    {"action": {"type": "click", "x": 101, "y": 4}, "coord_space": "pixel"},
    {"action": {"type": "click", "x": True, "y": 4}, "coord_space": "pixel"},
    {"action": {"type": "click", "x": 0.6, "y": 4}, "coord_space": "norm1000"},
    {"action": {"type": "click", "x": 1001, "y": 4}, "coord_space": "norm1000"},
    {"action": {"type": "key", "keys": "enter"}, "image_size": [200, 100]},
    {"action": {"action_type": "CLICK", "parameters": {"button": "left"}}},
    {"action": {"action_type": "SCROLL", "parameters": {"dx": 2, "dy": 3}}},
    {"action": {"action_type": "DRAG_TO", "parameters": {"x": 2, "y": 3}}},
    {"box_coordinates": [10, 10, 120, 4]},
    {"box_coordinates": [10, 10, -1, 4]},
    {"box_coordinates": [10, 10, 8, 4], "action": {"type": "done"}},
])
def test_bad_units_sizes_and_implicit_positions_are_not_guessed(label):
    with pytest.raises((ValueError, TypeError)):
        normalize_label(label, 101, 51)


def test_single_image_box_and_strict_input_boundaries(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    Image.new("RGB", (101, 51)).save(folder / "screen.png")
    Image.new("RGB", (101, 51)).save(tmp_path / "external.png")
    item = {"instruction": "Open settings", "image_path": "screen.png",
            "image_size": [101, 51], "category": "os", "box_coordinates": [40, 20, 21, 11]}
    path = _jsonl(folder / "labels.jsonl", item, {**item, "image_path": "../external.png"},
                  {**item, "image_path": "blocked.png", "formal_corpus": False},
                  {**item, "image_path": "blocked.png", "review": {"status": "rejected"}},
                  {**item, "image_path": "blocked.png"})
    out = tmp_path / "result"
    report = _run(path, out)
    assert report["rejections"] == {"source_excluded": 3, "invalid_image": 1}
    row, = _rows(out)
    assert row["domain"] == "grounding" and row["category"] == "os"
    assert row["target"]["action"] == {"type": "click", "x": 500, "y": 500}
    with pytest.raises(ValueError, match="new output"):
        _run(path, out)
    assert _rows(out) == [row]


def test_logged_video_uses_strict_prior_frame_independent_of_sampling(tmp_path):
    frames = [np.full_like(_screen(), 25 * i) for i in range(6)]
    source = _movie(tmp_path / "os.avi", frames)
    events = _jsonl(tmp_path / "events.jsonl", *[
        {"timestamp_s": t, "coord_space": "pixel", "action": {"type": "click", "x": 639, "y": 359}}
        for t in (0, .4, .43, .48, .3, .8, 8)
    ])
    out = tmp_path / "result"
    stats = _run(source, out, events=events, instruction="Select a menu", fps=1)
    assert stats["change_device"] == "unused"
    rows = _rows(out)
    assert [r["meta"]["obs_frame_index"] for r in rows] == [1, 3]
    assert all(r["meta"]["obs_timestamp_s"] < r["meta"]["timestamp_s"] for r in rows)
    assert all(not r["history"] and r["category"] == "os" for r in rows)
    assert stats["rejections"] == {"no_intervening_frame": 2, "no_aligned_observation": 2,
                                   "non_increasing_timestamp": 1}
    with Image.open(out / rows[0]["image"]) as image:
        assert abs(image.getpixel((0, 0))[0] - 25) <= 3


@pytest.mark.parametrize(("name", "app", "expected"), [
    ("", "Windows Explorer", "os"), ("", "Google Chrome", "browser"),
    ("", "OnlyOffice Forms", "office"), ("krita109", "", "drawing"),
    ("", "微信", "daily"), ("wording", "", "daily"),
    ("draft", "LibreOffice Writer", "office"), ("画图", "", "drawing"),
    ("Office", "Firefox", "browser"), ("", "系统设置", "os"),
])
def test_scene_hints_keep_specific_app_evidence(name, app, expected):
    assert classify(_screen(), [], name, app)[0] == expected


def test_pixel_layouts_and_ocr_without_file_names():
    screen = _screen()
    cv2.rectangle(screen, (110, 21), (554, 50), (12, 16, 18), 2)
    assert classify(screen, [])[0] == "browser"
    screen = _screen()
    for x in range(60, 540, 120):
        for y in range(60, 300, 40):
            cv2.rectangle(screen, (x, y), (x + 112, y + 32), (20, 20, 20), 1)
    assert classify(screen, [])[0] == "office"
    screen = _screen()
    screen[:] = 52
    screen[40:335, 50:550] = 250
    assert classify(screen, [])[0] == "drawing"
    assert classify(screen, [("File Explorer", (8, 8, 100, 20))])[0] == "os"
    screen = _screen()
    for x in (10, 50, 90):
        cv2.rectangle(screen, (x, 329), (x + 28, 357), (15, 30, 80), -1)
    assert classify(screen, [])[0] == "os"
    assert classify(_screen(), []) == ("daily", "fallback")


def test_grounding_does_not_invent_an_observed_click():
    screen = _screen()
    assert ground(screen, [], "Save").action is None
    words = [("保存", (30, 35, 60, 30)), ("另存为", (140, 35, 60, 30))]
    assert ground(screen, words, "点击保存").action == {"type": "click", "x": 60, "y": 50}
    assert ground(screen, words + [words[0]], "点击保存").action is None
    assert ground(screen, words, "").action is None
    cv2.rectangle(screen, (25, 25), (110, 75), (0, 30, 60), -1)
    assert ground(screen, words, "").operator == "control_grounding"


def _proposal(tmp_path, category, before, after, check=None):
    frames = (before, after, after if check is None else check)
    mask = ChangeMask("cpu")(*frames)
    cfg = PipelineConfig(video=tmp_path / "screen.avi", out_dir=tmp_path)
    return propose_change(frames, mask, category, cfg)


@pytest.mark.parametrize("dy", [-38, 51])
def test_page_scroll_direction_and_stability(tmp_path, dy):
    before = np.random.default_rng(31).integers(20, 240, size=(360, 640, 3), dtype=np.uint8)
    after = np.roll(before, -dy, axis=0)
    before[:48] = after[:48] = 180
    assert _proposal(tmp_path, "browser", before, after).action == {"type": "scroll", "dy": dy}
    assert _proposal(tmp_path, "browser", before, after, np.roll(after, 45, axis=0)).action is None


def test_profiles_and_negative_controls(tmp_path):
    a = _screen()
    b = a.copy()
    cv2.rectangle(b, (160, 100), (250, 140), (12, 16, 18), 2)
    assert _proposal(tmp_path, "office", a, b).operator == "cell_selection"
    assert _proposal(tmp_path, "daily", a, b).action is None
    cv2.rectangle(b, (160, 100), (250, 140), (12, 16, 18), -1)
    assert _proposal(tmp_path, "os", a, b).action is None
    cv2.putText(a, "File", (176, 130), 0, .7, (10, 10, 10), 2)
    assert _proposal(tmp_path, "os", a, b).operator == "icon_selection"
    assert _proposal(tmp_path, "os", a, b, a).action is None
    highlight = a.copy()
    cv2.rectangle(highlight, (156, 80), (260, 165), (20, 80, 180), 10)
    assert _proposal(tmp_path, "os", a, highlight).operator == "icon_highlight"
    c = a.copy()
    c[180:201, 80:82] = 0
    assert _proposal(tmp_path, "os", a, c).action is None
    cv2.line(c, (340, 180), (470, 260), (25, 80, 140), 6)
    assert _proposal(tmp_path, "drawing", a, c).action["type"] == "ink"
    a[:] = 52
    a[40:335, 50:550] = 250
    b = a.copy()
    b[110:188, 575:600] = 200
    assert _proposal(tmp_path, "drawing", a, b).operator == "outside_canvas"


def test_unresolved_video_needs_a_real_label_and_respects_per_file_limit(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    for i in range(2):
        a = _screen()
        b = a.copy()
        b[60:94, 90:155] = 10 + 30 * i
        b[60:94, 340:405] = 10 + 30 * i
        c = b.copy()
        c[175:212, 90:155] = 20
        c[175:212, 340:405] = 20
        _movie(clips / f"browser{i}.avi", [a] * 3 + [b] * 3 + [c] * 3)
    default = _run(clips, tmp_path / "default")
    assert default["counts"]["review"] == 0
    assert default["skipped_windows"]["competing_targets"] == 4
    out = tmp_path / "review"
    report = _run(clips, out, review_missed=1, instruction="Search")
    assert report["review_actions"] == {"needs_label": 2}
    assert report["counts"]["unresolved_windows"] == 2
    assert report["skipped_windows"]["competing_targets"] == 2
    assert report["counts"]["windows"] == report["counts"]["skipped"] + 2
    assert not _rows(out)
    pending = _rows(out, "review")
    assert len({r["meta"]["source_sha256"] for r in pending}) == 2
    assert all(r["pending_review"] and r["action"] is None and len(r["verification_images"]) == 2
               and r["meta"]["timestamp_source"] == "visual_window" for r in pending)
    assert "Add label" in (out / "review.html").read_text(encoding="utf8")
    source = out / "review.jsonl"
    decision = dict(id=pending[0]["id"], decision="approve")
    path = _jsonl(tmp_path / "decision.jsonl", decision)
    with pytest.raises(ValueError, match="instruction and valid action"):
        _run(source, tmp_path / "unverified", decisions=path)
    _jsonl(path, dict(decision, decision="correct", action=dict(type="key", keys="enter")))
    result = _run(source, tmp_path / "labelled", decisions=path)
    assert result["counts"]["deferred"] == 1
    assert result["review_decisions"] == {"competing_targets": {"added_label": 1}}
    sample, = _rows(tmp_path / "labelled")
    assert sample["target"]["action"] == {"type": "key", "keys": "enter"}
    assert sample["meta"]["action_source"] == "manual_review"
    assert not sample["history"] and "verification_images" not in sample
    assert len(list((tmp_path / "labelled/images").iterdir())) == 1
    with pytest.raises(ValueError, match="non-negative"):
        _run(clips, tmp_path / "invalid", review_missed=-1)


def test_visual_change_text_is_never_an_input_label(tmp_path, monkeypatch):
    from training.video_pipeline import speech, vlm_stage

    class TestModel:
        device, model_name = "cpu", "change-test"

        def generate_multi(self, images, prompt, max_new_tokens):
            assert len(images) == 3 and "chronological" in prompt
            return "TEXT"

        def close(self):
            pass

    monkeypatch.setattr(vlm_stage.VlmClient, "for_descriptions", lambda *_: TestModel())
    a = _screen()
    b = a.copy()
    b[60:94, 90:155] = b[60:94, 340:405] = 10
    video = _movie(tmp_path / "browser.avi", [a] * 3 + [b] * 3)
    out = tmp_path / "pending"
    _run(video, out, review_missed=1, describe="zh", vlm_model=tmp_path)
    note, = _rows(out, "descriptions")
    proposal, = _rows(out, "review")
    assert note["timestamp_source"] == "visual_window" and note["id"] == proposal["id"]
    assert note["description_source"] == "visual_change" and note["action_type"] is None
    assert note["description"] in (out / "review.html").read_text("utf8")
    assert not _rows(out) and not proposal["action"] and "description" not in proposal
    with pytest.raises(ValueError, match="no eligible actions"):
        speech.export(out, tmp_path / "bad", proposals=True)
    fixes = _jsonl(tmp_path / "decisions.jsonl",
                   dict(id=note["id"], decision="correct", action=dict(type="key", keys="enter"),
                        instruction="Submit the form"))
    decision = tmp_path / "labelled"
    _run(out / "review.jsonl", decision, decisions=fixes, describe="zh")
    fixed, = _rows(decision, "descriptions")
    assert fixed["description"] == "按回车键。" and fixed["description_source"] == "action"
    assert fixed["row_sha256"] != note["row_sha256"]


def test_known_proposal_can_be_narrated_without_acceptance(tmp_path):
    from training.video_pipeline import speech

    a = np.random.default_rng(22).integers(25, 225, (360, 640, 3), dtype=np.uint8)
    b = np.roll(a, -64, axis=0)
    a[:48] = b[:48] = 180
    video = _movie(tmp_path / "browser.avi", [a] * 3 + [b] * 3)
    out = tmp_path / "proposed"
    _run(video, out, describe="en")
    assert not _rows(out)
    with pytest.raises(ValueError, match="no eligible actions"):
        speech.export(out, tmp_path / "empty")
    with pytest.raises(ValueError, match="separate"):
        speech.export(out, tmp_path / "bad", proposals=True, field="instruction")
    plan = tmp_path / "listen"
    speech.export(out, plan, proposals=True)
    sample, = _rows(plan, "samples")
    assert sample["pending_review"] and "target" not in sample and "task" not in sample
    assert sample["proposal"]["type"] == "scroll" and sample["description"] == "Scroll down."
    step, = sample["steps"]
    assert step["obs_timestamp_s"] < step["timestamp_s"]
    assert step["timestamp_source"] == "visual_window"
    assert not (plan / "train.jsonl").exists()


def test_manual_label_queue_excludes_noise_motion_and_outside_canvas(tmp_path):
    a = _screen()
    tiny = a.copy()
    tiny[120:123, 220:225] = 1
    tiny[170:173, 250:255] = 1
    for b in (a, tiny, 255 - a):
        p = _proposal(tmp_path, "daily", a, b)
        assert p.action is None and not p.can_request_label
    a[:] = 52
    a[40:335, 50:550] = 250
    b = a.copy()
    b[110:188, 575:600] = 200
    p = _proposal(tmp_path, "drawing", a, b)
    assert p.operator == "outside_canvas" and not p.can_request_label


def test_review_ids_bind_corrections_to_original_evidence(tmp_path):
    before = _screen()
    before[140:188, 200:350] = 130
    after = before.copy()
    after[140:188, 200:350] = 20
    video = _movie(tmp_path / "daily.avi", [before] * 3 + [after] * 3)
    out = tmp_path / "draft"
    report = _run(video, out)
    assert report["counts"]["windows"] == 4 and report["counts"]["train"] == 0
    pending, = _rows(out, "review")
    assert pending["pending_review"] and pending["action"]["type"] == "click"
    assert pending["meta"]["obs_timestamp_s"] < min(pending["verification_timestamps_s"])
    assert pending["image"] not in pending["verification_images"]
    assert len(pending["verification_images"]) == 2
    assert not _rows(out)
    assert _run(out / "review.jsonl", tmp_path / "again")["rejections"] == {"source_excluded": 1}
    decisions = _jsonl(tmp_path / "decision.jsonl",
                       {"id": pending["id"], "decision": "correct", "instruction": "Press save",
                        "coord_space": "pixel", "action": {"type": "click", "x": 255, "y": 152}})
    result = tmp_path / "result"
    corrected = _run(video, result, decisions=decisions)
    assert corrected["review_decisions"] == {pending["meta"]["operator"]: {"correct": 1}}
    sample, = _rows(result)
    assert sample["target"]["action"] == {"type": "click", "x": 399, "y": 423}
    assert sample["meta"]["action_source"] == "manual_review"
    assert "verification_images" not in sample and "verification_images" not in sample["meta"]
    assert not has_review_blocker(sample) and mixer.validate_roundtrips(sample)
    assert len(list((result / "images").iterdir())) == 1
    assert not (result / "review").exists()
    fast = tmp_path / "fast"
    cached = _run(out / "review.jsonl", fast, decisions=decisions)
    assert cached["review_decisions"] == corrected["review_decisions"]
    assert _rows(fast) == [sample]
    Image.new("RGB", (640, 360)).save(out / pending["verification_images"][0])
    with pytest.raises(ValueError, match="image changed"):
        _run(out / "review.jsonl", tmp_path / "tamper", decisions=decisions)
    assert not (tmp_path / "tamper").exists()
    with pytest.raises(ValueError, match="stale"):
        _run(video, tmp_path / "stale", instruction="Something else", decisions=decisions)
    assert not (tmp_path / "stale").exists()


def test_unknown_screenshot_requires_explicit_correction_and_escapes_html(tmp_path):
    src = tmp_path / "images"
    src.mkdir()
    Image.new("RGB", (60, 60), "white").save(src / "x.png")
    Image.new("RGB", (60, 60), "white").save(src / "copy.png")
    Image.new("RGB", (60, 60), "blue").save(src / "y.png")
    (src / "broken.png").write_bytes(b"not a frame")
    task = "</script><script>untrusted()</script>"
    out = tmp_path / "out"
    assert main(["--input", str(src), "--out", str(out), "--instruction", task, "--ocr", "off"]) == 0
    assert task not in (out / "review.html").read_text(encoding="utf-8")
    a, b = _rows(out, "review")
    assert a["action"] is None and b["action"] is None
    decision = _jsonl(tmp_path / "reviewed.jsonl", {"id": a["id"], "decision": "approve"})
    with pytest.raises(ValueError, match="valid action"):
        _run(src, tmp_path / "bad", instruction=task, decisions=decision)
    assert not (tmp_path / "bad").exists()
    _jsonl(decision, {"id": a["id"], "decision": "reject"},
           {"id": b["id"], "decision": "correct", "instruction": "Click center",
            "action": {"type": "click", "x": 500, "y": 500}, "coord_space": "norm1000"})
    report = _run(src, tmp_path / "export", instruction=task, decisions=decision)
    assert report["review_decisions"] == {"no_text_match": {"added_label": 1, "reject": 1}}
    assert report["counts"]["train"] == 1 and report["counts"]["duplicate_files"] == 1
    assert report["rejections"] == {"invalid_image": 1, "review_rejected": 1}
    _jsonl(decision, {"id": b["id"], "decision": "reject"})
    report = _run(out / "review.jsonl", tmp_path / "partial", decisions=decision)
    assert report["counts"]["deferred"] == report["counts"]["rejections"] == 1
    assert report["counts"]["train"] == 0
    _jsonl(out / "review.jsonl", {**a, "formal_corpus": False})
    with pytest.raises(ValueError, match="changed review"):
        _run(out / "review.jsonl", tmp_path / "excluded", decisions=decision)


def test_text_matching_uses_whole_targets_and_control_alignment():
    screen = _screen()
    words = [("Mon", (12, 55, 30, 15)), ("Terminal", (235, 8, 90, 20))]
    assert ground(screen, words, "Go to the next month.").action is None
    assert ground(screen, words, 'Run "pwd" in the terminal.').action is None
    assert ground(screen, words, 'Type "Mon".').action is None
    words += [("Darktheme", (30, 100, 90, 20))]
    task = 'Turn on the "Dark theme" toggle.'
    assert ground(screen, words, task).action is None
    cv2.rectangle(screen, (510, 100), (550, 120), (30, 50, 90), -1)
    proposal = ground(screen, words, task)
    assert proposal.operator == "row_control"
    assert abs(proposal.action["x"] - 530) < 2


def test_pointer_proposal_is_not_an_observed_click(tmp_path):
    from training.video_pipeline.desktop_vision import _pointer_template

    clean = _screen()
    clean[:] = 190
    before = clean.copy()
    arrow = _pointer_template(17)
    y, x = 119, 199
    before[y:y+arrow.shape[0], x:x+arrow.shape[1]] = arrow[..., None]
    shot = ground(before, [], "Select a file")
    assert shot.operator == "visible_pointer" and shot.action == {"type": "click", "x": 200, "y": 120}
    assert _proposal(tmp_path, "os", before, clean).action is None
    after = before.copy()
    after[136:160, 190:250] = 10
    assert _proposal(tmp_path, "os", before, after).operator == "pointer_and_change"
    Image.fromarray(before).save(tmp_path / "file.png")
    batch = _jsonl(tmp_path / "cases.jsonl", {"image": "file.png", "instruction": "Select a file"})
    out = tmp_path / "draft"
    _run(batch, out)
    row, = _rows(out, "review")
    assert row["meta"]["operator"] == "visible_pointer" and has_review_blocker(row)
    assert not list((out / "images").iterdir())


def test_video_device_parity_on_nontrivial_changes():
    frames = np.random.default_rng(32).integers(0, 256, (3, 96, 144, 3), dtype=np.uint8)
    expected = np.minimum(np.max(np.abs(frames[0].astype(int) - frames[1]), axis=2),
                          np.max(np.abs(frames[0].astype(int) - frames[2]), axis=2)) >= 32
    assert np.array_equal(ChangeMask("cpu")(*frames), expected)
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        assert np.array_equal(ChangeMask("cuda:0")(*frames), expected)
    else:
        with pytest.raises((RuntimeError, AssertionError)):
            ChangeMask("cuda")


def test_logged_video_can_form_only_contiguous_task_chunks(tmp_path):
    source = _movie(tmp_path / "browser.avi", [np.full_like(_screen(), 15 * i) for i in range(8)])
    labels = _jsonl(tmp_path / "events.jsonl", *[
        {"timestamp_s": (i + .5) / 5, "instruction": "Task A" if i < 3 else "Task B",
         "action": {"type": "click", "x": 300+i, "y": 150}, "coord_space": "pixel"}
        for i in range(4)
    ])
    out = tmp_path / "draft"
    _run(source, out, events=labels)
    rows = _rows(out)
    assert rows[2]["meta"]["history_ids"] == [r["id"] for r in rows[:2]]
    assert rows[3]["task_id"] != rows[2]["task_id"] and not rows[3]["history"]
    frozen = _jsonl(tmp_path / "frozen.jsonl", {"id": "test", "task": "A different task",
                                               "image": str(tmp_path / "reserved.png")})
    Image.new("RGB", (120, 80), "red").save(tmp_path / "reserved.png")
    mixed = tmp_path / "mixed"
    assert mixer.main(["--video-dataset", str(out), "--frozen-eval", str(frozen), "--out", str(mixed)]) == 0
    chunks = [r for r in _rows(mixed) if r["target_kind"] == "chunk"]
    assert [r["target"]["actions"] for r in chunks] == [[r["target"]["action"] for r in rows[:3]]]


def test_task_boundaries_apply_even_with_the_same_episode_and_instruction(tmp_path):
    labels = []
    for i in range(6):
        image = f"step{i}.png"
        Image.new("RGB", (101, 101), (60, 40, 10 * i)).save(tmp_path / image)
        labels.append(dict(image=image, task="Edit document", episode_id="one", step=i,
                           task_id="a" if i < 2 else "b", platform="Windows",
                           application="Word" if i < 5 else "Excel",
                           action={"type": "done"} if i == 2 else {"type": "click", "x": i, "y": 50}))
    out = tmp_path / "draft"
    _run(_jsonl(tmp_path / "steps.jsonl", *labels), out, label_space="pixel")
    rows = _rows(out)
    assert len(rows) == 6 and len({r["episode_id"] for r in rows}) == 1
    assert rows[1]["task_id"] != rows[2]["task_id"]
    assert all(not rows[i]["history"] and not rows[i]["prev_image"] for i in (0, 2, 3))
    assert [len(g) for g in sequences.groups(rows)] == [1] * 6


def test_logged_video_groups_by_event_time_across_native_frame_rates(tmp_path):
    frames = []
    for i in range(36):
        frame = _screen()
        frame[20:100, 50:130 + i] = [60, 10, 50]
        frames.append(frame)
    video = _movie(tmp_path / "browser.avi", frames, fps=30)
    events = _jsonl(tmp_path / "events.jsonl", *[
        dict(id=f"event-{i}", timestamp_s=t, task="Review orders", application="Firefox",
             action=dict(type="click", x=80 + i, y=55)) for i, t in enumerate((.18, .48, .78))
    ])
    out = tmp_path / "draft"
    _run(video, out, events=events, label_space="pixel")
    rows = _rows(out)
    a, b, c = rows
    assert b["meta"]["obs_frame_index"] - a["meta"]["obs_frame_index"] > 2
    assert list(sequences.groups(rows)) == [rows]
    for fields in (
        dict(obs_timestamp_s=.17), dict(timestamp_s=1.35), dict(obs_frame_index=1),
        dict(operator="unverified"), dict(action_source="manual_review"),
    ):
        changed = [a, dict(b, meta={**b["meta"], **fields}), c]
        assert all(len(g) == 1 for g in sequences.groups(changed))
    assert all(len(g) == 1 for g in sequences.groups([a, dict(b, target=dict(
        action=dict(type="click", x=1000, y=1000))), c]))
    Image.new("RGB", (120, 80), "red").save(tmp_path / "held.png")
    frozen = _jsonl(tmp_path / "frozen.jsonl", dict(id="held", task="Another task", image="held.png"))
    mixed = tmp_path / "mixed"
    assert mixer.main(["--video-dataset", str(out), "--frozen-eval", str(frozen), "--out", str(mixed)]) == 0
    chunks = [r for r in _rows(mixed) if r["target_kind"] == "chunk"]
    assert [r["target"]["actions"] for r in chunks] == [[r["target"]["action"] for r in rows]]
    assert chunks[0]["meta"]["source_task_hashes"] == sequences.provenance(rows)["source_task_hashes"]


def test_one_video_keeps_a_common_split_but_separates_logged_episodes_and_gaps(tmp_path):
    source = _movie(tmp_path / "browser.avi", [np.full_like(_screen(), 16 * i) for i in range(14)])
    events = _jsonl(tmp_path / "events.jsonl", *[
        dict(step=step, episode_id=episode, task_id="same", timestamp_s=(i + .5) / 5,
             instruction="Open a tab", action=dict(type="click", x=45, y=80))
        for i, (step, episode) in enumerate(((1, "a"), (2, "b"), (3, "b"), (5, "b"),
                                             (6, "b"), (True, "b"), (7, "b"), (8, [])))
    ])
    out = tmp_path / "draft"
    report = _run(source, out, events=events, label_space="pixel")
    rows = _rows(out)
    assert report["rejections"] == {"invalid_episode": 2}
    assert [r["step"] for r in rows] == [1, 2, 3, 5, 6, 7]
    assert len({r["episode_id"] for r in rows}) == 1
    assert rows[0]["task_id"] != rows[1]["task_id"]
    assert [len(r["history"]) for r in rows] == [0, 0, 1, 0, 1, 0]
    assert all(len(group) == 1 for group in sequences.groups(rows))


def test_video_header_invalidates_cache_for_small_app_title_changes(tmp_path):
    from training.video_pipeline.desktop import Pipeline

    class Reader:
        def __call__(self, header):
            app = "Browser" if header[4, 4, 0] == 0 else "Office"
            return [(app, (0, 0, 50, 12))]

    pipe = Pipeline(Options(tmp_path, tmp_path, ocr="off"), tmp_path, {})
    pipe.reader = Reader()
    frame = np.zeros((360, 640, 3), np.uint8)
    assert pipe.scene(Item("x", 0, "video", Frame(frame)), "1")[0] == "browser"
    frame[:16, :45] = 115
    assert pipe.scene(Item("x", 1, "video", Frame(frame)), "1")[0] == "office"


def test_device_validation_and_unreadable_movie_in_batch(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    Image.new("RGB", (80, 40), "blue").save(folder / "settings.png")
    (folder / "broken.mp4").write_bytes(b"not a movie")
    out = tmp_path / "draft"
    with pytest.raises(ValueError, match="device"):
        run(Options(folder, out, device="unknown"))
    # Exercise the public CLI, including process shutdown after a decoder error.
    result = subprocess.run(
        [sys.executable, "-m", "training.video_pipeline", "--input", str(folder), "--out", str(out),
         "--device", "cpu", "--ocr", "off"],
        capture_output=True, text=True, check=True, timeout=30,
    )
    report = json.loads(result.stdout)
    assert report["rejections"] == {"invalid_video": 1}
    assert report["review_by_category"] == {"os": 1}


def test_malformed_or_stale_decisions_cannot_publish_partial_data(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (80, 40), "white").save(path)
    draft = tmp_path / "draft"
    _run(path, draft)
    row, = _rows(draft, "review")
    decision = {"id": row["id"], "decision": "correct", "instruction": "Click",
                "action": {"type": "click", "x": 80, "y": 40}, "coord_space": "pixel"}
    out = tmp_path / "out"
    for choices in [[decision], [decision, decision], [dict(decision, pending_review=True)]]:
        changes = _jsonl(tmp_path / "choices.jsonl", *choices)
        with pytest.raises(ValueError):
            _run(draft / "review.jsonl", out, decisions=changes)
        assert not out.exists()


@pytest.mark.parametrize(("task", "expected"), [
    ('On this LibreOffice app, please select the drawing toolbar.', "office"),
    ('In Google Sheets, change the title to "Browser".', "office"),
    ('Open the file "office.txt" in the file dialog.', "os"),
    ('在 Firefox 中打开“表格”。', "browser"),
    ('在画图里选中图层', "drawing"),
    ('Right click "Photoshop" in the file manager.', "os"),
    ('Open "Settings" in Visual Studio Code.', "daily"),
])
def test_instruction_app_ignores_quoted_strings_and_incidental_words(task, expected):
    assert classify(_screen(), [], instruction=task) == (expected, "instruction_app")
    assert classify(_screen(), [], app="Chrome", instruction=task)[1] == "application"
    assert classify(_screen(), [("Krita", (0, 0, 64, 16))], instruction=task) == ("drawing", "header_text")


def test_weak_application_hints_do_not_turn_content_into_titles():
    assert classify(_screen(), [], instruction='Search for "in Excel".') == ("daily", "fallback")
    assert classify(_screen(), [], instruction='Type a word in the editor.') == ("daily", "fallback")
    assert classify(_screen(), [], instruction='In Chrome, compare in Firefox.') == ("browser", "instruction_app")
    assert classify(_screen(), [], instruction='In Chrome, compare in Excel.') == ("daily", "fallback")
    words = [(s, (i*80, 20, 72, 16)) for i, s in enumerate(["Run", "Explorer", "Save", "Terminal"])]
    assert classify(_screen(), words, instruction="Select in the explorer and run it.") == ("daily", "editor_toolbar")
    assert classify(_screen(), [("Save As", (5, 5, 60, 16)), ("Downloads", (10, 34, 60, 16))]) == (
        "os", "file_dialog")


def test_cached_ocr_never_reuses_a_task_or_target(tmp_path, monkeypatch):
    from training.video_pipeline import desktop

    seen = []

    def recognize(self, image):
        seen.append(image.shape)
        return [("One", (40, 115, 60, 30)), ("Two", (230, 115, 60, 30))]

    monkeypatch.setattr(desktop.TextReader, "__call__", recognize)
    Image.fromarray(_screen()).save(tmp_path / "one.png")
    Image.fromarray(_screen()).save(tmp_path / "two.png")
    batch = _jsonl(tmp_path / "batch.jsonl",
                   {"image": "one.png", "instruction": 'Right-click "One" in Firefox.'},
                   {"image": "two.png", "instruction": 'Double click "Two" in Excel.'})
    out = tmp_path / "draft"
    report = run(Options(batch, out, device="cpu", ocr="auto"))
    assert seen == [(360, 640, 3)]
    a, b = _rows(out, "review")
    assert a["id"] != b["id"] and a["image"] == b["image"]
    assert a["category"] == "browser" and b["category"] == "office"
    assert a["action"] == {"type": "right_click", "x": 110, "y": 362}
    assert b["action"] == {"type": "double_click", "x": 407, "y": 362}
    assert report["review_actions"] == {"right_click": 1, "double_click": 1}
    assert not _rows(out)
    pipe = desktop.Pipeline(Options(tmp_path, tmp_path), tmp_path, {})
    for idx, (task, expected) in enumerate((("In Word, save", "office"), ("In Krita, save", "drawing"))):
        item = Item("clip", idx, "video", Frame(_screen()))
        assert pipe.scene(item, "clip", task)[0] == expected
    assert len(seen) == 2


def test_row_target_requires_a_unique_anchor_and_button_on_the_same_line():
    words = [("A-1", (10, 100, 50, 18)), ("A-10", (10, 145, 60, 18)),
             ("Edit", (420, 103, 60, 20)), ("Edit", (420, 145, 60, 20))]
    task = 'Click "Edit" in the row for "A-1".'
    found = ground(_screen(), words, task)
    assert found.operator == "row_target" and found.action == {"type": "click", "x": 450, "y": 113}
    for bad in [words[1:], words[:2] + words[3:], words + [words[0]], words + [words[2]]]:
        assert ground(_screen(), bad, task).operator == "ambiguous_row"
    chinese = [("蓝色", (12, 35, 62, 18)), ("修改", (420, 35, 60, 20)), ("修改", (420, 98, 60, 20))]
    assert ground(_screen(), chinese, "右键点击“蓝色”所在行的“修改”").action == {
        "type": "right_click", "x": 450, "y": 45}


@pytest.mark.parametrize(("task", "gesture"), [
    ('Hover over "View"', "move"), ('Right click "View"', "right_click"),
    ('In Excel, double-click "View".', "double_click"), ('在浏览器中右键点击“View”', "right_click"),
    ('请双击“View”', "double_click"), ('请右键单击“View”', "right_click"),
    ('悬停在“View”', "move"), ('Click "View"', "click"),
])
def test_explicit_point_gesture_prefers_named_target_over_unrelated_pointer(task, gesture):
    from training.video_pipeline.desktop_vision import _pointer_template

    rgb = _screen()
    marker = _pointer_template(17)
    rgb[80:80+marker.shape[0], 300:300+marker.shape[1]] = marker[..., None]
    assert pointer(rgb) is not None
    assert ground(rgb, [("View", (50, 130, 60, 20))], task).action == {
        "type": gesture, "x": 80, "y": 140}


def test_no_click_on_unresolved_multiple_steps_or_finished_state():
    screen = _screen()
    labels = [("Open", (270, 80, 60, 22)), ("Next", (550, 300, 60, 20))]
    assert ground(screen, labels, 'Choose "Blue" and click Next.').action is None
    assert ground(screen, labels, 'Do not click Open').action is None
    assert ground(screen, labels, 'Double-click "Open" then select Next.').action is None
    completed = [*labels, ("Opened report", (40, 280, 132, 16))]
    assert ground(screen, completed, 'Click "Open".').operator == "possible_after_state"
    assert ground(screen, completed, 'Click "Next".').action["type"] == "click"
    assert ground(screen, [("文件已保存", (20, 285, 90, 24))], '点击保存').operator == "possible_after_state"
    caption = [*labels, ("I agree", (125, 170, 68, 20))]
    assert ground(screen, caption, "Accept the terms and click Next").action is None
    caption = [*labels, ("I accept the policy", (125, 170, 140, 20))]
    cv2.rectangle(screen, (98, 171), (117, 190), (42, 45, 65), 1)
    proposal = ground(screen, caption, "Accept the policy and click Next")
    assert proposal.operator == "row_control" and abs(proposal.action["x"] - 108) <= 2


def test_pointer_rejects_competing_arrows_and_plain_shapes():
    from training.video_pipeline.desktop_vision import _pointer_template

    rgb = np.full_like(_screen(), 190)
    cv2.fillPoly(rgb, [np.array([[50, 80], [65, 95], [50, 95]])], (255, 255, 255))
    cv2.putText(rgb, "AAAA", (100, 150), 0, .8, (255, 255, 255), 2)
    assert pointer(rgb) is None
    for y, height in [(35, 12), (200, 32)]:
        marker = _pointer_template(height)
        rgb[y:y+marker.shape[0], 199:199+marker.shape[1]] = marker[..., None]
        if height == 12:
            assert pointer(rgb)[:2] == (200, 36)
            assert pointer(255 - rgb)[:2] == (200, 36)
    assert pointer(rgb) is None
    rgb[:] = 36
    # A raised index finger above a broad palm with three shorter fingers.
    rgb[140:151, 210:223] = 253
    rgb[128:143, 213:215] = 253
    for x in (216, 219, 222):
        rgb[134:143, x:x+1] = 253
    assert pointer(rgb)[:2] == (213, 127)


def test_rolling_windows_reuse_only_identical_adjacent_frames(monkeypatch, tmp_path):
    from training.video_pipeline import clean

    masks = [ChangeMask("cpu")]
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        masks.append(ChangeMask("cuda:0"))
    rng = np.random.default_rng(2)
    frames = [np.full((80, 120, 3), 120, np.uint8)] + [
        rng.integers(88, 153, (80, 120, 3), dtype=np.uint8) for _ in range(5)]
    for op in masks:
        for i in [0, 1, 2, 0, 3]:
            a, b, c = frames[i:i+3]
            expected = ((np.abs(a.astype(int) - b).max(2) >= 32) & (np.abs(a.astype(int) - c).max(2) >= 32))
            assert np.array_equal(op(a, b, c, reuse=True), expected)
        assert not op(a, a, c).any()
    observations = [Frame(f, i) for i, f in enumerate(frames)]
    seen = []
    monkeypatch.setattr(clean, "detect_canvas_rect", lambda rgb, margin: seen.append(id(rgb)))
    mask = np.zeros((80, 120), np.uint8)
    mask[35:39, 40:60] = 1
    cfg = PipelineConfig(video=tmp_path / "v.avi", out_dir=tmp_path)
    for i in range(4):
        propose_change(tuple(observations[i:i+3]), mask, "drawing", cfg)
    assert seen == [id(f) for f in frames]


def test_async_image_failure_never_publishes_a_draft(tmp_path, monkeypatch):
    from training.video_pipeline import desktop

    def broken(frame, path):
        raise OSError("PNG write failed")

    monkeypatch.setattr(desktop, "_save", broken)
    Image.fromarray(_screen()).save(tmp_path / "one.png")
    with pytest.raises(OSError, match="PNG write failed"):
        _run(tmp_path / "one.png", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_screenshot_correction_and_original_failure_cannot_both_be_accepted(tmp_path):
    Image.fromarray(_screen()).save(tmp_path / "plain.png")
    draft = tmp_path / "draft"
    stats = _run(tmp_path / "plain.png", draft, instruction="Click Save.")
    assert stats["review_actions"] == {"needs_label": 1}
    row, = _rows(draft, "review")
    decision = dict(id=row["id"], decision="correct", category="office", coord_space="norm1000",
                    action={"type": "click", "x": 125, "y": 254})
    with pytest.raises(ValueError, match="contradictory"):
        _run(draft / "review.jsonl", tmp_path / "bad",
             decisions=_jsonl(tmp_path / "bad.jsonl", dict(decision, verifier_success=False)))
    approved = tmp_path / "approved"
    _run(draft / "review.jsonl", approved, decisions=_jsonl(tmp_path / "ok.jsonl", decision))
    sample, = _rows(approved)
    assert sample["category"] == "office" and sample["meta"]["category_source"] == "manual_review"
