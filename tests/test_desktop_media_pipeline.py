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
from training.v2_labels import has_review_blocker
from training.video_pipeline.config import PipelineConfig
from training.video_pipeline.dataset import validate_dataset
from training.video_pipeline.desktop import Options, main, run
from training.video_pipeline.desktop_labels import normalize_label
from training.video_pipeline.desktop_media import Frame, Item
from training.video_pipeline.desktop_vision import ChangeMask, classify, ground, propose_change


def _jsonl(path: Path, *rows: dict) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _rows(out: Path, name="train") -> list[dict]:
    return list(map(json.loads, (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()))


def _run(source, out, **kwargs):
    return run(Options(source, out, device="cpu", ocr="off", **kwargs))


def _screen():
    return np.full((360, 640, 3), 240, dtype=np.uint8)


def _movie(path: Path, frames: list) -> Path:
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (640, 360))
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
    _run(video, result, decisions=decisions)
    sample, = _rows(result)
    assert sample["target"]["action"] == {"type": "click", "x": 399, "y": 423}
    assert sample["meta"]["action_source"] == "manual_review"
    assert "verification_images" not in sample and "verification_images" not in sample["meta"]
    assert not has_review_blocker(sample) and mixer.validate_roundtrips(sample)
    assert len(list((result / "images").iterdir())) == 1
    assert not (result / "review").exists()
    fast = tmp_path / "fast"
    _run(out / "review.jsonl", fast, decisions=decisions)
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
