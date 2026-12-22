import json
import sys
from pathlib import Path

import pytest

from openskydive.actions import Action
from openskydive.protocol import action_norm1000_to_pixel, action_pixel_to_norm1000

TRAINING_DIR = Path(__file__).resolve().parent.parent / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from import_videocua import map_action_log, parse_hotkey  # noqa: E402


def sample_log():
    return [
        {"action_type": "MOVE_TO", "timestamp": 1.0, "action_params": {"x": 150, "y": 300}},
        {"action_type": "CLICK", "timestamp": 1.1, "action_params": {"x": 150, "y": 300, "text": "Left", "numClicks": 1}},
        {"action_type": "CLICK", "timestamp": 2.0, "action_params": {"x": 600, "y": 450, "text": "Left", "numClicks": 2}},
        {"action_type": "CLICK", "timestamp": 2.5, "action_params": {"x": 700, "y": 500, "text": "Right", "numClicks": 1}},
        {"action_type": "TYPING", "timestamp": 3.0, "action_params": {"text": "hello"}},
        {"action_type": "PRESS", "timestamp": 4.0, "action_params": {"text": "Enter"}},
        {"action_type": "HOTKEY", "timestamp": 5.0, "action_params": {"text": "Ctrl + D"}},
        {"action_type": "SCROLL", "timestamp": 6.0, "action_params": {"scrollY": 240}},
        {"action_type": "MOVE_TO", "timestamp": 7.0, "action_params": {"x": 300, "y": 400}},
        {"action_type": "MOUSE_DOWN", "timestamp": 7.1, "action_params": {"text": "Left"}},
        {"action_type": "DRAG_TO", "timestamp": 7.5, "action_params": {"x": 900, "y": 540}},
        {"action_type": "MOUSE_UP", "timestamp": 7.5, "action_params": {"text": "Left"}},
        {"action_type": "TERMINATE_SUCCESS", "timestamp": 8.0, "action_params": {}},
    ]


def test_map_action_log_maps_actions_and_scales_coordinates():
    events, w, h = map_action_log(sample_log(), 1920, 1080, target_width=1280)
    assert (w, h) == (1280, 720)
    actions = [e["action"] for e in events]
    types = [a["type"] for a in actions]
    assert types == ["click", "double_click", "right_click", "type", "key", "key", "scroll", "drag", "done"]
    click = actions[0]
    assert (click["x"], click["y"]) == (100, 200) and click["label"] == "ui element"
    assert actions[1]["x"] == 400 and actions[1]["y"] == 300
    assert actions[3] == {"type": "type", "text": "hello"}
    assert actions[4] == {"type": "key", "keys": "enter"}
    assert actions[5] == {"type": "key", "keys": "ctrl+d"}
    # pyautogui positive scrollY = scroll up -> OpenSkydive negative amount = up
    assert actions[6]["amount"] < 0
    # drag starts at the last cursor position after MOVE_TO (300,400)->(200,267) and ends at (900,540)->(600,360)
    drag = actions[7]
    assert drag["type"] == "drag" and (drag["to_x"], drag["to_y"]) == (600, 360)
    assert drag["x"] == 200 and abs(drag["y"] - 267) <= 1
    assert actions[-1]["type"] == "done"


def test_parse_hotkey_variants():
    assert parse_hotkey({"text": "Ctrl + Shift + S"}) == "ctrl+shift+s"
    assert parse_hotkey({"keys": ["Ctrl", "C"]}) == "ctrl+c"
    assert parse_hotkey({"key": "Return"}) == "enter"
    assert parse_hotkey({}) is None


def test_videocua_single_actions_use_frame_pixels_before_wire_encoding():
    sample = TRAINING_DIR / "data" / "videocua_sample"
    meta = json.loads((sample / "meta.json").read_text(encoding="utf-8"))
    checked = 0
    for split in ("train", "eval"):
        for line in (sample / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["target_kind"] != "single":
                continue
            width, height = row["screen_size"]
            action = row["target"]["action"]
            wire = action_pixel_to_norm1000(Action(**action), width, height)
            restored = action_norm1000_to_pixel(wire, width, height)
            assert restored.type == action["type"]
            for field in ("text", "keys", "amount"):
                if field in action:
                    assert getattr(restored, field) == action[field], row["id"]
            for field, extent in (("x", width), ("y", height), ("to_x", width), ("to_y", height)):
                if field in action:
                    pixel = action[field]
                    assert type(pixel) is int and 0 <= pixel < extent, row["id"]
                    assert wire[field] == round(pixel * 1000 / (extent - 1)), row["id"]
                    # The committed sample has no axis longer than 1280 pixels.
                    assert abs(getattr(restored, field) - pixel) <= 1, row["id"]
            checked += 1
    assert checked == meta["single_records"] > 0


def _write_seekable_clip(cv2, np, path, codec):
    """Validate the encoder and reader separately from action conversion."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 10.0, (320, 200))
    try:
        if not writer.isOpened():
            return "no encoder"
        for i in range(40):
            writer.write(np.full((200, 320, 3), (i * 5, 80, 160), dtype=np.uint8))
    finally:
        writer.release()
    if not path.is_file() or not path.stat().st_size:
        return "empty file"
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened() or not 9.9 < reader.get(cv2.CAP_PROP_FPS) < 10.1:
            return "unreadable or wrong frame rate"
        for index in (4, 14, 29):
            reader.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = reader.read()
            if not ok or frame.shape[:2] != (200, 320) or abs(float(frame[40, 40, 0]) - index * 5) > 12:
                return f"cannot seek to frame {index}"
    finally:
        reader.release()
    return ""


@pytest.mark.parametrize("codecs", [(("mp4v", ".mp4"), ("MJPG", ".avi")), (("MJPG", ".avi"),)],
                         ids=["prefer-mp4", "mjpeg"])
def test_convert_task_with_synthetic_video(tmp_path, codecs):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    task_dir = tmp_path / "raw" / "DemoApp" / "1001"
    video_dir = task_dir / "video"
    video_dir.mkdir(parents=True)
    # The macOS wheel may read an MP4 but fail to write one. Never hand a
    # broken fixture to the importer or skip its record and history checks.
    failures = {}
    for codec, suffix in codecs:
        candidate = tmp_path / ("synthetic" + suffix)
        reason = _write_seekable_clip(cv2, np, candidate, codec)
        if not reason:
            candidate.rename(video_dir / ("video" + suffix))
            break
        failures[codec] = reason
    else:
        pytest.fail(f"No seekable synthetic clip with OpenCV {cv2.__version__}: {failures}")
    log = {
        "task_id": 1001,
        "task_instruction": "Click the button and type hi",
        "platform": "DemoApp",
        "action_log": [
            {"action_type": "CLICK", "timestamp": 0.5, "action_params": {"x": 100, "y": 50, "text": "Left", "numClicks": 1}},
            {"action_type": "TYPING", "timestamp": 1.5, "action_params": {"text": "hi"}},
            {"action_type": "TERMINATE_SUCCESS", "timestamp": 3.0, "action_params": {}},
        ],
    }
    (task_dir / "action_log.json").write_text(json.dumps(log), encoding="utf-8")
    from import_videocua import convert_task

    out_dir = tmp_path / "out"
    cache = {}
    recs = convert_task(cv2, task_dir, out_dir, cache, max_width=320, with_prev_frame=True, with_chunks=True)
    # 3 actions + 2 chunks
    assert len(recs) == 5, (codec, failures)
    singles = [r for r in recs if r["target_kind"] == "single"]
    chunks = [r for r in recs if r["target_kind"] == "chunk"]
    assert [r["target"]["action"]["type"] for r in singles] == ["click", "type", "done"]
    assert len(chunks) == 2
    assert chunks[0]["target"]["actions"][0]["type"] == "click"
    assert singles[0]["screen_size"] == [320, 200]
    assert singles[0]["history"] == []
    assert "prev_image" in singles[1] and "prev_image" not in singles[0]
    for r in recs:
        assert (out_dir / r["image"]).exists()
    assert len(cache) == 3
    # The importer must sample distinct frames immediately before each action.
    for row, index in zip(singles, (4, 14, 29)):
        sample = cv2.imread(str(out_dir / row["image"]))
        assert abs(float(sample[40, 40, 0]) - index * 5) <= 16


def test_merge_datasets(tmp_path):
    from merge_datasets import merge

    def make_ds(name, rec_ids):
        d = tmp_path / name
        (d / "images").mkdir(parents=True)
        recs = []
        for i, rid in enumerate(rec_ids):
            (d / "images" / f"{rid}.jpg").write_bytes(b"\xff\xd8\xff" + rid.encode())
            recs.append(
                {
                    "id": rid,
                    "task_id": "t1",
                    "split": "train",
                    "task": "do something",
                    "image": f"images/{rid}.jpg",
                    "target": {"action": {"type": "done", "text": "ok"}},
                }
            )
        (d / "train.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        (d / "eval.jsonl").write_text("", encoding="utf-8")
        return d

    d1 = make_ds("a", ["r1"])
    d2 = make_ds("b", ["r2"])
    out = tmp_path / "merged"
    meta = merge([d1, d2], out)
    assert meta["train_records"] == 2
    assert meta["unique_task_ids"] == 2
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len({r["task_id"] for r in rows}) == 2
    for r in rows:
        assert (out / r["image"]).exists()
