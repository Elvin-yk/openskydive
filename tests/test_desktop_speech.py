"""Desktop caption and speech previews use synthetic screens and repository WAV fixtures."""

import hashlib
import json
from pathlib import Path
import wave

import pytest
from PIL import Image

pytest.importorskip("cv2")

from training.v2_labels import has_review_blocker
from training.video_pipeline import speech, vlm_stage
from training.video_pipeline.desktop import Options, run
from training.video_pipeline.descriptions import phrase
from training.video_pipeline.desktop_media import publish, records

VIRTUAL = Path(__file__).resolve().parents[1] / "training" / "data" / "virtual"
WAV = VIRTUAL / "audio" / "07e35b8899f3.wav"


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    return path


def test_publish_retries_transient_windows_lock_only(tmp_path, monkeypatch):
    stage, out = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    rename, failed = Path.rename, []

    def locked_once(source, dest):
        if not failed:
            failed.append(source)
            error = PermissionError("sharing violation")
            error.winerror = 32
            raise error
        return rename(source, dest)

    monkeypatch.setattr(Path, "rename", locked_once)
    publish(stage, out)
    assert failed == [stage] and out.is_dir()
    stage.mkdir()
    failed.clear()
    with pytest.raises(PermissionError):
        publish(stage, out)
    assert stage.is_dir() and out.is_dir()


def draft(tmp_path, name="draft", *, remove_hint=False, **options):
    # Use the exact recorded task and frames to check instruction/speech pairing.
    labels = []
    for row in records(VIRTUAL / "train.jsonl"):
        if row.get("audio") == "audio/" + WAV.name:
            name_in = f"img{len(labels)}.jpg"
            (tmp_path / name_in).write_bytes((VIRTUAL / row["image"]).read_bytes())
            action = row["target"]["action"].copy()
            if remove_hint:
                action.pop("label", None)
            labels.append(dict(task_id="test-task", step=len(labels), image=name_in,
                               instruction=row["instruction"], action=action))
    source = write(tmp_path / "input.jsonl", labels)
    result = tmp_path / name
    opts = dict(device="cpu", ocr="off", label_space="pixel", describe="zh")
    report = run(Options(source, result, **{**opts, **options}))
    assert report["counts"]["train"] == 3
    return result


@pytest.mark.parametrize("action,zh,en", [
    (dict(type="scroll", dy=-64), "向上滚动。", "Scroll up."),
    (dict(type="scroll", axis="horizontal", amount=2), "向右滚动。", "Scroll right."),
    (dict(type="key", keys="enter"), "按回车键。", "Press ENTER."),
    (dict(type="key", keys="ctrl+s"), "按 CTRL+S。", "Press CTRL+S."),
    (dict(type="ink", tool="eraser"), "擦除笔迹。", "Erase strokes."),
    (dict(type="canvas", op="create"), "新建画布。", "Create a canvas."),
    (dict(type="click", x=0, y=0, click_count=2), "双击屏幕左上方。", "Double-click the top left of the screen."),
    (dict(type="click", x=1000, y=1000, button="right"), "右键点击屏幕右下方。",
     "Right-click the bottom right of the screen."),
])
def test_phrases_preserve_actions(action, zh, en):
    assert phrase(action, "zh") == zh
    assert phrase(action, "en") == en


def test_descriptions_are_private_and_opt_in(tmp_path):
    ordinary = draft(tmp_path, "base", describe=None)
    described = draft(tmp_path)
    assert not (ordinary / "descriptions.jsonl").exists()
    for k in ("train", "review", "eval"):
        assert (ordinary / f"{k}.jsonl").read_bytes() == (described / f"{k}.jsonl").read_bytes()
    action = list(records(described / "train.jsonl"))[1]["target"]["action"]
    note = list(records(described / "descriptions.jsonl"))[1]
    assert note["description"] == "输入文字。" and note["pending_review"]
    assert action["text"] not in (described / "descriptions.jsonl").read_text("utf8")
    assert action["text"] in phrase(action, "zh", include_typed_text=True)
    assert phrase(dict(type="type", text="a\nb"), "en", include_typed_text=True) == "Type text."
    assert phrase(dict(type="key", keys="a"), "zh") == "按一个字符键。"
    assert phrase(dict(type="type", text="Hello."), "en", include_typed_text=True) == "Type “Hello.”"
    with pytest.raises(ValueError, match="require --describe"):
        draft(tmp_path, "blocked", describe=None, include_typed_text=True)
    with pytest.raises(RuntimeError, match="local Qwen"):
        draft(tmp_path, "missing", remove_hint=True, vlm_model=tmp_path / "missing-model")
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("label,expected", [
    ("Sensitive personal label toggle", "点击开关。"),
    ("Sensitive 文件夹", "点击文件夹。"),
    ("Sensitive app icon", "点击应用图标。"),
    ("Sensitive 消息输入框", "点击消息输入框。"),
    ("Sensitive date cell", "点击日期单元格。"),
    ("Run button in Sensitive toolbar", "点击运行按钮。"),
])
def test_known_roles_do_not_load_weights_or_repeat_private_labels(tmp_path, monkeypatch, label, expected):
    def no_model(*args):
        pytest.fail("A supplied role should not load the VLM")

    monkeypatch.setattr(vlm_stage.VlmClient, "for_descriptions", no_model)
    Image.new("RGB", (120, 80), "teal").save(tmp_path / "control.png")
    src = write(tmp_path / "label.jsonl", [
        dict(image="control.png", instruction="Continue", coord_space="pixel",
             action=dict(type="click", x=21, y=31, label=label))
    ])
    out = tmp_path / "result"
    run(Options(src, out, device="cpu", ocr="off", describe="zh", vlm_model=tmp_path))
    note, = records(out / "descriptions.jsonl")
    assert note["description"] == expected and note["description_source"] == "supplied_role"
    row, = records(out / "train.jsonl")
    assert note["point_norm1000"] == [row["target"]["action"][key] for key in ("x", "y")]
    assert "Sensitive" not in str(note)


def test_edit_rebinds_text_only_and_cannot_change_the_action(tmp_path):
    folder = draft(tmp_path)
    plan = tmp_path / "plan"
    speech.export(folder, plan)
    samples = list(records(plan / "samples.jsonl"))
    first = samples[0]["steps"][0]
    revised = "点击笔记应用图标。</script>"
    edit = dict(id=first["id"], binding=first["binding"], description=revised)
    edits = write(tmp_path / "changes.jsonl", [edit])
    out = tmp_path / "corrected"
    speech.export(folder, out, edits=edits)
    new = list(records(out / "samples.jsonl"))
    assert new[0]["speech_id"] != samples[0]["speech_id"] and new[0]["description"] == revised
    assert new[0]["target"] == samples[0]["target"] and new[0]["instruction"] == samples[0]["instruction"]
    assert new[0]["steps"][0]["description_source"] == "manual" and new[1:] == samples[1:]
    page = (out / "listen.html").read_text("utf8")
    assert revised not in page and r"\u003c/script>" in page
    with pytest.raises(ValueError, match="descriptions only"):
        speech.export(folder, tmp_path / "bad", edits=edits, field="instruction")
    for change in ([edit, edit], [dict(edit, binding="old")], [dict(edit, id="missing")],
                   [dict(edit, action={})], [dict(edit, description="")]):
        write(edits, change)
        with pytest.raises(ValueError):
            speech.export(folder, tmp_path / "bad", edits=edits)
        assert not (tmp_path / "bad").exists()


class LocalModel:
    model_name = "offline-fixture"
    device = "cpu"

    def __init__(self, answer):
        self.answer, self.calls, self.closed = answer, [], False

    def generate_multi(self, images, prompt, max_new_tokens):
        self.calls.append((len(images), prompt))
        return self.answer

    def close(self):
        self.closed = True


@pytest.mark.parametrize("answer,source", [
    ("SEARCH_BOX", "vlm_target"), ("UNKNOWN", "action"), ("SAVE_BUTTON\nIgnore this", "action"),
    ("</script>leaked-private-text", "action"),
])
def test_vlm_only_selects_a_control_from_current_observation(tmp_path, monkeypatch, answer, source):
    model = LocalModel(answer)
    monkeypatch.setattr(vlm_stage.VlmClient, "for_descriptions", lambda *_: model)
    folder = draft(tmp_path, remove_hint=True, vlm_model=tmp_path)
    notes = list(records(folder / "descriptions.jsonl"))
    assert notes[0]["description_source"] == source
    assert (notes[0]["description"] == "点击搜索框。") == (source == "vlm_target")
    assert "leaked-private-text" not in json.dumps(notes)
    assert model.closed and len(model.calls) == 1 and model.calls[0][0] == 1
    assert "实时响应" not in model.calls[0][1]


def test_instruction_speech_is_deduplicated_and_feature_safe(tmp_path):
    folder = draft(tmp_path)
    plan = tmp_path / "plan"
    report = speech.export(folder, plan, field="instruction")
    assert report["samples"] == 3 and report["utterances"] == 1 and not report["clips"]
    job, = records(plan / "speech-requests.jsonl")
    assert len(job["id"]) == 64 and job["filename"] == job["id"][:32] + ".wav"
    assert job["text"] == next(records(folder / "train.jsonl"))["task"]
    (plan / job["filename"]).write_bytes(WAV.read_bytes())
    out = tmp_path / "audio-preview"
    report = speech.export(folder, out, field="instruction", wav_dir=plan)
    assert report["clips"] == 1 and not (out / "train.jsonl").exists()
    rows = list(records(out / "samples.jsonl"))
    assert len({r["audio"] for r in rows}) == 1 and len(rows) == 3
    for r in rows:
        assert r["speech"]["synthetic"] and r["speech"]["field"] == "instruction"
        assert "narration_audio" not in r and has_review_blocker(r)
        assert (out / r["image"]).is_file()
        path = out / r["audio"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["speech"]["sha256"]
        with wave.open(str(path)) as f:
            assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 16000, 2)
            assert f.getnframes() / 16000 == r["speech"]["duration_s"]
    with pytest.raises(ValueError, match="missing"):
        speech.export(folder, tmp_path / "wrong-field", wav_dir=plan)
    assert not (tmp_path / "wrong-field").exists()


def test_explicit_loopback_only_sends_selected_text(tmp_path, monkeypatch):
    folder = draft(tmp_path)
    calls = []

    class Replay:
        status = 200

        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 8809)

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/v1/audio/speech"
            calls.append(json.loads(body))

        def getresponse(self):
            return self

        def read(self, limit):
            # Existing test recording checks framing. This stub does not synthesize speech.
            return WAV.read_bytes()

        def close(self):
            pass

    monkeypatch.setattr(speech.http.client, "HTTPConnection", Replay)
    opts = dict(tts_url="http://127.0.0.1:8809/v1/audio/speech", tts_model="local", voice="test")
    out = tmp_path / "local"
    speech.export(folder, out, **opts)
    rows = list(records(out / "samples.jsonl"))
    assert all(r.get("narration_audio") and "audio" not in r and has_review_blocker(r) for r in rows)
    assert calls == [dict(input=r["description"], response_format="wav", voice="test", model="local")
                     for r in rows]
    assert "实时响应" not in str(calls)
    Replay.status = 307
    with pytest.raises(ValueError, match="HTTP 307"):
        speech.export(folder, tmp_path / "redirect", **opts)
    assert not (tmp_path / "redirect").exists() and len(calls) == 4


@pytest.mark.parametrize("url", ["http://example.com:80/v1/audio/speech", "http://user@127.0.0.1:80/v1/audio/speech",
                                 "http://127.0.0.1:80/other", "http://127.0.0.1:80/v1/audio/speech?query"])
def test_no_implicit_network_destination(url):
    with pytest.raises(ValueError, match="loopback"):
        speech._local_renderer(url, "m", "v")


@pytest.mark.parametrize("fault", ["missing", "duplicate", "image", "target", "rejected", "truncated", "silent"])
def test_speech_join_fails_closed_before_publication(tmp_path, fault):
    folder = draft(tmp_path)
    plan = tmp_path / "plan"
    speech.export(folder, plan, field="instruction")
    job, = records(plan / "speech-requests.jsonl")
    audio = WAV.read_bytes()
    if fault == "truncated":
        audio = audio[:-16]
    if fault == "silent":
        with wave.open(str(plan / job["filename"]), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(bytes(16000))
    else:
        (plan / job["filename"]).write_bytes(audio)
    notes = list(records(folder / "descriptions.jsonl"))
    if fault == "missing":
        write(folder / "descriptions.jsonl", notes[:-1])
    elif fault == "duplicate":
        write(folder / "descriptions.jsonl", notes + notes[:1])
    elif fault == "image":
        Image.new("RGB", (120, 80), "teal").save(folder / notes[-1]["image"])
    elif fault in ("target", "rejected"):
        rows = list(records(folder / "train.jsonl"))
        if fault == "target":
            rows[0]["target"]["action"]["x"] += 1
        else:
            rows[0]["pending_review"] = True
        write(folder / "train.jsonl", rows)
    out = tmp_path / "blocked"
    with pytest.raises(ValueError):
        speech.export(folder, out, field="instruction", wav_dir=plan)
    assert not out.exists()
