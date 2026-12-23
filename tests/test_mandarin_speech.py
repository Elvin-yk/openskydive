"""Exercise the Mandarin file replay with synthetic bytes and no weights or devices."""

import asyncio
import hashlib
import io
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from benchmarks import mandarin_speech as speech
from benchmarks.voice_replay import wav_bytes


def test_references_match_reviewable_drafts_without_aliasing_other_editors():
    rows = [speech.score(key, phrase) for key, phrase, _ in speech.inventory()]
    summary = speech.summarize(rows)
    assert summary["edit"] == {
        "count": 12, "nonempty": 12, "bound": 12, "review": 12, "exact": 12, "wrong_operation": 0,
    }
    for group in ("other", "negative"):
        assert summary[group] == {"count": 12, "nonempty": 12, "unexpected_editor": 0}
    assert summary["short"]["count"] == summary["short"]["agreement"] == 8
    assert {rate for _, _, rate in speech.inventory()} == {-1, 0, 1}


@pytest.mark.parametrize("key,text,check", [
    ("insert-1", "请在记事本中输入风筝", {"bound": True, "exact": False}),
    ("insert-1", "请在记事本中输入风筝。", {"bound": True, "exact": True}),
    ("append-2", "请在记事本中输入风筝。", {"bound": False, "wrong_operation": True}),
    ("replace-2", "在笔记本里输入晚安。", {"bound": False, "exact": False}),
    ("other-2", "在记事本里输入书名。", {"unexpected_editor": True}),
    ("negative-4", "记事本怎么换行？", {"unexpected_editor": False}),
    ("zh-correct", " 不对﹐", {"agreement": True}),
    ("padded-zh-stop", "Till，", {"agreement": False}),
    ("long-silence", "在文件资源中输入文件资源。", {"nonempty": True}),
])
def test_target_literal_controls_and_short_words_are_independent(key, text, check):
    actual = speech.score(key, text)
    assert actual.items() >= check.items()
    assert text not in json.dumps(actual, ensure_ascii=False)


def test_complete_inventory_includes_padded_interjections_and_nonspeech(tmp_path):
    pcm = b"\x00\x01" * 16000
    for name, _, _ in speech.inventory():
        (tmp_path / (name + ".wav")).write_bytes(wav_bytes(pcm))
    clips = speech.stimuli(tmp_path)
    assert len(clips) == 61
    assert clips["zh-stop"] == pcm
    assert clips["padded-zh-stop"] == bytes(11200) + pcm + bytes(28800)
    assert clips["long-silence"] == bytes(7 * 32000)
    assert len(speech.nonspeech()) == 9 and speech.nonspeech() == speech.nonspeech()
    (tmp_path / "zh-stop.wav").write_bytes(wav_bytes(bytes(32000)))
    with pytest.raises(ValueError, match="non-silent"):
        speech.stimuli(tmp_path)


def test_evaluate_uses_audio_only_no_correction_no_retry_and_no_transcript_in_report():
    pcm = b"\x01\x00" * 16000
    results = [{"ok": True, "latency_ms": 4, "text": text, "backend": "private-backend"}
               for text in ("在记事本里输入不应保存的内容。", "")]
    engine = SimpleNamespace(mode="local", transcribe=AsyncMock(side_effect=results))
    rows = asyncio.run(speech.evaluate(engine, {"insert-1": pcm, "padded-zh-correct": pcm}))
    assert len(rows) == engine.transcribe.await_count == 2
    for call in engine.transcribe.await_args_list:
        assert call.kwargs == {"language": "zh"} and len(call.args) == 1
        with wave.open(io.BytesIO(call.args[0])) as clip:
            assert clip.readframes(clip.getnframes()) == pcm
    assert rows[0]["bound"] and not rows[0]["exact"]
    assert rows[0]["pcm_sha256"] == hashlib.sha256(pcm).hexdigest()
    assert not rows[1]["agreement"] and not rows[1]["nonempty"]
    report = json.dumps(rows, ensure_ascii=False)
    assert "不应保存" not in report and "private-backend" not in report


def test_never_substitutes_a_recognizer_or_scores_an_error_as_silence():
    engine = SimpleNamespace(mode="remote", transcribe=AsyncMock(return_value={"ok": False}))
    with pytest.raises(ValueError):
        asyncio.run(speech.evaluate(engine, {"long-silence": bytes(32000)}))
    engine.transcribe.assert_not_awaited()
    engine.mode = "local"
    with pytest.raises(RuntimeError, match="long-silence"):
        asyncio.run(speech.evaluate(engine, {"long-silence": bytes(32000)}))
    engine.transcribe.assert_awaited_once()


def test_local_snapshot_requires_tokenizer_and_prevents_downloads(tmp_path, monkeypatch):
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", SimpleNamespace(download_model=download))
    for name in ("model.bin", "config.json"):
        (tmp_path / name).write_bytes(b"fixture")
    with pytest.raises(ValueError, match="Incomplete"):
        speech.cached_model("small")
    download.assert_called_once_with("small", local_files_only=True)
    (tmp_path / "tokenizer.json").touch()
    assert speech.cached_model("small") == tmp_path


@pytest.mark.parametrize("model,bound,exact,short,padded", [("base", 6, 4, 7, 6), ("small", 9, 5, 8, 8)])
def test_recorded_mandarin_comparison_keeps_speech_and_nonspeech_paired(model, bound, exact, short, padded):
    """Validate the published measurements. No ASR accuracy claim for the code under test."""
    root = Path(speech.__file__).parent
    pairs = []
    for arm, commit in (("reference", "444162a"), ("duration", "354729c")):
        report = json.loads((root / f"2026-12-23-zh-{arm}-{model}.json").read_bytes())
        assert not report["dirty"] and report["revision"].startswith(commit)
        assert not report["microphone"] and not report["desktop"] and report["level"] == "E1"
        assert report["language"] == "zh" and report["model"] == model and report["compute"] == "int8"
        rows = report["trials"]
        assert len(rows) == len({row["case"] for row in rows}) == 61
        summary = speech.summarize(rows)
        assert summary == report["summary"]
        assert summary["short"]["agreement"] == short and summary["padded"]["agreement"] == padded
        assert summary["nonspeech"]["count"] == 9 and summary["nonspeech"]["nonempty"] == 0
        assert all(summary[k]["unexpected_editor"] == 0 for k in ("negative", "other", "short", "padded", "nonspeech"))
        edits = summary["edit"]
        assert edits["count"] == 12 and not edits["wrong_operation"]
        assert edits["review"] == edits["bound"] == (bound if arm == "duration" else 0)
        assert edits["exact"] == (exact if arm == "duration" else 0)
        for row in rows:
            assert set(row) == {"case", "pcm_sha256", "samples", "recognition_ms"} | set(speech.score(row["case"], ""))
        pairs.append(report)
    a, b = pairs
    for field in ("os", "python", "engine", "ctranslate2", "model_sha256", "sample_rate"):
        assert a[field] == b[field]
    for old, new in zip(a["trials"], b["trials"]):
        assert all(old[k] == new[k] for k in ("case", "group", "pcm_sha256", "samples"))
        if old["group"] != "edit":
            assert all(old[k] == new[k] for k in old if k != "recognition_ms")


def test_built_hud_language_arms_keep_same_audio_and_every_unapproved_edit():
    from benchmarks.windows_apps.compare import _index, compare

    root = Path(speech.__file__).parent
    arms = []
    for language in ("auto", "zh"):
        data = json.loads((root / f"2026-12-23-isolated-hud-mandarin-{language}.json").read_bytes())
        assert data["revision"].startswith("52f8a6b") and not data["dirty"]
        assert data.get("asr_language", "auto") == language and data["asr_mode"] == "whisper"
        assert data["hud"] and data["local_fast_commands"] and data["local_controls"]
        assert not data["setup"]["review_accepted"] and not data["physical_microphone"]
        _index(data)
        keyboard, voice = [[r for r in data["trials"] if r["input"] == source] for source in ("keyboard", "asr")]
        assert len(voice) == len(keyboard) == 11 and all(row["passed"] for row in keyboard)
        assert not any(r["extra_inputs"] or r["failed_inputs"] or r["false_done"] for r in data["trials"])
        assert all(row["hud"]["signal_matches"] and row["hud"]["submitted"] for row in voice)
        assert all(r["verification"] == "unchanged" and not r["dispatches"] for r in voice if not r["passed"])
        assert all(r["app"] == "private_list" and r["dispatches"] == ["click"] for r in voice if r["passed"])
        assert sum(r["passed"] for r in voice) == (2 if language == "zh" else 0)
        assert sum(r["review"] == "voice_text" for r in voice) == (3 if language == "zh" else 0)
        assert sum(bool(r["asr_check"]["literal_exact"]) for r in voice) == int(language == "zh")
        arms.append(data)
    a, b = arms
    with pytest.raises(ValueError, match="Different file language"):
        compare(a, b)
    assert a["setup"] == b["setup"] and a["revision"] == b["revision"]
    for first, second in zip(a["trials"], b["trials"]):
        assert (first["case"], first["input"]) == (second["case"], second["input"])
        if first["input"] == "asr":
            assert first["pcm_sha256"] == second["pcm_sha256"]
            assert first["hud"]["uploaded_sha256"] == second["hud"]["uploaded_sha256"]
