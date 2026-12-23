"""Exercise the Mandarin file replay with synthetic bytes and no weights or devices."""

import asyncio
import hashlib
import io
import json
import sys
import wave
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
