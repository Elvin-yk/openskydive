"""Exercise the local Whisper adapter without a codec, model download or microphone."""

import asyncio
import io
import sys
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from benchmarks.voice_replay import InvalidTranscript, recognize_wav
from openskydive.config import Settings
from openskydive.gateway import create_gateway_app
from openskydive.gateway.stt import GatewaySTT


def wav(samples, *, rate=16000, channels=1):
    payload = io.BytesIO()
    with wave.open(payload, "wb") as audio:
        audio.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return payload.getvalue()


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr("openskydive.gateway.stt.faster_whisper_installed", lambda: True)
    engine = GatewaySTT(backend="whisper")
    model = Mock()
    model.transcribe.return_value = ([SimpleNamespace(text="  停 ")], SimpleNamespace(language="zh"))
    monkeypatch.setattr(engine, "_ensure_local_model", Mock(return_value=model))
    return engine


@pytest.mark.parametrize("frame,rate,count", [
    ([0], 16000, 7 * 16000),
    ([46], 8000, 2200),
    ([-9], 44100, 3055),
    ([1], 16000, 1),
    ([32767, -32767], 16000, 290),
])
def test_constant_signal_cannot_generate_a_command(engine, frame, rate, count):
    audio = wav(frame * count, rate=rate, channels=len(frame))
    response = asyncio.run(engine.transcribe(audio, language=" zh "))
    assert response["ok"] and response["status"] == 200 and response["latency_ms"] >= 0
    assert response["text"] == "" and response["language"] == "zh"
    assert response["backend"] == engine.backend_name
    engine._ensure_local_model.assert_not_called()


@pytest.mark.parametrize("seconds,vad,language", [(1, False, "zh"), (15, False, ""), (16, True, "en")])
def test_quiet_variation_keeps_every_sample_and_vad_policy(engine, seconds, vad, language):
    samples = [0, 1] * (seconds * 8000)
    response = asyncio.run(engine.transcribe(wav(samples), language=language))
    assert response["ok"] and response["text"] == "停"
    model = engine._ensure_local_model.return_value
    model.transcribe.assert_called_once()
    (received,), options = model.transcribe.call_args
    np.testing.assert_array_equal(received, np.asarray(samples, dtype=np.float32) / 32768.0)
    assert options["vad_filter"] is vad and ("vad_parameters" in options) is vad
    assert options["language"] == (language or None)
    assert ("initial_prompt" in options) is (language == "zh")


@pytest.mark.parametrize("samples,status,text", [
    ([0, 0], 200, ""), ([0, 1], 200, "停"), ([], 400, ""),
    ([np.nan], 400, ""), ([0, np.inf], 400, ""), (None, 400, ""),
])
def test_codec_input_checked_once_before_inference(engine, samples, status, text, monkeypatch):
    decode = Mock(return_value=np.asarray(samples, dtype=np.float32))
    if samples is None:
        decode.side_effect = ValueError("private file contents")
    monkeypatch.setitem(sys.modules, "faster_whisper.audio", SimpleNamespace(decode_audio=decode))
    response = asyncio.run(engine.transcribe(b"encoded audio"))
    assert response["ok"] is (status == 200) and response["status"] == status
    assert response["text"] == text and "private file contents" not in str(response)
    decode.assert_called_once()
    (stream,), kwargs = decode.call_args
    assert stream.getvalue() == b"encoded audio" and kwargs == {"sampling_rate": 16000}
    if text:
        call = engine._ensure_local_model.return_value.transcribe.call_args
        assert call.args[0] is decode.return_value and call.kwargs["vad_filter"]
    else:
        engine._ensure_local_model.assert_not_called()


def test_remote_recognizer_keeps_original_payload(monkeypatch):
    service = AsyncMock(return_value={"ok": True, "text": ""})
    monkeypatch.setattr("openskydive.gateway.stt.transcribe_openai_compat", service)
    audio = wav([0] * 8000)
    remote = GatewaySTT(backend="remote", base_url="http://127.0.0.1:8080")
    asyncio.run(remote.transcribe(audio, language="en"))
    service.assert_awaited_once()
    assert service.await_args.kwargs["audio_bytes"] == audio
    assert service.await_args.kwargs["language"] == "en"


def test_silent_upload_is_a_missing_transcript_not_an_action(engine, monkeypatch):
    monkeypatch.delenv("OPENSKYDIVE_ASR_TOKEN", raising=False)

    async def exercise():
        async with TestServer(create_gateway_app(Settings(provider="mock"), stt=engine)) as server:
            address = str(server.make_url("/gateway/v1"))
            with pytest.raises(InvalidTranscript) as failure:
                await recognize_wav(address, bytes(7 * 32000), {})
            assert failure.value.count == 0

    asyncio.run(exercise())
    engine._ensure_local_model.assert_not_called()
