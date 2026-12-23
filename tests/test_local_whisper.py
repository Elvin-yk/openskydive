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
from openskydive.gateway import stt
from openskydive.gateway.streaming_asr import SenseVoiceVadASR, SherpaStreamingASR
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
    monkeypatch.setattr("openskydive.gateway.stt._decode_audio_file", decode)
    response = asyncio.run(engine.transcribe(b"encoded audio"))
    assert response["ok"] is (status == 200) and response["status"] == status
    assert response["text"] == text and "private file contents" not in str(response)
    decode.assert_called_once_with(b"encoded audio")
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


@pytest.mark.parametrize("factory", [SenseVoiceVadASR, SherpaStreamingASR])
def test_pcm_duration_checked_before_resampling_or_loading(factory, monkeypatch, tmp_path):
    local = factory(models_dir=tmp_path)
    load = Mock()
    monkeypatch.setattr(local, "_ensure_loaded", load)
    interpolate = Mock()
    monkeypatch.setattr(np, "linspace", interpolate)
    response = local.transcribe_wav_sync(wav([0, 1] * 246, rate=1))
    assert not response["ok"] and response["status"] == 413 and not response["text"]
    interpolate.assert_not_called()
    load.assert_not_called()


def test_long_pcm_rejected_as_a_whole_over_http(engine, monkeypatch):
    from openskydive.providers.openai_compat import transcribe_openai_compat

    codec = Mock()
    monkeypatch.setattr("openskydive.gateway.stt._decode_audio_file", codec)

    async def exercise():
        async with TestServer(create_gateway_app(Settings(provider="mock"), stt=engine)) as server:
            address = str(server.make_url("/gateway/v1"))
            result = await transcribe_openai_compat(
                base_url=address, audio_bytes=wav([0, 1] * 256, rate=1),
            )
            assert not result["ok"] and result["status"] == 413 and not result["text"]

    asyncio.run(exercise())
    engine._ensure_local_model.assert_not_called()
    codec.assert_not_called()


def pcm8(payload, rate=8000):
    output = io.BytesIO()
    with wave.open(output, "wb") as clip:
        clip.setparams((1, 1, rate, 0, "NONE", "not compressed"))
        clip.writeframes(payload)
    return output.getvalue()


def test_unsigned_pcm_silence_and_malformed_input_with_real_codec(engine):
    pytest.importorskip("av")
    result = asyncio.run(engine.transcribe(pcm8(bytes([128]) * 56000), language="zh"))
    assert result["ok"] and not result["text"]
    for bad_audio in (b"unrecognized", pcm8(b"")):
        result = asyncio.run(engine.transcribe(bad_audio))
        assert not result["ok"] and result["status"] == 400 and result["text"] == ""
    engine._ensure_local_model.assert_not_called()


@pytest.mark.parametrize("container,codec", [("flac", "flac"), ("webm", "libopus")])
def test_compressed_audio_resampled_and_flushed(engine, container, codec):
    av = pytest.importorskip("av")
    buffer = io.BytesIO()
    rate = 48000
    samples = np.round(3000 * np.sin(np.arange(rate) * (2 * np.pi * 440 / rate))).astype(np.int16)
    with av.open(buffer, mode="w", format=container) as media:
        stream = media.add_stream(codec, rate=rate)
        stream.codec_context.layout = "mono"
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            media.mux(packet)
        for packet in stream.encode():
            media.mux(packet)
    result = asyncio.run(engine.transcribe(buffer.getvalue()))
    assert result["ok"] and result["text"] == "停"
    call = engine._ensure_local_model.return_value.transcribe.call_args
    pcm = call.args[0]
    assert pcm.dtype == np.float32 and pcm.shape == (16000,)
    assert call.kwargs["vad_filter"] is True
    assert np.corrcoef(samples[::3], pcm)[0, 1] > 0.98


def test_resampler_flush_counts_toward_file_limit(engine, monkeypatch):
    pytest.importorskip("av")
    monkeypatch.setattr("openskydive.gateway.stt.MAX_DECODED_SAMPLES", 15999)
    result = asyncio.run(engine.transcribe(pcm8(bytes([127, 129]) * 4000)))
    assert not result["ok"] and result["status"] == 413 and not result["text"]
    engine._ensure_local_model.assert_not_called()
    monkeypatch.setattr("openskydive.gateway.stt.MAX_DECODED_SAMPLES", 16000)
    result = asyncio.run(engine.transcribe(pcm8(bytes([127, 129]) * 4000)))
    assert result["ok"] and result["text"] == "停"


@pytest.fixture
def speech_detector(monkeypatch):
    detect = Mock(return_value=[])
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", SimpleNamespace(
        get_speech_timestamps=detect, VadOptions=SimpleNamespace,
    ))
    return detect


@pytest.mark.parametrize("ranges,desktop", [
    ([(6400, 30400)], True),
    ([(6400, 30399)], False),
    ([(1200, 19000), (25600, 36000)], False),
    ([(1000, 2000), (10000, 42000)], True),
    ([], False),
    ([(-1, 24000)], False),
    ([(0, 48001)], False),
])
def test_mandarin_prompt_requires_sustained_speech_not_total_duration(engine, speech_detector, ranges, desktop):
    speech_detector.return_value = [{"start": a, "end": b} for a, b in ranges]
    data = wav([0] * 5600 + [0, 10] * 14000 + [0] * 14400)
    result = asyncio.run(engine.transcribe(data, language="zh"))
    assert result["ok"] and result["text"] == "停"
    speech_detector.assert_called_once()
    (signal, options), _ = speech_detector.call_args
    assert options.speech_pad_ms == 0 and options.min_silence_duration_ms == 160
    model = engine._ensure_local_model.return_value
    model.transcribe.assert_called_once()
    (sent,), kwargs = model.transcribe.call_args
    assert sent is signal and sent.size == 48000 and not kwargs["vad_filter"]
    expected = stt._ZH_DESKTOP_PROMPT if desktop else stt._ZH_SHORT_PROMPT
    assert kwargs["initial_prompt"] == expected


@pytest.mark.parametrize("language,seconds,codec", [
    ("", 4, False), ("en", 4, False), ("zh", 1, False), ("zh", 16, False), ("zh", 4, True),
])
def test_no_speech_detection_for_other_recognition_paths(
    engine, speech_detector, monkeypatch, language, seconds, codec,
):
    samples = [0, 1] * (seconds * 8000)
    if codec:
        monkeypatch.setattr(stt, "_decode_audio_file", lambda _: np.asarray(samples, dtype=np.float32))
    result = asyncio.run(engine.transcribe(b"encoded" if codec else wav(samples), language=language))
    assert result["ok"] and result["text"] == "停"
    speech_detector.assert_not_called()
    kwargs = engine._ensure_local_model.return_value.transcribe.call_args.kwargs
    assert kwargs.get("initial_prompt") == (stt._ZH_SHORT_PROMPT if language == "zh" else None)


def test_missing_duration_estimate_keeps_prior_prompt_and_complete_signal(engine, speech_detector):
    speech_detector.side_effect = RuntimeError("unavailable")
    result = asyncio.run(engine.transcribe(wav([1, 2] * 32000), language="zh"))
    assert result["ok"] and result["text"] == "停"
    call = engine._ensure_local_model.return_value.transcribe.call_args
    assert call.args[0].size == 64000 and call.kwargs["initial_prompt"] == stt._ZH_SHORT_PROMPT


def test_mandarin_hint_survives_whisper_http_compatibility_path(engine, speech_detector):
    from openskydive.providers.openai_compat import transcribe_openai_compat

    speech_detector.return_value = [{"start": 2400, "end": 27000}]

    async def exercise():
        async with TestServer(create_gateway_app(Settings(provider="mock"), stt=engine)) as server:
            response = await transcribe_openai_compat(
                base_url=str(server.make_url("/gateway/v1")),
                audio_bytes=wav([0, 50] * 17000), language="zh-CN",
            )
            assert response["ok"] and response["text"] == "停"

    asyncio.run(exercise())
    kwargs = engine._ensure_local_model.return_value.transcribe.call_args.kwargs
    assert kwargs["language"] == "zh" and kwargs["initial_prompt"] == stt._ZH_DESKTOP_PROMPT
