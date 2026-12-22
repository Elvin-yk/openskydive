"""Unit and WebSocket integration tests for sherpa-onnx true-streaming ASR + Silero VAD."""

from __future__ import annotations

import asyncio
import subprocess
import struct
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from openskydive.config import Settings, gateway_stt_ws_url
from openskydive.gateway import AdapterRegistry, create_gateway_app
from openskydive.gateway.streaming_asr import (
    SenseVoiceVadSession,
    SherpaStreamingASR,
    StreamingASRSession,
    sherpa_onnx_installed,
)
from openskydive.gateway.stt import GatewaySTT


@pytest.mark.parametrize("option,expected", [(None, True), ("0", False), ("off", False), ("1", True), ("unknown", True)])
def test_sensevoice_formatting_is_an_explicit_process_option(monkeypatch, tmp_path, option, expected):
    from openskydive.gateway import streaming_asr

    monkeypatch.delenv("OPENSKYDIVE_STT_USE_ITN", raising=False)
    if option is not None:
        monkeypatch.setenv("OPENSKYDIVE_STT_USE_ITN", option)
    monkeypatch.setenv("OPENSKYDIVE_STT_IDLE_SILENCE_MS", "1000")
    monkeypatch.delenv("OPENSKYDIVE_STT_ACTIVE_SILENCE_MS", raising=False)
    monkeypatch.setattr("openskydive.gateway.stt.sherpa_onnx_installed", lambda: True)
    monkeypatch.setattr(streaming_asr, "ensure_sensevoice_models", lambda path: [tmp_path] * 3)
    load = Mock()
    monkeypatch.setitem(sys.modules, "sherpa_onnx", SimpleNamespace(OfflineRecognizer=SimpleNamespace(from_sense_voice=load)))
    stt = GatewaySTT(backend="sensevoice", sherpa_dir=str(tmp_path))
    assert ("no-itn" in stt.backend_name) == (not expected)
    load.assert_not_called()
    engine = stt._ensure_sensevoice_engine()
    assert (engine.idle_silence_ms, engine.active_silence_ms) == (1000, 330)
    assert engine.preload()
    assert load.call_args.kwargs["use_itn"] is expected


def test_base_gateway_without_numpy():
    # Simulate the base installation in a fresh interpreter even on ML workstations.
    code = """
import sys
sys.modules['numpy'] = None
from openskydive.gateway import create_gateway_app
from openskydive.gateway import streaming_asr as asr
assert not asr.sherpa_onnx_installed()
assert asr.wav_bytes_to_float32_16k(b'RIFF' + bytes(64)) is None
try:
    asr.StreamingASRSession(None, None)
except RuntimeError as exc:
    assert 'openskydive[asr]' in str(exc)
else:
    raise AssertionError('expected missing optional speech dependency')
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


class _FakeStream:
    def __init__(self) -> None:
        self.samples_fed = 0

    def accept_waveform(self, _sr: int, samples: Any) -> None:
        self.samples_fed += len(samples)


class _FakeRecognizer:
    def __init__(self, texts: list[str], endpoint_at: int = 2) -> None:
        self._texts = texts
        self._endpoint_at = endpoint_at
        self._calls = 0

    def create_stream(self) -> _FakeStream:
        return _FakeStream()

    def is_ready(self, _stream: _FakeStream) -> bool:
        return False

    def decode_stream(self, _stream: _FakeStream) -> None:
        pass

    def get_result(self, _stream: _FakeStream) -> str:
        idx = min(self._calls, len(self._texts) - 1)
        self._calls += 1
        return self._texts[idx]

    def is_endpoint(self, _stream: _FakeStream) -> bool:
        return self._calls >= self._endpoint_at

    def reset(self, stream: _FakeStream) -> None:
        stream.samples_fed = 0


def test_gateway_stt_ws_url_derivation():
    assert gateway_stt_ws_url("http://127.0.0.1:9999") == "ws://127.0.0.1:9999/gateway/v1/audio/stream"
    assert gateway_stt_ws_url("ws://127.0.0.1:9999/gateway/v1/ws") == "ws://127.0.0.1:9999/gateway/v1/audio/stream"
    assert gateway_stt_ws_url("https://gw.example.com") == "wss://gw.example.com/gateway/v1/audio/stream"


def test_streaming_asr_session_emits_partial_and_final():
    rec = _FakeRecognizer(["打开", "打开浏览器", "打开浏览器"], endpoint_at=2)
    sess = StreamingASRSession(rec, vad=None)
    chunk = struct.pack("<" + "h" * 512, *([1000] * 512))

    evs1 = sess.feed_pcm16(chunk)
    assert any(e["type"] == "vad" and e["speaking"] is True for e in evs1)
    assert any(e["type"] == "partial" and e["text"] == "打开" for e in evs1)

    evs2 = sess.feed_pcm16(chunk)
    assert any(e["type"] == "partial" and e["text"] == "打开浏览器" for e in evs2)
    assert any(e["type"] == "final" and e["text"] == "打开浏览器" for e in evs2)


def test_gateway_audio_stream_websocket_and_health():
    async def scenario():
        stt = GatewaySTT(backend="off")
        reg = AdapterRegistry()
        app = create_gateway_app(Settings(), registry=reg, stt=stt)

        async with TestServer(app) as server:
            async with aiohttp.ClientSession() as http:
                async with http.get(server.make_url("/gateway/v1/health")) as resp:
                    data = await resp.json()
                    assert data["ok"] is True
                    assert data["stt_streaming"] is False

                async with http.ws_connect(server.make_url("/gateway/v1/audio/stream")) as ws:
                    msg = await ws.receive_json()
                    assert msg["type"] == "unavailable"
                    assert msg["streaming_unavailable"] is True

    asyncio.run(scenario())


def test_gateway_audio_stream_live_sherpa_websocket():
    """End-to-end real sherpa-onnx Streaming Paraformer + Silero VAD WebSocket handshake & feed."""
    if not sherpa_onnx_installed():
        pytest.skip("Install the optional ASR extra for local model tests")

    async def scenario():
        stt = GatewaySTT(backend="sherpa")
        assert stt.supports_streaming is True
        reg = AdapterRegistry()
        app = create_gateway_app(Settings(), registry=reg, stt=stt)

        async with TestServer(app) as server:
            async with aiohttp.ClientSession() as http:
                async with http.get(server.make_url("/gateway/v1/health")) as resp:
                    data = await resp.json()
                    assert data["stt_streaming"] is True
                    assert "sensevoice" in data["stt_backend"]

                async with http.ws_connect(server.make_url("/gateway/v1/audio/stream")) as ws:
                    ready = await ws.receive_json()
                    assert ready["type"] == "ready"
                    assert ready["sample_rate"] == 16000
                    # Send adaptive mode toggle + 64ms of silence + ping/flush.
                    await ws.send_json({"type": "mode", "active": True})
                    await ws.send_bytes(b"\x00\x00" * 1024)
                    await ws.send_json({"type": "ping"})
                    pong = await ws.receive_json()
                    assert pong["type"] == "pong"
                    await ws.send_json({"type": "flush"})
                    await ws.close()

    asyncio.run(scenario())


def test_sensevoice_clean_transcript_strips_tags_and_fillers():
    from openskydive.gateway.streaming_asr import _clean_transcript
    from openskydive.local_commands import LocalCommandRouter

    assert _clean_transcript("<|zh|><|NEUTRAL|><|Speech|>打开2048游戏") == "打开2048游戏"
    assert _clean_transcript("呃。") == ""
    assert _clean_transcript("嗯") == ""
    assert _clean_transcript("H.") == ""
    assert _clean_transcript("The.") == ""
    assert _clean_transcript("你你你你你。") == ""
    assert _clean_transcript("上上上。") == "上上上。"
    assert _clean_transcript("停停停！") == "停停停！"
    assert _clean_transcript("  打开   Chrome  ") == "打开 Chrome"

    router = LocalCommandRouter()
    m1 = router.match("打开Firefox。", screen_size=(3840, 2160), runtime_mode="real")
    assert m1 and m1[0].action.type == "open_app" and m1[0].action.text == "firefox"
    m2 = router.match("点开微信。", screen_size=(3840, 2160), runtime_mode="real")
    assert m2 and m2[0].action.type == "open_app" and m2[0].action.text == "wechat"
    for phrase in ("打开fif。", "打开filef。", "打开 fire force。", "打开 file source.", "open fire fox"):
        assert _clean_transcript(phrase) == phrase
        local = router.match(phrase, runtime_mode="real", spoken=True)
        assert local and local[0].action.type == "open_app" and local[0].action.text == "firefox"
        assert router.match(phrase, runtime_mode="real") is None
    for phrase in ("在fire force上玩2048游戏。", "firerefox.", "搜索 fire force", "输入“请下来  we chat”",
                   'type "we chat  and sub lime"', "输入打开fif。", "点击任务栏里的filef。"):
        assert _clean_transcript(phrase) == phrase
        assert not (plans := router.match(phrase, spoken=True)) or plans[0].action.type != "open_app"
    m3 = router.match("好，打开Firefox。", screen_size=(3840, 2160), runtime_mode="real")
    assert m3 and m3[0].action.type == "open_app" and m3[0].action.text == "firefox"
    m4 = router.match("点开任务栏里的微信。", screen_size=(3840, 2160), runtime_mode="real")
    assert m4 is None  # The requested taskbar icon is not a generic launch.
    m5 = router.match("上。", screen_size=(3840, 2160), runtime_mode="real")
    assert m5 and [p.action.keys for p in m5[:-1]] == ["up"] and m5[-1].action.type == "done"
    m6 = router.match("按方向键上下上下。", screen_size=(3840, 2160), runtime_mode="real")
    assert m6 and [p.action.keys for p in m6[:-1]] == ["up", "down", "up", "down"]
    m7 = router.match("好，开始玩这个游戏呃，我说方向键上下上下。", screen_size=(3840, 2160), runtime_mode="real")
    assert m7 is None  # Starting the game needs an observation before the first key.
    m8 = router.match("up down left right", screen_size=(3840, 2160), runtime_mode="real")
    assert m8 and [p.action.keys for p in m8[:-1]] == ["up", "down", "left", "right"]
    m9 = router.match("啊，我指挥你玩吧，左右左右。", screen_size=(3840, 2160), runtime_mode="real")
    assert m9 and [p.action.keys for p in m9[:-1]] == ["left", "right", "left", "right"]
    m10 = router.match("上下上下。", screen_size=(3840, 2160), runtime_mode="real")
    assert m10 and [p.action.keys for p in m10[:-1]] == ["up", "down", "up", "down"]
    # A Chinese expression meaning "approximately" must not trigger arrow keys.
    assert router.match("超过100分左右。", screen_size=(3840, 2160), runtime_mode="real") is None

    # Correct Mandarin stop-command homophones without altering requests to download or keep listening.
    assert _clean_transcript("超过100分的时候听下来。") == "超过100分的时候停下来。"
    assert _clean_transcript("请下来就行了。") == "停下来就行了。"
    assert _clean_transcript("超过400分再再请下来。") == "超过400分再再停下来。"
    assert _clean_transcript("先听下。") == "先停下。"
    assert _clean_transcript("请下载这个文件。") == "请下载这个文件。"
    assert _clean_transcript("继续听下去。") == "继续听下去。"
    assert _clean_transcript("听一下音乐。") == "听一下音乐。"


class _EnergyVad:
    speaking = False

    def accept_waveform(self, samples):
        assert len(samples) == 512
        self.speaking = bool(samples[0])

    def is_speech_detected(self):
        return self.speaking

    def empty(self):
        return True

    def reset(self):
        self.speaking = False


@pytest.mark.parametrize("outcome", ["first", "unchanged", "stop", "changed", "noise"])
def test_form_redecode_preserves_samples_and_cannot_repair_a_different_target(outcome):
    import numpy as np

    session = SenseVoiceVadSession(None, _EnergyVad())
    speech = b"\x00\x10" * (512 * 21)
    quiet = bytes(1024)
    gap = ((b"\0\0\x01\0" * 256) if outcome == "noise" else quiet) * 20
    session._transcribe_partial = lambda _: "Uncheck daily notices"
    rejected = "Uncheck daily noticesices. Do not submit."
    accepted = "Uncheck daily notices. Do not submit."
    second = {"first": accepted, "changed": "Uncheck orders. Do not submit.", "stop": "Stop."}.get(outcome, rejected)
    decode = session._transcribe_samples = Mock(side_effect=[rejected, second])
    events = session.feed_pcm16(speech + gap + speech + quiet * 16) + session.flush()
    finals = [e["text"] for e in events if e["type"] == "final"]
    assert decode.call_count == (1 if outcome == "noise" else 2)
    original = decode.call_args_list[0].args[0]
    for call in decode.call_args_list[1:]:
        audio = call.args[0]
        assert len(audio) < len(original)
        assert np.array_equal(audio[audio != 0], original[original != 0])
    if outcome in {"first", "stop"}:
        assert finals == ["Stop." if outcome == "stop" else accepted]
    else:
        assert not finals and events[-1]["code"] == "ambiguous_form"


@pytest.mark.parametrize("result", ["complete", "different", "passive", "stop"])
def test_only_one_field_can_survive_two_pauses_in_a_form(result):
    session = SenseVoiceVadSession(None, _EnergyVad())
    speech = b"\x00\x10" * (512 * 21)
    quiet = bytes(1024) * 17
    prefix = "Unchecked daily mail." if result == "passive" else "Do not submit the form."
    session._transcribe_partial = lambda _: prefix
    events = session.feed_pcm16(speech + quiet)
    if result != "passive":
        session._transcribe_partial = lambda _: "Do not submit the form in the city field type."
        events += session.feed_pcm16(speech + quiet)
    assert not any(e["type"] == "final" for e in events)
    value = {
        "complete": "Do not submit the form. In the city field, type New York.",
        "different": "Do not submit the form. In the country field, type New York.",
        "passive": "Unchecked daily mail. Do not submit the form.", "stop": "Stop.",
    }[result]
    session._transcribe_partial = session._transcribe_samples = lambda _: value
    events += session.feed_pcm16(speech + quiet) + session.flush()
    assert [e["speaking"] for e in events if e["type"] == "vad"] == [True, False]
    finals = [e["text"] for e in events if e["type"] == "final"]
    if result in {"complete", "stop"}:
        assert finals == [value]
    else:
        assert not finals and events[-1]["code"] == "ambiguous_form"


def _session(model):
    if model == "sensevoice":
        session = SenseVoiceVadSession(None, _EnergyVad())
        session._transcribe_partial = lambda samples: "Open Notes."
        session._transcribe_samples = lambda samples: "Open Notes and wait."
        return session
    return StreamingASRSession(_FakeRecognizer(["Open Notes and wait."], endpoint_at=1), _EnergyVad())


@pytest.mark.parametrize("packet", [190, 1280, 8192, 200000])
@pytest.mark.parametrize("continuation", [
    "Uncheck security updates. Do not submit the form.",
    "Uncheck a different entry. Do not submit the form.",
    "Uncheck security updates. Send a message.",
    "Stop.",
])
def test_form_hold_decodes_one_waveform_without_dispatching_a_partial(packet, continuation):
    session = _session("sensevoice")
    speech, quiet = b"\x00\x10" * 512, bytes(1024)
    samples = speech * 22 + quiet * 20 + speech * 20 + quiet * 20
    session._transcribe_partial = lambda audio: "Uncheck security updates"
    decode = session._transcribe_samples = Mock(return_value=continuation)
    events = []
    for offset in range(0, len(samples), packet):
        events.extend(session.feed_pcm16(samples[offset:offset + packet]))
    events.extend(session.flush())
    assert [e["speaking"] for e in events if e["type"] == "vad"] == [True, False]
    assert decode.call_count == 1 and len(decode.call_args.args[0]) >= 62 * 512
    finals = [e["text"] for e in events if e["type"] == "final"]
    if continuation.startswith("Uncheck security updates. Do not") or continuation == "Stop.":
        assert finals == [continuation]
    else:
        assert not finals and events[-1]["type"] == "error" and events[-1]["code"] == "ambiguous_form"
    assert session.flush() == []


@pytest.mark.parametrize("packet", [190, 1280, 200000])
@pytest.mark.parametrize("final,allowed", [
    ("在记事本里面输入，Blue Moon。", True), ("记事本里面输入蓝色", True),
    ("停止。", True), ("在记事本里面输入蓝色然后按下回车", False),
    ("打开蓝牙", False), ("在其他窗口里面输入草稿。", False),
    ("错记事本里面输入草稿。", False),
])
@pytest.mark.parametrize("prefix", ["呃，记事本里面输入。", "2记事本里面输入。"])
def test_notepad_pause_keeps_one_waveform_and_no_standalone_value(packet, final, allowed, prefix):
    session = _session("sensevoice")
    session._transcribe_partial = lambda samples: prefix
    decode = session._transcribe_samples = Mock(return_value=final)
    speech, quiet = b"\x00\x10" * 512, bytes(1024)
    samples = speech * 22 + quiet * 20 + speech * 20 + quiet * 20
    events = []
    for offset in range(0, len(samples), packet):
        events.extend(session.feed_pcm16(samples[offset:offset + packet]))
    events.extend(session.flush())
    assert [e["speaking"] for e in events if e["type"] == "vad"] == [True, False]
    assert decode.call_count == 1 and len(decode.call_args.args[0]) >= 62 * 512
    assert [e["text"] for e in events if e["type"] == "final"] == ([final] if allowed else [])
    if not allowed:
        assert events[-1]["code"] == "ambiguous_entry"


@pytest.mark.parametrize("active,semantic,idle,partial,held", [
    (False, True, 450, "呃，记事本里面输入。", True),
    (True, True, 450, "记事本里面输入。", False),
    (False, False, 450, "记事本里面输入。", False),
    (False, True, 450, "记事本里面输入蓝色", False),
    (False, True, 450, "Check Product Updates box.", True),
    (False, True, 450, "Do not submit the form.", True),
    (True, True, 450, "Do not submit", False),
    (False, False, 450, "Uncheck alerts", False),
    (False, True, 390, "Uncheck alerts", False),
    (False, True, 450, "Check my email", False),
    (False, True, 450, "Type check the sample box", False),
    (False, True, 450, "Stop!", False),
])
def test_form_hold_is_bounded_idle_only_and_resettable(active, semantic, idle, partial, held):
    session = SenseVoiceVadSession(None, _EnergyVad(), idle_silence_ms=idle, semantic_endpoint=semantic)
    session._transcribe_partial = session._transcribe_samples = lambda samples: partial
    session.set_agent_active(active)
    speech, quiet = b"\x00\x10" * 512, bytes(1024)
    events = session.feed_pcm16(speech * 20 + quiet * 15)
    assert bool([e for e in events if e["type"] == "final"]) is not held
    if held:
        assert session.feed_pcm16(quiet * 17)[-1]["text"] == partial
        session.feed_pcm16(speech * 20 + quiet * 15)
        assert session.flush()[-1]["text"] == partial
        session.feed_pcm16(speech * 20 + quiet * 15)
        session.reset()
        session._transcribe_partial = session._transcribe_samples = lambda samples: "New sentence"
        assert session.feed_pcm16(speech * 20 + quiet * 15)[-1]["text"] == "New sentence"


@pytest.mark.parametrize("model", ["sensevoice", "paraformer"])
def test_asr_uses_sample_boundaries_and_clears_the_idle_tail(model):
    speech = b"\x00\x10" * 512
    quiet = bytes(1024)
    pcm = speech * 18 + quiet * 6 + speech * 15 + quiet * 18
    for n in (1280, 190, 8192, len(pcm)):
        session = _session(model)
        events = []
        for i in range(0, len(pcm), n):
            events += session.feed_pcm16(pcm[i:i+n])
        assert [e["speaking"] for e in events if e["type"] == "vad"] == [True, False]
        assert [e["text"] for e in events if e["type"] == "final"] == ["Open Notes and wait."]
        assert session.feed_pcm16(speech[:900]) == []
        assert session.flush() == []
        assert session.feed_pcm16(quiet) == []
        assert session.flush() == []
        with pytest.raises(ValueError):
            session.feed_pcm16(b"\x01")


@pytest.mark.parametrize("model", ["sensevoice", "paraformer"])
def test_overflow_is_not_an_actionable_utterance(model):
    speech = b"\x00\x10" * 512
    session = _session(model)
    events = session.feed_pcm16(speech * 471)
    assert events[-1]["type"] == "error"
    assert not [e for e in events if e["type"] == "final"]
    assert session.flush() == []
    with pytest.raises(ValueError):
        session.feed_pcm16(speech)
    session.reset()
    assert session.feed_pcm16(speech * 15)[0] == {"type": "vad", "speaking": True}
    assert session.flush()[-1]["reason"] == "flush"
    assert session.flush() == []


def test_stt_only_gateway_flush_ack_and_incomplete_pcm(monkeypatch):
    async def run():
        stt = GatewaySTT(backend="off")
        stt.mode = "sensevoice"
        monkeypatch.setattr(stt, "create_stream_session", lambda: _session("sensevoice"))
        app = create_gateway_app(Settings(), registry=AdapterRegistry(), stt=stt, auth_tokens={"local"})
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            async with http.get(server.make_url("/gateway/v1/health")) as resp:
                capabilities = await resp.json()
                assert capabilities["modes"] == []
                assert capabilities["active_audio_requests"] == 0
                assert capabilities["stt_streaming"]
            async with http.get(server.make_url("/gateway/v1/ws")) as resp:
                assert resp.status == 404
            url = server.make_url("/gateway/v1/audio/stream")
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await http.ws_connect(url)
            async with http.ws_connect(url, headers={"Authorization": "Bearer local"}) as ws:
                assert (await ws.receive_json())["type"] == "ready"
                async with http.get(server.make_url("/gateway/v1/health")) as resp:
                    assert (await resp.json())["active_audio_requests"] == 1
                await ws.send_bytes(b"\x00\x10" * 8000)
                await ws.send_json({"type": "flush"})
                events = []
                while not events or events[-1]["type"] != "flushed":
                    events.append(await ws.receive_json(timeout=2))
                assert [e["type"] for e in events] == ["vad", "partial", "vad", "final", "flushed"]
                await ws.send_bytes(b"\x01")
                assert (await ws.receive_json(timeout=2))["type"] == "error"

    asyncio.run(run())


@pytest.mark.parametrize("args", [
    ["--no-stt"], ["--stt-backend", "remote"], ["--stt-base-url", "https://example.invalid"],
    ["--provider", "mock"], ["--demo"],
])
def test_standalone_recognition_rejects_remote_and_planner_options(args, capsys):
    from openskydive.cli import main

    assert main(["gateway", "--stt-only", *args]) == 2
    assert "local STT backend" in capsys.readouterr().err
