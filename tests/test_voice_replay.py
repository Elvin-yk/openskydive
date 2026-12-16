"""The virtual speech benchmark must not leak reference tasks to its model."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from benchmarks.voice_replay import replay, single_transcript
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings


@pytest.mark.parametrize("finals", [[], [" "], ["a", "b"]])
def test_split_or_missing_transcript_is_a_failed_trial(finals):
    socket = AsyncMock()
    socket.receive_json.side_effect = [{"type": "final", "text": text} for text in finals] + [{"type": "flushed"}]
    with pytest.raises(ValueError, match="complete transcript"):
        asyncio.run(single_transcript(socket))


@pytest.mark.parametrize("native", [False, True])
def test_voice_benchmark_delivers_audio_to_one_destination_and_accepts_only_recognized_text(native):
    async def run():
        pcm = b"\x02\x01" * 1420
        received = bytearray()

        async def recognize(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json({"type": "ready", "sample_rate": 16000})
            async for message in ws:
                if isinstance(message.data, bytes):
                    received.extend(message.data)
                else:
                    assert message.json() == {"type": "flush"}
                    await ws.send_json({"type": "partial", "text": "wrong"})
                    await ws.send_json({"type": "final", "text": "recognized"})
                    await ws.send_json({"type": "flushed"})
                    break
            return ws

        app = web.Application()
        app.router.add_get("/{path:.*}", recognize)
        async with TestServer(app) as server:
            settings = Settings(
                gateway_url="127.0.0.1:17880", gateway_profile="continuous", vision_only=True,
                voice_input="native" if native else "stream", stt_base_url=str(server.make_url("/")),
            )
            link = SimpleNamespace(client=SimpleNamespace(session_capabilities={"audio": native}))
            engine = SimpleNamespace(
                settings=settings, runtime=VirtualRuntime(), open_media=AsyncMock(return_value=link), active=False,
                speech_started=AsyncMock(), speech_ended=AsyncMock(), send_audio=AsyncMock(),
                run_task=AsyncMock(return_value={"status": "done"}), _runner=asyncio.get_running_loop().create_future(),
                session=SimpleNamespace(status="done", id="test"), store=SimpleNamespace(get_events=lambda sid: []),
            )
            engine._runner.set_result(None)
            try:
                info = {}
                assert (await replay(engine, pcm, info))["status"] == "done"
                engine.speech_started.assert_awaited_once_with(pcm=native)
                engine.speech_ended.assert_awaited_once_with(pcm=native)
                sent = b"".join(c.args[0] for c in engine.send_audio.await_args_list)
                assert (sent, bytes(received)) == ((pcm, b"") if native else (b"", pcm))
                if native:
                    engine.run_task.assert_not_called()
                else:
                    engine.run_task.assert_awaited_once_with("recognized", source="voice")
                assert "recognized" not in str(info)
                settings.vision_only = False
                with pytest.raises(ValueError, match="virtual desktop"):
                    await replay(engine, pcm, {})
                engine.open_media.assert_awaited_once()
            finally:
                engine.runtime.close()

    asyncio.run(run())
