"""Stream a local recording to loopback ASR, or replay it on a virtual desktop."""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from contextlib import AsyncExitStack
from typing import Any

from benchmarks.continuous_smoke import CHUNK, RATE, loopback
from openskydive.client.asr import speech_session
from openskydive.config import gateway_stt_ws_url
from openskydive.routing import resolve_connection


class InvalidTranscript(ValueError):
    def __init__(self, count: int):
        self.count = count
        super().__init__("Expected one complete transcript")


class RecognitionFailure(RuntimeError):
    def __init__(self, code: str):
        self.code = code if code in ("ambiguous_entry", "ambiguous_form", "unavailable") else "recognizer"
        super().__init__("Local recognition failed")


async def single_transcript(socket: Any) -> str:
    """A split or missing final is a failed trial, never a prompt to repair by hand."""
    await socket.send_json({"type": "flush"})
    results = []
    while True:
        message = await socket.receive_json(timeout=10)
        if message["type"] == "final":
            results.append(message["text"].strip())
        elif message["type"] == "flushed":
            if len(results) != 1 or not results[0]:
                raise InvalidTranscript(len(results))
            return results[0]
        elif message["type"] in {"unavailable", "error"}:
            raise RecognitionFailure("unavailable" if message["type"] == "unavailable" else message.get("code", ""))


async def open_recognizer(stack: AsyncExitStack, address: str):
    loopback(address)
    http = await stack.enter_async_context(speech_session())
    key = os.getenv("OPENSKYDIVE_ASR_TOKEN")
    socket = await stack.enter_async_context(http.ws_connect(
        gateway_stt_ws_url(address), headers={"Authorization": f"Bearer {key}"} if key else {},
    ))
    ready = await socket.receive_json(timeout=8)
    if ready.get("type") != "ready" or ready.get("sample_rate") != RATE:
        raise RuntimeError("Expected local streaming ASR")
    return socket


async def play_pcm(send, pcm: bytes, timings: dict) -> None:
    start = time.perf_counter()
    for offset in range(0, len(pcm), CHUNK * 2):
        data = pcm[offset:offset + CHUNK * 2]
        due = start + (offset + len(data)) / (RATE * 2)
        await asyncio.sleep(max(0, due - time.perf_counter()))
        await send(data)
    timings["endpoint"] = time.perf_counter()
    timings["replay_ms"] = round(1000 * (timings["endpoint"] - start))
    timings["pcm_sha256"] = hashlib.sha256(pcm).hexdigest()


async def recognize(address: str, pcm: bytes, timings: dict) -> str:
    """Replay without access to a runtime, reference answer or fallback transcript."""
    async with AsyncExitStack() as stack:
        socket = await open_recognizer(stack, address)
        await play_pcm(socket.send_bytes, pcm, timings)
        text = await single_transcript(socket)
        timings["recognition_ms"] = round(1000 * (time.perf_counter() - timings["endpoint"]))
        return text


async def replay(engine: Any, pcm: bytes, timings: dict) -> dict:
    """The reference instruction and verifier are intentionally unavailable here."""
    from openskydive.backends.virtual import VirtualRuntime

    settings = engine.settings
    route = resolve_connection(settings)
    native = route.voice == "native"
    if (not isinstance(engine.runtime, VirtualRuntime) or not settings.vision_only
            or route.problem or route.voice not in {"native", "stream"}
            or (not route.continuous and settings.gateway_profile != "step")):
        raise ValueError("Speech trials require a supported vision-only virtual desktop")
    if not settings.gateway_url and settings.provider != "openai":
        raise ValueError("The direct trial requires the local OpenAI-compatible service")
    loopback(settings.gateway_url or settings.effective_base_url)
    if not native:
        loopback(settings.stt_base_url)
    async with AsyncExitStack() as stack:
        if route.continuous:
            link = await engine.open_media()
            if link.client.session_capabilities.get("audio") is not native:
                raise RuntimeError("Wrong audio recipient")
        if native:
            send = engine.send_audio
        else:
            socket = await open_recognizer(stack, settings.stt_base_url)
            send = socket.send_bytes
        if route.continuous:
            await engine.speech_started(pcm=native)
        await play_pcm(send, pcm, timings)
        if engine.active:
            raise RuntimeError("Unexpected action loop before endpoint")
        if route.continuous:
            await engine.speech_ended(pcm=native)
        if not native:
            text = await single_transcript(socket)
            timings["recognition_ms"] = round(1000 * (time.perf_counter() - timings["endpoint"]))
            return await engine.run_task(text, source="voice")
        # The native speech endpoint starts the task. Never send it a second time.
        await engine._runner
        return {"status": engine.session.status, "events": engine.store.get_events(engine.session.id)}
