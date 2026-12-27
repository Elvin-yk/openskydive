"""Validate one whole-clip reply before exposing any text to the desktop."""

from __future__ import annotations

import json
import math
from typing import Any

import aiohttp
from aiohttp import web


class AudioUploadError(ValueError):
    """HTTP-mapped validation error for bounded audio upload parsing."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def normalize_whisper_language(language: str | None) -> str:
    """Normalize a spoken language tag for Whisper-compatible endpoints.

    Empty or ``auto`` omits the parameter so the backend auto-detects.
    Cantonese (``yue``) falls back to ``zh`` because OpenAI Whisper rejects ``yue``.
    """
    raw = str(language or "").strip().lower()
    if not raw or raw == "auto":
        return ""
    base = raw.split("-", 1)[0].split("_", 1)[0]
    return "zh" if base == "yue" else base


def _audio_filename_for_content_type(content_type: str) -> str:
    low = content_type.lower()
    if "webm" in low:
        return "voice.webm"
    if "ogg" in low:
        return "voice.ogg"
    if "mpeg" in low or "mp3" in low:
        return "voice.mp3"
    return "voice.wav"


async def read_audio_upload(
    request: web.Request,
    *,
    max_bytes: int,
    default_language: str = "",
    default_model: str = "",
    max_parts: int = 16,
    max_field_bytes: int = 256,
) -> tuple[bytes, str, str, str, str]:
    """Read a raw or multipart audio upload with strict total and field byte limits."""
    filename = "voice.wav"
    content_type = request.content_type or "audio/wav"
    language = str(request.query.get("language") or default_language or "").strip()
    model = str(request.query.get("model") or default_model or "").strip()

    if "multipart/form-data" in content_type.lower():
        total_budget = max_bytes + 64 * 1024
        total_read = 0
        part_count = 0
        seen_file = False
        audio_bytes = b""
        try:
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                part_count += 1
                if part_count > max_parts:
                    raise AudioUploadError(400, "Too many multipart form fields.")
                if part.name == "file":
                    if seen_file:
                        raise AudioUploadError(400, "Upload only one audio file per request.")
                    seen_file = True
                    filename = part.filename or filename
                    content_type = part.headers.get("Content-Type") or "audio/wav"
                    chunks: list[bytes] = []
                    file_bytes = 0
                    while True:
                        chunk = await part.read_chunk(65536)
                        if not chunk:
                            break
                        file_bytes += len(chunk)
                        total_read += len(chunk)
                        if file_bytes > max_bytes or total_read > total_budget:
                            raise AudioUploadError(413, "Audio file too large (max 15 MB).")
                        chunks.append(chunk)
                    audio_bytes = b"".join(chunks)
                elif part.name in ("language", "model"):
                    buf = bytearray()
                    while True:
                        chunk = await part.read_chunk(max_field_bytes + 1)
                        if not chunk:
                            break
                        total_read += len(chunk)
                        if len(buf) + len(chunk) > max_field_bytes or total_read > total_budget:
                            raise AudioUploadError(413, f"Form field '{part.name}' is too large.")
                        buf.extend(chunk)
                    val = buf.decode("utf-8", errors="strict").strip()
                    if val:
                        if part.name == "language":
                            language = val
                        else:
                            model = val
                else:
                    while True:
                        chunk = await part.read_chunk(65536)
                        if not chunk:
                            break
                        total_read += len(chunk)
                        if total_read > total_budget:
                            raise AudioUploadError(413, "Multipart audio payload too large.")
        except AudioUploadError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AudioUploadError(400, f"Invalid multipart audio payload: {exc}") from exc
        return audio_bytes, filename, content_type, language, model

    cached = getattr(request, "_read_bytes", None)
    if cached is not None:
        if len(cached) > max_bytes:
            raise AudioUploadError(413, "Audio payload too large (max 15 MB).")
        return bytes(cached), _audio_filename_for_content_type(content_type), content_type, language, model

    chunks = []
    total = 0
    async for chunk in request.content.iter_chunked(65536):
        total += len(chunk)
        if total > max_bytes:
            raise AudioUploadError(413, "Audio payload too large (max 15 MB).")
        chunks.append(chunk)
    return b"".join(chunks), _audio_filename_for_content_type(content_type), content_type, language, model


async def _body(response: aiohttp.ClientResponse) -> str:
    data = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        if len(data) + len(chunk) > 1024 * 1024:
            raise ValueError("Transcription response too large.")
        data.extend(chunk)
    return data.decode("utf-8-sig").strip()


async def read_transcription(response: aiohttp.ClientResponse, *, gateway: bool) -> dict[str, Any]:
    """A failed response must never become a command, even if it claims success."""
    status = response.status
    if not 200 <= status < 300:
        code = status if 400 <= status < 600 else 502
        message = {
            401: "STT API key invalid (HTTP 401).",
            403: "Access to transcription denied (HTTP 403).",
            404: "Transcription endpoint not found (HTTP 404). Check the configured URL.",
            429: "Transcription rate limit reached (HTTP 429).",
        }.get(status, f"Transcription service returned HTTP {status}. Check the configured URL.")
        result = {"ok": False, "text": "", "status": code, "error": message}
        if gateway and status == 503:
            try:
                body = json.loads(await _body(response))
                if isinstance(body, dict) and body.get("ok") is False and body.get("gateway_stt_unavailable") is True:
                    result["gateway_stt_unavailable"] = True
                    result["error"] = "Gateway transcription is disabled."
            except (ValueError, RecursionError):
                pass
        return result

    invalid = {"ok": False, "text": "", "status": 502, "error": "Invalid transcription response."}
    try:
        raw = await _body(response)
        if response.content_type == "text/html":
            return invalid
        # Some existing Whisper services explicitly return a plain transcript.
        if not gateway and response.content_type == "text/plain" and not raw.startswith(("{", "[", "<")):
            return {"ok": True, "status": status, "text": raw}
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return invalid
    if (not isinstance(data, dict) or not isinstance(data.get("text"), str)
            or data.get("ok", not gateway) is not True or data.get("error")
            or type(data.get("status", status)) is not int or not 200 <= data.get("status", status) < 300
            or data.get("gateway_stt_unavailable")):
        return invalid
    text = data["text"].strip()
    if not text.isascii() and any(0xD800 <= ord(c) <= 0xDFFF for c in text):
        return invalid
    result = {"ok": True, "status": status, "text": text}
    if gateway:
        if isinstance(data.get("backend"), str):
            result["backend"] = data["backend"]
        latency = data.get("latency_ms")
        if type(latency) in (int, float) and 0 <= latency < math.inf:
            result["latency_ms"] = latency
    return result
