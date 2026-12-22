"""Validate one whole-clip reply before exposing any text to the desktop."""

from __future__ import annotations

import json
import math
from typing import Any

import aiohttp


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
