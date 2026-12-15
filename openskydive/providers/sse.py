"""Small async helpers for Server-Sent Events and HTTP error reporting."""

from __future__ import annotations

from typing import AsyncIterator

import aiohttp

from .base import ProviderError


async def iter_sse_data(resp: aiohttp.ClientResponse) -> AsyncIterator[str]:
    """Yield the payload of each ``data:`` SSE line."""
    buffer = ""
    async for raw in resp.content.iter_any():
        buffer += raw.decode("utf-8", errors="replace")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip("\r")
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                yield line[5:].strip()
    tail = buffer.strip()
    if tail.startswith("data:"):
        yield tail[5:].strip()


async def raise_for_status(resp: aiohttp.ClientResponse, provider: str, hint: str = "") -> None:
    if resp.status < 400:
        return
    body = ""
    try:
        body = (await resp.text())[:600]
    except Exception:  # noqa: BLE001
        pass
    msg = f"{provider} API error {resp.status}: {body or resp.reason}"
    if resp.status in (401, 403):
        hint = hint or "Check the API key (environment variable or Settings → API key)."
    elif resp.status == 404:
        hint = hint or "Check the model name and base URL in Settings."
    elif resp.status == 429:
        hint = hint or "Rate limited — wait a moment or try a faster/smaller model."
    raise ProviderError(msg, hint=hint, status=resp.status)
