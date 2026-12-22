"""Outbound control and media handshakes are specific to one configured URL."""

from __future__ import annotations

import asyncio

import aiohttp


class RedirectRefused(ValueError):
    """The endpoint asked the transport to change its destination."""


def websocket_session(*, timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientSession:
    # ws_connect has no per-call redirect flag. Reject a redirect before
    # another request can inherit credentials or receive a media stream.
    async def refuse(session, context, params):
        raise RedirectRefused("Connect to the final WebSocket endpoint directly.")

    trace = aiohttp.TraceConfig()
    trace.on_request_redirect.append(refuse)
    return aiohttp.ClientSession(timeout=timeout, trace_configs=[trace])


def handshake_error(exc: Exception) -> str:
    """Keep addresses, query credentials and server content out of diagnostics."""
    if isinstance(exc, RedirectRefused):
        return str(exc)
    if isinstance(exc, aiohttp.WSServerHandshakeError):
        return f"WebSocket handshake failed (HTTP {exc.status})."
    if isinstance(exc, asyncio.TimeoutError):
        return "WebSocket handshake timed out."
    return "WebSocket connection failed. Check the endpoint and credentials."
