#!/usr/bin/env python3
"""Minimal HTTP + WebSocket loopback bridge to a remote still.fail peer station gateway.

Example on boden-4090-single:
    python scripts/peer_ws_bridge.py \
        --listen-host 127.0.0.1 --listen-port 8781 \
        --upstream "$STILLFAIL_PEER_HTTP/boden-beijing-A100-8-node-02/8780"

Then point openskydive client at:
    openskydive serve --browser https://example.com --vision-only --realtime \
        --gateway-url http://127.0.0.1:8781 --host 0.0.0.0 --port 8790 --no-open
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

import aiohttp
from aiohttp import WSMsgType, web

logging.basicConfig(level=logging.INFO, format="[peer-bridge] %(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("peer_ws_bridge")

MAX_WS_BYTES = 16 * 1024 * 1024


class PeerBridge:
    def __init__(self, upstream: str) -> None:
        self.upstream = upstream.rstrip("/")
        self.client: aiohttp.ClientSession | None = None

    async def start(self, _app: web.Application) -> None:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=20)
        self.client = aiohttp.ClientSession(timeout=timeout)

    async def stop(self, _app: web.Application) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None

    def _target_url(self, request: web.Request, *, ws: bool = False) -> str:
        rel = request.rel_url.raw_path_qs
        base = self.upstream
        if ws:
            if base.startswith("https://"):
                base = "wss://" + base[len("https://") :]
            elif base.startswith("http://"):
                base = "ws://" + base[len("http://") :]
        return f"{base}{rel}"

    async def handle(self, request: web.Request) -> web.StreamResponse:
        assert self.client is not None
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return await self._proxy_ws(request)
        return await self._proxy_http(request)

    async def _proxy_http(self, request: web.Request) -> web.StreamResponse:
        assert self.client is not None
        url = self._target_url(request, ws=False)
        body = await request.read()
        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in {"host", "content-length", "transfer-encoding", "connection"}
        }
        try:
            async with self.client.request(request.method, url, headers=fwd_headers, data=body or None) as resp:
                data = await resp.read()
                out_headers = {
                    k: v
                    for k, v in resp.headers.items()
                    if k.lower() not in {"transfer-encoding", "content-encoding", "content-length", "connection"}
                }
                return web.Response(status=resp.status, body=data, headers=out_headers)
        except Exception as exc:
            logger.warning("HTTP proxy error to %s: %s", url, exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    async def _proxy_ws(self, request: web.Request) -> web.WebSocketResponse:
        assert self.client is not None
        url = self._target_url(request, ws=True)
        req_protos = [
            p.strip()
            for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
            if p.strip()
        ]
        fwd_headers = {}
        if "Authorization" in request.headers:
            fwd_headers["Authorization"] = request.headers["Authorization"]

        try:
            upstream_ws = await self.client.ws_connect(
                url,
                headers=fwd_headers,
                protocols=tuple(req_protos) if req_protos else (),
                max_msg_size=MAX_WS_BYTES,
                heartbeat=20.0,
            )
        except Exception as exc:
            logger.warning("WS upstream connect failed (%s): %s", url, exc)
            raise web.HTTPBadGateway(text=f"Upstream WS connect failed: {exc}") from exc

        selected_proto = upstream_ws.protocol
        client_ws = web.WebSocketResponse(
            protocols=(selected_proto,) if selected_proto else (),
            max_msg_size=MAX_WS_BYTES,
            heartbeat=20.0,
        )
        await client_ws.prepare(request)
        logger.info("WS bridged: %s -> %s (protocol=%s)", request.path, url, selected_proto)

        async def c2u() -> None:
            async for msg in client_ws:
                if msg.type == WSMsgType.TEXT:
                    await upstream_ws.send_str(msg.data)
                elif msg.type == WSMsgType.BINARY:
                    await upstream_ws.send_bytes(msg.data)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                    break

        async def u2c() -> None:
            async for msg in upstream_ws:
                if msg.type == WSMsgType.TEXT:
                    await client_ws.send_str(msg.data)
                elif msg.type == WSMsgType.BINARY:
                    await client_ws.send_bytes(msg.data)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                    break

        t1 = asyncio.create_task(c2u())
        t2 = asyncio.create_task(u2c())
        try:
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for d in done:
                exc = d.exception()
                if exc is not None:
                    logger.debug("WS bridge leg ended with: %s", exc)
        finally:
            if not upstream_ws.closed:
                await upstream_ws.close()
            if not client_ws.closed:
                await client_ws.close()
        return client_ws


def main() -> int:
    ap = argparse.ArgumentParser(description="HTTP + WebSocket loopback bridge for remote OpenSkydive gateway")
    ap.add_argument("--listen-host", default="127.0.0.1")
    ap.add_argument("--listen-port", type=int, default=8781)
    ap.add_argument("--upstream", required=True, help="Upstream base HTTP URL, e.g. $STILLFAIL_PEER_HTTP/node/8780")
    args = ap.parse_args()

    bridge = PeerBridge(args.upstream)
    app = web.Application(client_max_size=MAX_WS_BYTES)
    app.on_startup.append(bridge.start)
    app.on_cleanup.append(bridge.stop)
    app.router.add_route("*", "/{tail:.*}", bridge.handle)

    logger.info("Listening on http://%s:%d -> %s", args.listen_host, args.listen_port, bridge.upstream)
    web.run_app(app, host=args.listen_host, port=args.listen_port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
