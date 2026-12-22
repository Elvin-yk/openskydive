"""Reserve a browser test origin on a private loopback socket."""

from __future__ import annotations

import errno
import secrets
import socket
from contextlib import asynccontextmanager

from aiohttp import web


def _bind() -> socket.socket:
    # Windows assigned port 10080 to a fixture. Edge rejected the URL
    # before navigation. Bind in the dynamic range and retain the socket
    # until the server takes ownership, including during concurrent tests.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        for _ in range(16):
            try:
                listener.bind(("127.0.0.1", 49152 + secrets.randbelow(16384)))
                return listener
            except OSError as exc:
                if exc.errno not in {errno.EADDRINUSE, errno.EACCES}:
                    raise
        raise RuntimeError("No free loopback port for the browser fixture")
    except BaseException:
        listener.close()
        raise


@asynccontextmanager
async def browser_origin(app: web.Application):
    """Start one server, without retrying the application or any browser request."""
    with _bind() as listener:
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        runner = web.AppRunner(app, handler_cancellation=True)
        try:
            await runner.setup()
            await web.SockSite(runner, listener).start()
            yield origin
        finally:
            await runner.cleanup()
