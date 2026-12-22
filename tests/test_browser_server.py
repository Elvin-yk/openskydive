"""Exercise the listener shared by the HUD, settings and application tests."""

import asyncio
import errno
import secrets
import socket
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import aiohttp
import pytest
from aiohttp import web

from benchmarks.browser_server import _bind, browser_origin


def test_loopback_browser_serves_one_application_even_on_a_collision():
    async def scenario():
        visits = []

        async def handle(request):
            visits.append(request.path)
            return web.Response(text="local")

        app = web.Application()
        app.router.add_get("/", handle)
        with _bind() as occupied:
            busy = occupied.getsockname()[1]
            choose = secrets.randbelow
            attempts = []

            def candidate(limit):
                attempts.append(limit)
                return busy - 49152 if len(attempts) == 1 else choose(limit)

            with patch("benchmarks.browser_server.secrets.randbelow", side_effect=candidate):
                async with browser_origin(app) as origin, aiohttp.ClientSession() as http:
                    url = urlsplit(origin)
                    assert url.hostname == "127.0.0.1" and url.port != busy and 49152 <= url.port <= 65535
                    assert len(attempts) >= 2
                    async with http.get(origin + "/", allow_redirects=False) as reply:
                        assert await reply.text() == "local"
                assert visits == ["/"]

    asyncio.run(scenario())


@pytest.mark.parametrize("error", [errno.EADDRINUSE, errno.EACCES, errno.EBADF])
def test_only_retry_binding_with_a_bounded_attempt_count(error):
    sock = Mock(spec=socket.socket)
    sock.bind.side_effect = OSError(error, "fixture unavailable")
    retry = error != errno.EBADF
    with patch("benchmarks.browser_server.socket.socket", return_value=sock), \
            pytest.raises(RuntimeError if retry else OSError):
        _bind()
    assert sock.bind.call_count == (16 if retry else 1)
    sock.close.assert_called_once_with()
    for call in sock.bind.call_args_list:
        host, port = call.args[0]
        assert host == "127.0.0.1" and 49152 <= port <= 65535
