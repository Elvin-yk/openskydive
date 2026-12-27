"""The local log explains a failure without storing a credential."""

import asyncio
import logging
import os
import stat
import sys
from contextlib import contextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from openskydive.config import Settings
from openskydive.diagnostics import redact, start_log
from openskydive.providers.catalog import probe_provider
from openskydive.providers.check import try_model

KEY = "sk-" + "0123456789abcdef" * 2


@contextmanager
def log_in(folder):
    root = logging.getLogger("openskydive")
    handlers, level = list(root.handlers), root.level
    for handler in handlers:
        root.removeHandler(handler)
    try:
        yield start_log(folder)
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()
        for handler in handlers:
            root.addHandler(handler)
        root.setLevel(level)


@pytest.mark.parametrize("text", [
    f"key {KEY} is wrong", "Authorization: Bearer abc.def", "Your api key: ****cdef is invalid",
    "AIza" + "Sy0123456789abcdef", "token 0123456789abcdef0123456789abcdef",
])
def test_anything_like_a_key_is_masked(text):
    clean = redact(text)
    assert "***" in clean
    assert not any(part in clean for part in ("cdef", "abc.def"))


def test_ordinary_text_stays_readable_and_short():
    assert redact("model claude-sonnet-5-6\n does not\texist") == "model claude-sonnet-5-6 does not exist"
    assert len(redact("word " * 500)) <= 301


def run(handler, *, model_list=False):
    async def scenario():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", handler)
        async with TestServer(app) as server:
            url = str(server.make_url("/v1"))
            if model_list:
                return await probe_provider(provider="deepseek", base_url=url, api_key=KEY)
            return await try_model(Settings(provider="deepseek", base_url=url, api_key=KEY, model="deepseek-flash",
                                            openai_tool_calling=False, openai_json_format="json_object"))
    return asyncio.run(scenario())


def test_a_refused_request_leaves_the_status_and_the_reason(tmp_path):
    async def refuse(request):
        return web.json_response({"error": {"message": f"Images are not enabled for {KEY}"}}, status=400)

    with log_in(tmp_path) as log:
        result = run(refuse)
        text = log.read_text(encoding="utf-8")
    assert result["reason"] == "rejected" and "Images" not in str(result)
    assert "400" in text and "Images are not enabled for ***" in text
    assert "failed (rejected): 127.0.0.1, model deepseek-flash, json_object" in text
    assert KEY not in text


def test_an_unusable_answer_is_recorded(tmp_path):
    async def chat(request):
        return web.json_response({"choices": [{"message": {"content": '{"click": [719, 708]}'}, "finish_reason": "stop"}]})

    with log_in(tmp_path) as log:
        assert run(chat)["reason"] == "reply"
        text = log.read_text(encoding="utf-8")
    assert '{"click": [719, 708]}' in text and "missing_action" in text


def test_a_failed_model_list_is_recorded(tmp_path):
    async def refuse(request):
        return web.Response(status=401, text=KEY)

    with log_in(tmp_path) as log:
        assert run(refuse, model_list=True)["status"] == 401
        text = log.read_text(encoding="utf-8")
    assert "Model list failed: 127.0.0.1, HTTP 401" in text and KEY not in text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_only_the_user_can_read_the_log(tmp_path):
    with log_in(tmp_path) as log:
        assert stat.S_IMODE(os.stat(log).st_mode) == 0o600


def test_a_folder_that_cannot_be_written_does_not_stop_the_start(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    with log_in(blocked) as log:
        assert log is None
