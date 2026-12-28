"""Offline checks for the isolated drawing experiment. No live credentials or requests."""

import argparse
import asyncio
import base64
from contextlib import asynccontextmanager
from io import BytesIO
import json

import pytest
from PIL import Image

from benchmarks import drawing_tool as lab
from openskydive.config import Settings


def tool_choice(*actions):
    call = {"type": "function", "function": {"name": "draw", "arguments": json.dumps({"actions": actions})}}
    return {"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}


def compact_choice(text):
    return {"message": {"content": text}, "finish_reason": "stop"}


@pytest.mark.parametrize("mode", lab.MODES)
def test_only_the_original_task_changes_between_requests(mode):
    requests = [lab.request("deepseek-flash", task, mode, "connected") for task in lab.TASKS]
    for task, payload in zip(lab.TASKS, requests):
        system, user = payload["messages"]
        assert system["role"] == "system"
        assert user["content"].pop(0) == {"type": "text", "text": task}
        assert payload == requests[0]
    source = requests[0]["messages"][1]["content"][0]["image_url"]["url"]
    with Image.open(BytesIO(base64.b64decode(source.split(",")[1]))) as image:
        assert image.size == (1920, 1080)
        assert image.getextrema() == ((255, 255),) * 3
    if mode == "compact":
        assert "tools" not in requests[0]
    else:
        tool, = requests[0]["tools"]
        assert tool["function"]["name"] == "draw"
        fields = tool["function"]["parameters"]["properties"]["actions"]["items"]["properties"]
        assert fields["type"]["enum"] == ["annotate", "ink"]
        assert ("rx" in fields) == (mode == "tool-center")


def test_ellipse_and_ink_render_identically_across_formats():
    mark = dict(type="annotate", shape="ellipse", x=551, y=203, rx=63, ry=35,
                rotation_degrees=30, fill="#EE3344", stroke="#332211", width=6)
    path = dict(type="ink", tool="pen", points=[[19, 20], [102, 88], [210, 92]], color="#AABBCC")
    corners = dict(type="annotate", shape="ellipse", x=488, y=168, to_x=614, to_y=238,
                   rotation_degrees=30, fill="#EE3344", stroke="#332211", width=6)
    compact = compact_choice("ellipse 488 168 614 238 rotation_degrees=30 fill=#EE3344 stroke=#332211 width=6\n"
                             "pen 19,20 102,88 210,92 color=#AABBCC")
    runs = [lab.evaluate(tool_choice(mark, path), "tool-center"),
            lab.evaluate(tool_choice(corners, path), "tool"), lab.evaluate(compact, "compact")]
    for frame, report in runs:
        assert report["format_ok"] and report["fits_batch"]
        assert report["actions"] == [corners, path]
        assert frame.getpixel((551, 203)) != (255, 255, 255)
        assert frame.tobytes() == runs[0][0].tobytes()


def test_duplicates_and_long_lists_are_measured_without_suppression():
    circle = dict(type="annotate", shape="circle", x=121, y=101, radius=22)
    n = lab.MAX_ACTIONS_LIMIT
    _, report = lab.evaluate(tool_choice(*([circle] * n), dict(circle, fill="#AA2233")), "tool")
    assert report["format_ok"] and not report["fits_batch"]
    assert len(report["actions"]) == n + 1
    assert report["actions"][-1]["fill"] == "#AA2233"


def test_rejected_lines_are_visible_and_do_not_hide_the_tail():
    choice = compact_choice("line 50 60 70 80\nellipse 10,10 25,25\nline 20 50 80 130")
    _, report = lab.evaluate(choice, "compact")
    assert not report["format_ok"] and not report["fits_batch"]
    assert report["errors"][0].startswith("line 2:")
    assert [a["x"] for a in report["actions"]] == [50, 20]
    assert report["message"]["content"] == choice["message"]["content"]
    truncated = dict(compact_choice("circle 90 85 20"), finish_reason="length")
    assert not lab.evaluate(truncated, "compact")[1]["format_ok"]


def test_no_desktop_actions_or_implicit_shape_repairs():
    oval = dict(type="annotate", shape="ellipse", x=100, y=100, rx=40, ry=10)
    choice = tool_choice({"type": "click", "x": 3, "y": 4}, dict(oval, rx=0), dict(oval, rx=101),
                         dict(oval, to_x=2), dict(oval, shape_note=""), dict(oval, ry=1.5))
    frame, report = lab.evaluate(choice, "tool-center")
    assert not report["format_ok"] and not report["actions"]
    assert len(report["errors"]) == 6
    assert frame.getextrema() == ((255, 255),) * 3
    assert not lab.evaluate(tool_choice(oval), "tool")[1]["format_ok"]


def test_live_runner_uses_one_request_and_saves_only_drawing_evidence(tmp_path, monkeypatch):
    args = argparse.Namespace(out=tmp_path, format="tool", prompt="baseline", thinking=False, tasks=["Draw a path"])
    settings = Settings(provider="deepseek", model="deepseek-flash", api_key="fixture-only-secret")
    monkeypatch.setattr(lab, "load_settings", lambda: settings)
    calls = []

    class Response:
        status = 200

        async def json(self):
            choice = tool_choice(dict(type="ink", tool="pen", points=[[30, 30], [90, 55]]))
            choice["message"]["reasoning_content"] = "private-fixture"
            return {"choices": [choice]}

    class Session:
        @asynccontextmanager
        async def post(self, url, *, json, headers, allow_redirects):
            assert url == "https://api.deepseek.com/v1/chat/completions"
            assert not allow_redirects
            assert headers["Authorization"] == "Bearer fixture-only-secret"
            calls.append(json)
            yield Response()

    @asynccontextmanager
    async def session(**kwargs):
        yield Session()

    monkeypatch.setattr(lab.aiohttp, "ClientSession", session)
    asyncio.run(lab.run(args))
    record, = tmp_path.glob("*/01.json")
    data = record.read_text(encoding="utf-8")
    assert json.loads(data)["format_ok"] and record.with_suffix(".png").is_file()
    assert not any(s in data for s in ("fixture-only-secret", "private-fixture", "data:image"))
    settings.base_url = "https://example.invalid/v1"
    with pytest.raises(SystemExit, match="official DeepSeek"):
        asyncio.run(lab.run(args))
    assert len(calls) == 1
