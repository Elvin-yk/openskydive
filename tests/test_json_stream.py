import asyncio
import json
from unittest.mock import patch

from openskydive.actions import parse_plans
from openskydive.agent import AgentEngine, scan_json_objects
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.json_stream import JsonObjectStream
from openskydive.providers.base import Provider, summarize_json_objects
from openskydive.store import Store


def test_every_split_preserves_object_boundaries_and_offsets():
    first = json.dumps(
        {"actions": [{"type": "type", "text": '中文 {x} \\"} \\'}, {"type": "noop"}]},
        ensure_ascii=False,
    )
    second = '{"action":{"type":"done",},}'
    tail = '{"unfinished":'
    prefix = 'noise " \n```json\n'
    raw = prefix + first + second + "\n```\n" + tail
    assert summarize_json_objects(raw) == [first, second]
    assert scan_json_objects(raw, len(prefix) + len(first)) == ([second], len(raw) - len(tail))
    for cut in range(len(raw) + 1):
        stream = JsonObjectStream()
        emitted = stream.feed(raw[:cut])
        assert emitted == [obj for obj in (first, second) if obj in raw[:cut]]
        assert stream.feed("") == []
        assert emitted + stream.feed(raw[cut:]) == [first, second]
        assert stream.pending_length == len(tail)


def test_complete_single_action_decodes_once_and_preserves_markdown_argument():
    text = "```json{}```"
    raw = json.dumps({"action": {"type": "type", "text": text}})
    with patch("openskydive.actions.json.loads", wraps=json.loads) as loads:
        assert parse_plans(raw)[0].action.text == text
        loads.assert_called_once_with(raw)


def test_engine_handles_character_stream_and_skips_invalid_objects():
    class FragmentedProvider(Provider):
        async def stream_raw(self, ctx):
            response = "{bad}" + json.dumps({"action": {"type": "noop", "text": '"} 📝'}}, ensure_ascii=False)
            for char in response:
                yield char
            yield '{"type":"done",}'

    engine = AgentEngine(
        Settings(provider="mock", step_delay_ms=0),
        VirtualRuntime(),
        Store(":memory:"),
        provider=FragmentedProvider(),
    )
    result = asyncio.run(engine.run_task("test"))
    assert result["status"] == "done"
    actions = [e["data"]["action"] for e in result["events"] if e["type"] == "action"]
    assert actions == [{"type": "noop", "text": '"} 📝'}, {"type": "done"}]
