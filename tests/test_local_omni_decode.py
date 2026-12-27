"""Test command boundaries with a deterministic tokenizer and no model or device."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from openskydive.actions import ActionError
from openskydive.gateway import SessionConfig, TurnRequest
from openskydive.gateway.local_omni import LocalOmniAdapter, _LocalOmniRuntime
from openskydive.protocol import INVALID_ACTION, MODEL_UNAVAILABLE, encode_frame_message, validate_frame_message
from openskydive.protocol.client_v2 import build_profile


@pytest.mark.parametrize(("fmt", "raw", "count"), [
    ("compact", "click 250 400 Note\nclick 500 600 Save conf=87", 2),
    ("compact", "click 250 400 Note\ninvalid", 0),
    ("compact", "click 250 400 Note conf=87\nclick 500 600 Save", 0),
    ("compact", "click 250 400 Note\nclick 500 600 Save\nclick 100 200 Extra", 0),
    ("json", '{"action":{"type":"click","x":250,"y":400,"label":"Note"},"confidence":87}', 1),
    ("streamed_pixel", "click 25 40 Note conf=87", 1),
    ("streamed_pixel", "pen 0,0 319,199 conf=87", 1),
    ("streamed_pixel", "pen 0,0 320,199 conf=87", 0),
    ("compact", "pen 0,0 1000,1000 conf=87", 1),
    ("json", '{"action":{"type":"ink","tool":"pen","points":[[0,0],[1000,1000]]},"confidence":87}', 1),
])
def test_local_omni_validates_complete_response_and_preserves_joint_metadata(fmt, raw, count):
    async def run():
        adapter = LocalOmniAdapter(compact=fmt != "json", kv_mode="prefix")
        metadata = {}
        if fmt != "streamed_pixel":
            metadata["model_profile"] = build_profile(format=fmt, confidence=True, max_actions=2)

        def generate(**kwargs):
            normalized = kwargs["session_state"].normalized
            assert normalized == (fmt != "streamed_pixel")
            prompt = adapter._runtime.system_prompt + adapter._runtime._build_turn_prompt(
                is_incremental=False, task=kwargs["task"], screen_size=kwargs["screen_size"],
                num_images=1, has_audio=False, history_lines=[], user_messages=[], instructions="",
                normalized=normalized,
            )
            assert ("norm1000" in prompt) == normalized
            assert ("Use full screenshot pixels" in prompt) != normalized
            assert "Coordinates are screen pixels" not in prompt
            assert "Use screen pixel coordinates" not in prompt
            if kwargs["on_line"] is not None:
                for line in raw.splitlines():
                    kwargs["on_line"](line)
            return raw, 5, 3, 25

        adapter._runtime.generate = generate
        session = await adapter.open(SessionConfig(
            session_id="local", mode="realtime", task="Mark a control", metadata=metadata
        ))
        try:
            frame, _ = encode_frame_message(Image.new("RGB", (320, 200)), session_id="local",
                                            frame_seq=1, screen_size=(320, 200))
            packet = validate_frame_message(frame, expected_session_id="local")
            req = TurnRequest(session_id="local", turn_id="turn", obs_seq=1, step=1, frame=packet)
            events = [event async for event in session.infer(req)]
            actions = [event.data for event in events if event.kind == "action"]
            assert len(actions) == count
            if count:
                assert actions[0]["confidence"] == 87
                assert all("confidence" not in action for action in actions[1:])
                assert all(action["response_action_count"] == count for action in actions)
                if "pen" in raw:
                    assert actions[0]["action"] == {
                        "type": "ink", "tool": "pen", "points": [[0, 0], [1000, 1000]],
                    }
                else:
                    assert actions[0]["action"]["x"] == (78 if fmt == "streamed_pixel" else 250)
            else:
                assert [e.kind for e in events] == ["error"]
                assert events[0].data["code"] == INVALID_ACTION
        finally:
            await session.close()

    asyncio.run(run())


def decode(pieces, budget, seen):
    rt = _LocalOmniRuntime(compact=True)
    rt._stop_ids = {len(pieces)}

    def text(ids, **kwargs):
        return "".join(pieces[i] for i in ids)

    def token(i):
        return SimpleNamespace(item=lambda: i)

    logits = MagicMock()
    logits.__getitem__.return_value.argmax.return_value = token(0)
    rt._processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=text))
    graph = SimpleNamespace(step=lambda previous: token(previous.item() + 1))
    return rt._decode_incremental(
        logits=logits, kv=None, start_pos=0, max_new=budget, graph=graph, cancel_event=None,
        on_line=seen.append if seen is not None else None,
    )


@pytest.mark.parametrize("pieces", [
    ["type ", "first", " second"],
    ["click 21 ", "3", "4"],
    ["key ", "ctrl", "+s"],
])
def test_budget_does_not_turn_incomplete_text_or_coordinates_into_input(pieces):
    seen = []
    with pytest.raises(ActionError, match="truncated"):
        decode(pieces, 2, seen)
    assert seen == []
    with pytest.raises(ActionError, match="truncated"):
        decode(pieces, 2, None)


def test_previous_complete_line_is_not_replayed_or_joined_to_a_truncated_command():
    seen = []
    with pytest.raises(ActionError, match="truncated"):
        decode(["click 21 30\n", "type part", "ial"], 2, seen)
    assert seen == ["click 21 30"]


@pytest.mark.parametrize(("pieces", "limit"), [
    (["type ", "hello"], 2),  # EOS is the next token, exactly at the limit.
    (["type ", "hello"], 4),
    (["type hello\n", "key enter"], 1),
    (["type hello\n", "\n"], 2),
    (["\n", "type hello"], 3),
])
def test_final_complete_line_is_emitted_once(pieces, limit):
    seen = []
    assert decode(pieces, limit, seen)[0] == "type hello"
    assert seen == ["type hello"]


@pytest.mark.parametrize(("reply", "expected"), [
    ("click 25, 97 private-label", INVALID_ACTION),
    (ActionError("truncated private-label"), INVALID_ACTION),
    (RuntimeError("worker failure"), MODEL_UNAVAILABLE),
])
def test_bad_model_reply_is_distinct_from_an_offline_worker(reply, expected):
    async def run():
        adapter = LocalOmniAdapter(compact=True, kv_mode="prefix")

        def generate(**kwargs):
            if isinstance(reply, Exception):
                raise reply
            kwargs["on_line"](reply)
            return reply, 5, 3, 25

        adapter._runtime.generate = generate
        session = await adapter.open(SessionConfig(session_id="local", mode="realtime", task="Mark a control"))
        try:
            frame, _ = encode_frame_message(Image.new("RGB", (320, 200)), session_id="local",
                                            frame_seq=1, screen_size=(320, 200))
            packet = validate_frame_message(frame, expected_session_id="local")
            req = TurnRequest(session_id="local", turn_id="turn1", obs_seq=1, step=1, frame=packet)
            event, = [e async for e in session.infer(req)]
            assert event.kind == "error" and event.data["code"] == expected
            assert event.data["retryable"] is False and "private-label" not in str(event.data)
        finally:
            await session.close()

    asyncio.run(run())


def test_compact_decode_preserves_trailing_spaces_on_type_lines():
    seen = []
    assert decode(["type bear \n"], 1, seen)[0] == "type bear "
    assert seen == ["type bear "]


def test_local_omni_streaming_preserves_type_text_and_thought_lines():
    async def run():
        adapter = LocalOmniAdapter(compact=True, kv_mode="prefix")
        lines = ["thought: plan note", "type S3_FILE_URL=", "type bear ", "key win+r"]
        raw = "\n".join(lines)

        def generate(**kwargs):
            for line in lines:
                kwargs["on_line"](line)
            return raw, 5, 4, 20.0

        adapter._runtime.generate = generate
        session = await adapter.open(SessionConfig(session_id="local", mode="realtime", task="Type"))
        try:
            frame, _ = encode_frame_message(
                Image.new("RGB", (320, 200)), session_id="local",
                frame_seq=1, screen_size=(320, 200),
            )
            packet = validate_frame_message(frame, expected_session_id="local")
            req = TurnRequest(session_id="local", turn_id="turn", obs_seq=1, step=1, frame=packet)
            events = [event async for event in session.infer(req)]
            assert [e.data["text"] for e in events if e.kind == "thought"] == ["plan note"]
            actions = [e.data["action"] for e in events if e.kind == "action"]
            assert actions == [
                {"type": "type", "text": "S3_FILE_URL="},
                {"type": "type", "text": "bear "},
                {"type": "key", "keys": "meta+r"},
            ]
        finally:
            await session.close()

    asyncio.run(run())


def test_local_omni_streaming_final_confidence_and_nonfinal_failure():
    async def run(lines):
        adapter = LocalOmniAdapter(compact=True, kv_mode="prefix")
        raw = "\n".join(lines)

        def generate(**kwargs):
            for line in lines:
                kwargs["on_line"](line)
            return raw, 5, 4, 20.0

        adapter._runtime.generate = generate
        session = await adapter.open(SessionConfig(session_id="local", mode="realtime", task="Click"))
        try:
            frame, _ = encode_frame_message(
                Image.new("RGB", (320, 200)), session_id="local",
                frame_seq=1, screen_size=(320, 200),
            )
            packet = validate_frame_message(frame, expected_session_id="local")
            req = TurnRequest(session_id="local", turn_id="turn", obs_seq=1, step=1, frame=packet)
            return [event async for event in session.infer(req)]
        finally:
            await session.close()

    events = asyncio.run(run(["click 10 20 A", "click 30 40 B conf=82.5"]))
    actions = [e.data for e in events if e.kind == "action"]
    assert len(actions) == 2
    assert actions[0]["action"]["type"] == "click"
    assert "confidence" not in actions[0]
    assert actions[1]["confidence"] == 82.5

    events = asyncio.run(run(["click 10 20 A conf=80", "click 30 40 B"]))
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == INVALID_ACTION
