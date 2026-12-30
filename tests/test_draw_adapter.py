"""Exercise direct drawing with an in-memory desktop and a loopback model."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.protocol.actions_v3 import ANNOTATION_SHAPES, PEN_TOOLS
from openskydive.providers.action_schema import draw_tool
from openskydive.providers.base import ActionEnvelopeError, PlanContext, ProviderError, ReadOnlyViolation
from openskydive.providers.openai_compat import OpenAICompatProvider, _decode_draw
from openskydive.store import Store

from time_limits import HANG_S


def marks(count):
    return [dict(type="annotate", shape="line", x=60 + 50 * i, y=100, to_x=60 + 50 * i, to_y=350,
                 color="#ff0000", width=10) for i in range(count)]


DONE = {"type": "done", "text": "Marked"}


def ctx_for_draw():
    return PlanContext("Draw a diagram", 1, Image.new("RGB", (1920, 1080)), (3840, 2160),
                       metadata={"drawing": True, "read_only": True, "drawing_targets": False}, draw_capacity=40)


def test_draw_uses_pixels_and_keeps_gateway_limits():
    ctx = ctx_for_draw()
    flash = OpenAICompatProvider(model="deepseek-flash", base_url="https://api.deepseek.com/v1", tool_calling=True)
    assert flash._should_escalate_thinking(ctx)
    ctx.metadata["drawing_targets"] = True
    assert not flash._should_escalate_thinking(ctx)
    oval = {"type": "annotate", "shape": "ellipse", "x": 900, "y": 500, "rx": 70, "ry": 125,
            "rotation_degrees": -30}
    result = json.loads(_decode_draw(json.dumps({"actions": [oval]}), ctx))["actions"][0]
    assert result == {"type": "annotate", "shape": "ellipse", "x": 1660, "y": 750, "to_x": 1940,
                      "to_y": 1250, "rotation_degrees": -30}
    ctx.accept_norm1000 = True
    ctx.metadata["drawing_action_limit"] = 3
    with pytest.raises(ActionEnvelopeError, match="drawing_limit"):
        _decode_draw(json.dumps({"actions": marks(4)}), ctx)
    with pytest.raises(ReadOnlyViolation):
        _decode_draw(json.dumps({"actions": [*marks(1), {"type": "click", "x": 10, "y": 20}]}), ctx)


def test_flash_draw_budget_and_reasoning_are_scoped_to_the_tool():
    ctx = ctx_for_draw()
    config = dict(model="deepseek-flash", base_url="https://api.deepseek.com/v1", tool_calling=True)
    flash = OpenAICompatProvider(**config)
    opts = dict(frame_size=ctx.pixel_frame, drawing_limit=24, action_limit=ctx.draw_limit)
    payload = flash._tool_payload([], thinking_enabled=flash._should_escalate_thinking(ctx), **opts)
    assert payload["max_tokens"] == 8192 and payload["reasoning_effort"] == "low"
    ctx.metadata.update(retry_envelope=True, retry_truncated=True)
    retry = flash._tool_payload([], thinking_enabled=flash._should_escalate_thinking(ctx), **opts)
    assert retry["max_tokens"] == 8192 and retry["thinking"]["type"] == "disabled"
    assert OpenAICompatProvider(**config, max_tokens=768)._tool_payload([], **opts)["max_tokens"] == 768
    assert "max_tokens" not in flash._tool_payload([], frame_size=ctx.pixel_frame)


def test_draw_tool_offers_only_geometry_captions_and_paint():
    tool = draw_tool((1920, 1080), point_limit=24, action_limit=40)
    item = tool["function"]["parameters"]["properties"]["actions"]["items"]
    fields = item["properties"]
    assert item["additionalProperties"] is False
    assert fields["shape"]["enum"] == list(ANNOTATION_SHAPES)
    assert fields["tool"]["enum"] == [*PEN_TOOLS, "text1"]
    assert set(fields) == {
        "type", "shape", "tool", "x", "y", "to_x", "to_y", "points", "rx", "ry", "radius",
        "rotation_degrees", "start_degrees", "end_degrees", "color", "fill", "stroke", "width", "text", "size",
    }


@pytest.mark.parametrize("bad,reason,fields", [
    (dict(marks(1)[0], id="local", ttl_ms=1000, style="fancy"), "extra_fields", ["id", "style", "ttl_ms"]),
    (dict(marks(1)[0], rx=10, ry=20), "extra_fields", ["rx", "ry"]),
    (dict(type="annotate", shape="ellipse", x=10, y=10, to_x=50, to_y=50), "extra_fields", ["to_x", "to_y"]),
    (dict(type="annotate", shape="ellipse", x=10, y=10, rx=2, ry=0), "drawing_bounds", ["ry"]),
    (dict(type="ink", tool="pen", points=[[1, 1]], stroke="red"), "extra_fields", ["stroke"]),
    (dict(type=None), "invalid_step", ["type"]),
    (dict(DONE, color=None), "extra_fields", ["color"]),
    (dict(DONE, text=None), "invalid_step", ["text"]),
])
def test_draw_field_diagnostics_are_one_based_and_local(bad, reason, fields):
    with pytest.raises(ActionEnvelopeError) as failure:
        _decode_draw(json.dumps({"actions": [*marks(9), bad]}), ctx_for_draw())
    error = failure.value
    assert error.reason == reason and error.details == {"action_index": 10, "fields": fields}
    wire = ActionEnvelopeError.from_message(str(error))
    assert wire.reason == reason and wire.details == {}


def test_draw_diagnostics_bound_and_redact_untrusted_keys():
    extras = {"a private\nmessage": True, "b" * 64: True, "sk-sensitive-key": True, "unlisted": True, "z": True}
    with pytest.raises(ActionEnvelopeError) as failure:
        _decode_draw(json.dumps({"actions": [{**DONE, **extras}]}), ctx_for_draw())
    assert failure.value.details["fields"] == ["<redacted>", "<redacted>", "<redacted>", "unlisted"]


@pytest.mark.parametrize("bad", [
    {"type": "annotate", "shape": "ellipse", "x": 100, "y": 200, "rx": 115, "ry": 10},
    {"type": "annotate", "shape": "ellipse", "x": 100, "y": 200, "rx": True, "ry": 10},
    {"type": "annotate", "shape": "ellipse", "x": 100, "y": 200, "to_x": 120, "to_y": 210},
    {"type": "ink", "tool": "eraser", "points": [[50, 50], [100, 100]]},
    {"type": "ink", "tool": "pen", "points": [[50, 50]] * 25},
    {"type": "ask", "text": "More detail?"},
    {"type": "annotate", "shape": "line", "x": 10, "y": 10, "to_x": 20, "to_y": 20, "id": "existing"},
])
def test_draw_rejects_invalid_tail(bad):
    with pytest.raises(ActionEnvelopeError):
        _decode_draw(json.dumps({"actions": [*marks(9), bad]}), ctx_for_draw())


@pytest.mark.parametrize("case", ["stream", "truncated", "refused", "reasoning", "plain_json", "wrong_function"])
def test_draw_stream_accepts_only_the_requested_function_and_bounds_http_retries(case):
    async def run():
        requests = []
        args = json.dumps({"actions": marks(2)})

        async def respond(request):
            requests.append(await request.json())
            assert len(requests) <= 2
            if case in ("refused", "reasoning"):
                feature = "tools" if case == "refused" else "reasoning_effort"
                return web.Response(status=400, text=f"Unsupported {feature}")
            if case == "plain_json":
                return web.json_response({"choices": [{"message": {"content": args}, "finish_reason": "stop"}]})
            name = "desktop" if case == "wrong_function" else "draw"
            events = []
            tail = (args[30:-20], "length") if case == "truncated" else (args[30:], "tool_calls")
            for part, raw, reason in ((name[:2], args[:30], None), (name[2:], *tail)):
                call = {"index": 0, "function": {"name": part, "arguments": raw}}
                choice = {"delta": {"tool_calls": [call]}, "finish_reason": reason}
                events.append("data: " + json.dumps({"choices": [choice]}))
            if case == "truncated":
                events.append('data: {"choices":[],"usage":{"completion_tokens":8192}}')
            return web.Response(content_type="text/event-stream", text="\n\n".join([*events, "data: [DONE]", ""]))

        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        async with TestServer(app) as http:
            provider = OpenAICompatProvider(model="synthetic", base_url=str(http.make_url("/v1")),
                                            tool_calling=True, api_key="local")
            provider._official_flash = case in ("reasoning", "truncated")
            ctx = ctx_for_draw()
            ctx.screen_size = ctx.screen.size
            try:
                if case == "stream":
                    response, = [raw async for raw in provider.stream_raw(ctx)]
                    assert json.loads(response) == {"actions": marks(2)}
                else:
                    with pytest.raises(ProviderError) as failure:
                        async for _ in provider.stream_raw(ctx):
                            pytest.fail("An unsupported or ambiguous response must produce no marks.")
                    if case == "truncated":
                        assert isinstance(failure.value, ActionEnvelopeError) and failure.value.reason == "truncated"
                        assert provider.last_usage.output_tokens == requests[0]["max_tokens"] == 8192
                assert all(r["tools"][0]["function"]["name"] == "draw" for r in requests)
                assert len(requests) == (2 if case == "reasoning" else 1)
                if case == "reasoning":
                    assert requests[0]["reasoning_effort"] == "low" and "reasoning_effort" not in requests[1]
            finally:
                await provider.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=HANG_S))


def read_rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


async def run_drawing(root, replies, *, stop_between=False, record=True, max_steps=40, truncate_first=False):
    requests = []

    async def respond(request):
        request_body = await request.json()
        requests.append(request_body)
        assert len(requests) <= len(replies)
        actions = replies[len(requests) - 1]
        call = {"type": "function", "id": "call", "function": {
            "name": "draw", "arguments": json.dumps({"actions": actions}),
        }}
        message = {"tool_calls": [call], "reasoning_content": "private model reasoning"}
        finish = "length" if truncate_first and len(requests) == 1 else "tool_calls"
        return web.json_response({"choices": [{"message": message, "finish_reason": finish}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", respond)
    async with TestServer(app) as http:
        settings = Settings(
            provider="openai", base_url=str(http.make_url("/v1")), api_key="local-credential", model="synthetic",
            openai_tool_calling=True, monitor="off", vision_only=True, record_trajectory=record,
            local_fast_commands=False, step_delay_ms=0, ui_settle=False, takeover_guard=False, max_steps=max_steps,
        )
        runtime, store = VirtualRuntime(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(settings, runtime, store, recordings_dir=root)
        frames = []

        async def capture():
            if stop_between and frames:
                engine._cancel.set()
            frames.append(1)
            return Image.new("RGB", runtime.size, "white")

        runtime.capture = capture
        try:
            result = await asyncio.wait_for(engine.run_task("画一组竖线"), 10)
            return result, requests, runtime.execute.await_count, len(frames)
        finally:
            await engine.close()
            runtime.close()
            store.close()


@pytest.mark.parametrize("count", [8, 9, 18])
def test_draw_groups_pin_one_model_call_and_check_delivery(tmp_path, count):
    outcome, requests, executed, captures = asyncio.run(run_drawing(tmp_path, [[*marks(count), DONE]]))
    assert outcome["status"] == "done", [e["data"] for e in outcome["events"] if e["type"] == "error"]
    assert len(requests) == 1 and executed == count
    assert captures == 1 + (count + 7) // 8
    tool, = requests[0]["tools"]
    assert tool["function"]["name"] == "draw"
    assert tool["function"]["parameters"]["properties"]["actions"]["maxItems"] == 40
    assert "at most 40 commands" in str(requests[0]["messages"])
    session, = tmp_path.iterdir()
    turns = read_rows(session / "drawing_turns.jsonl")
    receipts = read_rows(session / "trajectory.jsonl")
    assert len(turns) == 1 and turns[0]["codec"] == "draw_pixel"
    assert turns[0]["proposal"] == [r["action"] for r in receipts]
    assert [r["frame_seq"] for r in receipts] == [1 + i // 8 for i in range(count + 1)]
    assert "private model reasoning" not in str(turns) and "local-credential" not in str(turns)


def test_draw_stops_between_groups(tmp_path):
    outcome, requests, executed, _ = asyncio.run(run_drawing(tmp_path, [[*marks(13), DONE]], stop_between=True))
    assert outcome["status"] == "stopped" and len(requests) == 1 and executed == 8
    session, = tmp_path.iterdir()
    turn, = read_rows(session / "drawing_turns.jsonl")
    assert turn["interrupted"] and len(turn["proposal"]) == 14
    assert len(read_rows(session / "trajectory.jsonl")) == 8


def test_truncated_draw_discards_even_a_valid_prefix_and_retries_the_composition(tmp_path):
    outcome, requests, executed, captures = asyncio.run(run_drawing(
        tmp_path, [marks(4), [*marks(18), DONE]], truncate_first=True,
    ))
    assert outcome["status"] == "done" and executed == 18 and captures == 5
    assert [r["max_tokens"] for r in requests] == [8192, 8192]
    actions = [r["tools"][0]["function"]["parameters"]["properties"]["actions"] for r in requests]
    assert [a["maxItems"] for a in actions] == [40, 39]
    assert actions[1]["items"]["properties"]["points"]["maxItems"] == 24
    prompt = str(requests[1]["messages"])
    assert "token limit" in prompt and "at most 39 commands" in prompt and "one short action" not in prompt
    session, = tmp_path.iterdir()
    rejected, repaired = read_rows(session / "drawing_turns.jsonl")
    assert rejected["rejection"] == "truncated" and not rejected["proposal"]
    assert repaired["retry"] and repaired["frame_seq"] > rejected["frame_seq"]
    assert len(repaired["proposal"]) == 19 and repaired["proposal"][-1] == DONE
    assert repaired["proposal"] == [row["action"] for row in read_rows(session / "trajectory.jsonl")]


def test_draw_records_invalid_proposal_separately_and_retries_once(tmp_path):
    bad = [*marks(12), dict(type="annotate", shape="circle", x=99000, y=90, radius=30, text="invalid private text")]
    outcome, requests, executed, _ = asyncio.run(run_drawing(tmp_path, [bad, bad]))
    assert outcome["status"] == "error" and len(requests) == 2 and executed == 0
    session, = tmp_path.iterdir()
    turns = read_rows(session / "drawing_turns.jsonl")
    assert [t["rejection"] for t in turns] == ["drawing_bounds", "drawing_bounds"]
    assert [t["retry"] for t in turns] == [False, True]
    assert not any(t["proposal"] for t in turns)
    assert "invalid private text" not in str(turns)
    assert not (session / "trajectory.jsonl").exists()


def test_extra_field_is_logged_without_echoing_the_rejected_call(tmp_path, caplog):
    bad = [*marks(4), dict(marks(5)[-1], shape_note="sensitive model output")]
    outcome, requests, executed, _ = asyncio.run(run_drawing(tmp_path, [bad, [*marks(5), DONE]]))
    assert outcome["status"] == "done" and executed == 5 and len(requests) == 2
    event, = [e["data"] for e in outcome["events"] if e["type"] == "model_format"]
    details = {"action_index": 5, "fields": ["shape_note"]}
    assert event == {"step": 1, "reason": "extra_fields", **details}
    assert "extra_fields (draw action 5, fields shape_note)" in caplog.text
    session, = tmp_path.iterdir()
    rejected, repaired = read_rows(session / "drawing_turns.jsonl")
    assert rejected["rejection_details"] == details and not rejected["proposal"]
    assert repaired["retry"] and "rejection_details" not in repaired
    assert "sensitive model output" not in str([caplog.text, outcome, rejected, repaired, requests])
    assert "shape_note" not in str(requests[1])
    assert "Remove extra fields" in str(requests[1]["messages"])


def test_draw_respects_task_budget_and_recording_preference(tmp_path):
    result, requests, executed, _ = asyncio.run(run_drawing(
        tmp_path, [[*marks(9), DONE], [*marks(3), DONE]], record=False, max_steps=9,
    ))
    assert result["status"] == "done" and executed == 3
    assert [r["tools"][0]["function"]["parameters"]["properties"]["actions"]["maxItems"]
            for r in requests] == [9, 8]
    assert not list(tmp_path.iterdir())


def test_export_replays_each_prefix_and_matches_normalized_runtime_prompt(tmp_path):
    from openskydive.drawing import drawing_instructions, drawing_note
    from openskydive.gateway.local_omni import _LocalOmniRuntime
    from training.export_drawing import export_drawing
    from training.train_omni_v2 import build_prompt_text, target_compact_text

    root, dest = tmp_path / "sessions", tmp_path / "approved"
    outcome, _, _, _ = asyncio.run(run_drawing(root, [[*marks(10), DONE]]))
    assert outcome["status"] == "done"
    session, = root.iterdir()
    assert export_drawing(session, dest, approved_turns=[1]) == 4
    rows = read_rows(dest / "examples.jsonl")
    assert [r["chunk_len"] for r in rows] == [3, 3, 2, 3]
    assert [r["meta"]["replayed"] for r in rows] == [False, True, True, False]
    assert [len(r["history"]) for r in rows] == [0, 3, 6, 8]
    runtime = _LocalOmniRuntime(compact=True)
    runtime._image_token = "<image>"
    for row, count in zip(rows, [0, 3, 6, 8]):
        with Image.open(dest / row["image"]) as frame:
            assert [frame.getpixel((60 + i * 50, 250))[1] < 100 for i in range(10)] == [i < count for i in range(10)]
        assert target_compact_text(row) == row["compact_v2"]
        prompt = build_prompt_text(row, output_format="compact")
        expected = runtime._build_turn_prompt(
            is_incremental=False, task=row["task"], screen_size=tuple(row["screen_size"]), num_images=1,
            has_audio=False, history_lines=row["history"], user_messages=[],
            instructions=drawing_instructions("", compact=True),
            observation=drawing_note(row["drawing_context"]), normalized=True,
        )
        assert expected == runtime._media_prefix(1, False) + prompt + "<|im_end|>\n<|im_start|>assistant\n"
        assert "norm1000" in prompt and "at most 3 commands" in prompt
        assert "draw_pixel" not in prompt and "call draw" not in prompt.lower()
    assert rows[-1]["compact_v2"].endswith("done Marked")


def test_export_filters_reviews_and_fails_closed_without_a_receipt(tmp_path):
    from training.export_drawing import export_drawing

    root, dest = tmp_path / "sessions", tmp_path / "approved"
    outcome, _, _, _ = asyncio.run(run_drawing(root, [marks(1), [*marks(2), DONE]]))
    assert outcome["status"] == "done"
    session, = root.iterdir()
    with pytest.raises(ValueError):
        export_drawing(session, dest, approved_turns=[])
    with pytest.raises(ValueError):
        export_drawing(session, dest, approved_turns=[1], max_actions=9)
    turn_file = session / "drawing_turns.jsonl"
    older, approved = read_rows(turn_file)
    approved.update(revision=1, corrections=["靠左一些"])
    turn_file.write_text("\n".join(json.dumps(t) for t in [older, approved]), "utf-8")
    with pytest.raises(ValueError, match="revision"):
        export_drawing(session, dest, approved_turns=[1])
    assert export_drawing(session, dest, approved_turns=[2], max_actions=1) == 3
    rows = read_rows(dest / "examples.jsonl")
    assert rows[0]["drawing_context"]["corrections"] == ["靠左一些"]
    assert all(row["target_kind"] == "single" for row in rows)
    path = session / "trajectory.jsonl"
    steps = read_rows(path)
    steps[-1]["result"]["ok"] = False
    path.write_text("\n".join(json.dumps(s) for s in steps), "utf-8")
    with pytest.raises(ValueError, match="receipt"):
        export_drawing(session, tmp_path / "failed", approved_turns=[2])
    assert not (tmp_path / "failed").exists()
    meta_file = session / "meta.json"
    meta = json.loads(meta_file.read_text("utf-8"))
    meta["status"] = "revoked"
    meta_file.write_text(json.dumps(meta), "utf-8")
    with pytest.raises(ValueError, match="non-revoked"):
        export_drawing(session, tmp_path / "revoked", approved_turns=[2])
