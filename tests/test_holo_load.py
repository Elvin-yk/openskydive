"""Load accounting, isolation and cancellation, without running model weights."""

import asyncio
import json

import pytest

from benchmarks.holo_load import Measured, delta, evaluate, metrics, options, together
from benchmarks.holo_report import paired, report

from vllm_fixture import completion, engine


def test_counter_deltas_cover_every_call_and_do_not_cross_a_server_restart():
    prefix = "vllm:request_queue_time_seconds"
    text = f"""
# HELP ignore_this
{prefix}_sum{{engine="0"}} 0.045
{prefix}_count{{engine="0"}} 5
{prefix}_sum{{engine="1"}} 0.02
{prefix}_count{{engine="1"}} 3
vllm:e2e_request_latency_seconds_sum{{engine="0"}} NaN
vllm:num_requests_running{{engine="0"}} 1
vllm:request_queue_time_seconds_bucket{{le="1"}} 10
"""
    after = metrics(text)
    before = metrics(f"{prefix}_sum 0.015\n{prefix}_count 3")
    assert after == {"request_queue_time_seconds_sum": 0.065, "request_queue_time_seconds_count": 8,
                     "num_requests_running": 1}
    assert delta(before, after) == {"request_queue_time": {"n": 5, "total_ms": 50.0}}
    assert not delta(after, before) and not delta({}, after) and not delta(after, {})


def test_load_options_pin_local_endpoints_and_bound_parallelism():
    assert options(["--out", "run.jsonl"]).clients == [1]
    for argv in (["--clients", "8"], ["--pairs", "0"], ["--seconds", "-1"],
                 ["--pairs", "2", "--seconds", "5"]):
        with pytest.raises(SystemExit):
            options([*argv, "--out", "run.jsonl"])
    with pytest.raises(ValueError):
        Measured("https://example.org/v1")


def test_paired_latency_matches_by_slot_even_in_reverse_order_and_preserves_failure_counts():
    def trial(ok, ms):
        return {"passed": ok, "proposal_ms": ms, "effect_ms": None if not ok else ms,
                "elapsed_ms": ms + 1 if ms is not None else 12}

    waves = [
        {"changed": False, "rows": [trial(True, 50), trial(True, 5), trial(False, 4)]},
        {"changed": True, "rows": [trial(True, 44), trial(False, 20), trial(True, 10)]},
        {"changed": True, "rows": [trial(False, None), trial(True, 7), trial(True, 17)]},
        {"changed": False, "rows": [trial(False, 3), trial(True, 9), trial(True, 14)]},
    ]
    result = paired(waves, 4)
    assert result["outcomes"] == {"both": 3, "static_only": 1, "changed_only": 1, "neither": 1}
    assert result["verified_per_second"] == 2
    assert result["changed_minus_static_ms"] == {
        key: {"n": 3, "p50": -2, "p95": 3} for key in ("proposal", "elapsed", "effect")
    }
    waves[0]["rows"][0]["proposal_ms"] = None
    result = paired(waves, 0)
    assert result["verified_per_second"] is None
    assert result["changed_minus_static_ms"]["proposal"]["n"] == 2
    assert result["changed_minus_static_ms"]["effect"]["n"] == 3


def test_fault_drains_other_clients():
    async def scenario():
        stopped = asyncio.Event()

        async def fail():
            await asyncio.sleep(0)
            raise RuntimeError

        async def other():
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        with pytest.raises(RuntimeError):
            await together([fail(), other()])
        assert stopped.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("profile", ["step", "continuous"])
def test_load_uses_fresh_session_salts_and_preserves_each_outcome(profile):
    async def scenario():
        async def respond(payload):
            prompt = payload["messages"][0]["content"][1]["text"]
            if payload["max_tokens"] == 1:
                return completion("", reason="length")
            if "Executed actions: Click" in prompt:
                return completion("Done")
            if "structured_outputs" in payload:
                return completion("Click: " + ("red" if "red button" in prompt else "blue") + " button")
            x = 200 if "red button" in prompt else 800
            return completion(f'{{"x": {x}, "y": 500}}')

        records = []
        async with engine(respond=respond) as (server, calls):
            adapter = Measured(server.url)
            await evaluate(adapter, [profile], [2], None, 2, records.append)
            assert not adapter.traces
        assert records[-1]["block"]["pairs"] == 2
        meta = {"meta": {"profiles": [profile], "clients": [2], "warmup_pairs": 1,
                         "pairs": 2, "seconds": None}}
        full = [meta, *records, {"completed": True}]
        reduced = report(map(json.dumps, full))
        first = reduced["first_wave"]
        assert (first["profile"], first["clients"], first["changed"]) == (profile, 2, True)
        assert first["wave_ms"] == records[0]["elapsed_ms"]
        assert first["summary"]["n"] == first["summary"]["passed"] == 2
        assert first["summary"]["proposal_ms"]["p95"] == max(r["proposal_ms"] for r in records[0]["rows"])
        block, = reduced["blocks"]
        assert block["paired"]["outcomes"] == dict(both=4, static_only=0, changed_only=0, neither=0)
        assert block["paired"]["changed_minus_static_ms"]["effect"]["n"] == 4
        assert block["paired"]["verified_per_second"] == round(8 / block["seconds"], 4)
        for key in ("warmup", "changed", "static"):
            assert block[key]["n"] == block[key]["passed"] == block[key]["proposal_ms"]["n"] == 4
            assert block[key]["prefetch_ms"]["n"] == (4 if profile == "continuous" else 0)
            assert block[key]["first_cache_hits"] == 4
            assert not block[key]["engine"]
        for incomplete in (full[1:], full[:-1], full[:2] + full[3:], full + full[-1:],
                           full[:3] + full[2:], full[:3] + [{**full[3], "rows": []}] + full[4:]):
            with pytest.raises(ValueError):
                report(map(json.dumps, incomplete))
        records.pop()
        assert [r["changed"] for r in records] == [True, False, False, True, True, False]
        assert [r["pair"] for r in records] == [-1, -1, 0, 0, 1, 1]
        for r in records:
            assert len(r["rows"]) == 2 and {x["color"] for x in r["rows"]} == {"red", "blue"}
            for row in r["rows"]:
                assert row["passed"], row
                trace = row["trace"]
                assert trace and trace["decide_ms"] and trace["prepare"]
                assert trace["calls"][0]["prefetch"] == (profile == "continuous")
                assert (row["prefetch_ms"] is not None) == (profile == "continuous")
        salts = {call["cache_salt"] for call in calls}
        assert len(salts) == 12
        output = json.dumps(records)
        assert not any(salt in output for salt in salts)
        assert all(field not in output for field in ["messages", "prompt", "session_id", "base64", "Click:"])

    asyncio.run(scenario())
