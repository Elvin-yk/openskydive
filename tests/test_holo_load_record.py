"""Recompute the accounting for the two local, keyboard-only, virtual Holo panels."""

import json
import math
from pathlib import Path


def test_sustained_holo_record_preserves_denominators_and_preroll_costs():
    runs = json.loads((Path(__file__).parents[1] / "benchmarks" / "2026-12-23-holo-load.json").read_text("utf-8"))["runs"]
    assert [r["sequences"] for r in runs] == [1, 4]
    first, second = (r["meta"] for r in runs)
    for key in ("revision", "size", "frames", "model", "os", "python"):
        assert first[key] == second[key]
    assert first["profiles"] == second["profiles"][::-1] == ["step", "continuous"]
    assert first["clients"] == second["clients"][::-1] == [1, 2, 4]
    measured = []
    for run in runs:
        meta, blocks = run["meta"], run["blocks"]
        assert not meta["dirty"] and meta["level"] == "E2" and meta["seconds"] == 1800
        assert meta["input"] == "keyboard" and meta["runtime"] == "virtual" and meta["vision_only"]
        assert [(b["profile"], b["clients"]) for b in blocks] == [
            (p, n) for p in meta["profiles"] for n in meta["clients"]
        ]
        device = run["device"]
        assert device["observed_s"] >= sum(b["seconds"] for b in blocks)
        assert 0 < device["initial_mib"] < device["max_mib"] <= device["mib"]
        assert 0 < device["samples"] == device["utilization_pct"]["n"]
        assert 0 < run["weights_s"] <= run["ready_s"]
        first_wave = run["first_wave"]
        assert first_wave["profile"] == meta["profiles"][0] and first_wave["changed"]
        assert first_wave["summary"]["n"] == first_wave["clients"] == meta["clients"][0]
        assert first_wave["summary"]["waves"] == 1
        total = 0
        for block in blocks:
            assert block["seconds"] >= meta["seconds"]
            continuous = block["profile"] == "continuous"
            n = block["pairs"] * block["clients"]
            total += 2 * n
            assert block["warmup"]["n"] == 2 * block["clients"] and block["warmup"]["waves"] == 2
            for arm in ("warmup", "static", "changed"):
                cell = block[arm]
                count = block["warmup"]["n"] if arm == "warmup" else n
                assert cell["n"] == cell["passed"] == cell["matched"] == cell["dispatches"] == count
                assert cell["status"] == {"done": count} and not cell["errors"]
                assert not any(cell[k] for k in ("extra_inputs", "incorrect_inputs", "human", "false_done", "model_false_done"))
                for key in ("capture_ms", "observation_ms", "proposal_ms", "dispatch_ms", "effect_ms", "elapsed_ms"):
                    metric = cell[key]
                    assert metric["n"] == count and 0 <= metric["p50"] <= metric["p95"] < math.inf
                tokens = cell["tokens"]
                calls = count * (4 if continuous else 3)
                assert tokens["calls"] == tokens["reported"] == calls
                assert tokens.get("prefetch", 0) == cell["prefetch_ms"]["n"] == count * int(continuous)
                assert tokens["prompt"] == (2880 if continuous else 2192) * count
                assert tokens["output"] == (22 if continuous else 21) * count
                assert cell["first_cached_tokens"]["n"] == count
                hits = (count // 2 if arm == "warmup" else count if arm == "static" else 0) if continuous else 0
                assert cell["first_cache_hits"] == hits and tokens["cached"] == hits * 576
                assert "request_queue_time" in cell["engine"]
                for metric in cell["engine"].values():
                    assert metric["waves"] == cell["waves"] and metric["calls"] == calls
                    assert 0 <= metric["mean_ms"] < math.inf
            paired = block["paired"]
            assert paired["outcomes"] == {"both": n, "static_only": 0, "changed_only": 0, "neither": 0}
            assert paired["verified_per_second"] == round(2 * n / block["seconds"], 4)
            for metric in paired["changed_minus_static_ms"].values():
                assert metric["n"] == n and metric["p50"] <= metric["p95"]
        measured.append(total)
    assert measured == [17718, 22914]
