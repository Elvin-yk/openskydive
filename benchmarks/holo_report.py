"""Reduce a completed Holo load run without hiding missing clients or partial pairs."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from benchmarks.flash_compare import _percentiles


def blocks(records):
    """Require the exact matrix and both frames for every scheduled pair, including warmup."""
    meta = next(records, {}).get("meta")
    if not meta or meta.get("warmup_pairs") != 1:
        raise ValueError("Missing run metadata")
    for profile in meta["profiles"]:
        for clients in meta["clients"]:
            waves = []
            while True:
                event = next(records, {})
                if "block" in event:
                    block = event["block"]
                    if ((block["profile"], block["clients"]) != (profile, clients)
                            or len(waves) != 2 * (block["pairs"] + 1) or block["pairs"] < 1
                            or not math.isfinite(block["seconds"]) or block["seconds"] < 0
                            or (meta["pairs"] is not None and block["pairs"] != meta["pairs"])
                            or (meta["seconds"] and block["seconds"] < meta["seconds"])):
                        raise ValueError("Incomplete block")
                    yield meta, block, waves
                    break
                index = len(waves) // 2 - 1
                changed = (index + len(waves)) % 2 == 1
                if (event.get("profile") != profile or event.get("clients") != clients
                        or event.get("pair") != index or event.get("changed") is not changed
                        or len(event.get("rows", [])) != clients):
                    raise ValueError("Missing, duplicate or out-of-order load trial")
                for j, row in enumerate(event["rows"]):
                    if row["color"] != ("blue", "red")[(index + j) % 2]:
                        raise ValueError("Unpaired workloads")
                waves.append(event)
    if next(records, {}) != {"completed": True} or next(records, None) is not None:
        raise ValueError("Missing or ambiguous end of run")


def counters(waves):
    counts, totals, samples = Counter(), Counter(), Counter()
    for wave in waves:
        for name, row in wave["engine"].items():
            counts[name] += row["n"]
            totals[name] += row["total_ms"]
            samples[name] += 1
    return {name: {"waves": samples[name], "calls": n, "mean_ms": round(totals[name] / n, 3)}
            for name, n in counts.items() if n}


def summarize(waves):
    rows = [row for w in waves for row in w["rows"]]
    first_cache = []
    totals = Counter()
    draws = []
    for row in rows:
        trace = row.get("trace")
        if not trace:
            continue
        if trace["decide_ms"]:
            draws.append(trace["decide_ms"][0])
        calls = trace["calls"]
        foreground = next((c for c in calls if not c["prefetch"]), {})
        if foreground.get("cached") is not None:
            first_cache.append(foreground["cached"])
        for call in calls:
            if "inputs" in call:
                totals["calls"] += 1
                totals["prompt"] += call["inputs"]
                totals["output"] += call["outputs"]
                if call["prefetch"]:
                    totals["prefetch"] += 1
                if call.get("cached") is not None:
                    totals["reported"] += 1
                    totals["cached"] += call["cached"]
    durations = ("capture_ms", "prefetch_ms", "observation_ms", "proposal_ms", "dispatch_ms",
                 "effect_ms", "elapsed_ms")
    counts = ("passed", "matched", "human", "false_done", "model_false_done", "dispatches",
              "extra_inputs", "incorrect_inputs")
    return {
        "n": len(rows), "waves": len(waves), "status": dict(Counter(r["status"] for r in rows)),
        "errors": dict(Counter(c for r in rows for c in r["errors"])),
        **{k: sum(r[k] for r in rows) for k in counts},
        **{k: _percentiles([r[k] for r in rows if r[k] is not None]) for k in durations},
        "first_decision_ms": _percentiles(draws),
        "first_cache_hits": sum(v > 0 for v in first_cache),
        "first_cached_tokens": _percentiles(first_cache),
        "tokens": dict(totals), "engine": counters(waves),
    }


def paired(waves, seconds):
    """Compare the same client slot and target across two waves, after block validation."""
    outcomes = dict(both=0, static_only=0, changed_only=0, neither=0)
    deltas = {k: [] for k in ("proposal", "effect", "elapsed")}
    for first, second in zip(waves[::2], waves[1::2], strict=True):
        static, changed = (second, first) if first["changed"] else (first, second)
        for a, b in zip(static["rows"], changed["rows"], strict=True):
            if not a["passed"] or not b["passed"]:
                key = "static_only" if a["passed"] else "changed_only" if b["passed"] else "neither"
                outcomes[key] += 1
                continue
            outcomes["both"] += 1
            for name, samples in deltas.items():
                key = name + "_ms"
                if a[key] is not None and b[key] is not None:
                    samples.append(round(b[key] - a[key], 3))
    passed = 2 * outcomes["both"] + outcomes["static_only"] + outcomes["changed_only"]
    return {
        "outcomes": outcomes,
        "verified_per_second": round(passed / seconds, 4) if seconds else None,
        "changed_minus_static_ms": {k: _percentiles(v) for k, v in deltas.items()},
    }


def report(source):
    output = {"blocks": []}
    for meta, block, waves in blocks((json.loads(line) for line in source)):
        output["meta"] = meta
        if not output["blocks"]:
            # Only the very first wave can include cold model execution.
            first = waves[0]
            output["first_wave"] = {
                "profile": first["profile"], "clients": first["clients"], "changed": first["changed"],
                "wave_ms": first["elapsed_ms"], "summary": summarize([first]),
            }
        output["blocks"].append({
            **block, "warmup": summarize(waves[:2]),
            "paired": paired(waves[2:], block["seconds"]),
            "static": summarize([w for w in waves[2:] if not w["changed"]]),
            "changed": summarize([w for w in waves[2:] if w["changed"]]),
        })
    if not output["blocks"]:
        raise ValueError("Empty load matrix")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.path.open(encoding="utf-8") as source:
        result = report(source)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
