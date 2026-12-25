"""Unit tests for the offline four-metric Pareto comparison benchmark."""

from __future__ import annotations

import json
import pytest

from benchmarks.direct_pareto import compare_pareto, export_sessions, format_markdown, main
from openskydive.store import Store


def _row(
    case: str,
    arm: str,
    outcome: str,
    elapsed_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    trial: int = 0,
    condition: str = "cold",
    first_effect_ms: float | None = 500.0,
    cache_hit: int = 0,
    steps: int = 2,
) -> dict:
    return {
        "condition": condition,
        "case": case,
        "trial": trial,
        "arm": arm,
        "outcome": outcome,
        "elapsed_ms": elapsed_ms,
        "first_effect_ms": first_effect_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_cache_hit_tokens": cache_hit,
        "steps": steps,
    }


def test_compare_pareto_metrics_frontier_verdicts_and_pricing():
    records = [
        # baseline_tools: 50% success, 50% abort, slower, higher tokens
        _row("open", "baseline_tools", "verified", 4000, 1000, 200, cache_hit=200),
        _row("scroll", "baseline_tools", "invalid", 3000, 1200, 300, first_effect_ms=None),
        # normalized: dominates baseline_tools on all 4 metrics
        _row("open", "normalized", "verified", 2000, 800, 100, cache_hit=400),
        _row("scroll", "normalized", "verified", 2500, 900, 100, cache_hit=450),
        # flash: faster & cheaper than baseline_tools/normalized, lower success (Pareto tradeoff)
        _row("open", "flash", "no_effect", 1200, 500, 50, cache_hit=250, first_effect_ms=None),
        _row("scroll", "flash", "no_effect", 1500, 500, 50, first_effect_ms=None),
        # slow_worse: dominated by normalized on all 4 metrics
        _row("open", "slow_worse", "verified", 5000, 1500, 300, cache_hit=0),
        _row("scroll", "slow_worse", "error", 6000, 1600, 400, first_effect_ms=None),
    ]
    report = compare_pareto(
        records,
        baseline="baseline_tools",
        price_in_per_1m=1.0,
        price_out_per_1m=2.0,
        price_cached_per_1m=0.1,
    )
    cold = report["cold"]
    assert cold["baseline_tools"]["verified_pct"] == 50.0
    assert cold["baseline_tools"]["abort_pct"] == 50.0
    assert cold["baseline_tools"]["pareto_optimal"] is False

    norm = cold["normalized"]
    assert norm["verified_pct"] == 100.0
    assert norm["abort_pct"] == 0.0
    assert norm["elapsed_ms"] == {"n": 2, "p50": 2000.0, "p95": 2500.0}
    assert norm["tokens"]["total_sum"] == 1900
    assert norm["tokens"]["cache_hit_pct"] == 50.0
    # uncached = 850 * 1.0 + cached = 850 * 0.1 + output = 200 * 2.0 = 1335 / 1e6
    assert norm["tokens"]["estimated_usd"] == pytest.approx(0.001335)
    assert norm["pareto_optimal"] is True
    assert norm["vs_baseline"]["verdict"] == "dominates"
    assert norm["vs_baseline"]["success_delta_pp"] == 50.0
    assert norm["vs_baseline"]["abort_delta_pp"] == -50.0
    assert norm["vs_baseline"]["p50_speedup_pct"] == pytest.approx(33.33)
    assert norm["vs_baseline"]["paired_verified_n"] == 1
    assert norm["vs_baseline"]["paired_verified_p50_speedup_pct"] == pytest.approx(50.0)

    flash = cold["flash"]
    assert flash["pareto_optimal"] is True
    assert flash["vs_baseline"]["verdict"] == "pareto_tradeoff"

    worse = cold["slow_worse"]
    assert worse["pareto_optimal"] is False
    assert worse["vs_baseline"]["verdict"] == "dominated"

    md = format_markdown(report)
    assert "### Condition: `cold`" in md
    assert "Est. USD" in md
    assert "`normalized`" in md
    assert "dominates" in md


@pytest.mark.parametrize("bad_records", [
    [],
    [{"case": "a"}],
    [_row("a", "x", "verified", 100, 10, 5), _row("a", "x", "verified", 100, 10, 5)],
    [_row("a", "x", "verified", 100, 10, 5), _row("a", "y", "verified", 100, 10, 5), _row("b", "x", "verified", 100, 10, 5)],
    [_row("a", "x", "verified", 100, 10, 5, cache_hit=11)],
    [_row("a", "x", "verified", 100, 10, 5, first_effect_ms=150)],
    [_row("a", "x", "verified", 100, 10, 5, trial=True)],
    [_row("a", "x", "unknown", 100, 10, 5)],
])
def test_compare_pareto_rejects_invalid_or_unmatched_records(bad_records):
    with pytest.raises(ValueError):
        compare_pareto(bad_records)


def test_export_sessions_and_cli(tmp_path, capsys):
    db_path = tmp_path / "sessions.db"
    store = Store(db_path)
    try:
        store.create_session("s1", "open notepad", mode="real", provider="deepseek", model="deepseek-flash", started_at=100.0)
        store.add_event("s1", "action", {"ok": True, "action": {"type": "open_app", "text": "notepad"}}, ts=101.2)
        store.add_event("s1", "flash_turn", {"prompt_cache_hit_tokens": 300}, ts=101.3)
        store.update_session("s1", status="done", ended_at=102.5, step_count=2, input_tokens=800, output_tokens=120)

        store.create_session("s2", "scroll page", mode="real", provider="deepseek", model="deepseek-flash", started_at=200.0)
        store.add_event("s2", "error", {"code": "loop_guard", "message": "stuck"}, ts=204.0)
        store.update_session("s2", status="error", ended_at=204.5, step_count=4, input_tokens=1000, output_tokens=200)
    finally:
        store.close() if hasattr(store, "close") else store._conn.close()

    exported = export_sessions(db_path, arm="normalized", case_prefix="live", mode="real", model="deepseek-flash")
    assert len(exported) == 2
    by_case = {r["case"]: r for r in exported}
    assert by_case["live:s1"]["outcome"] == "verified"
    assert by_case["live:s1"]["elapsed_ms"] == 2500.0
    assert by_case["live:s1"]["first_effect_ms"] == 1200.0
    assert by_case["live:s1"]["prompt_cache_hit_tokens"] == 300
    assert by_case["live:s2"]["outcome"] == "loop_guard"
    assert by_case["live:s2"]["first_effect_ms"] is None

    paired = tmp_path / "paired.json"
    paired.write_text(
        json.dumps([
            _row("open", "baseline_tools", "verified", 2000, 500, 100),
            _row("open", "normalized", "verified", 1500, 400, 80),
        ]),
        encoding="utf-8",
    )
    assert main(["compare", str(paired), "--format", "markdown"]) == 0
    assert "dominates" in capsys.readouterr().out
    assert main(["export-sessions", str(db_path), "--arm", "normalized"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert len(cli_out) == 2
