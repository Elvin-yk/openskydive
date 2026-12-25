"""Compare desktop agent arms on four Pareto metrics: success, latency, aborts, and tokens.

This tool is offline and stdlib-only. It never connects to a model, controls a
desktop, or mutates a session database.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

OUTCOMES = frozenset({
    "verified", "wrong_target", "no_effect", "invalid", "blocked", "uncertain",
    "false_done", "handoff", "timeout", "error", "loop_guard", "other",
})
ABORT_OUTCOMES = frozenset({"invalid", "timeout", "error", "loop_guard", "blocked"})
REQUIRED_FIELDS = frozenset({
    "case", "trial", "arm", "outcome", "elapsed_ms", "prompt_tokens", "completion_tokens",
})
OPTIONAL_FIELDS = frozenset({
    "condition", "first_effect_ms", "prompt_cache_hit_tokens", "steps",
})
ALL_FIELDS = REQUIRED_FIELDS | OPTIONAL_FIELDS
_NON_EFFECT_ACTIONS = frozenset({"wait", "move", "annotate", "noop", "done", "ask"})


def _is_nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_pos_time(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _percentiles(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        **{
            f"p{p}": round(float(ordered[math.ceil(p * len(ordered) / 100) - 1]), 2) if ordered else None
            for p in (50, 95)
        },
    }


def _pct_speedup(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline is None or baseline <= 0:
        return None
    return round(100.0 * (1.0 - candidate / baseline), 2)


def _normalize_record(row: Any, index: int) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"Row {index} must be a JSON object.")
    missing = REQUIRED_FIELDS - row.keys()
    extra = row.keys() - ALL_FIELDS
    if missing or extra:
        raise ValueError(f"Row {index} has invalid fields (missing={sorted(missing)}, extra={sorted(extra)}).")
    case = row["case"]
    arm = row["arm"]
    condition = row.get("condition", "default")
    outcome = row["outcome"]
    trial = row["trial"]
    elapsed = row["elapsed_ms"]
    first = row.get("first_effect_ms")
    prompt_tokens = row["prompt_tokens"]
    completion_tokens = row["completion_tokens"]
    cache_hit = row.get("prompt_cache_hit_tokens", 0)
    steps = row.get("steps", 0)
    if (
        not isinstance(case, str) or not case.strip()
        or not isinstance(arm, str) or not arm.strip()
        or not isinstance(condition, str) or not condition.strip()
        or outcome not in OUTCOMES
        or not _is_nonneg_int(trial)
        or not _is_pos_time(elapsed)
        or (first is not None and (not _is_pos_time(first) or first > elapsed))
        or not _is_nonneg_int(prompt_tokens)
        or not _is_nonneg_int(completion_tokens)
        or not _is_nonneg_int(cache_hit)
        or cache_hit > prompt_tokens
        or not _is_nonneg_int(steps)
    ):
        raise ValueError(f"Row {index} violates the Pareto evaluation contract.")
    return {
        "condition": condition,
        "case": case,
        "trial": trial,
        "arm": arm,
        "outcome": outcome,
        "elapsed_ms": float(elapsed),
        "first_effect_ms": float(first) if first is not None else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_cache_hit_tokens": cache_hit,
        "steps": steps,
    }


def _objective_vector(entry: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return 4-metric vector oriented so higher is better on every dimension."""
    p50 = entry["elapsed_ms"]["p50"]
    return (
        float(entry["verified_pct"]),
        -float(p50 if p50 is not None else math.inf),
        -float(entry["abort_pct"]),
        -float(entry["tokens"]["total_mean"]),
    )


def _dominates(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def _verdict(candidate: dict[str, Any], baseline: dict[str, Any]) -> str:
    vc, vb = _objective_vector(candidate), _objective_vector(baseline)
    if vc == vb:
        return "equal"
    if _dominates(vc, vb):
        return "dominates"
    if _dominates(vb, vc):
        return "dominated"
    return "pareto_tradeoff"


def compare_pareto(
    records: list[dict[str, Any]],
    *,
    baseline: str = "baseline_tools",
    price_in_per_1m: float | None = None,
    price_out_per_1m: float | None = None,
    price_cached_per_1m: float | None = None,
) -> dict[str, Any]:
    """Aggregate matched multi-arm trials on success, latency, aborts, and tokens."""
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty array of trial records.")
    groups: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    arms_seen: set[str] = set()
    for index, raw in enumerate(records, start=1):
        row = _normalize_record(raw, index)
        key = (row["condition"], row["case"], row["trial"])
        arm = row["arm"]
        if arm in groups[key]:
            raise ValueError(f"Row {index} duplicates arm {arm!r} for {key}.")
        groups[key][arm] = row
        arms_seen.add(arm)

    for key, group in groups.items():
        if set(group) != arms_seen:
            missing = sorted(arms_seen - set(group))
            raise ValueError(f"Trial {key} is missing arms: {missing}.")

    has_pricing = price_in_per_1m is not None or price_out_per_1m is not None
    p_in = float(price_in_per_1m or 0.0)
    p_out = float(price_out_per_1m or 0.0)
    p_cached = float(price_cached_per_1m) if price_cached_per_1m is not None else p_in

    ordered_arms = sorted(arms_seen)
    report: dict[str, Any] = {}
    for condition in sorted({key[0] for key in groups}):
        rows = [group for key, group in groups.items() if key[0] == condition]
        summary: dict[str, Any] = {}
        for arm in ordered_arms:
            subset = [group[arm] for group in rows]
            outcomes = Counter(r["outcome"] for r in subset)
            attempts = len(subset)
            verified = outcomes["verified"]
            aborts = sum(outcomes[k] for k in ABORT_OUTCOMES)
            prompt_sum = sum(r["prompt_tokens"] for r in subset)
            completion_sum = sum(r["completion_tokens"] for r in subset)
            cache_hit_sum = sum(r["prompt_cache_hit_tokens"] for r in subset)
            totals = [r["prompt_tokens"] + r["completion_tokens"] for r in subset]
            total_sum = sum(totals)
            tokens: dict[str, Any] = {
                "total_mean": round(total_sum / attempts, 2),
                "total_p50": _percentiles([float(t) for t in totals])["p50"],
                "total_sum": total_sum,
                "prompt_sum": prompt_sum,
                "completion_sum": completion_sum,
                "cache_hit_sum": cache_hit_sum,
                "cache_hit_pct": round(100.0 * cache_hit_sum / prompt_sum, 2) if prompt_sum > 0 else 0.0,
            }
            if has_pricing:
                uncached_in = max(0, prompt_sum - cache_hit_sum)
                usd = (uncached_in * p_in + cache_hit_sum * p_cached + completion_sum * p_out) / 1_000_000.0
                tokens["estimated_usd"] = round(usd, 6)
            first_effects = [r["first_effect_ms"] for r in subset if r["first_effect_ms"] is not None]
            summary[arm] = {
                "attempts": attempts,
                "outcomes": dict(sorted(outcomes.items())),
                "verified_pct": round(100.0 * verified / attempts, 2),
                "abort_pct": round(100.0 * aborts / attempts, 2),
                "elapsed_ms": _percentiles([r["elapsed_ms"] for r in subset]),
                "first_effect_ms": _percentiles(first_effects),
                "tokens": tokens,
            }

        vectors = {arm: _objective_vector(summary[arm]) for arm in ordered_arms}
        for arm in ordered_arms:
            summary[arm]["pareto_optimal"] = not any(
                other != arm and _dominates(vectors[other], vectors[arm]) for other in ordered_arms
            )

        if baseline in summary:
            base = summary[baseline]
            for arm in ordered_arms:
                if arm == baseline:
                    continue
                cand = summary[arm]
                paired_verified = [
                    (group[arm]["elapsed_ms"], group[baseline]["elapsed_ms"])
                    for group in rows
                    if group[arm]["outcome"] == group[baseline]["outcome"] == "verified"
                ]
                cand_pv = _percentiles([a for a, _ in paired_verified])
                base_pv = _percentiles([b for _, b in paired_verified])
                base_tok = base["tokens"]["total_mean"]
                cand_tok = cand["tokens"]["total_mean"]
                summary[arm]["vs_baseline"] = {
                    "baseline": baseline,
                    "success_delta_pp": round(cand["verified_pct"] - base["verified_pct"], 2),
                    "p50_speedup_pct": _pct_speedup(cand["elapsed_ms"]["p50"], base["elapsed_ms"]["p50"]),
                    "p95_speedup_pct": _pct_speedup(cand["elapsed_ms"]["p95"], base["elapsed_ms"]["p95"]),
                    "paired_verified_n": len(paired_verified),
                    "paired_verified_p50_speedup_pct": _pct_speedup(cand_pv["p50"], base_pv["p50"]),
                    "paired_verified_p95_speedup_pct": _pct_speedup(cand_pv["p95"], base_pv["p95"]),
                    "abort_delta_pp": round(cand["abort_pct"] - base["abort_pct"], 2),
                    "token_delta_pct": round(100.0 * (cand_tok - base_tok) / base_tok, 2) if base_tok > 0 else None,
                    "verdict": _verdict(cand, base),
                }
        report[condition] = summary
    return report


def format_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown comparison table for each condition."""
    sections: list[str] = []
    for condition, arms in report.items():
        has_usd = any("estimated_usd" in entry["tokens"] for entry in arms.values())
        header = (
            "| Arm | N | Success % | Abort % | P50 ms | P95 ms | Avg Tokens | Cache Hit % |"
            + (" Est. USD |" if has_usd else "")
            + " Pareto | vs Baseline |"
        )
        sep = (
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            + (" ---: |" if has_usd else "")
            + " :---: | --- |"
        )
        lines = [f"### Condition: `{condition}`", "", header, sep]
        for arm, entry in arms.items():
            tok = entry["tokens"]
            vs = entry.get("vs_baseline")
            vs_text = vs["verdict"] if vs else "baseline"
            pareto = "yes" if entry.get("pareto_optimal") else "no"
            usd_col = f" ${tok.get('estimated_usd', 0.0):.6f} |" if has_usd else ""
            lines.append(
                f"| `{arm}` | {entry['attempts']} | {entry['verified_pct']:.2f}% | "
                f"{entry['abort_pct']:.2f}% | {entry['elapsed_ms']['p50']} | {entry['elapsed_ms']['p95']} | "
                f"{tok['total_mean']:.1f} | {tok['cache_hit_pct']:.2f}% |{usd_col} {pareto} | {vs_text} |"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _map_session_outcome(status: str, error_code: str) -> str:
    if status == "done":
        return "verified"
    if status == "stopped":
        return "handoff"
    if status == "error":
        code = error_code.lower()
        if code == "loop_guard":
            return "loop_guard"
        if "timeout" in code:
            return "timeout"
        if code in {"invalid", "invalid_action", "malformed_output"}:
            return "invalid"
        if code in {"blocked", "client_obscured", "control_conflict", "task_scope"}:
            return "blocked"
        return "error"
    return "other"


def export_sessions(
    db_path: Path | str,
    *,
    arm: str,
    case_prefix: str = "session",
    limit: int = 50,
    mode: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Export sessions from an OpenSkydive SQLite database (read-only) as trial records."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Session database not found: {path}")
    uri = f"{path.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
        clauses: list[str] = []
        params: list[Any] = []
        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        in_col = "input_tokens" if "input_tokens" in cols else "0 AS input_tokens"
        out_col = "output_tokens" if "output_tokens" in cols else "0 AS output_tokens"
        query = (
            f"SELECT id, task, status, mode, provider, model, started_at, ended_at, step_count, "
            f"{in_col}, {out_col} FROM sessions {where} ORDER BY started_at DESC LIMIT ?"
        )
        params.append(int(limit))
        rows = conn.execute(query, params).fetchall()
        records: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            events = conn.execute(
                "SELECT ts, type, data FROM events WHERE session_id = ? ORDER BY id ASC",
                (row["id"],),
            ).fetchall()
            started = float(row["started_at"])
            ended_raw = row["ended_at"]
            if ended_raw is not None:
                elapsed_ms = max(1.0, round((float(ended_raw) - started) * 1000.0, 2))
            elif events:
                elapsed_ms = max(1.0, round((float(events[-1]["ts"]) - started) * 1000.0, 2))
            else:
                elapsed_ms = 1.0
            error_code = ""
            first_effect_ms: float | None = None
            cache_hit_tokens = 0
            for ev in events:
                ev_type = str(ev["type"])
                try:
                    data = json.loads(ev["data"]) if ev["data"] else {}
                except ValueError:
                    data = {}
                if not isinstance(data, dict):
                    data = {}
                if ev_type == "error" and data.get("code"):
                    error_code = str(data["code"])
                if first_effect_ms is None and ev_type == "action" and data.get("ok") is True:
                    action = data.get("action")
                    action_type = action.get("type") if isinstance(action, dict) else None
                    if action_type not in _NON_EFFECT_ACTIONS:
                        delta_ms = max(1.0, round((float(ev["ts"]) - started) * 1000.0, 2))
                        first_effect_ms = min(delta_ms, elapsed_ms)
                if ev_type in {"flash_turn", "usage"}:
                    hit = data.get("prompt_cache_hit_tokens")
                    if type(hit) is int and hit > 0:
                        cache_hit_tokens += hit
            prompt_tokens = max(0, int(row["input_tokens"] or 0))
            completion_tokens = max(0, int(row["output_tokens"] or 0))
            cache_hit_tokens = min(cache_hit_tokens, prompt_tokens)
            records.append({
                "condition": str(row["mode"] or "default"),
                "case": f"{case_prefix}:{row['id']}",
                "trial": 0,
                "arm": arm,
                "outcome": _map_session_outcome(str(row["status"] or ""), error_code),
                "elapsed_ms": elapsed_ms,
                "first_effect_ms": first_effect_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_cache_hit_tokens": cache_hit_tokens,
                "steps": max(0, int(row["step_count"] or 0)),
            })
        return records
    finally:
        conn.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cmp_p = sub.add_parser("compare", help="Compare matched trial JSON records on 4 Pareto metrics.")
    cmp_p.add_argument("trials", type=Path, help="Path to a JSON array of trial records.")
    cmp_p.add_argument("--baseline", default="baseline_tools", help="Baseline arm name for deltas.")
    cmp_p.add_argument("--price-in-per-1m", type=float, default=None, help="USD per 1M uncached input tokens.")
    cmp_p.add_argument("--price-out-per-1m", type=float, default=None, help="USD per 1M output tokens.")
    cmp_p.add_argument("--price-cached-per-1m", type=float, default=None, help="USD per 1M cached input tokens.")
    cmp_p.add_argument("--format", choices=("json", "markdown"), default="json", help="Output format.")

    exp_p = sub.add_parser("export-sessions", help="Read-only export from an OpenSkydive SQLite store.")
    exp_p.add_argument("db", type=Path, help="Path to sessions SQLite database.")
    exp_p.add_argument("--arm", required=True, help="Arm label assigned to exported records.")
    exp_p.add_argument("--case-prefix", default="session", help="Prefix for generated case IDs.")
    exp_p.add_argument("--limit", type=int, default=50, help="Maximum recent sessions to export.")
    exp_p.add_argument("--mode", default=None, help="Filter by session mode (e.g. real, virtual).")
    exp_p.add_argument("--model", default=None, help="Filter by session model name.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            data = json.loads(args.trials.read_text(encoding="utf-8-sig"))
            report = compare_pareto(
                data,
                baseline=args.baseline,
                price_in_per_1m=args.price_in_per_1m,
                price_out_per_1m=args.price_out_per_1m,
                price_cached_per_1m=args.price_cached_per_1m,
            )
            if args.format == "markdown":
                print(format_markdown(report))
            else:
                print(json.dumps(report, indent=2))
            return 0
        if args.command == "export-sessions":
            exported = export_sessions(
                args.db,
                arm=args.arm,
                case_prefix=args.case_prefix,
                limit=args.limit,
                mode=args.mode,
                model=args.model,
            )
            print(json.dumps(exported, indent=2))
            return 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
