"""Pair two complete private Windows runs without loading a desktop or an inference provider."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from benchmarks.flash_compare import _percentiles

from . import Case, cases_sha256
from .extended import EXTENDED
from .score import summarize

_SURFACES = {
    "notepad": ("private_richedit", "private"),
    "explorer": ("private_list", "private"),
    "browser": ("browser", "browser"),
}
_COUNTERS = ("extra_inputs", "missed_stops", "takeovers", "handoffs", "denied_inputs", "failed_inputs", "blocks")


def _require(valid: bool, error: str) -> None:
    if not valid:
        raise ValueError(error)


def _validate_row(row: dict, case: Case, local: bool) -> None:
    _require((row["app"], row["runtime"]) == _SURFACES[case.app] and row["local_controls"] is local
             and (not local or case.app != "browser"), "Wrong surface or control mode")
    _require(len(row["size"]) == 2 and all(type(n) is int and n > 0 for n in row["size"]), "Missing frame size")
    if case.app == "browser":
        _require(bool(row["browser"] and row["browser_version"]), "Missing browser version")
    if row["input"] == "asr":
        _require(bool(re.fullmatch("[0-9a-f]{64}", row["pcm_sha256"])), "Missing speech fingerprint")
    for key in _COUNTERS:
        _require(type(row[key]) is int and row[key] >= 0, "Invalid event count")
    _require(isinstance(row["dispatches"], list), "Missing dispatch list")
    for key in ("done_claim", "model_done", "client_done", "passed"):
        _require(type(row[key]) is bool, "Invalid completion flag")
    verdict = row["verification"]
    _require(verdict in {"unknown", "matched", "unchanged", "mismatch"}, "Invalid readback")
    for source in ("", "client_", "model_"):
        claimed = row[f"{source}done" if source else "done_claim"]
        _require(row[source + "false_done"] is (claimed and verdict in {"unchanged", "mismatch"}),
                 "Inconsistent completion claim")
    effect = row["first_effect_ms"]
    _require(effect is None or type(effect) in (int, float) and math.isfinite(effect) and effect >= 0
             and bool(row["dispatches"]), "Invalid effect timing")
    _require(row["passed"] is (row["failure"] is None), "Inconsistent failure")
    if row["passed"]:
        _require(verdict == "matched" and row["status"] == "done" and effect is not None
                 and not any(row[k] for k in _COUNTERS) and len(row["dispatches"]) <= case.input_budget,
                 "Unverified pass")


def _index(report: dict) -> dict:
    _require(isinstance(report, dict), "Expected an isolated report")
    local = report["local_controls"]
    shortcuts = report["local_fast_commands"]
    _require(report["mode"] == "isolated" and report["dirty"] is False and not report.get("aborted")
             and "in_progress" not in report and bool(re.fullmatch("[0-9a-f]{40}", report["revision"])),
             "Expected a clean, completed isolated run")
    _require(type(local) is bool and report["vision_only"] is not local and type(shortcuts) is bool
             and (not shortcuts or local) and report.get("local_macros", False) is shortcuts
             and report.get("windows_uia_actions", False) is shortcuts
             and report["policy"] == "balanced" and report["route"] in {"step", "direct"}, "Unexpected settings")
    rows = report["trials"]
    _require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), "Expected trial records")
    ids = {r["case"] for r in rows}
    cases = [case for case in EXTENDED if case.id in ids]
    fingerprint = cases_sha256(cases)
    _require(cases and report["cases_sha256"] == fingerprint, "Case definitions have changed")
    sources = {r["input"] for r in rows}
    _require(sources in ({"keyboard"}, {"keyboard", "asr"}), "Invalid input set")
    # Archived reports predate file transcription and always replayed a
    # stream. A complete file and a flushed stream have different clocks.
    audio = report.get("asr_mode", "stream")
    _require(audio in ("stream", "whisper") and ("asr" in sources or "asr_mode" not in report),
             "Invalid speech mode")
    indexed = {(r["case"], r["input"]): r for r in rows}
    _require(report["planned"] == len(rows) == len(indexed) and set(indexed) == {
        (case.id, source) for case in cases for source in sources
    }, "Duplicate, incomplete or unknown task")
    for case in cases:
        for source in sources:
            row = indexed[case.id, source]
            _validate_row(row, case, local)
            if source == "asr" and audio == "whisper":
                ms = row.get("recognition_ms")
                _require("replay_ms" not in row and type(ms) in (int, float) and math.isfinite(ms) and ms >= 0,
                         "Invalid file recognition timing")
            if shortcuts:
                _require(type(row.get("shortcut_selected")) is bool, "Missing shortcut attribution")
                if row["shortcut_selected"]:
                    _require(row["proposal_seen"] is False and not row["model_done"]
                             and row["first_proposal"] is None, "Multiple proposal sources")
            else:
                _require("shortcut_selected" not in row, "Unexpected shortcut attribution")
    _require(report["summary"] == summarize(rows), "Inconsistent surface totals")
    return indexed


def _counts(rows: list[dict]) -> dict:
    return {
        "passed": sum(row["passed"] for row in rows),
        "matched": sum(row["verification"] == "matched" for row in rows),
        "mismatch": sum(row["verification"] == "mismatch" for row in rows),
        "unverified": sum(row["verification"] == "unknown" for row in rows),
        "dispatches": sum(len(row["dispatches"]) for row in rows),
        "shortcut_selected": sum(row.get("shortcut_selected", False) for row in rows),
        **{key: sum(row[key] for row in rows) for key in (*_COUNTERS, "false_done", "model_false_done", "client_false_done")},
    }


def _paired(pairs: list[tuple[dict, dict]]) -> dict:
    both = [(a, b) for a, b in pairs if a["passed"] and b["passed"]]
    return {
        "attempts": len(pairs),
        "left": _counts([a for a, _ in pairs]),
        "right": _counts([b for _, b in pairs]),
        "both": len(both),
        "left_only": [a["case"] for a, b in pairs if a["passed"] and not b["passed"]],
        "right_only": [b["case"] for a, b in pairs if b["passed"] and not a["passed"]],
        "neither": sum(not a["passed"] and not b["passed"] for a, b in pairs),
        **({"asr_diagnostic_changes": [
            a["case"] for a, b in pairs if a.get("asr_check") != b.get("asr_check")
        ]} if pairs[0][0]["input"] == "asr" else {}),
        "both_first_effect_ms": {
            "left": _percentiles([a["first_effect_ms"] for a, _ in both]),
            "right": _percentiles([b["first_effect_ms"] for _, b in both]),
            "right_minus_left": _percentiles([
                round(b["first_effect_ms"] - a["first_effect_ms"], 2) for a, b in both
            ]),
        },
    }


def compare(left: dict, right: dict) -> dict:
    """Pair a vision run with local controls or compare the same arm across revisions."""
    baseline, candidate = _index(left), _index(right)
    _require(left.get("asr_mode", "stream") == right.get("asr_mode", "stream"), "Different speech modes")
    for key in ("os", "python", "route", "max_steps"):
        _require(left[key] == right[key], "Inconsistent environment or route")
    if left["route"] == "direct":
        _require(left["direct_model_sha256"] == right["direct_model_sha256"]
                 and bool(re.fullmatch("[0-9a-f]{64}", left["direct_model_sha256"])), "Different direct models")
    controls = left["local_controls"] != right["local_controls"]
    shortcuts = left["local_fast_commands"] != right["local_fast_commands"]
    if shortcuts:
        _require(not controls and right["local_fast_commands"] and left["revision"] == right["revision"],
                 "Compare assisted controls first and shortcuts second at one revision")
    if controls:
        _require(right["local_controls"] and left["revision"] == right["revision"],
                 "Compare vision first and controls second at one revision")
        # Browser fixtures never expose UIA. Explicitly account for them in the output.
        retained = {k: r for k, r in baseline.items() if r["runtime"] == "private"}
    else:
        retained = baseline
    _require(retained.keys() == candidate.keys(), "Unpaired tasks or inputs")
    groups = defaultdict(list)
    for key in sorted(retained):
        a, b = retained[key], candidate[key]
        for field in ("size", "browser", "browser_version", "pcm_sha256"):
            _require(a.get(field) == b.get(field), "Mismatched frame, browser or speech sample")
        groups[a["app"], a["input"]].append((a, b))
    return {
        "comparison": "controls" if controls else "shortcuts" if shortcuts else "repeat",
        "revisions": [r["revision"] for r in (left, right)],
        "local_controls": [r["local_controls"] for r in (left, right)],
        "local_fast_commands": [r["local_fast_commands"] for r in (left, right)],
        "route": left["route"], "mode": "isolated",
        "excluded_browser_trials": len(baseline) - len(retained),
        "paired": len(retained),
        "groups": [
            {"app": app, "input": source, **_paired(pairs)}
            for (app, source), pairs in sorted(groups.items())
        ],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(*(json.loads(p.read_text("utf-8")) for p in (args.left, args.right)))
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        parser.error("Invalid or incomparable reports. Check the isolated run requirements.")
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
