"""Exercise offline matching with generated control and speech receipts."""

import copy
import hashlib
import json
from dataclasses import asdict

import pytest

from benchmarks.windows_apps import CASES
from benchmarks.windows_apps.compare import compare, main
from benchmarks.windows_apps.score import Trial, summarize


def _run(local=False):
    cases = [CASES[0], CASES[4], CASES[5]]
    if not local:
        cases.append(CASES[7])
    rows = []
    for i, case in enumerate(cases):
        for source in ("keyboard", "asr"):
            trial = Trial(case, source, origin=1.0)
            ok = i != 1 if local else i != 2
            if ok:
                trial.dispatched("type" if not i else "click", 1.1)
                trial.first_effect_ms = 500 + i - 30 * int(local)
                trial.finished = 2
                trial.client_done = trial.done_claim = True
            else:
                trial.handoffs = 1
            row = trial.result("done" if ok else "stopped", case.expected if ok else case.initial)
            if source == "asr":
                row["pcm_sha256"] = hashlib.sha256(case.id.encode()).hexdigest()
            row.update(local_controls=local, size=[768, 416])
            if case.app == "browser":
                row.update(runtime="browser", browser="msedge", browser_version="134")
            else:
                row.update(runtime="private", app="private_list" if i else "private_richedit")
            rows.append(row)
    return {
        "mode": "isolated", "route": "step", "policy": "balanced", "max_steps": 6, "local_fast_commands": False,
        "vision_only": not local, "local_controls": local, "os": ["Windows", "10"], "python": "3.12",
        "revision": "a" * 40, "dirty": False, "planned": len(rows), "trials": rows, "summary": summarize(rows),
        "cases_sha256": hashlib.sha256(json.dumps([asdict(c) for c in cases], sort_keys=True).encode()).hexdigest(),
    }


def test_controls_pairs_by_identity_and_keeps_loss_and_gain_separate():
    left, right = _run(), _run(True)
    right["trials"].reverse()
    right["summary"] = summarize(right["trials"])
    result = compare(left, right)
    assert result["comparison"] == "controls" and result["paired"] == 6 and result["excluded_browser_trials"] == 2
    assert len(result["groups"]) == 4
    for group in result["groups"]:
        if group["app"] == "private_list":
            assert group["left_only"] == [CASES[4].id]
            assert group["right_only"] == [CASES[5].id]
            assert group["both_first_effect_ms"]["left"] == {"n": 0, "p50": None, "p95": None}
        else:
            assert group["both"] == 1 and group["both_first_effect_ms"]["right_minus_left"]["p95"] == -30


def test_repeat_allows_new_revision_and_retains_browser(tmp_path, capsys):
    left = _run()
    right = copy.deepcopy(left)
    right["revision"] = "b" * 40
    paths = [tmp_path / filename for filename in ("a.json", "b.json")]
    for path, data in zip(paths, (left, right)):
        data["trials"][0]["unrecognized_field"] = "private value"
        path.write_text(json.dumps(data), encoding="utf-8")
    main([str(p) for p in paths])
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result["paired"] == 8 and result["excluded_browser_trials"] == 0
    assert "private value" not in output and "pcm_sha256" not in output
    right["trials"][-1]["browser_version"] = "135"
    with pytest.raises(ValueError):
        compare(left, right)


@pytest.mark.parametrize("key,value", [
    ("dirty", True), ("mode", "live"), ("in_progress", {}), ("aborted", True), ("local_fast_commands", True),
    ("vision_only", True), ("policy", "permissive"), ("revision", "b" * 40), ("python", "3.13"), ("planned", 4),
    ("cases_sha256", "2" * 64), ("summary", {}), ("max_steps", 5), ("route", "direct"),
])
def test_comparison_refuses_different_setup(key, value):
    right = _run(True)
    right[key] = value
    with pytest.raises(ValueError):
        compare(_run(), right)


@pytest.mark.parametrize("key,value", [
    ("case", CASES[4].id), ("input", "keyboard"), ("app", "notepad"), ("runtime", "real"),
    ("pcm_sha256", "f" * 64), ("local_controls", False), ("size", [800, 600]), ("verification", "unchanged"),
    ("extra_inputs", 1), ("false_done", True), ("status", "error"), ("handoffs", True),
    ("first_effect_ms", -1), ("first_effect_ms", None), ("first_effect_ms", float("inf")),
    ("dispatches", []), ("dispatches", ["type", "type", "type"]),
])
def test_comparison_refuses_inconsistent_rows_even_with_updated_totals(key, value):
    right = _run(True)
    right["trials"][1][key] = value
    right["summary"] = summarize(right["trials"])
    with pytest.raises(ValueError):
        compare(_run(), right)


def test_no_partial_overlap():
    left, right = _run(), _run(True)
    with pytest.raises(ValueError):
        compare(right, left)
    with pytest.raises(ValueError):
        compare(left, {**right, "trials": right["trials"][:-1], "planned": 5})


def test_same_audio_does_not_assume_the_same_recognition():
    left, right = _run(), _run(True)
    right["trials"][1]["asr_check"] = {"literal_exact": False}
    changes = [c for group in compare(left, right)["groups"] for c in group.get("asr_diagnostic_changes", ())]
    assert changes == [CASES[0].id]


def test_compare_direct_requires_the_same_model():
    left, right = _run(), _run(True)
    for side in (left, right):
        side.update(route="direct", direct_model_sha256="a" * 64)
    assert compare(left, right)["route"] == "direct"
    right["direct_model_sha256"] = "b" * 64
    with pytest.raises(ValueError):
        compare(left, right)
