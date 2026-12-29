"""Only synthetic, opt-in fixtures. Independent checks must stay separate from all recorder signals."""

import asyncio
import json
import sys

import pytest

from benchmarks.evidence_review import main, reconcile
from controller_fixture import CLICK, DONE, Script, desktop
from time_limits import HANG_S
from openskydive.actions import Action
from openskydive.client.recorder import TrajectoryRecorder


def sample(tmp_path, session="synthetic-session", *, status="done", claim=True, revoked=False):
    recorder = TrajectoryRecorder(session, task="private task", mode="virtual", screen_size=(1280, 800),
                                  root=tmp_path, source="voice")
    recorder.save_frame(1, b"private 1")
    recorder.save_frame(2, b"private 2")
    evidence = recorder.evidence
    for rev in range(2):
        evidence.proposal(step=1, frame=rev + 1, revision=rev, planner="step",
                          action=Action("click", x=1, y=1), size=(1280, 800), original=None)
        evidence.receipt(1, {"type": "click", "x": 1000, "y": 0}, ok=True, cancelled=rev == 0)
        if rev == 0:
            evidence.event("model_completion", {}, step=1, revision=rev)
            evidence.corrected(1, "guidance")
        else:
            evidence.event("control_verification", {"status": "matched"}, step=1, revision=rev)
            if claim:
                evidence.event("model_completion", {}, step=1, revision=rev)
    if revoked:
        recorder.revoke()
    if status:
        recorder.finish(status)
    return recorder.root


def test_repeated_steps_keep_partial_effect_and_false_completions_independent(tmp_path):
    root = sample(tmp_path)
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    form = reconcile(root)
    assert "private" not in str(form) and "synthetic-session" not in str(form)
    assert form["attempts"] == [
        {"ordinal": 1, "step": 1, "revision": 0, "verification": "unknown"},
        {"ordinal": 2, "step": 1, "revision": 1, "verification": "unknown"},
    ]
    form.update(source="verifier", terminal="mismatch", failure="focus")
    form["attempts"][0]["verification"] = "matched"
    form["attempts"][1]["verification"] = "mismatch"
    output = reconcile(root, form)
    assert output["terminal"] == {
        "controller": "done", "independent": "mismatch", "client_failure": "unknown", "model_claim": True,
        "review_failure": "focus", "client_false_done": True, "model_false_done": True,
    }
    assert output["receipts"] == {"acknowledged": 1, "cancelled": 1}
    assert output["corrections"] == [{"after": 1, "revision": 1, "kind": "guidance"}]
    assert output["effects"] == {"matched": 1, "mismatch": 1}
    old, current = output["attempts"]
    assert old["client_failure"] == "execution" and old["attempted"] == old["proposed"] == "click"
    assert old["before_correction"] and not old["disagreement"] and old["proposal_changed"]
    assert not current["before_correction"] and current["disagreement"] and current["local"] == "matched"
    assert current["frames"] == "before_only"
    assert not any(v in str(output) for v in (form["binding"], "synthetic-session", "private", str(root)))
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}


def test_only_completion_from_the_last_revision_can_be_compared(tmp_path):
    root = sample(tmp_path, status="stopped", claim=False)
    form = reconcile(root)
    form.update(source="operator", terminal="mismatch")
    result = reconcile(root, form)
    assert not result["terminal"]["model_claim"]
    assert result["terminal"]["model_false_done"] is result["terminal"]["client_false_done"] is None
    assert result["effects"] == {"unknown": 2}


@pytest.mark.parametrize("fault", [
    "wrong_session", "revision", "stale_index", "omit", "duplicate", "reorder", "boolean", "unknown_source",
    "free_text", "invalid_label", "extra_field", "status", "revoked", "unfinished", "malformed", "geometry",
])
def test_stale_or_incomplete_joins_are_not_scored(tmp_path, fault):
    root = sample(tmp_path)
    form = reconcile(root)
    form.update(source="operator")
    if fault == "wrong_session":
        root = sample(tmp_path, "other-session")
    elif fault == "revision":
        form["revision"] += 1
    elif fault == "stale_index":
        _change(root, "evidence", lambda d: d["steps"][0].update(visual_change=True))
    elif fault == "omit":
        form["attempts"].pop()
    elif fault == "duplicate":
        form["attempts"][1] = form["attempts"][0]
    elif fault == "reorder":
        form["attempts"].reverse()
    elif fault == "boolean":
        form["attempts"][0]["step"] = True
    elif fault == "unknown_source":
        form["source"] = "unknown"
    elif fault == "free_text":
        form["failure"] = "private"
    elif fault == "invalid_label":
        form["attempts"][1]["verification"] = "success"
    elif fault == "extra_field":
        form["attempts"][0]["text"] = "private"
    elif fault == "status":
        _change(root, "meta", lambda d: d.update(status="error"))
    elif fault == "revoked":
        root, form = sample(tmp_path, "revoked-session", revoked=True), None
    elif fault == "unfinished":
        root, form = sample(tmp_path, "active-session", status=None), None
    elif fault == "malformed":
        (root / "meta.json").write_text('{"status":"revoked","status":"done"}', encoding="utf-8")
    elif fault == "geometry":
        _change(root, "evidence", lambda d: d["steps"][0]["proposal"].update(x=1001))
        form = None
    with pytest.raises(ValueError):
        reconcile(root, form)


def _change(root, name, change):
    path = root / (name + ".json")
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_live_recorder_with_no_independent_effect_does_not_gain_success_from_done(tmp_path, transport):
    async def scenario():
        async with desktop(transport, Script([CLICK], [DONE]), record_trajectory=True) as (engine, rt):
            engine._recordings_dir = tmp_path
            await asyncio.wait_for(engine.run_task("Inspect the private demo"), HANG_S)
    asyncio.run(scenario())
    [root] = tmp_path.iterdir()
    form = reconcile(root)
    form["source"] = "verifier"
    result = reconcile(root, form)
    assert result["terminal"]["controller"] == "done"
    assert result["terminal"]["independent"] == "unknown"
    assert result["terminal"]["client_false_done"] is None
    assert result["attempts"][0]["frames"] == "paired"
    assert result["effects"] == {"unknown": 1}
    for frame in (root / "frames").glob("*.jpg"):
        frame.write_bytes(b"")
    assert reconcile(root, form)["attempts"][0]["frames"] == "missing"


def test_command_returns_blank_form_or_bounded_report_and_hides_bad_paths(tmp_path, monkeypatch, capsys):
    root = sample(tmp_path)
    monkeypatch.setattr(sys, "argv", ["review", str(root)])
    main()
    form = json.loads(capsys.readouterr().out)
    assert form == reconcile(root)
    form.update(source="verifier")
    checks = tmp_path / "private-labels.json"
    checks.write_text(json.dumps(form), encoding="utf-8-sig")
    monkeypatch.setattr(sys, "argv", ["review", str(root), str(checks)])
    main()
    assert json.loads(capsys.readouterr().out) == reconcile(root, form)
    checks.write_text('{"token":"private"}', encoding="utf-8")
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "private" not in captured.err and str(root) not in captured.err
