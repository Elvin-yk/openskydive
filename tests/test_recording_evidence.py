"""Prove that recorded action receipts, readbacks and outcomes stay separate."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from openskydive.actions import Action
from openskydive.backends.base import ActionResult
from openskydive.client.evidence import ActionEvidence, EVIDENCE_SCHEMA
from openskydive.protocol.actions_v3 import ACTIONS_SCHEMA_VERSION, COORDINATE_SPACE, action_pixel_to_v3
from openskydive.ui_elements import Control, ControlSnapshot

from controller_fixture import CLICK, DONE, Script, assisted, desktop


def read_report(root):
    [meta_file] = root.glob("*/meta.json")
    meta = json.loads(meta_file.read_text("utf-8"))
    assert meta["evidence"] == "evidence.json"
    report = json.loads((meta_file.parent / "evidence.json").read_text("utf-8"))
    assert report["schema"] == EVIDENCE_SCHEMA
    assert report["action_schema"] == meta["action_schema"] == ACTIONS_SCHEMA_VERSION
    assert report["coordinate_space"] == meta["coordinate_space"] == COORDINATE_SPACE
    assert report["terminal"]["verification"] == "unknown"
    assert report["terminal"]["status"] == meta["status"]
    text = json.dumps(report, ensure_ascii=False)
    for secret in [meta["task"], meta["session_id"], "Notes", "Reported by model", "private", "秘密"]:
        assert secret not in text
    for row in report["steps"]:
        for name in ("before_frame", "after_frame"):
            if row[name] is not None:
                assert (meta_file.parent / f"frames/frame_{row[name]:05d}.jpg").is_file()
    return report


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("receipt", ["acknowledged", "failed", "cancelled"])
def test_link_only_later_recorded_observations(tmp_path, transport, receipt):
    async def scenario():
        plan = Script([CLICK], [DONE])
        async with desktop(transport, plan, record_trajectory=True, policy="permissive") as (engine, rt):
            engine._recordings_dir = tmp_path
            rt.execute.return_value = ActionResult(receipt == "acknowledged", "private failure", cancelled=receipt == "cancelled")
            await asyncio.wait_for(engine.run_task("Inspect the private demo"), 4)
            report = read_report(tmp_path)
            first = report["steps"][0]
            assert first["planner"] == ("direct" if transport == "direct" else "step")
            assert first["receipt"] == receipt and first["before_frame"] is not None
            assert first["attempted"] == first["selected"] == first["proposal"]
            assert first["verification"] == first["effect"] == "unknown"
            assert not first["model_completion"]
            rt.execute.assert_awaited_once()
            if receipt == "acknowledged":
                first, second = report["steps"]
                assert first["before_frame"] < first["after_frame"] == second["before_frame"]
                assert second["model_completion"] and second["proposal"] == {"type": "done"}
                assert second["receipt"] is second["attempted"] is second["after_frame"] is None
            else:
                assert first["after_frame"] is None and first["failure"] == "execution"

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("effect", ["already", "toggled", "control_unchanged", "unknown"])
def test_control_readback_and_retargeting_keep_original_proposal(tmp_path, transport, effect):
    async def scenario():
        async with desktop(transport, Script([CLICK]), record_trajectory=True) as (engine, rt):
            engine._recordings_dir = tmp_path
            controls = assisted(engine, rt, native=True)
            item = Control((123, 9), "CheckBox", "Notes", (80, 90, 152, 124), True, "Toggle", int(effect == "already"))
            controls.observe.return_value = ControlSnapshot((123, 12), rt.size, (item,))
            controls.read_effect = AsyncMock(return_value=effect)
            result = await asyncio.wait_for(engine.run_task("Check the Notes box.", source="voice"), 4)
            report = read_report(tmp_path)
            assert report["source"] == "voice"
            [row] = report["steps"]
            assert not row["model_completion"] and row["after_frame"] is None
            assert row["check"] == "control" and row["verification"] == result["control_verification"]
            assert row["proposal"]["type"] == "click"
            if effect == "already":
                controls.activate.assert_not_awaited()
                assert row["receipt"] is row["attempted"] is None and row["verification"] == "matched"
            else:
                controls.activate.assert_awaited_once()
                assert row["receipt"] == "acknowledged" and row["attempted"] == row["selected"]
                assert row["proposal"] != row["attempted"]
                center = action_pixel_to_v3(Action("click", x=item.center[0], y=item.center[1]), *rt.size)
                assert row["attempted"] == {k: center[k] for k in ("x", "y", "type")}
                assert row["effect"] == effect
                if effect != "toggled":
                    assert row["verification"] != "matched" and report["terminal"]["failure"] == "execution"
                else:
                    assert row["verification"] == "matched"

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_read_only_projection_and_guide_never_create_input_evidence(tmp_path, transport):
    async def scenario():
        async with desktop(transport, Script([CLICK], [DONE]), record_trajectory=True, policy="guide") as (engine, rt):
            engine._recordings_dir = tmp_path
            await asyncio.wait_for(engine.run_task("Where is Notes? Point only, do not click."), 4)
            row = read_report(tmp_path)["steps"][0]
            assert row["proposal"]["type"] == "click" and row["selected"]["type"] == "annotate"
            assert row["attempted"] is row["receipt"] is None

    asyncio.run(scenario())


@pytest.mark.parametrize("code", ["speech_fragment", "speech_target", "dictation_destination"])
def test_spoken_handoff_before_first_observation_has_no_proposal_or_transcript(code):
    evidence = ActionEvidence("voice")
    evidence.event("error", {"code": code, "message": "private target"}, step=0, revision=0)
    report = evidence.report("stopped")
    assert report["terminal"]["failure"] == "transcription"
    assert not report["steps"] and "private" not in json.dumps(report)


def test_corrections_cancel_frame_pairing_and_all_fields_are_allowlisted():
    evidence = ActionEvidence("private")
    for revision, frame in enumerate((5, 12)):
        evidence.proposal(step=revision + 1, revision=revision, frame=frame, planner="private",
                          action=Action("click", x=99, y=99), size=(100, 100), original=None)
        if not revision:
            evidence.receipt(1, {"type": "drag", "x": 0, "y": 1000, "to_x": 2000, "to_y": False,
                                 "label": "private"}, ok=True, cancelled=False)
            evidence.corrected(1, "guidance")
            evidence.observed(12, 1)
    evidence.event("error", {"code": "entry_mismatch", "revision": 0}, step=2, revision=1)
    evidence.event("action", {"norm_action": {"type": "type", "text": "private", "x": 2},
                              "focus_blocked": True}, step=2, revision=1)
    evidence.event("confirm_result", {"approved": "private", "request_id": "private"}, step=2, revision=1)
    evidence.event("ui_settle", {"screen_changed": True}, step=2, revision=1)
    result = evidence.report("private")
    assert "private" not in json.dumps(result)
    assert result["terminal"] == {"status": "unknown", "verification": "unknown", "failure": "unknown"}
    assert result["corrections"] == [{"revision": 1, "kind": "guidance", "after": 1}]
    first, last = result["steps"]
    assert first["proposal"] == {"type": "click", "x": 1000, "y": 1000}
    assert first["attempted"] == {"type": "drag", "x": 0, "y": 1000}
    assert first["after_frame"] is None and last["selected"] == {"type": "type"}
    assert last["failure"] == "focus" and last["approval"] == "denied"
    assert last["visual_change"] and last["verification"] == "unknown"


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_local_key_never_attaches_a_frame_or_keystroke_to_evidence(tmp_path, transport):
    async def scenario():
        async with desktop(transport, Script(), record_trajectory=True) as (engine, rt):
            engine._recordings_dir = tmp_path
            engine.settings.local_fast_commands = True
            await asyncio.wait_for(engine.run_task("press up"), 4)
            rt.execute.assert_awaited_once()
            row, end = read_report(tmp_path)["steps"]
            assert end["proposal"] == {"type": "done"} and not end["model_completion"]
            assert end["attempted"] is end["receipt"] is None
            assert row["planner"] == "l0" and row["attempted"] == {"type": "key"}
            assert row["before_frame"] is row["after_frame"] is None
            assert not list(tmp_path.rglob("*.jpg"))

    asyncio.run(scenario())


def test_index_failure_leaves_a_closed_legacy_record(tmp_path, monkeypatch):
    from openskydive.client.recorder import TrajectoryRecorder

    def fail(*_args):
        raise OSError("fixture")

    monkeypatch.setattr("openskydive.client.recorder.write_private_file", fail)
    recorder = TrajectoryRecorder("test", task="private", mode="virtual", screen_size=(100, 100), root=tmp_path)
    with pytest.raises(OSError):
        recorder.finish("stopped")
    meta = json.loads(recorder.meta_path.read_text("utf-8"))
    assert meta["status"] == "stopped" and "evidence" not in meta
    assert recorder.save_frame(2, b"private") is None


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("decline", [True, False])
def test_client_stop_reason_is_attached_without_inventing_an_input(tmp_path, transport, decline):
    async def scenario():
        proposal = CLICK if decline else {"type": "type", "text": "rm -rf /"}
        plan = Script([proposal], [DONE])
        async with desktop(transport, plan, record_trajectory=True, policy="strict") as (engine, rt):
            engine._recordings_dir = tmp_path

            async def answer(event):
                if event["type"] == "confirm_request":
                    assert decline
                    assert engine.resolve_confirmation(False, event["data"]["request_id"])

            engine.broadcaster = answer
            result = await asyncio.wait_for(engine.run_task("Inspect the private demo"), 5)
            assert result["status"] == "stopped"
            rt.execute.assert_not_awaited()
            report = read_report(tmp_path)
            row, = report["steps"]
            stage = "confirmation" if decline else "safety"
            assert row["receipt"] is row["attempted"] is None and row["failure"] == stage
            assert report["terminal"] == {"status": "stopped", "verification": "unknown", "failure": stage}
    asyncio.run(scenario())


@pytest.mark.parametrize("code,stage", [
    ("held_input_conflict", "safety"), ("display_unavailable", "target"), ("control_state_target", "target"),
    ("input_release_failed", "execution"), ("selection_scope", "decision"), ("entry_focus_changed", "focus"),
])
def test_new_handoffs_are_bounded_and_cannot_cross_a_revision(code, stage):
    evidence = ActionEvidence("text")
    evidence.event("error", {"code": code}, step=0, revision=0)
    assert evidence.report("error")["terminal"]["failure"] == stage
    evidence.corrected(1, "guidance")
    evidence.event("session_end", {"status": "stopped", "stop_reason": "action_declined", "revision": 0},
                   step=0, revision=1)
    assert evidence.report("stopped")["terminal"]["failure"] == "unknown"
