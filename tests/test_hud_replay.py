"""Check the published replay without starting a browser or collecting audio."""

import json
import math
from pathlib import Path

from benchmarks.hud_replay import summary


def test_stop_record_covers_both_transports_and_all_interruption_points():
    path = Path(__file__).parents[1] / "benchmarks" / "2026-12-22-hud-stop.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["level"] == "E0" and not report["dirty"]
    assert report["model"] == report["recognizer"] == "scripted"
    assert report["runtime"] == "virtual" and not report["physical_microphone"]
    assert report["block_samples"] * report["detection_blocks"] / report["sample_rate"] == 0.128
    groups = report["groups"]
    assert len(groups) == 6
    assert {(g["mode"], g["transport"], g["phase"]) for g in groups} == {
        (mode, route, phase)
        for mode in ("stream", "whisper")
        for route, phase in (("direct", "review"), ("direct", "inference"), ("gateway", "inference"))
    }
    for group in groups:
        trials = group["trials"]
        assert len(trials) == 20
        assert summary(trials) == group["summary"]
        for row in trials:
            assert row["late_proposals"] == int(group["phase"] == "inference")
            assert 0 <= row["send_to_ack_ms"] <= row["callback_to_ack_ms"] < math.inf
    rows = [r for g in groups for r in g["trials"]]
    result = summary(rows)
    assert result["interrupts"] == 120 and result["late_proposals"] == 80
    for metric in ("send_to_ack_ms", "callback_to_ack_ms"):
        ordered = sorted(t[metric] for t in rows)
        assert result[metric] == {"n": 120, "p50": ordered[59], "p95": ordered[113]}


def test_active_stop_record_includes_page_evidence_for_every_interruption():
    path = Path(__file__).parents[1] / "benchmarks" / "2026-12-23-hud-active.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["level"] == "E0" and not report["dirty"]
    assert report["model"] == report["recognizer"] == "scripted"
    assert report["runtime"] == "browser" and not report["physical_microphone"]
    assert report["block_samples"] * report["detection_blocks"] / report["sample_rate"] == 0.128
    events = {
        "typing": ["input:A"],
        "hold": ["down:Control", "down:a", "up:a", "up:Control"],
    }
    groups = report["groups"]
    assert len(groups) == 8
    assert {(g["mode"], g["transport"], g["phase"]) for g in groups} == {
        (mode, route, phase)
        for mode in ("stream", "whisper")
        for route in ("direct", "gateway")
        for phase in events
    }
    rows = []
    for group in groups:
        trials = group["trials"]
        assert group["browser"] and len(trials) == 20
        assert summary(trials) == group["summary"]
        for row in trials:
            assert row["page_events"] == events[group["phase"]]
            assert row["extra_input"] == 0 and row["missed_stop"] is False
            assert 0 <= row["send_to_ack_ms"] <= row["callback_to_ack_ms"] < math.inf
        rows.extend(trials)
    assert summary(rows) == {
        "interrupts": 160, "late_proposals": 0,
        "callback_to_ack_ms": {"n": 160, "p50": 26, "p95": 37.2},
        "send_to_ack_ms": {"n": 160, "p50": 25.9, "p95": 37.1},
    }
