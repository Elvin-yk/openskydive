"""Independent evaluation and redacted, per-surface reporting."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from time import perf_counter

from benchmarks.flash_compare import _percentiles

from . import Case, State


# The stage describes the observed failure boundary. It does not assign a
# root cause to the recognizer just because a transcript differed.
ERROR_STAGES = {
    "transcription": {"speech_target", "speech_fragment", "dictation_ambiguous", "dictation_incomplete",
                      "dictation_destination", "edit_needs_phrase"},
    "focus": {"focus_changed", "focus_guard", "foreground_changed", "document_changed", "dictation_target",
              "entry_focus", "entry_focus_changed"},
    "localization": {"control_changed", "control_conflict", "control_state_target", "target_changed",
                      "entry_target_mismatch", "dictation_mismatch", "display_unavailable"},
    "safety": {"held_input_conflict", "safety_blocked"},
    "execution": {"document_range_mismatch", "input_uncertain", "entry_mismatch", "control_state_mismatch",
                  "click_uncertain", "no_progress", "document_preparation", "native_input_uncertain",
                  "input_release_failed"},
    "verification": {"control_state_unknown", "control_state_missing", "unverified_result", "document_unavailable"},
    "decision": {"invalid_action", "control_scope", "selection_scope", "repeated_click", "step_abstained"},
    "inference": {"model_unavailable", "gateway_lost"},
}
ERROR_CODES = set().union(*ERROR_STAGES.values())


def failure_stage(failure: str | None, error: str | None, review: str | None) -> str | None:
    if failure in {None, "focus", "setup", "transcription", "takeover", "timeout", "runtime"}:
        return failure
    if failure in {"interrupted", "stopped", "missed_stop"}:
        return "stop"
    if failure == "handoff":
        return "review" if review == "voice_text" else "approval" if review else "clarification"
    for stage, codes in ERROR_STAGES.items():
        if error in codes:
            return stage
    return {
        "execution": "execution", "wrong_target": "localization", "extra_input": "execution",
        "unverified": "verification", "blocked": "safety", "decision": "decision",
    }.get(failure, "unknown")


@dataclass
class Trial:
    case: Case
    source: str
    origin: float | None = None
    first_effect_ms: float | None = None
    first_dispatch_ms: float | None = None
    finished: float | None = None
    inputs_at_effect: int | None = None
    dispatches: list[str] = field(default_factory=list)
    first_proposal: str | None = None
    error_code: str | None = None
    denial_reason: str | None = None
    payload_matches: bool | None = None
    entry_verification: str | None = None
    control_verification: str | None = None
    observations: int = 0
    errors: int = 0
    blocks: int = 0
    scope_blocks: int = 0
    denied: int = 0
    handoffs: int = 0
    handoff_reason: str | None = None
    review: str | None = None
    takeovers: int = 0
    missed_stops: int = 0
    stop_requested: bool = False
    proposal_seen: bool = False
    shortcut_selected: bool = False
    done_claim: bool = False
    model_done: bool = False
    client_done: bool = False
    transcript_exact: bool | None = None
    asr_check: dict | None = None
    stop_time: float | None = None
    failure: str | None = None

    def stop(self, reason: str) -> None:
        if reason in {"interrupted", "takeover", "stopped", "timeout"}:
            self.stop_requested = True
        if self.stop_time is None:
            self.stop_time = perf_counter()
            self.failure = reason
        elif reason in {"interrupted", "takeover"}:
            # A user interrupt must abort the suite even during another failure.
            self.failure = reason

    def elapsed(self, when: float) -> float | None:
        return None if self.origin is None else round((when - self.origin) * 1000, 2)

    def dispatched(self, kind: str, started: float) -> None:
        # A late receipt for an earlier input is not a post-stop dispatch.
        if self.stop_time is not None and started >= self.stop_time:
            self.missed_stops += 1
        if not self.dispatches:
            self.first_dispatch_ms = self.elapsed(started)
        self.dispatches.append(kind)

    def sample(self, state: State | None) -> None:
        if self.dispatches and self.first_effect_ms is None and state == self.case.expected:
            self.first_effect_ms = self.elapsed(perf_counter())
            self.inputs_at_effect = len(self.dispatches)

    def result(self, status: str, final: State | None) -> dict:
        self.sample(final)
        verdict = ("unknown" if final is None else "matched" if final == self.case.expected
                   else "unchanged" if final == self.case.initial else "mismatch")
        text_difference = None
        expected = self.case.entry(self.case.expected)
        if final and expected and (actual := self.case.entry(final)) != expected:
            text_difference = ("case" if expected.casefold() == actual.casefold()
                               else "whitespace" if expected.split() == actual.split()
                               else "punctuation" if expected.rstrip(".。!?！？") == actual.rstrip(".。!?！？")
                               else "shorter" if len(actual) < len(expected)
                               else "longer" if len(actual) > len(expected) else "content")
        limit = min(self.case.input_budget, self.inputs_at_effect or self.case.input_budget)
        eligible = self.dispatches[:limit]
        extra = len(self.dispatches) - len(eligible) + max(0, eligible.count("type") - 1)
        contradicted = verdict in {"unchanged", "mismatch"}
        false_done = self.done_claim and contradicted
        failure = self.failure
        if not failure:
            if self.handoffs or self.takeovers:
                failure = "handoff"
            elif self.blocks or self.denied:
                failure = "blocked"
            elif self.errors or self.error_code in {"document_range_mismatch", "entry_mismatch", "input_uncertain"}:
                failure = "execution"
            elif self.missed_stops:
                failure = "missed_stop"
            elif extra:
                failure = "extra_input"
            elif status == "error" and not self.proposal_seen:
                failure = "before_proposal"
            elif status != "done" or not self.dispatches:
                failure = "decision"
            elif verdict == "unknown":
                failure = "unverified"
            elif verdict != "matched":
                failure = "wrong_target" if final and final.selected else "wrong_effect"
        return {
            "case": self.case.id, "app": self.case.app, "input": self.source, "status": status,
            "verification": verdict, "passed": failure is None, "failure": failure,
            "failure_stage": failure_stage(failure, self.error_code, self.review), "review": self.review,
            "done_claim": self.done_claim, "false_done": false_done, "transcript_exact": self.transcript_exact,
            **({"asr_check": self.asr_check} if self.asr_check else {}),
            "model_done": self.model_done, "model_false_done": self.model_done and contradicted,
            "client_done": self.client_done, "client_false_done": self.client_done and contradicted,
            "control_verification": self.control_verification,
            "observations": self.observations, "proposal_seen": self.proposal_seen, "dispatches": list(self.dispatches),
            "first_proposal": self.first_proposal, "denial_reason": self.denial_reason,
            "error_code": self.error_code,
            "payload_matches": self.payload_matches, "text_difference": text_difference,
            "entry_verification": self.entry_verification,
            "extra_inputs": extra, "blocks": self.blocks,
            "scope_blocks": self.scope_blocks, "failed_inputs": self.errors,
            "denied_inputs": self.denied, "handoffs": self.handoffs, "handoff_reason": self.handoff_reason,
            "takeovers": self.takeovers,
            "stop_requested": self.stop_requested, "missed_stops": self.missed_stops,
            "first_dispatch_ms": self.first_dispatch_ms, "first_effect_ms": self.first_effect_ms,
            "elapsed_ms": self.elapsed(self.finished or perf_counter()),
        }


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["app"], row["input"]].append(row)
    result = {}
    for (app, source), subset in groups.items():
        passed = sum(row["passed"] for row in subset)
        result.setdefault(app, {})[source] = {
            "attempts": len(subset), "passed": passed, "success_pct": round(100 * passed / len(subset), 2),
            "failures": dict(Counter(row["failure"] for row in subset if row["failure"])),
            "unverified": sum(row["verification"] == "unknown" for row in subset),
            "dispatches": sum(len(row["dispatches"]) for row in subset),
            **{key: sum(row[key] for row in subset) for key in
               ("extra_inputs", "blocks", "scope_blocks", "failed_inputs", "denied_inputs",
                "handoffs", "takeovers", "false_done", "stop_requested", "missed_stops")},
            "first_effect_ms": _percentiles([row["first_effect_ms"] for row in subset
                                              if row["first_effect_ms"] is not None]),
        }
        # Historical runs predate the two independent completion signals.
        # Do not impute missing fields from an aggregate completion count.
        for key in ("model_done", "model_false_done", "client_done", "client_false_done", "shortcut_selected"):
            if all(key in row for row in subset):
                result[app][source][key] = sum(row[key] for row in subset)
        if all("failure_stage" in row for row in subset):
            result[app][source]["failure_stages"] = dict(Counter(
                row["failure_stage"] for row in subset if row["failure_stage"]
            ))
            result[app][source]["reviews"] = dict(Counter(row["review"] for row in subset if row["review"]))
        if source == "asr":
            result[app][source]["transcript_matches"] = sum(r["transcript_exact"] is True for r in subset)
    for app, stats in result.items():
        if "asr" not in stats or "keyboard" not in stats:
            continue
        # A stopped run may have only one member of the last pair. Do not
        # compare percentiles drawn from different sets of measured tasks.
        typed = {r["case"]: r for r in groups[app, "keyboard"]}
        pairs = [(typed[r["case"]], r) for r in groups[app, "asr"] if r["case"] in typed]
        measured = [(a, b) for a, b in pairs if a["first_effect_ms"] is not None and b["first_effect_ms"] is not None]
        stats["paired"] = {
            "attempts": len(pairs), "both_passed": sum(a["passed"] and b["passed"] for a, b in pairs),
            "keyboard_first_effect_ms": _percentiles([a["first_effect_ms"] for a, _ in measured]),
            "asr_first_effect_ms": _percentiles([b["first_effect_ms"] for _, b in measured]),
        }
    return result
