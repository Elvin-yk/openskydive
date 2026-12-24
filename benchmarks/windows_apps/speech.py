"""Redacted recognition diagnostics. No application, model proposal, or automatic text correction."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from unicodedata import normalize

from benchmarks.flash_compare import _percentiles
from benchmarks.voice_replay import InvalidTranscript, RecognitionFailure, recognize, recognize_wav
from openskydive.client.control_state import StateRequest, state_request
from openskydive.client.dictation import Dictation, document_edit, incomplete_entry, parse_dictation, speech_handoff
from openskydive.client.scope import TaskScope

from . import Case


def _compact(text: str) -> str:
    """A secondary diagnostic only. Formatting can change the meaning of a filename or value."""
    return "".join(c for c in text.casefold() if c.isalnum())


def _binding(goal: StateRequest | None, op: str, draft: Dictation | None) -> tuple[str, str]:
    """Compare the requested operation and destination separately from the value."""
    if goal is not None:
        kind = "select" if goal.pattern == "SelectionItem" else ("check" if goal.desired else "uncheck")
        return kind, normalize("NFC", goal.name).casefold()
    if draft and draft.label:
        return "field", normalize("NFC", draft.label).casefold()
    if draft or op:
        return (draft.operation if draft else op), "notepad"
    return "unbound", ""


def _interpret(text: str) -> tuple[str, tuple[str, str], str]:
    scope = TaskScope().restrict(text)
    if scope.read_only:
        return "ordinary", ("read_only", ""), ""
    if incomplete_entry(text) or speech_handoff(text):
        return "ambiguous", ("handoff", ""), ""
    try:
        draft = parse_dictation(text)
    except ValueError:
        return "ambiguous", ("handoff", ""), ""
    op, literal = document_edit(text)
    return ("review" if draft and draft.review else "ordinary",
            _binding(state_request(text), op, draft), draft.text if draft else literal)


def agreement(case: Case, transcript: str) -> dict:
    """Inspect the public reference only after ASR returns. Never feed it to inference."""
    status = ("exact" if transcript == case.prompt else "formatting" if _compact(transcript) == _compact(case.prompt)
              else "different")
    kind, binding, value = _interpret(transcript)
    _, expected, literal = _interpret(case.prompt)
    return {
        "agreement": status, "dictation": kind, "binding": binding[0],
        "same_target": binding == expected if binding[1] and expected[1] else None,
        "literal_exact": value == literal if literal else None,
    }


def _row(case: Case, pcm: bytes) -> dict:
    return {"case": case.id, "app": case.app, "pcm_sha256": sha256(pcm).hexdigest(),
            "agreement": None, "dictation": None, "literal_exact": None, "failure": None,
            "binding": None, "same_target": None}


async def inspect_draft(case: Case, pcm: bytes, address: str, *, mode: str = "stream", language: str = "") -> dict:
    """A fresh renderer must show a single matching final without submitting it."""
    from benchmarks.hud_replay import draft_replay, hud

    async with hud(mode=mode, auto=False, draft_asr=address, voice_lang=language) as test:
        transcript, measured = await draft_replay(test, pcm)
        result = {**_row(case, pcm), "browser": test.browser}
    result.update(check_delivery(mode, measured))
    if not result["failure"]:
        result.update(agreement(case, transcript))
    return result


def check_delivery(mode: str, measured: dict) -> dict:
    """Only transport and draft evidence. No case, task text or reference answer."""
    result = {"failure": None}
    file = mode == "whisper"
    for key in ("replay_ms", "final_offset_ms", "finals", "pcm_matches", "draft_matches"):
        result[key] = measured[key]
    if file:
        for key in ("uploads", "uploaded_samples", "uploaded_sha256", "signal_matches", "request_ms"):
            result[key] = measured.get(key)
    else:
        result["flushed"] = measured["flushed"]
    if error := measured["error"]:
        errors = {"upload_count", "wav_format", "timing", "timeout"} if file else {"ambiguous_entry", "ambiguous_form"}
        result["failure"] = error if error in errors else "recognizer"
    elif not measured["signal_matches" if file else "pcm_matches"]:
        result["failure"] = "audio_mismatch"
    elif not file and not measured["flushed"]:
        result["failure"] = "flush"
    elif measured["finals"] != 1:
        result["failure"] = "final_count"
    elif not measured["draft_matches"]:
        result["failure"] = "draft"
    return result


async def inspect_audio(case: Case, pcm: bytes, address: str, *, mode: str = "stream", language: str = "") -> dict:
    if language and mode != "whisper":
        raise ValueError("Language hints require explicit file transcription")
    if mode not in ("stream", "whisper"):
        raise ValueError("Unsupported speech mode")
    timings = {}
    result = _row(case, pcm)
    try:
        if mode == "whisper":
            transcript = await recognize_wav(address, pcm, timings, language=language)
        else:
            transcript = await recognize(address, pcm, timings)
    except InvalidTranscript as exc:
        result.update(failure="final_count", finals=exc.count)
    except RecognitionFailure as exc:
        result.update(failure=exc.code)
    except Exception:
        # Transport exceptions can include local addresses or credentials.
        result.update(failure="recognizer")
    else:
        result.update(agreement(case, transcript), finals=1)
    for key in ("recognition_ms", "replay_ms"):
        if key in timings:
            result[key] = timings[key]
    return result


def summarize_speech(rows: list[dict]) -> dict:
    finals = [r for r in rows if r["agreement"] is not None]
    literals = [r for r in finals if r["literal_exact"] is not None]
    summary = {
        "attempts": len(rows), "single_final": len(finals),
        "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
        "agreement": dict(Counter(r["agreement"] for r in finals)),
        "dictation": dict(Counter(r["dictation"] for r in finals)),
        "literal": {"measured": len(literals), "exact": sum(r["literal_exact"] for r in literals)},
        "recognition_ms": _percentiles([r["recognition_ms"] for r in finals if "recognition_ms" in r]),
    }
    if rows and all("binding" in r for r in rows):
        comparable = [r for r in finals if r["same_target"] is not None]
        summary["binding"] = dict(Counter(r["binding"] for r in finals))
        summary["target"] = {"compared": len(comparable), "same": sum(r["same_target"] for r in comparable)}
    if rows and all("draft_matches" in r for r in rows):
        summary.pop("recognition_ms")
        summary.update(
            single_final=sum(r["finals"] == 1 for r in rows),
            pcm_matches=sum(r["pcm_matches"] for r in rows),
            accepted_drafts=len(finals),
            final_offset_ms=_percentiles([r["final_offset_ms"] for r in finals]),
        )
        if all("signal_matches" in r for r in rows):
            summary.update(
                single_upload=sum(r["uploads"] == 1 for r in rows),
                signal_matches=sum(r["signal_matches"] for r in rows),
                request_ms=_percentiles([r["request_ms"] for r in finals]),
            )
    return summary
