"""Redacted recognition diagnostics. No application, model proposal, or automatic text correction."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

from benchmarks.flash_compare import _percentiles
from benchmarks.voice_replay import InvalidTranscript, RecognitionFailure, recognize
from openskydive.client.dictation import parse_dictation
from openskydive.client.scope import TaskScope

from . import Case


def _compact(text: str) -> str:
    """A secondary diagnostic only. Formatting can change the meaning of a filename or value."""
    return "".join(c for c in text.casefold() if c.isalnum())


def agreement(case: Case, transcript: str) -> dict:
    """Inspect the public reference only after ASR returns. Never feed it to inference."""
    status = ("exact" if transcript == case.prompt else "formatting" if _compact(transcript) == _compact(case.prompt)
              else "different")
    expected = TaskScope().restrict(case.prompt)
    actual = TaskScope().restrict(transcript)
    try:
        draft = parse_dictation(transcript)
    except ValueError:
        return {"agreement": status, "dictation": "ambiguous", "literal_exact": False if expected.literal else None}
    value = draft.text if draft else actual.literal
    return {
        "agreement": status, "dictation": "review" if draft and draft.review else "ordinary",
        "literal_exact": value == expected.literal if expected.literal else None,
    }


def _row(case: Case, pcm: bytes) -> dict:
    return {"case": case.id, "app": case.app, "pcm_sha256": sha256(pcm).hexdigest(),
            "agreement": None, "dictation": None, "literal_exact": None, "failure": None}


async def inspect_draft(case: Case, pcm: bytes, address: str) -> dict:
    """A fresh renderer must show a single matching final without submitting it."""
    from benchmarks.hud_replay import draft_replay, hud

    async with hud(auto=False, draft_asr=address) as test:
        transcript, measured = await draft_replay(test, pcm)
        result = {**_row(case, pcm), "browser": test.browser}
    for key in ("replay_ms", "final_offset_ms", "finals", "pcm_matches", "draft_matches", "flushed"):
        result[key] = measured[key]
    if error := measured["error"]:
        result["failure"] = error if error in {"ambiguous_entry", "ambiguous_form"} else "recognizer"
    elif not measured["pcm_matches"]:
        result["failure"] = "audio_mismatch"
    elif not measured["flushed"]:
        result["failure"] = "flush"
    elif measured["finals"] != 1:
        result["failure"] = "final_count"
    elif not measured["draft_matches"]:
        result["failure"] = "draft"
    else:
        result.update(agreement(case, transcript))
    return result


async def inspect_audio(case: Case, pcm: bytes, address: str) -> dict:
    timings = {}
    result = _row(case, pcm)
    try:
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
    if rows and all("draft_matches" in r for r in rows):
        summary.pop("recognition_ms")
        summary.update(
            single_final=sum(r["finals"] == 1 for r in rows),
            pcm_matches=sum(r["pcm_matches"] for r in rows),
            accepted_drafts=len(finals),
            final_offset_ms=_percentiles([r["final_offset_ms"] for r in finals]),
        )
    return summary
