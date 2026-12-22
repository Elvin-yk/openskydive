"""Shared provenance fields for response-level confidence supervision."""

from typing import Any, Mapping

OUTCOME_KEYS = ("target_success", "rollout_success", "verifier_success", "success")
SOURCE_KEYS = ("label_source", "confidence_source", "label_origin")
EXTRACTION_SCORE_KEYS = (
    "fit_score",
    "color_delta",
    "clip_conf",
    "clip_label",
    "shape_kind",
    "extraction_score",
    "extract_score",
)
DEFAULT_ALLOWED_LABEL_SOURCES = (
    "human_verified",
    "human_reviewed",
    "manual_verified",
    "verified_rollout",
    "rollout_verified",
    "closed_loop_verified",
    "verifier_verified",
    "human_audit_verified",
    "verified",
)


def usable_confidence_score(record: Mapping[str, Any]) -> bool:
    """Exclude proxy scores from both confidence-head and text targets."""
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    target = record.get("target") if isinstance(record.get("target"), Mapping) else {}
    containers = (record, target, meta)
    sources = {
        str(part[key]).strip().lower() for part in containers for key in SOURCE_KEYS if part.get(key)
    }
    if sources:
        return len(sources) == 1 and sources.issubset(DEFAULT_ALLOWED_LABEL_SOURCES)
    if meta.get("generated_chunk") or meta.get("source_video"):
        return False
    return not any(key in part for part in containers for key in EXTRACTION_SCORE_KEYS)
