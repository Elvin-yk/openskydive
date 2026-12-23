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
    "ocr_score",
    "ocr_conf",
    "ocr_confidence",
    "ocr_hit",
    "teacher_score",
    "teacher_confidence",
    "model_score",
    "model_confidence",
    "vlm_score",
    "vlm_confidence",
    "reward_model_score",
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


def has_negative_outcome(record: Mapping[str, Any]) -> bool:
    """Keep explicit failures out of positive demonstration imports."""
    parts = (record, record.get("meta"), record.get("target"), record.get("review"))
    return any(part.get(key) is False for part in parts
               if isinstance(part, Mapping) for key in (*OUTCOME_KEYS, "is_positive"))


def has_review_blocker(record: Mapping[str, Any]) -> bool:
    """Explicit exclusions win over any positive marker in another container."""
    for part in (record, record.get("meta"), record.get("target"), record.get("review")):
        if not isinstance(part, Mapping):
            continue
        if any(part.get(k) is True for k in ("not_approved", "pending_review", "rejected", "quarantined")):
            return True
        if part.get("approved") is False or part.get("formal_corpus") is False:
            return True
        for key in ("status", "review_status", "decision"):
            status = str(part.get(key) or "").lower().strip().replace("-", "_").replace(" ", "_")
            if status.startswith(("pending", "reject", "quarantin", "unreviewed", "not_approved", "needs_review")):
                return True
    return False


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
