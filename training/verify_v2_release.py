#!/usr/bin/env python3
"""Independent CPU-only release admission verifier for OpenSkydive v2 data.

This module does not train, download, upload, or mutate existing datasets.  It
validates a prepared release package and writes a hashed manifest only when all
formal gates pass.  Mock integration runs are always marked non-deliverable and
can never write a formal manifest.

Canonical compliant input layout (all paths may be absolute or relative; data
filenames are relative to ``package_dir`` and evidence/frozen-eval paths are
relative to the spec file directory)::

    release_spec.json
    train.jsonl
    rlcd_pairs.jsonl
    eval.jsonl
    mix_report.json
    isolation_report.json
    evidence/license.md
    evidence/private-use.md
    evidence/row-review.md
    evidence/reviewed_rows.jsonl
    frozen_eval.jsonl

``release_spec.json`` fields (schema ``openskydive.v2_release_spec.v1``)::

    {
      "schema": "openskydive.v2_release_spec.v1",
      "release_id": "name",
      "package_dir": ".",
      "train_file": "train.jsonl",
      "rlcd_file": "rlcd_pairs.jsonl",
      "eval_file": "eval.jsonl",
      "mix_report": "mix_report.json",
      "isolation_report": "isolation_report.json",
      "allowed_image_roots": ["images", "captures"],
      "sources": [{
        "id": "source_id",
        "match": {"source_dataset": ["source_id"]},
        "status": "approved",
        "synthetic": false,
        "provenance_kind": "public_dataset",
        "source_url": "https://...",
        "license": "MIT",
        "license_evidence_file": "evidence/license.md",
        "license_evidence_sha256": "<sha256>",
        "private_training_use": {
          "approved": true,
          "scope": ["private_training_use"],
          "method": "human_legal_review",
          "reviewer": "human reviewer",
          "reviewed_at": "2026-12-22",
          "evidence_file": "evidence/private-use.md",
          "evidence_sha256": "<sha256>"
        }
      }],
      "row_review": {
        "method": "line_by_line_human_review",
        "reviewer": "human reviewer",
        "reviewed_at": "2026-12-22",
        "evidence_file": "evidence/row-review.md",
        "evidence_sha256": "<sha256>",
        "manifest_file": "evidence/reviewed_rows.jsonl",
        "manifest_sha256": "<sha256>",
        "train_sha256": "<optional but recommended sha256 of train.jsonl>"
      },
      "frozen_evals": [{
        "id": "frozen_eval_name",
        "path": "frozen_eval.jsonl",
        "sha256": "<sha256>",
        "rows": 1,
        "image_hashes_sha256": "<optional sha256 of row-order image hash list>"
      }],
      "policy": {
        "min_single_rows": 1,
        "min_three_action_rows": 1,
        "max_repeated_row_share": 0.25,
        "max_duplicate_input_share": 0.25,
        "max_conflicting_inputs": 0,
        "min_confidence_coverage": 1.0,
        "require_label_source": true,
        "require_rlcd": true,
        "min_rlcd_pairs": 1,
        "allowed_label_sources": ["human_verified"],
        "required_domains": null,
        "allow_missing_target_domains": []
      }
    }

Each non-empty line in ``evidence/reviewed_rows.jsonl`` must contain::

    {"id": "<train row id>", "source_id": "<source id>",
     "image_sha256": "<actual image sha256>",
     "prev_image_sha256": null, "decision": "approved",
     "row_sha256": "<canonical row sha256, recommended>"}

For controlled batch admission, ``row_review.method`` may instead be
``batch_sampled_operator_review``.  In that mode every manifest entry must
carry matching per-row ``row_sha256`` and ``image_sha256`` bindings, the spec
must bind ``operator_audit_file``/``operator_audit_sha256`` plus
``sample_review_file``/``sample_review_sha256`` (or inline ``sample_review``),
and sample sign-off records must cover every enabled source, meet the
configured ``sample_pass_rate_threshold`` (default 0.95), and be human
sign-offs rather than OCR/extraction/model scores.  The strict line-by-line
mode remains unchanged.  S2 rows may omit response confidence only when
``policy.allow_unlabeled_confidence_for_s2`` is true and
``min_confidence_coverage`` is 0.0; non-null values still need a valid 0..100
scalar and approved source.

The row review manifest must bind the train file either by the global
``train_sha256`` or by per-row canonical ``row_sha256`` (recommended both).
Canonical JSON hashing uses UTF-8, sorted keys, and compact separators
(``json.dumps(obj, ensure_ascii=False, sort_keys=True,
separators=(",", ":"))``).  ``image_hashes_sha256`` is the SHA-256 of compact
JSON of the row-order list of resolved image hashes (including prev images).

A passing formal verification writes ``release_manifest.json`` containing
SHA-256 bindings for the train/RLCD/eval/report files, evidence files, frozen
eval files, and every referenced image.  ``--verify-manifest`` recomputes those
bindings to detect post-audit replacement.  Never commit spec/evidence/data or
generated manifests containing local paths.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.protocol.actions_v3 import validate_v3_action
from openskydive.compact_v2 import parse_compact_plans_v2
from training.v2_labels import DEFAULT_ALLOWED_LABEL_SOURCES, EXTRACTION_SCORE_KEYS, SOURCE_KEYS, has_review_blocker
from training.check_eval_isolation import (
    audit_isolation,
    intermediate_refs,
    load_dataset,
    normalize_task_text,
    resolve_image_path,
    resolve_row_images,
    row_image_refs,
)

SCHEMA_SPEC = "openskydive.v2_release_spec.v1"
SCHEMA_REPORT = "openskydive.v2_release_verification.v1"
SCHEMA_MANIFEST = "openskydive.v2_release_manifest.v1"
SCHEMA_REVIEW = "openskydive.v2_row_review.v1"

PROTOCOL = "openskydive.model_output.v2"
ACTION_SCHEMA = "openskydive.actions.v3"
COORD_SPACE = "norm1000"

ALLOWED_DOMAINS = (
    "grounding",
    "multistep_gui",
    "drawing_ink",
    "vector_annotation",
    "game_action",
)

REPLAY_QA_SCHEMA_VIEW = "openskydive.replay_qa.v1"
GENERAL_QA_RECORD_TYPE = "general_qa"
REPLAY_ALLOWED_LICENSES = ("CC-BY-4.0", "MIT", "Apache-2.0", "CC0-1.0")
_REPLAY_LICENSE_LOOKUP = {item.lower(): item for item in REPLAY_ALLOWED_LICENSES}
REPLAY_FORBIDDEN_ACTION_KEYS = (
    "target",
    "actions",
    "action",
    "compact_v2",
    "action_tokens",
    "target_actions",
    "target_structured",
)

APPROVED_STATUSES = {"approved", "release_ready", "verified", "cleared"}
ALLOWED_PROVENANCE_KINDS = {
    "public_dataset",
    "licensed_video",
    "human_capture",
    "first_party_capture",
    "human_demonstration",
    "screen_recording",
}
ALLOWED_HUMAN_METHODS = {
    "human_legal_review",
    "manual_human_review",
    "human_review",
    "legal_review",
    "manual_review",
    "human_audit",
}
ALLOWED_LINE_BY_LINE_ROW_REVIEW_METHODS = {
    "line_by_line_human_review",
    "manual_line_by_line",
    "human_line_by_line",
    "line_by_line_review",
}
BATCH_SAMPLED_ROW_REVIEW_METHOD = "batch_sampled_operator_review"
ALLOWED_BATCH_ROW_REVIEW_METHODS = {BATCH_SAMPLED_ROW_REVIEW_METHOD}
ALLOWED_ROW_REVIEW_METHODS = (
    ALLOWED_LINE_BY_LINE_ROW_REVIEW_METHODS | ALLOWED_BATCH_ROW_REVIEW_METHODS
)
ALLOWED_PRIVATE_USE_SCOPES = {"private_training_use", "private_research_training"}
BATCH_ONLY_LABEL_SOURCES = {"operator_verified_source_log", "grounding_bbox_verified"}
ALLOWED_SAMPLE_REVIEW_METHODS = {
    "human_sample_review",
    "human_batch_sample_review",
    "human_batch_review",
    "human_visual_review",
    "manual_sample_review",
    "manual_visual_review",
    "batch_sampled_human_review",
    "human_review",
    "human_reviewed",
    "manual_review",
}
DEFAULT_SAMPLE_PASS_RATE_THRESHOLD = 0.95
AUTOMATED_SUCCESS_TOKENS = (
    "ocr",
    "extract",
    "extraction",
    "heuristic",
    "model",
    "teacher",
    "clip",
    "vlm",
    "llm",
    "reward_model",
)
BANNED_LICENSE_VALUES = {
    "",
    "not-declared",
    "not_declared",
    "unknown",
    "none",
    "n/a",
    "na",
    "unverified",
    "pending",
    "quarantine",
    "tbd",
}
BANNED_SOURCE_TOKENS = (
    "synthetic",
    "simulated",
    "simulation",
    "sim_",
    "mock",
    "fake",
    "generated",
    "procedural",
    "virtual",
    "desktop_game",
    "game_v1",
    "game_v2",
    "pending",
    "candidate",
    "quarantine",
    "unreviewed",
)
BANNED_APPROVAL_TOKENS = (
    "model",
    "llm",
    "gpt",
    "claude",
    "gemini",
    "auto",
    "script",
    "program",
    "format",
    "schema",
    "score",
    "heuristic",
    "extract",
    "fit",
    "clip",
    "rule",
    "ocr",
    "teacher",
    "vlm",
    "synthetic",
    "mock",
    "pending",
    "candidate",
    "quarantine",
)
DEFAULT_POLICY = {
    "min_single_rows": 1,
    "min_three_action_rows": 1,
    "min_three_action_share": 0.0,
    "max_repeated_row_share": 0.25,
    "max_duplicate_input_share": 0.25,
    "max_conflicting_inputs": 0,
    "min_confidence_coverage": 1.0,
    "allow_unlabeled_confidence_for_s2": False,
    "require_label_source": True,
    "require_rlcd": True,
    "min_rlcd_pairs": 1,
    "allowed_label_sources": list(DEFAULT_ALLOWED_LABEL_SOURCES),
    "required_domains": None,
    "allow_missing_target_domains": [],
    "max_domain_share_deviation": None,
    "min_replay_sample_share": None,
    "min_replay_token_share": None,
    "max_replay_sample_share": None,
    "max_replay_token_share": None,
}
_MISSING = object()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    return _file_bytes_sha256(canonical_json_bytes(obj))


def canonical_row_sha256(row: Mapping[str, Any]) -> str:
    return canonical_json_sha256(dict(row))


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value.strip().lower()))


def _path_within(path: Path, root: Path) -> bool:
    try:
        p = os.path.normcase(os.path.abspath(str(path)))
        r = os.path.normcase(os.path.abspath(str(root)))
        return os.path.commonpath([p, r]) == r
    except (ValueError, OSError):
        return False


def _resolve_relative(base_dir: Path, value: Any) -> Path:
    raw = str(value).strip()
    p = Path(raw)
    if not p.is_absolute():
        p = base_dir / p
    return p


def _get_dotted(row: Mapping[str, Any], dotted: str) -> Any:
    cur: Any = row
    for part in str(dotted).split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return _MISSING
    return cur


def _normalise_scalar_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def is_general_qa_row(row: Mapping[str, Any]) -> bool:
    """Return True for validated replay general-QA rows (never action targets)."""
    if not isinstance(row, Mapping):
        return False
    return (
        str(row.get("record_type") or "").strip().lower() == GENERAL_QA_RECORD_TYPE
        and str(row.get("schema_view") or "").strip() == REPLAY_QA_SCHEMA_VIEW
    )


def looks_like_replay_row(row: Mapping[str, Any]) -> bool:
    """Detect both valid replay rows and malformed replay rows for strict checks."""
    if not isinstance(row, Mapping):
        return False
    if is_general_qa_row(row):
        return True
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    return (
        str(row.get("target_kind") or "").strip().lower() == GENERAL_QA_RECORD_TYPE
        or str(row.get("record_type") or "").strip().lower()
        in {GENERAL_QA_RECORD_TYPE, "replay_qa"}
        or str(row.get("schema_view") or "").strip() == REPLAY_QA_SCHEMA_VIEW
        or meta.get("is_replay") is True
        or meta.get("not_action_target") is True
    )


def _approx_token_count(text: Any) -> int:
    value = str(text or "")
    if not value.strip():
        return 0
    chunks = re.findall(r"[A-Za-z]+|\d|[^\sA-Za-z\d]", value)
    return max(1, int(math.ceil(len(chunks) * 0.9)))


def _replay_answer_tokens_est(row: Mapping[str, Any]) -> int:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    est = meta.get("answer_tokens_est")
    if isinstance(est, int) and not isinstance(est, bool) and est > 0:
        return int(est)
    answer = str(row.get("answer") or "").strip()
    if not answer:
        return 1
    return _approx_token_count(answer) + 1


def _action_token_cost(token_strings: Sequence[Any]) -> int:
    cost = 0
    for token in token_strings:
        text = str(token)
        if text.startswith("<|") and text.endswith("|>"):
            cost += 1
        else:
            cost += max(1, int(math.ceil(len(text) / 4)))
    return cost


def _action_row_tokens_est(row: Mapping[str, Any], output_format: str = "") -> int:
    tokens = row.get("action_tokens")
    if isinstance(tokens, list) and tokens:
        return _action_token_cost(tokens) + 1
    target = row.get("target") if isinstance(row.get("target"), Mapping) else {}
    text = row.get("compact_v2") or target.get("compact") or ""
    fmt = str(output_format or "").strip().lower()
    if fmt == "compact" and text:
        return _approx_token_count(text) + 1
    try:
        from openskydive.action_codec_v2 import COORD_BINS, encode_chunk_v2
        from openskydive.actions import normalize_action

        actions = target.get("actions")
        if not isinstance(actions, list) or not actions:
            single = target.get("action")
            actions = [single] if isinstance(single, Mapping) else []
        if actions:
            normalized = [
                normalize_action(dict(action), COORD_BINS, COORD_BINS)
                for action in actions
            ]
            return (
                _action_token_cost(encode_chunk_v2(normalized, COORD_BINS, COORD_BINS))
                + 1
            )
    except Exception:
        pass
    if not text:
        return 0
    count = _approx_token_count(text)
    if fmt == "compact":
        return count + 1
    return max(1, int(round(count * 0.63))) + 1


def _normalise_path_text(value: Any) -> str:
    return str(value).strip().replace("\\", "/")


def _normalise_patterns(value: Any) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value]
    return [str(value)]


def _pattern_matches(value: Any, pattern: str) -> bool:
    if value is _MISSING or value is None:
        return False
    val = _normalise_path_text(value)
    pat = _normalise_path_text(pattern)
    if "*" in pat or "?" in pat:
        return fnmatch.fnmatchcase(val, pat)
    return val == pat


def _value_matches_patterns(value: Any, patterns: Any, *, match_basename: bool = False) -> bool:
    pats = _normalise_patterns(patterns)
    for pat in pats:
        if _pattern_matches(value, pat):
            return True
        if match_basename and value is not _MISSING and value is not None:
            if _pattern_matches(Path(str(value)).name, pat):
                return True
    return False


def _parse_date(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    text = value.strip()
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _normalise_scope(scope: Any) -> set[str]:
    values: list[str] = []
    if isinstance(scope, str):
        values = [scope]
    elif isinstance(scope, (list, tuple, set)):
        values = [str(v) for v in scope if v is not None]
    out: set[str] = set()
    for v in values:
        out.add(re.sub(r"[\s\-]+", "_", v.strip().lower()))
    return out


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return f


def _safe_load_json(path: Path) -> Any:
    text = path.read_text(encoding="utf-8-sig")
    return json.loads(text)


def _load_jsonl_objects(path: Path) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {lineno}: {exc}") from exc
            if not isinstance(obj, Mapping):
                raise ValueError(f"line {lineno} is not a JSON object")
            rows.append(obj)
    return rows


def _load_review_manifest(path: Path) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    if path.suffix.lower() == ".json":
        doc = _safe_load_json(path)
        if isinstance(doc, list):
            return [r for r in doc if isinstance(r, Mapping)], {}
        if not isinstance(doc, Mapping):
            raise ValueError("review manifest JSON must be an object or array")
        raw_rows = doc.get("rows", doc.get("records", doc.get("reviewed_rows")))
        if not isinstance(raw_rows, list):
            raise ValueError("review manifest JSON needs a rows/records array")
        rows = [r for r in raw_rows if isinstance(r, Mapping)]
        if len(rows) != len(raw_rows):
            raise ValueError("every review manifest row must be an object")
        metadata = {k: v for k, v in doc.items() if k not in {"rows", "records", "reviewed_rows"}}
        return rows, metadata
    return _load_jsonl_objects(path), {}


def _load_sample_review_file(path: Path) -> tuple[list[Any], dict[str, Any]]:
    if path.suffix.lower() == ".json":
        doc = _safe_load_json(path)
        if isinstance(doc, list):
            return list(doc), {}
        if not isinstance(doc, Mapping):
            raise ValueError("sample review JSON must be an object or array")
        for key in ("sample_reviews", "sample_review", "samples", "batches", "records", "rows"):
            if key in doc:
                raw = doc.get(key)
                if isinstance(raw, list):
                    metadata = {k: v for k, v in doc.items() if k != key}
                    return list(raw), metadata
                if isinstance(raw, Mapping):
                    metadata = {k: v for k, v in doc.items() if k != key}
                    return [raw], metadata
                raise ValueError(f"sample review JSON {key} must be an array or object")
        if any(k in doc for k in ("reviewer", "source_id", "source_ids", "sample_size", "passed_count", "pass_rate")):
            return [dict(doc)], {}
        raise ValueError("sample review JSON needs a records/samples/batches array")
    return [dict(r) for r in _load_jsonl_objects(path)], {}


def _reviewer_issue(value: Any, code: str, label: str) -> tuple[str, str, str | None] | None:
    text = _normalise_scalar_text(value) if value is not None else ""
    if len(text) < 2:
        return (code, f"{label} must name a human reviewer", text or None)
    low = text.lower()
    if any(tok in low for tok in BANNED_APPROVAL_TOKENS):
        return (code, f"{label} looks automated/model-generated, not human review", text)
    return None


def _record_source_ids(record: Mapping[str, Any]) -> list[str]:
    raw: list[Any] = []
    for key in ("source_id", "source"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            raw.append(value)
    multi = record.get("source_ids")
    if isinstance(multi, list):
        raw.extend(multi)
    elif isinstance(multi, str) and multi.strip():
        raw.append(multi)
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            norm = _normalise_scalar_text(item)
            if norm not in out:
                out.append(norm)
    return out


def _int_value(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _automated_success_issues(obj: Any, path: str = "audit") -> list[tuple[str, str, str]]:
    issues: list[tuple[str, str, str]] = []
    if isinstance(obj, Mapping):
        value_key_tokens = (
            "outcome_source",
            "execution_source",
            "success_source",
            "label_source",
            "confidence_source",
            "pass_basis",
            "sample_basis",
            "execution_basis",
            "approval_method",
            "verification_source",
            "evidence_source",
            "method",
            "review_method",
            "operator_method",
            "verification_method",
            "basis",
            "signal",
            "metric",
        )
        for key, value in obj.items():
            key_text = re.sub(r"[\s\-]+", "_", str(key).strip().lower())
            child = f"{path}.{key}"
            if key_text in value_key_tokens and isinstance(value, str):
                low = value.lower()
                if any(tok in low for tok in AUTOMATED_SUCCESS_TOKENS + ("score",)):
                    issues.append(
                        (
                            "automated_metric_masquerading_as_execution_success",
                            "operator audit cannot use OCR/extraction/model scores as execution success evidence",
                            f"{child}={value}",
                        )
                    )
            auto_key = any(
                tok in key_text for tok in ("ocr", "extract", "model", "teacher", "clip", "vlm", "llm")
            )
            outcome_key = any(
                tok in key_text for tok in ("success", "outcome", "pass_basis", "execution_result", "approved_by")
            )
            if auto_key and outcome_key:
                truthy = (
                    value is True
                    or (
                        isinstance(value, str)
                        and value.strip().lower()
                        not in {"", "false", "no", "0", "none", "not_used", "disabled"}
                    )
                    or (isinstance(value, (int, float)) and not isinstance(value, bool) and value != 0)
                )
                if truthy:
                    issues.append(
                        (
                            "automated_metric_masquerading_as_execution_success",
                            "operator audit cannot derive execution success from OCR/extraction/model scores",
                            f"{child}={value}",
                        )
                    )
            issues.extend(_automated_success_issues(value, child))
    elif isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            issues.extend(_automated_success_issues(value, f"{path}[{idx}]"))
    return issues


def validate_sample_review_records(
    records: Any,
    required_sources: Sequence[str] | set[str],
    *,
    pass_rate_threshold: float = DEFAULT_SAMPLE_PASS_RATE_THRESHOLD,
    row_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    row_source_ids: Mapping[str, str] | None = None,
    source_row_counts: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate batch-sampled human sign-off records without trusting OCR/model scores."""
    errors: list[dict[str, Any]] = []
    required = sorted({str(s) for s in required_sources})
    required_set = set(required)

    def err(code: str, message: str, example: Any = None) -> None:
        errors.append({"code": code, "message": message, "example": None if example is None else str(example)})

    thr = _number(pass_rate_threshold)
    if thr is None or thr < 0.0 or thr > 1.0:
        err("invalid_sample_review_threshold", "sample pass-rate threshold must be a number in [0, 1]", pass_rate_threshold)
        thr = DEFAULT_SAMPLE_PASS_RATE_THRESHOLD

    if not isinstance(records, (list, tuple)) or not records:
        err("sample_review_empty", "batch-sampled admission requires non-empty human sample sign-off records")
        records_list: list[Any] = []
    else:
        records_list = list(records)

    covered: set[str] = set()
    unknown: set[str] = set()
    per_record: list[dict[str, Any]] = []
    by_source: dict[str, dict[str, Any]] = {}
    total_sample_size = 0
    total_passed = 0.0
    min_rate: float | None = None

    for idx, raw in enumerate(records_list, 1):
        if not isinstance(raw, Mapping):
            err("sample_review_record_invalid", "sample review record must be an object", f"record {idx}")
            continue
        prefix = f"record {idx}"
        source_ids = _record_source_ids(raw)
        if not source_ids:
            err("sample_review_source_missing", "sample review record must declare source_id/source_ids", prefix)
        for sid in source_ids:
            if sid not in required_set:
                unknown.add(sid)
                err("sample_review_unknown_source", "sample review names an unknown or disabled source", f"{prefix}:{sid}")
            else:
                covered.add(sid)

        reviewer_issue = _reviewer_issue(raw.get("reviewer"), "sample_review_reviewer_not_human", "sample review reviewer")
        if reviewer_issue:
            err(*reviewer_issue)

        reviewed_at = raw.get("reviewed_at", raw.get("date"))
        if not _parse_date(reviewed_at):
            err("sample_review_date_invalid", "sample review reviewed_at must be an ISO date/datetime", prefix)

        decision_raw = raw.get("decision", raw.get("review_status", raw.get("status")))
        decision = _normalise_scalar_text(decision_raw).lower() if decision_raw is not None else ""
        approved_flag = raw.get("approved") is True or raw.get("signed_off") is True
        if decision not in APPROVED_STATUSES and not approved_flag:
            err("sample_review_not_approved", "sample review record needs an explicit human approved sign-off", prefix)

        for key in ("steps_verified", "outcome_verified", "privacy_verified", "training_rights_verified", "human_verified"):
            if key in raw and raw.get(key) is not True:
                err("sample_review_not_approved", f"sample review flag {key} must be true when present", prefix)

        method_raw = None
        method_values: list[str] = []
        for key in ("method", "review_method", "approval_method"):
            value = raw.get(key)
            if value is None or not _normalise_scalar_text(value):
                continue
            if method_raw is None:
                method_raw = value
            method = re.sub(r"[\s\-]+", "_", _normalise_scalar_text(value).lower())
            method_values.append(method)
            low_method = method.lower()
            if any(tok in low_method for tok in AUTOMATED_SUCCESS_TOKENS + ("score", "format", "schema", "auto", "script")):
                err(
                    "sample_review_method_not_human",
                    "sample review must be human sample review, not OCR/extraction/model/format sign-off",
                    f"{prefix}.{key}={value}",
                )
            elif method not in ALLOWED_SAMPLE_REVIEW_METHODS:
                err(
                    "sample_review_method_not_human",
                    "sample review method must be an approved human sample-review method",
                    f"{prefix}.{key}={value}",
                )
        if len(set(method_values)) > 1:
            err(
                "sample_review_method_conflict",
                "sample review method fields disagree",
                f"{prefix}:{','.join(sorted(set(method_values)))}",
            )
        for field in (
            "outcome_source",
            "execution_source",
            "success_source",
            "label_source",
            "confidence_source",
            "pass_basis",
            "sample_basis",
            "verification_source",
            "evidence_source",
            "basis",
            "metric",
            "signal",
            "source",
        ):
            if field in raw and isinstance(raw.get(field), str):
                low_val = raw[field].lower()
                if any(tok in low_val for tok in AUTOMATED_SUCCESS_TOKENS + ("score",)):
                    err(
                        "sample_review_automated_metric_not_execution_success",
                        "sample sign-off cannot use OCR/extraction/model scores as execution success",
                        f"{prefix}.{field}={raw[field]}",
                    )
        for key in raw:
            low_key = re.sub(r"[\s\-]+", "_", str(key).strip().lower())
            if any(tok in low_key for tok in ("ocr", "extract", "model", "teacher", "clip", "vlm", "llm")) and any(
                metric in low_key for metric in ("score", "confidence", "pass", "success", "rate", "outcome")
            ):
                err(
                    "sample_review_automated_metric_not_execution_success",
                    "sample sign-off record must not carry OCR/extraction/model score fields as success evidence",
                    f"{prefix}.{key}",
                )

        sample_ids_raw = raw.get("sample_ids", raw.get("row_ids"))
        sample_ids: list[str] | None = None
        if sample_ids_raw is not None:
            if not isinstance(sample_ids_raw, list) or not sample_ids_raw or any(
                not isinstance(item, str) or not item.strip() for item in sample_ids_raw
            ):
                err("sample_review_sample_ids_invalid", "sample_ids must be a non-empty list of row ids", prefix)
                sample_ids = []
            else:
                sample_ids = [_normalise_scalar_text(item) for item in sample_ids_raw]
                if len(set(sample_ids)) != len(sample_ids):
                    err("sample_review_sample_ids_duplicate", "sample_ids contains duplicate row ids", prefix)
                if row_by_id is not None:
                    for rid in sample_ids:
                        if rid not in row_by_id:
                            err("sample_review_unknown_row", "sample_ids references a row not in train", f"{prefix}:{rid}")
                        elif row_source_ids is not None and row_source_ids.get(rid) not in source_ids:
                            err(
                                "sample_review_sample_row_source_mismatch",
                                "sampled row does not belong to the record's source_id",
                                f"{prefix}:{rid}",
                            )

        size_raw = raw.get("sample_size", raw.get("sample_count", raw.get("n_samples", raw.get("reviewed_count"))))
        sample_size = _int_value(size_raw)
        if size_raw is None and sample_ids is not None and sample_ids:
            sample_size = len(sample_ids)
        if sample_size is None:
            err("sample_review_sample_size_invalid", "sample_size must be a positive integer", f"{prefix}:{size_raw}")
        elif sample_size <= 0:
            err("sample_review_sample_size_invalid", "sample_size must be a positive integer", f"{prefix}:{sample_size}")
        elif sample_ids is not None and sample_ids and sample_size != len(sample_ids):
            err(
                "sample_review_sample_size_mismatch",
                "sample_size must match the number of declared sample_ids",
                f"{prefix}:{sample_size}!={len(sample_ids)}",
            )

        passed_raw = None
        for key in ("passed_count", "pass_count", "approved_count", "passed", "passed_samples"):
            if key in raw and raw.get(key) is not None:
                passed_raw = raw.get(key)
                break
        failed_raw = None
        for key in ("failed_count", "fail_count", "failed"):
            if key in raw and raw.get(key) is not None:
                failed_raw = raw.get(key)
                break
        passed_count: int | None = None
        if isinstance(passed_raw, list):
            passed_count = len(passed_raw)
        elif passed_raw is not None:
            passed_count = _int_value(passed_raw)
            if passed_count is None:
                err("sample_review_passed_count_invalid", "passed_count must be an integer or list", prefix)
        failed_count: int | None = None
        if isinstance(failed_raw, list):
            failed_count = len(failed_raw)
        elif failed_raw is not None:
            failed_count = _int_value(failed_raw)
            if failed_count is None:
                err("sample_review_passed_count_invalid", "failed_count must be an integer or list", prefix)

        if passed_count is not None and sample_size is not None and sample_size > 0:
            if passed_count < 0 or passed_count > sample_size:
                err(
                    "sample_review_passed_count_invalid",
                    "passed_count must be in [0, sample_size]",
                    f"{prefix}:{passed_count}/{sample_size}",
                )
                passed_count = None
        if failed_count is not None and sample_size is not None and sample_size > 0:
            if failed_count < 0 or failed_count > sample_size:
                err(
                    "sample_review_passed_count_invalid",
                    "failed_count must be in [0, sample_size]",
                    f"{prefix}:{failed_count}/{sample_size}",
                )
                failed_count = None
        if passed_count is not None and failed_count is not None and sample_size is not None:
            if passed_count + failed_count != sample_size:
                err(
                    "sample_review_counts_mismatch",
                    "passed_count + failed_count must equal sample_size",
                    f"{prefix}:{passed_count}+{failed_count}!={sample_size}",
                )
        if passed_count is None and failed_count is not None and sample_size is not None and sample_size > 0:
            passed_count = sample_size - failed_count

        rate_raw = None
        for key in ("pass_rate", "pass_ratio", "success_rate", "approved_rate"):
            if key in raw and raw.get(key) is not None:
                rate_raw = raw.get(key)
                break
        declared_rate = _number(rate_raw)
        if rate_raw is not None and (declared_rate is None or declared_rate < 0.0 or declared_rate > 1.0):
            err("sample_review_pass_rate_invalid", "pass_rate must be a number in [0, 1]", f"{prefix}:{rate_raw}")
            declared_rate = None

        rate: float | None = None
        if passed_count is not None and sample_size is not None and sample_size > 0:
            rate = passed_count / sample_size
            if declared_rate is not None and abs(declared_rate - rate) > 1e-6:
                err(
                    "sample_review_pass_rate_mismatch",
                    "declared pass_rate does not match passed_count / sample_size",
                    f"{prefix}:{declared_rate}!={rate}",
                )
        elif declared_rate is not None:
            rate = declared_rate
        else:
            err("sample_review_pass_rate_missing", "sample review record needs passed_count/failed_count or pass_rate", prefix)

        if sample_size is not None and sample_size > 0 and source_row_counts is not None:
            for sid in source_ids:
                if sid in source_row_counts and sample_size > int(source_row_counts[sid]):
                    err(
                        "sample_review_size_exceeds_source_rows",
                        "sample_size exceeds the number of train rows for the source",
                        f"{prefix}:{sid}:{sample_size}>{source_row_counts[sid]}",
                    )

        if rate is not None:
            if rate + 1e-9 < float(thr):
                err(
                    "sample_review_pass_rate_below_threshold",
                    f"sample review pass rate {rate:.4f} is below required threshold {thr:.4f}",
                    prefix,
                )
            if min_rate is None or rate < min_rate:
                min_rate = rate
            total_sample_size += int(sample_size or 0)
            total_passed += rate * float(sample_size or 0)
            for sid in source_ids:
                bucket = by_source.setdefault(
                    sid,
                    {"records": 0, "sample_size": 0, "passed_equivalent": 0.0, "pass_rates": []},
                )
                bucket["records"] += 1
                bucket["sample_size"] += int(sample_size or 0)
                bucket["passed_equivalent"] += rate * float(sample_size or 0)
                bucket["pass_rates"].append(round(rate, 6))

        per_record.append(
            {
                "record_index": idx,
                "source_ids": source_ids,
                "reviewer": _normalise_scalar_text(raw.get("reviewer")),
                "reviewed_at": reviewed_at if isinstance(reviewed_at, str) else None,
                "decision": decision or ("approved" if approved_flag else ""),
                "sample_size": sample_size,
                "passed_count": passed_count,
                "pass_rate": round(rate, 6) if rate is not None else None,
                "method": _normalise_scalar_text(method_raw) if method_raw is not None else None,
            }
        )

    if records_list:
        for sid in required:
            if sid not in covered:
                err("sample_review_source_missing", "batch sample review does not cover every enabled source", sid)

    for sid, bucket in list(by_source.items()):
        bucket["pass_rate_mean_of_rates"] = (
            sum(bucket["pass_rates"]) / len(bucket["pass_rates"]) if bucket["pass_rates"] else None
        )
        bucket["pass_rates"] = bucket["pass_rates"][:10]

    stats = {
        "records": len(per_record),
        "required_sources": required,
        "covered_sources": sorted(covered),
        "unknown_sources": sorted(unknown),
        "pass_rate_threshold": thr,
        "min_record_pass_rate": round(min_rate, 6) if min_rate is not None else None,
        "aggregate_pass_rate": (
            round(total_passed / total_sample_size, 6) if total_sample_size > 0 else None
        ),
        "total_sample_size": total_sample_size,
        "by_source": by_source,
        "record_summaries": per_record,
    }
    return errors, stats


class _BlockerLog:
    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []

    def add(self, code: str, message: str, example: Any = None, count: int = 1) -> None:
        key = str(code)
        if key not in self._items:
            self._items[key] = {
                "code": key,
                "message": str(message),
                "count": 0,
                "examples": [],
            }
            self._order.append(key)
        rec = self._items[key]
        rec["count"] += int(max(1, count))
        if example is not None and len(rec["examples"]) < 10:
            text = str(example)
            if text not in rec["examples"]:
                rec["examples"].append(text)

    def to_list(self) -> list[dict[str, Any]]:
        return [self._items[k] for k in self._order]

    def has_errors(self) -> bool:
        return bool(self._items)


class ReleaseVerifier:
    def __init__(
        self,
        spec_path: Path | str,
        *,
        package_dir_override: Path | str | None = None,
        mock_mode: bool = False,
    ) -> None:
        self.spec_path = Path(spec_path).resolve()
        self.spec_dir = self.spec_path.parent
        self.package_dir_override = (
            Path(package_dir_override).resolve() if package_dir_override is not None else None
        )
        self.mock_mode = bool(mock_mode)
        self.log = _BlockerLog()
        self.warnings: list[str] = []
        self.spec: dict[str, Any] = {}
        self.package_dir: Path = self.spec_dir
        self.files: dict[str, dict[str, Any]] = {}
        self.images: dict[str, dict[str, Any]] = {}
        self.image_cache: dict[str, str] = {}
        self.allowed_roots: list[Path] = []
        self.sources: list[dict[str, Any]] = []
        self.policy: dict[str, Any] = dict(DEFAULT_POLICY)
        self.train_rows: list[Mapping[str, Any]] = []
        self.rlcd_rows: list[Mapping[str, Any]] = []
        self.eval_rows: list[Mapping[str, Any]] = []
        self.frozen_eval_entries: list[dict[str, Any]] = []
        self.row_by_id: dict[str, Mapping[str, Any]] = {}
        self.row_source_ids: dict[str, str] = {}
        self.row_current_hashes: dict[str, str] = {}
        self.row_prev_hashes: dict[str, str] = {}
        self.row_actions: dict[str, list[dict[str, Any]]] = {}
        self.row_action_sigs: dict[str, str] = {}
        self.replay_ids: set[str] = set()
        self.review_mode: str = "line_by_line_human_review"
        self.metrics: dict[str, Any] | None = None
        self._metrics_cache: dict[str, Any] | None = None
        self.report: dict[str, Any] = {
            "schema": SCHEMA_REPORT,
            "ok": False,
            "delivery_eligible": False,
            "mock": self.mock_mode,
            "release_id": None,
            "generated_at": _utc_now(),
            "spec": {"path": str(self.spec_path), "sha256": None},
            "package_dir": None,
            "blockers": [],
            "warnings": [],
            "checks": {
                "files": {},
                "sources": {},
                "row_review": {},
                "paths": {},
                "frozen_evals": {},
                "reports_binding": {},
                "dataset_audit": {},
                "confidence_labels": {},
                "policy": {},
                "replay": {},
            },
            "files": {},
            "image_files": [],
            "image_merkle_root": None,
            "summary": {},
        }

    # ------------------------------------------------------------------ files
    def add_file(self, role: str, path: Path) -> dict[str, Any] | None:
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_file():
                self.log.add(f"{role}_missing", f"required file missing for {role}", example=str(path))
                return None
            data = resolved.read_bytes()
        except (OSError, RuntimeError):
            self.log.add(f"{role}_missing", f"required file missing or unreadable for {role}", example=str(path))
            return None
        rec = {
            "role": role,
            "path": str(resolved),
            "sha256": _file_bytes_sha256(data),
            "size": len(data),
        }
        self.files[role] = rec
        return rec

    def check_expected_hash(
        self,
        *,
        expected: Any,
        actual: str,
        code_prefix: str,
        label: str,
        example: Any = None,
    ) -> None:
        if expected is None or not str(expected).strip():
            self.log.add(f"{code_prefix}_hash_missing", f"{label} expected sha256 is required", example=example)
            return
        if not _is_hex64(expected):
            self.log.add(f"{code_prefix}_hash_invalid", f"{label} expected sha256 is not a 64-hex digest", example=example)
            return
        if str(expected).strip().lower() != actual:
            self.log.add(
                f"{code_prefix}_hash_mismatch",
                f"{label} sha256 does not match expected value",
                example=example,
            )

    def verify_evidence_file(
        self,
        *,
        role: str,
        path_value: Any,
        expected_sha: Any,
        code_prefix: str,
        label: str,
        base_dir: Path | None = None,
    ) -> dict[str, Any] | None:
        if path_value is None or not str(path_value).strip():
            self.log.add(f"{code_prefix}_missing", f"{label} evidence file is missing")
            return None
        base = base_dir or self.spec_dir
        path = _resolve_relative(base, path_value)
        if not path.is_file():
            self.log.add(f"{code_prefix}_missing", f"{label} evidence file does not exist", example=str(path_value))
            return None
        try:
            data = path.read_bytes()
        except OSError:
            self.log.add(f"{code_prefix}_unreadable", f"{label} evidence file cannot be read", example=str(path_value))
            return None
        if not data:
            self.log.add(f"{code_prefix}_empty", f"{label} evidence file is empty", example=str(path_value))
        actual = _file_bytes_sha256(data)
        self.check_expected_hash(
            expected=expected_sha,
            actual=actual,
            code_prefix=code_prefix,
            label=label,
            example=str(path_value),
        )
        rec = {
            "role": role,
            "path": str(path.resolve()),
            "sha256": actual,
            "size": len(data),
        }
        self.files[role] = rec
        return rec

    def record_image(self, path: Path, role: str) -> str | None:
        key = str(path.resolve())
        sha = self.image_cache.get(key)
        if sha is None:
            try:
                sha = file_sha256(path)
            except OSError:
                self.log.add("image_unreadable", "image file cannot be read", example=key)
                return None
            self.image_cache[key] = sha
            self.images[key] = {"path": key, "sha256": sha, "roles": set()}
        self.images[key]["roles"].add(role)
        return sha

    def resolve_image_ref(
        self,
        raw: Any,
        *,
        base_dir: Path,
        roots: Sequence[Path],
        missing_code: str,
        outside_code: str,
        label: str,
    ) -> tuple[Path | None, str | None]:
        if raw is None or not isinstance(raw, (str, os.PathLike)) or not str(raw).strip():
            self.log.add(missing_code, f"{label} path is missing")
            return None, None
        path = _resolve_relative(base_dir, raw)
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError):
            self.log.add(missing_code, f"{label} does not exist", example=str(raw))
            return None, None
        if not resolved.is_file():
            self.log.add(missing_code, f"{label} is not a regular file", example=str(raw))
            return None, None
        if not roots or not any(_path_within(resolved, root) for root in roots):
            self.log.add(outside_code, f"{label} escapes allowed image roots", example=str(raw))
            return None, None
        return resolved, None

    # ------------------------------------------------------------------ spec
    def load_spec(self) -> bool:
        if not self.spec_path.is_file():
            self.log.add("spec_missing", "release spec file does not exist", example=str(self.spec_path))
            return False
        data = self.spec_path.read_bytes()
        self.report["spec"]["sha256"] = _file_bytes_sha256(data)
        self.files["spec"] = {
            "role": "spec",
            "path": str(self.spec_path),
            "sha256": self.report["spec"]["sha256"],
            "size": len(data),
        }
        try:
            doc = json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.log.add("spec_invalid_json", f"release spec is not valid UTF-8 JSON: {exc}")
            return False
        if not isinstance(doc, Mapping):
            self.log.add("spec_not_object", "release spec root must be a JSON object")
            return False
        self.spec = dict(doc)
        schema = self.spec.get("schema")
        if schema is not None and schema != SCHEMA_SPEC:
            self.log.add("spec_schema_mismatch", f"expected spec schema {SCHEMA_SPEC}")
        self.report["release_id"] = self.spec.get("release_id")
        spec_mock = bool(
            self.spec.get("mock") is True
            or self.spec.get("integration_only") is True
            or str(self.spec.get("delivery", "")).strip().lower() == "mock"
            or str(self.spec.get("mode", "")).strip().lower() == "mock"
        )
        if spec_mock and not self.mock_mode:
            self.log.add(
                "mock_not_allowed_for_delivery",
                "spec is marked mock/integration-only and cannot be a formal release",
            )
        if spec_mock and self.mock_mode:
            self.report["mock"] = True
            self.warnings.append("mock_integration_only: never write or use this as a formal release")
        pkg_raw = (
            str(self.package_dir_override)
            if self.package_dir_override is not None
            else str(self.spec.get("package_dir", "."))
        )
        pkg = Path(pkg_raw)
        if not pkg.is_absolute():
            pkg = self.spec_dir / pkg
        try:
            pkg = pkg.resolve(strict=True)
        except (OSError, RuntimeError):
            pkg = pkg.resolve()
        self.package_dir = pkg
        self.report["package_dir"] = str(pkg)
        if not pkg.is_dir():
            self.log.add("package_dir_missing", "package_dir does not exist", example=str(pkg))

        roots_raw = self.spec.get("allowed_image_roots")
        if not isinstance(roots_raw, list) or not roots_raw:
            self.log.add("allowed_image_roots_missing", "spec.allowed_image_roots must be a non-empty list")
        else:
            for item in roots_raw:
                if not isinstance(item, str) or not item.strip():
                    self.log.add("allowed_image_root_invalid", "allowed_image_roots contains an invalid entry")
                    continue
                root = _resolve_relative(self.spec_dir, item)
                try:
                    resolved_root = root.resolve(strict=True)
                except (OSError, RuntimeError):
                    self.log.add(
                        "allowed_image_root_missing",
                        "allowed image root does not exist",
                        example=item,
                    )
                    continue
                if not resolved_root.is_dir():
                    self.log.add(
                        "allowed_image_root_not_directory",
                        "allowed image root is not a directory",
                        example=item,
                    )
                    continue
                self.allowed_roots.append(resolved_root)
        if not self.allowed_roots:
            self.log.add("no_usable_allowed_image_roots", "no usable allowed image roots available")

        raw_policy = self.spec.get("policy", {})
        if raw_policy is None:
            raw_policy = {}
        if not isinstance(raw_policy, Mapping):
            self.log.add("invalid_policy", "spec.policy must be an object")
            raw_policy = {}
        merged = dict(DEFAULT_POLICY)
        merged.update(dict(raw_policy))
        self.policy = self._validate_policy(merged)
        return True

    def _validate_policy(self, p: dict[str, Any]) -> dict[str, Any]:
        out = dict(p)
        for key in ("min_single_rows", "min_three_action_rows", "max_conflicting_inputs", "min_rlcd_pairs"):
            v = out.get(key)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                self.log.add("invalid_policy", f"policy.{key} must be a non-negative integer", example=key)
                out[key] = DEFAULT_POLICY[key]
        for key in (
            "min_three_action_share",
            "max_repeated_row_share",
            "max_duplicate_input_share",
            "min_confidence_coverage",
        ):
            v = _number(out.get(key))
            if v is None or v < 0 or v > 1:
                self.log.add("invalid_policy", f"policy.{key} must be a number in [0, 1]", example=key)
                out[key] = DEFAULT_POLICY[key]
            else:
                out[key] = v
        for key in ("require_label_source", "require_rlcd", "allow_unlabeled_confidence_for_s2"):
            if not isinstance(out.get(key), bool):
                self.log.add("invalid_policy", f"policy.{key} must be boolean", example=key)
                out[key] = DEFAULT_POLICY[key]
        md = out.get("max_domain_share_deviation")
        if md is not None:
            mdv = _number(md)
            if mdv is None or mdv < 0 or mdv > 1:
                self.log.add("invalid_policy", "policy.max_domain_share_deviation must be in [0, 1] or null")
                out["max_domain_share_deviation"] = None
            else:
                out["max_domain_share_deviation"] = mdv
        for key in (
            "min_replay_sample_share",
            "min_replay_token_share",
            "max_replay_sample_share",
            "max_replay_token_share",
        ):
            val = out.get(key)
            if val is None:
                continue
            num = _number(val)
            if num is None or num < 0 or num > 1:
                self.log.add(
                    "invalid_policy",
                    f"policy.{key} must be a number in [0, 1] or null",
                    example=key,
                )
                out[key] = None
            else:
                out[key] = num
        for minimum, maximum in (
            ("min_replay_sample_share", "max_replay_sample_share"),
            ("min_replay_token_share", "max_replay_token_share"),
        ):
            lo_val = out.get(minimum)
            hi_val = out.get(maximum)
            if lo_val is not None and hi_val is not None and float(lo_val) > float(hi_val) + 1e-12:
                self.log.add(
                    "invalid_policy",
                    f"policy.{minimum} must not exceed policy.{maximum}",
                    example=f"{lo_val}>{hi_val}",
                )
        raw_allowed = out.get("allowed_label_sources")
        if not isinstance(raw_allowed, (list, tuple)) or not raw_allowed:
            self.log.add("invalid_policy", "policy.allowed_label_sources must be a non-empty list")
            allowed = list(DEFAULT_ALLOWED_LABEL_SOURCES)
        else:
            allowed = []
            for item in raw_allowed:
                if not isinstance(item, str) or not item.strip():
                    self.log.add("invalid_policy", "allowed_label_sources contains an empty/non-string value")
                    continue
                low = item.strip().lower()
                if any(tok in low for tok in BANNED_APPROVAL_TOKENS):
                    self.log.add(
                        "invalid_policy",
                        "allowed_label_sources cannot include extraction/model/format/pending sources",
                        example=item,
                    )
                    continue
                allowed.append(low)
            if not allowed:
                allowed = list(DEFAULT_ALLOWED_LABEL_SOURCES)
        out["allowed_label_sources"] = sorted(set(allowed))
        for key in ("required_domains", "allow_missing_target_domains"):
            val = out.get(key)
            if val is None:
                continue
            if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
                self.log.add("invalid_policy", f"policy.{key} must be a list of domain names or null")
                out[key] = None if key == "required_domains" else []
            else:
                for d in val:
                    if d not in ALLOWED_DOMAINS:
                        self.log.add("invalid_policy", f"unknown domain in policy.{key}", example=d)
        return out

    # --------------------------------------------------------------- sources
    def check_reviewer(self, value: Any, code: str, label: str) -> None:
        text = _normalise_scalar_text(value) if value is not None else ""
        if len(text) < 2:
            self.log.add(code, f"{label} must name a human reviewer", example=text or None)
            return
        low = text.lower()
        if any(tok in low for tok in BANNED_APPROVAL_TOKENS):
            self.log.add(code, f"{label} looks automated/model-generated, not human review", example=text)

    def check_date(self, value: Any, code: str, label: str) -> None:
        if not _parse_date(value):
            self.log.add(code, f"{label} must be an ISO date/datetime", example=str(value))

    def load_sources(self) -> None:
        raw_sources = self.spec.get("sources")
        if not isinstance(raw_sources, list) or not raw_sources:
            self.log.add("sources_missing", "spec.sources must be a non-empty list of approved sources")
            return
        seen_ids: set[str] = set()
        source_reports: list[dict[str, Any]] = []
        for idx, entry in enumerate(raw_sources):
            if not isinstance(entry, Mapping):
                self.log.add("source_not_object", "each spec.sources entry must be an object", example=str(idx))
                continue
            record: dict[str, Any] = dict(entry)
            audit_file = entry.get("audit_file")
            if audit_file is not None:
                audit_path = _resolve_relative(self.spec_dir, audit_file)
                if not audit_path.is_file():
                    self.log.add("source_audit_file_missing", "source audit_file does not exist", example=str(audit_file))
                else:
                    try:
                        doc = _safe_load_json(audit_path)
                    except (OSError, ValueError, json.JSONDecodeError) as exc:
                        self.log.add("source_audit_file_invalid", f"source audit_file is invalid JSON: {exc}", example=str(audit_file))
                        doc = None
                    if isinstance(doc, Mapping):
                        merged_doc = dict(doc)
                        merged_doc.update({k: v for k, v in entry.items() if k != "audit_file"})
                        record = merged_doc
                        self.add_file(f"source_audit:{idx}", audit_path)
            sid = _normalise_scalar_text(record.get("id", record.get("source_id", "")))
            if not sid:
                self.log.add("source_missing_id", "every source needs a stable id")
                sid = f"source_{idx}"
            if sid in seen_ids:
                self.log.add("source_duplicate_id", "source ids must be unique", example=sid)
            seen_ids.add(sid)

            ident_parts = [sid]
            for alias in (_normalise_patterns(record.get("aliases", [])) if record.get("aliases") is not None else []):
                ident_parts.append(alias)
            if isinstance(record.get("match"), Mapping):
                for k, v in record["match"].items():
                    ident_parts.extend(_normalise_patterns(v))
            ident_text = " ".join(ident_parts).lower()
            if any(tok in ident_text for tok in BANNED_SOURCE_TOKENS):
                self.log.add(
                    "source_excluded_simulation_or_pending",
                    "source identifier/match contains synthetic/mock/pending markers",
                    example=sid,
                )

            status_raw = record.get("status", record.get("review_status", record.get("audit_status")))
            status = _normalise_scalar_text(status_raw).lower() if status_raw is not None else ""
            if status not in APPROVED_STATUSES:
                self.log.add(
                    "source_status_not_approved",
                    "source must have explicit approved status; pending/quarantine/candidate are blocked",
                    example=f"{sid}:{status_raw}",
                )

            flags = {
                k: record.get(k)
                for k in ("synthetic", "is_synthetic", "simulated", "is_simulation", "is_mock")
                if k in record
            }
            if any(
                v is True or _normalise_scalar_text(v).lower() in {"true", "yes", "1"}
                for v in flags.values()
            ):
                self.log.add("source_is_synthetic", "synthetic/simulated/mock sources are excluded", example=sid)
            has_false_flag = ("synthetic" in flags and flags["synthetic"] is False) or (
                "is_synthetic" in flags and flags["is_synthetic"] is False
            )
            if not has_false_flag:
                self.log.add(
                    "source_synthetic_flag_missing",
                    "source must explicitly declare synthetic:false (or is_synthetic:false)",
                    example=sid,
                )

            pk_raw = record.get("provenance_kind", record.get("kind"))
            pk = _normalise_scalar_text(pk_raw).lower() if pk_raw is not None else ""
            if pk not in ALLOWED_PROVENANCE_KINDS:
                self.log.add(
                    "source_provenance_not_allowed",
                    "source provenance_kind must be a real-capture/public-dataset class",
                    example=f"{sid}:{pk_raw}",
                )

            lic_raw = record.get("license")
            lic = _normalise_scalar_text(lic_raw) if isinstance(lic_raw, str) else ""
            if (
                not isinstance(lic_raw, str)
                or not lic
                or lic.lower() in BANNED_LICENSE_VALUES
                or any(tok in lic.lower() for tok in ("not-declared", "not_declared", "unknown", "unverified", "pending", "unlicensed"))
            ):
                self.log.add("source_license_invalid", "source license must be explicitly established", example=f"{sid}:{lic_raw}")
            ref_found = any(
                _normalise_scalar_text(record.get(k, ""))
                for k in ("source_url", "source_reference", "source_uri", "repository", "source_hash", "source_sha256")
            )
            if not ref_found:
                self.log.add("source_reference_missing", "source needs a source_url/source_reference or source hash", example=sid)

            self.verify_evidence_file(
                role=f"source:{sid}:license_evidence",
                path_value=record.get("license_evidence_file", record.get("license_evidence")),
                expected_sha=record.get("license_evidence_sha256"),
                code_prefix=f"source:{sid}:license_evidence",
                label=f"source {sid} license",
            )

            ptu = record.get("private_training_use")
            if not isinstance(ptu, Mapping):
                self.log.add("private_training_use_missing", "source private_training_use audit evidence is required", example=sid)
            else:
                if ptu.get("approved") is not True:
                    self.log.add("private_training_use_not_approved", "private training use must be explicitly approved", example=sid)
                scopes = _normalise_scope(ptu.get("scope"))
                if not (scopes & ALLOWED_PRIVATE_USE_SCOPES):
                    self.log.add(
                        "private_training_use_scope_missing",
                        "private_training_use.scope must explicitly include private_training_use or private_research_training",
                        example=sid,
                    )
                method_raw = ptu.get("method", ptu.get("review_method"))
                method = _normalise_scalar_text(method_raw).lower()
                if method not in ALLOWED_HUMAN_METHODS:
                    self.log.add(
                        "private_training_use_method_not_human",
                        "private training use requires human/legal review, not format/model approval",
                        example=f"{sid}:{method_raw}",
                    )
                self.check_reviewer(
                    ptu.get("reviewer"),
                    "private_training_use_reviewer_not_human",
                    "private_training_use.reviewer",
                )
                self.check_date(
                    ptu.get("reviewed_at"),
                    "private_training_use_review_date",
                    "private_training_use.reviewed_at",
                )
                self.verify_evidence_file(
                    role=f"source:{sid}:private_training_use_evidence",
                    path_value=ptu.get("evidence_file", ptu.get("evidence")),
                    expected_sha=ptu.get("evidence_sha256"),
                    code_prefix=f"source:{sid}:private_training_use_evidence",
                    label=f"source {sid} private training use",
                )

            match = record.get("match")
            aliases = record.get("aliases")
            if not isinstance(match, Mapping) and not aliases:
                self.log.add("source_match_missing", "source needs a match mapping or aliases", example=sid)
            self.sources.append(
                {
                    "id": sid,
                    "record": record,
                    "match": match if isinstance(match, Mapping) else None,
                    "aliases": aliases,
                }
            )
            source_reports.append(
                {
                    "id": sid,
                    "status": status,
                    "synthetic": has_false_flag,
                    "provenance_kind": pk,
                    "license": lic,
                    "match": dict(match) if isinstance(match, Mapping) else None,
                    "aliases": aliases,
                }
            )
        self.report["checks"]["sources"] = {
            "configured": len(raw_sources),
            "loaded": len(self.sources),
            "sources": source_reports,
        }

    def _source_matches_row(self, source: dict[str, Any], row: Mapping[str, Any]) -> bool:
        match = source.get("match")
        aliases = source.get("aliases")
        if isinstance(match, Mapping) and match:
            for field, patterns in match.items():
                value = _get_dotted(row, str(field))
                if value is _MISSING:
                    return False
                basename = str(field).lower().endswith(("file", "path"))
                if not _value_matches_patterns(value, patterns, match_basename=basename):
                    return False
            return True
        if aliases:
            row_candidates: set[str] = set()
            for candidate in (
                row.get("source_dataset"),
                row.get("source"),
                _get_dotted(row, "meta.source_label"),
                _get_dotted(row, "meta.source_type"),
                Path(str(_get_dotted(row, "meta.source_file"))).name
                if _get_dotted(row, "meta.source_file") is not _MISSING
                else None,
            ):
                if candidate is not _MISSING and candidate is not None:
                    row_candidates.add(_normalise_scalar_text(candidate))
                    row_candidates.add(_normalise_path_text(candidate))
            for alias in _normalise_patterns(aliases):
                for cand in row_candidates:
                    if _pattern_matches(cand, alias):
                        return True
            return False
        return False

    def match_row_sources(self) -> None:
        self.report["checks"]["sources"]["row_matches"] = {}
        replay_skipped = 0
        for row in self.train_rows:
            rid = _normalise_scalar_text(row.get("id", ""))
            if not rid:
                continue
            if is_general_qa_row(row):
                # Replay rows carry per-row license/attribution provenance and
                # are validated separately instead of matching skill sources.
                replay_skipped += 1
                continue
            matched = [s["id"] for s in self.sources if self._source_matches_row(s, row)]
            if not matched:
                self.log.add("unmapped_source_row", "train row does not map to any approved source record", example=rid)
                continue
            if len(matched) > 1:
                self.log.add(
                    "ambiguous_source_row",
                    "train row matches multiple source records",
                    example=f"{rid}:{','.join(matched)}",
                )
                continue
            self.row_source_ids[rid] = matched[0]
        counts = Counter(self.row_source_ids.values())
        self.report["checks"]["sources"]["row_matches"] = dict(sorted(counts.items()))
        self.report["checks"]["sources"]["replay_rows_validated_separately"] = replay_skipped
        for sid in [s["id"] for s in self.sources]:
            if counts.get(sid, 0) == 0:
                self.warnings.append(f"approved source record is not used by any train row: {sid}")


    # ------------------------------------------------------------- core files
    def data_path(self, key: str, default: str) -> Path | None:
        raw = self.spec.get(key, default)
        if raw is None or not str(raw).strip():
            self.log.add(f"{key}_path_missing", f"spec.{key} must name a file", example=str(raw))
            return None
        p = Path(str(raw))
        if not p.is_absolute():
            p = self.package_dir / p
        return p

    def load_core_files(self) -> bool:
        paths = {
            "train": self.data_path("train_file", "train.jsonl"),
            "rlcd": self.data_path("rlcd_file", "rlcd_pairs.jsonl"),
            "eval": self.data_path("eval_file", "eval.jsonl"),
            "mix_report": self.data_path("mix_report", "mix_report.json"),
            "isolation_report": self.data_path("isolation_report", "isolation_report.json"),
        }
        core_records: dict[str, dict[str, Any]] = {}
        for role, path in paths.items():
            if path is None:
                continue
            rec = self.add_file(role, path)
            if rec is not None:
                if not _path_within(Path(rec["path"]), self.package_dir):
                    self.log.add(
                        "data_file_outside_package_dir",
                        f"{role} file escapes package_dir",
                        example=rec["path"],
                    )
                core_records[role] = rec
        if not all(r in core_records for r in ("train", "rlcd", "eval", "mix_report", "isolation_report")):
            return False

        expected = self.spec.get("expected_hashes", {})
        if expected is not None:
            if not isinstance(expected, Mapping):
                self.log.add("expected_hashes_invalid", "spec.expected_hashes must be an object")
            else:
                aliases = {
                    "train": ("train", "train_file", "train.jsonl"),
                    "rlcd": ("rlcd", "rlcd_file", "rlcd_pairs.jsonl"),
                    "eval": ("eval", "eval_file", "eval.jsonl"),
                    "mix_report": ("mix_report", "mix_report.json"),
                    "isolation_report": ("isolation_report", "isolation_report.json"),
                }
                for role, keys in aliases.items():
                    exp_val = _MISSING
                    for k in keys:
                        if k in expected:
                            exp_val = expected[k]
                            break
                    if exp_val is not _MISSING:
                        self.check_expected_hash(
                            expected=exp_val,
                            actual=core_records[role]["sha256"],
                            code_prefix=f"{role}_file",
                            label=f"{role} file",
                            example=core_records[role]["path"],
                        )
        try:
            self.train_rows = _load_jsonl_objects(Path(core_records["train"]["path"]))
        except (OSError, ValueError) as exc:
            self.log.add("train_file_invalid", f"train.jsonl is invalid: {exc}")
            self.train_rows = []
        try:
            self.rlcd_rows = _load_jsonl_objects(Path(core_records["rlcd"]["path"]))
        except (OSError, ValueError) as exc:
            self.log.add("rlcd_file_invalid", f"rlcd_pairs.jsonl is invalid: {exc}")
            self.rlcd_rows = []
        try:
            self.eval_rows = _load_jsonl_objects(Path(core_records["eval"]["path"]))
        except (OSError, ValueError) as exc:
            self.log.add("eval_file_invalid", f"eval.jsonl is invalid: {exc}")
            self.eval_rows = []
        try:
            self.mix_report = _safe_load_json(Path(core_records["mix_report"]["path"]))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.log.add("mix_report_invalid", f"mix_report.json is invalid: {exc}")
            self.mix_report = None
        if not isinstance(self.mix_report, Mapping):
            if self.mix_report is not None:
                self.log.add("mix_report_not_object", "mix_report.json root must be a JSON object")
            self.mix_report = None
        try:
            self.isolation_report = _safe_load_json(Path(core_records["isolation_report"]["path"]))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.log.add("isolation_report_invalid", f"isolation_report.json is invalid: {exc}")
            self.isolation_report = None
        if not isinstance(self.isolation_report, Mapping):
            if self.isolation_report is not None:
                self.log.add("isolation_report_not_object", "isolation_report.json root must be a JSON object")
            self.isolation_report = None
        self.report["checks"]["files"] = {
            "train_rows": len(self.train_rows),
            "rlcd_rows": len(self.rlcd_rows),
            "eval_rows": len(self.eval_rows),
            "hashes": {k: v["sha256"] for k, v in core_records.items()},
        }
        return True

    # ------------------------------------------------------------- row schema
    @staticmethod
    def extract_target_actions(target: Any, target_kind: Any, chunk_len: Any) -> tuple[list[dict[str, Any]], str | None]:
        if not isinstance(target, Mapping):
            return [], "target must be an object"
        if target.get("action") is not None and target.get("actions") is not None:
            return [], "target cannot supply both action and actions"
        kind = str(target_kind or "").strip()
        if kind == "single":
            action = target.get("action")
            if not isinstance(action, Mapping):
                return [], "single target must contain action object"
            if chunk_len is not None and chunk_len not in (1, "1"):
                return [], "single target chunk_len must be 1"
            return [dict(action)], None
        if kind == "chunk":
            actions = target.get("actions")
            if not isinstance(actions, list) or not actions:
                return [], "chunk target must contain non-empty actions list"
            if any(not isinstance(a, Mapping) for a in actions):
                return [], "chunk actions must all be objects"
            if not isinstance(chunk_len, int) or isinstance(chunk_len, bool):
                return [], "chunk target needs integer chunk_len"
            if chunk_len != len(actions):
                return [], "chunk_len must equal number of actions"
            if chunk_len < 1 or chunk_len > 3:
                return [], "formal v2 chunk_len must be in 1..3"
            return [dict(a) for a in actions], None
        return [], "target_kind must be 'single' or 'chunk'"

    @staticmethod
    def row_action_signature(actions: Sequence[Mapping[str, Any]]) -> str:
        return canonical_json_sha256(list(actions))

    def _validate_replay_row(
        self, rid: str, row: Mapping[str, Any], cur_sha: str | None
    ) -> None:
        """Validate a general_qa replay row without any action-format assumptions."""
        meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
        record_type = _normalise_scalar_text(row.get("record_type", "")).lower()
        if record_type != GENERAL_QA_RECORD_TYPE:
            self.log.add(
                "replay_invalid_record_type",
                f"replay row record_type must be {GENERAL_QA_RECORD_TYPE!r}",
                example=f"{rid}:{record_type}",
            )
        schema_view = _normalise_scalar_text(row.get("schema_view", ""))
        if schema_view != REPLAY_QA_SCHEMA_VIEW:
            self.log.add(
                "replay_invalid_schema_view",
                f"replay row schema_view must be {REPLAY_QA_SCHEMA_VIEW!r}",
                example=f"{rid}:{schema_view}",
            )
        target_kind = _normalise_scalar_text(row.get("target_kind", "")).lower()
        if target_kind != GENERAL_QA_RECORD_TYPE:
            self.log.add(
                "replay_invalid_target_kind",
                "replay row target_kind must be 'general_qa', never single/chunk",
                example=f"{rid}:{target_kind}",
            )
        if not meta:
            self.log.add(
                "replay_meta_missing",
                "replay row needs meta with not_action_target:true and image_sha256",
                example=rid,
            )
        if meta.get("not_action_target") is not True:
            self.log.add(
                "replay_not_action_target_missing",
                "replay row meta.not_action_target must be true",
                example=rid,
            )
        meta_record_type = _normalise_scalar_text(meta.get("record_type", "")).lower()
        if "record_type" in meta and meta_record_type != GENERAL_QA_RECORD_TYPE:
            self.log.add(
                "replay_meta_record_type_mismatch",
                "replay row meta.record_type is inconsistent",
                example=rid,
            )
        meta_schema = _normalise_scalar_text(meta.get("schema_view", ""))
        if "schema_view" in meta and meta_schema != REPLAY_QA_SCHEMA_VIEW:
            self.log.add(
                "replay_meta_schema_view_mismatch",
                "replay row meta.schema_view is inconsistent",
                example=rid,
            )
        for container_name, container in (("row", row), ("meta", meta)):
            for key in REPLAY_FORBIDDEN_ACTION_KEYS:
                if key in container and container[key] not in (None, [], "", {}):
                    self.log.add(
                        "replay_forbidden_action_keys",
                        f"replay row must not carry action-format key {key!r}",
                        example=f"{rid}:{container_name}.{key}",
                    )
        if row.get("confidence") is not None:
            self.log.add(
                "replay_confidence_not_allowed",
                "general_qa replay confidence must be null (confidence head is masked)",
                example=rid,
            )
        if row.get("rlcd_negatives"):
            self.log.add(
                "replay_rlcd_negatives_not_allowed",
                "general_qa replay rows must not carry RLCD action negatives",
                example=rid,
            )
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not normalize_task_text(prompt).strip():
            prompt = row.get("task")
        if not isinstance(prompt, str) or not normalize_task_text(prompt).strip():
            self.log.add(
                "replay_missing_prompt",
                "general_qa replay row needs non-empty prompt/task",
                example=rid,
            )
        answer = row.get("answer")
        if not isinstance(answer, str) or not normalize_task_text(answer).strip():
            self.log.add(
                "replay_missing_answer",
                "general_qa replay row needs non-empty answer",
                example=rid,
            )
        if not _normalise_scalar_text(row.get("source_dataset", "")):
            self.log.add(
                "replay_source_missing",
                "general_qa replay row needs source_dataset provenance",
                example=rid,
            )
        raw_license = row.get("license")
        license_text = (
            _normalise_scalar_text(raw_license) if isinstance(raw_license, str) else ""
        )
        canonical_license = _REPLAY_LICENSE_LOOKUP.get(license_text.lower())
        if canonical_license is None:
            self.log.add(
                "replay_invalid_license",
                f"general_qa replay license must be one of {list(REPLAY_ALLOWED_LICENSES)}",
                example=f"{rid}:{raw_license}",
            )
        if "license" in meta:
            meta_license_raw = meta.get("license")
            meta_license_text = (
                _normalise_scalar_text(meta_license_raw)
                if isinstance(meta_license_raw, str)
                else ""
            )
            meta_canonical = _REPLAY_LICENSE_LOOKUP.get(meta_license_text.lower())
            if meta_canonical is None:
                self.log.add(
                    "replay_invalid_license",
                    "replay meta.license is not in the replay allowlist",
                    example=f"{rid}:meta.license",
                )
            elif canonical_license is not None and meta_canonical != canonical_license:
                self.log.add(
                    "replay_license_mismatch",
                    "replay row license and meta.license disagree",
                    example=rid,
                )
        attribution = row.get("attribution")
        if not isinstance(attribution, str) or not attribution.strip():
            self.log.add(
                "replay_attribution_missing",
                "general_qa replay row needs non-empty attribution",
                example=rid,
            )
        if "attribution" in meta:
            meta_attr = meta.get("attribution")
            if not isinstance(meta_attr, str) or not meta_attr.strip():
                self.log.add(
                    "replay_attribution_missing",
                    "general_qa replay meta.attribution must be non-empty when present",
                    example=rid,
                )
            elif (
                isinstance(attribution, str)
                and attribution.strip()
                and meta_attr.strip() != attribution.strip()
            ):
                self.log.add(
                    "replay_attribution_mismatch",
                    "replay row attribution and meta.attribution disagree",
                    example=rid,
                )
        expected_top = row.get("image_sha256")
        top_text = (
            _normalise_scalar_text(expected_top) if isinstance(expected_top, str) else ""
        )
        if not _is_hex64(top_text):
            self.log.add(
                "replay_image_sha_missing",
                "general_qa replay row needs a 64-hex image_sha256",
                example=rid,
            )
        elif cur_sha is not None and top_text.lower() != cur_sha:
            self.log.add(
                "replay_image_sha_mismatch",
                "replay row image_sha256 does not match image bytes",
                example=rid,
            )
        meta_sha_raw = meta.get("image_sha256")
        meta_sha = (
            _normalise_scalar_text(meta_sha_raw) if isinstance(meta_sha_raw, str) else ""
        )
        if not _is_hex64(meta_sha):
            self.log.add(
                "replay_meta_image_sha_missing",
                "general_qa replay row needs meta.image_sha256 (64-hex)",
                example=rid,
            )
        elif cur_sha is not None and meta_sha.lower() != cur_sha:
            self.log.add(
                "replay_meta_image_sha_mismatch",
                "replay meta.image_sha256 does not match image bytes",
                example=rid,
            )
        elif _is_hex64(top_text) and top_text.lower() != meta_sha.lower():
            self.log.add(
                "replay_image_sha_mismatch",
                "replay row image_sha256 and meta.image_sha256 disagree",
                example=rid,
            )
        size = row.get("screen_size")
        if size is not None:
            valid_size = (
                isinstance(size, (list, tuple))
                and len(size) == 2
                and all(
                    isinstance(v, int) and not isinstance(v, bool) and v > 0
                    for v in size
                )
            )
            if not valid_size:
                self.log.add(
                    "replay_invalid_screen_size",
                    "replay screen_size must be [positive_width, positive_height]",
                    example=rid,
                )

    def validate_train_rows(self) -> None:
        if not self.train_rows:
            self.log.add("train_empty", "train.jsonl must contain at least one row")
            return
        root = self.allowed_roots
        path_report = {"checked": 0, "current_images_hashed": 0, "previous_images_hashed": 0}
        for idx, row in enumerate(self.train_rows):
            if not isinstance(row, Mapping):
                self.log.add("invalid_train_row", "train row must be a JSON object", example=f"row {idx + 1}")
                continue
            rid_raw = row.get("id")
            rid = _normalise_scalar_text(rid_raw) if rid_raw is not None else ""
            if not rid:
                self.log.add("train_row_missing_id", "train row is missing a stable id", example=f"row {idx + 1}")
                rid = f"<row:{idx + 1}>"
            if rid in self.row_by_id:
                self.log.add("duplicate_row_ids", "train row ids must be unique", example=rid)
            else:
                self.row_by_id[rid] = row

            if has_review_blocker(row):
                self.log.add("row_review_not_approved", "train row has a blocked review decision", example=rid)
            is_replay = looks_like_replay_row(row)
            if not is_replay:
                task_raw = row.get("task")
                if not isinstance(task_raw, str) or not normalize_task_text(task_raw).strip():
                    self.log.add("missing_task_text", "every train row must include strict non-empty task text", example=rid)
            instruction = row.get("instruction")
            if instruction is not None and (
                not isinstance(instruction, str) or not normalize_task_text(instruction).strip()
            ):
                self.log.add("missing_instruction_text", "train row instruction must be non-empty when present", example=rid)

            if not is_replay:
                domain = _normalise_scalar_text(row.get("domain", ""))
                if domain not in ALLOWED_DOMAINS:
                    self.log.add("invalid_domain", "train row has unknown/empty domain", example=f"{rid}:{domain}")

            source_tokens: list[str] = []
            for value in (
                row.get("source_dataset"),
                row.get("source"),
                _get_dotted(row, "meta.source_label"),
                _get_dotted(row, "meta.source_type"),
            ):
                if value is not _MISSING and value is not None:
                    source_tokens.append(_normalise_scalar_text(value).lower())
            for value in (
                _get_dotted(row, "meta.synthetic"),
                _get_dotted(row, "meta.is_synthetic"),
                _get_dotted(row, "meta.is_mock"),
                _get_dotted(row, "meta.pending_review"),
            ):
                if value is True:
                    source_tokens.append("true-synthetic-marker")
            if any(tok in " ".join(source_tokens) for tok in BANNED_SOURCE_TOKENS):
                self.log.add(
                    "row_excluded_simulation_or_pending_source",
                    "train row references a synthetic/mock/pending source",
                    example=rid,
                )

            path_report["checked"] += 1
            cur_path, _ = self.resolve_image_ref(
                row.get("image"),
                base_dir=self.package_dir,
                roots=root,
                missing_code="missing_current_observation",
                outside_code="current_observation_outside_allowed_roots",
                label="current observation",
            )
            cur_sha: str | None = None
            if cur_path is not None:
                cur_sha = self.record_image(cur_path, "train:current")
                if cur_sha is not None:
                    path_report["current_images_hashed"] += 1
                    self.row_current_hashes[rid] = cur_sha
                    meta = row.get("meta")
                    if isinstance(meta, Mapping) and meta.get("image_sha256"):
                        exp_meta = _normalise_scalar_text(meta.get("image_sha256")).lower()
                        if exp_meta != cur_sha:
                            self.log.add(
                                "row_meta_image_hash_mismatch",
                                "meta.image_sha256 does not match current observation bytes",
                                example=rid,
                            )

            prev_raw = row.get("prev_image")
            if prev_raw not in (None, ""):
                prev_path, _ = self.resolve_image_ref(
                    prev_raw,
                    base_dir=self.package_dir,
                    roots=root,
                    missing_code="missing_previous_observation",
                    outside_code="previous_observation_outside_allowed_roots",
                    label="previous observation",
                )
                if prev_path is not None:
                    prev_sha = self.record_image(prev_path, "train:previous")
                    if prev_sha is not None:
                        path_report["previous_images_hashed"] += 1
                        self.row_prev_hashes[rid] = prev_sha
                        meta = row.get("meta")
                        if isinstance(meta, Mapping) and meta.get("prev_image_sha256"):
                            exp_meta = _normalise_scalar_text(meta.get("prev_image_sha256")).lower()
                            if exp_meta != prev_sha:
                                self.log.add(
                                    "row_meta_prev_image_hash_mismatch",
                                    "meta.prev_image_sha256 does not match previous observation bytes",
                                    example=rid,
                                )

            if is_replay:
                self._validate_replay_row(rid, row, cur_sha)
                self.replay_ids.add(rid)
                continue

            target_kind = row.get("target_kind")
            chunk_len = row.get("chunk_len")
            obs_images = _get_dotted(row, "meta.obs_images")
            private = _get_dotted(row, "meta.intermediate_sha256") is not _MISSING
            if private:
                refs = intermediate_refs(row)
                if not refs or obs_images is not _MISSING or target_kind != "chunk" or chunk_len != 3:
                    self.log.add("invalid_chunk_observations", "expected two digests for a triple", example=rid)
                obs_images = refs
            if obs_images is not _MISSING:
                if not isinstance(obs_images, list):
                    self.log.add("invalid_chunk_observations", "meta.obs_images must be a list", example=rid)
                else:
                    for ref in obs_images:
                        path, _ = self.resolve_image_ref(
                            ref, base_dir=self.package_dir, roots=root,
                            missing_code="missing_chunk_observation",
                            outside_code="chunk_observation_outside_allowed_roots",
                            label="chunk observation",
                        )
                        if path is not None:
                            digest = self.record_image(path, "train:chunk")
                            if private and digest != Path(ref).name:
                                self.log.add("chunk_observation_hash_mismatch",
                                             "intermediate observation bytes changed", example=rid)
            actions, err = self.extract_target_actions(row.get("target"), target_kind, chunk_len)
            if err:
                self.log.add("invalid_target_action", err, example=rid)
                continue
            if not actions:
                continue
            invalid_action = False
            for action in actions:
                try:
                    validate_v3_action(action)
                except Exception as exc:  # very small protocol guard; any failure blocks
                    self.log.add("invalid_target_action", f"action failed v3 validation: {exc}", example=rid)
                    invalid_action = True
                    break
            if invalid_action:
                continue
            try:
                if "action_tokens" in row or "compact_v2" in row:
                    from training.v2_data_mixer import validate_roundtrips

                    validate_roundtrips(row)
                elif row["target"].get("compact"):
                    # Older records can supply the trainer's text fallback directly.
                    plans = parse_compact_plans_v2(row["target"]["compact"], 1001, 1001)
                    if [validate_v3_action(p.action.to_dict()) for p in plans] != actions:
                        raise ValueError("target.compact does not match actions")
            except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
                self.log.add("inconsistent_training_target", f"inconsistent action encodings: {exc}", example=rid)
            # Keep checking the structured actions for conflicts even on a text mismatch.
            self.row_actions[rid] = actions
            self.row_action_sigs[rid] = self.row_action_signature(actions)
        self.report["checks"]["paths"] = path_report

    # ---------------------------------------------------------------- RLCD
    def validate_rlcd_rows(self) -> None:
        rlcd_report = {"rows": len(self.rlcd_rows), "valid": 0, "unknown_positive": 0}
        if not self.rlcd_rows and self.policy.get("require_rlcd"):
            self.log.add("rlcd_empty", "RLCD pairs file must contain pairs for formal release")
        for idx, pair in enumerate(self.rlcd_rows):
            if not isinstance(pair, Mapping):
                self.log.add("invalid_rlcd_row", "RLCD row must be an object", example=f"row {idx + 1}")
                continue
            pair_id = _normalise_scalar_text(pair.get("pair_id", f"rlcd-{idx + 1}"))
            positive_id = _normalise_scalar_text(pair.get("positive_id", ""))
            pos_row = self.row_by_id.get(positive_id)
            if pos_row is None:
                self.log.add("rlcd_unknown_positive", "RLCD pair positive_id is not in train rows", example=pair_id)
                rlcd_report["unknown_positive"] += 1
                continue
            img_path, _ = self.resolve_image_ref(
                pair.get("image"),
                base_dir=self.package_dir,
                roots=self.allowed_roots,
                missing_code="missing_rlcd_image",
                outside_code="rlcd_image_outside_allowed_roots",
                label="RLCD pair image",
            )
            pair_sha = self.record_image(img_path, "rlcd:image") if img_path is not None else None
            train_sha = self.row_current_hashes.get(positive_id)
            if pair_sha is not None and train_sha is not None and pair_sha != train_sha:
                self.log.add(
                    "rlcd_image_not_positive_image",
                    "RLCD pair image hash does not match its positive train row image",
                    example=pair_id,
                )
            positive = pair.get("positive")
            negative = pair.get("negative")
            if not isinstance(positive, Mapping) or not isinstance(negative, Mapping):
                self.log.add("rlcd_invalid_pair", "RLCD pair needs positive and negative objects", example=pair_id)
                continue
            pos_target = positive.get("target")
            pos_actions, pos_err = self.extract_target_actions(
                pos_target, pos_row.get("target_kind"), pos_row.get("chunk_len")
            )
            if pos_err:
                self.log.add("rlcd_positive_target_invalid", pos_err, example=pair_id)
            elif pos_actions and positive_id in self.row_action_sigs:
                if self.row_action_signature(pos_actions) != self.row_action_sigs[positive_id]:
                    self.log.add(
                        "rlcd_positive_target_mismatch",
                        "RLCD positive target does not match train row target",
                        example=pair_id,
                    )
            if negative.get("is_positive") is not False:
                self.log.add("rlcd_negative_marked_positive", "RLCD negative must explicitly set is_positive:false", example=pair_id)
            neg_reward = _number(negative.get("reward"))
            if neg_reward is None or neg_reward > 0:
                self.log.add("rlcd_negative_reward_invalid", "RLCD negative reward must be numeric <= 0", example=pair_id)
            neg_target = negative.get("target")
            if not isinstance(neg_target, Mapping):
                self.log.add("rlcd_negative_target_missing", "RLCD negative needs a target object", example=pair_id)
            else:
                neg_actions, neg_err = self.extract_target_actions(
                    neg_target, pos_row.get("target_kind"), pos_row.get("chunk_len")
                )
                if not neg_err and neg_actions and positive_id in self.row_action_sigs:
                    if self.row_action_signature(neg_actions) == self.row_action_sigs[positive_id]:
                        self.log.add(
                            "rlcd_negative_equals_positive",
                            "RLCD negative target equals positive target",
                            example=pair_id,
                        )
            rlcd_report["valid"] += 1
        if self.policy.get("min_rlcd_pairs", 0) > len(self.rlcd_rows):
            self.log.add(
                "rlcd_pairs_below_min",
                f"RLCD pair count {len(self.rlcd_rows)} is below policy min {self.policy.get('min_rlcd_pairs')}",
            )
        self.report["checks"]["rlcd"] = rlcd_report

    # --------------------------------------------------------- row review
    def _validate_operator_audit(self, cfg: Mapping[str, Any], section: dict[str, Any]) -> None:
        raw = cfg.get("operator_audit_file", cfg.get("operator_audit"))
        expected_sha = cfg.get("operator_audit_sha256")
        if isinstance(raw, Mapping):
            expected_sha = raw.get("sha256") or raw.get("file_sha256") or expected_sha
            raw = raw.get("file", raw.get("path"))
        rec = self.verify_evidence_file(
            role="row_review:operator_audit",
            path_value=raw,
            expected_sha=expected_sha,
            code_prefix="row_review_operator_audit",
            label="row review operator audit",
        )
        info: dict[str, Any] = {
            "bound": rec is not None,
            "path": rec.get("path") if rec else None,
            "sha256": rec.get("sha256") if rec else None,
            "valid_json": False,
        }
        section["operator_audit"] = info
        if rec is None:
            return
        path = Path(str(rec["path"]))
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError:
            self.log.add("row_review_operator_audit_invalid", "operator audit file cannot be read as UTF-8")
            return
        if not text.strip():
            self.log.add("row_review_operator_audit_invalid", "operator audit file is empty")
            return
        doc: Any = None
        if path.suffix.lower() == ".json":
            try:
                doc = json.loads(text)
            except json.JSONDecodeError as exc:
                self.log.add("row_review_operator_audit_invalid", f"operator audit file is invalid JSON: {exc}")
                return
        else:
            stripped = text.strip()
            if stripped.startswith(("{", "[")):
                try:
                    doc = json.loads(stripped)
                except json.JSONDecodeError:
                    doc = None
        if doc is not None:
            if not isinstance(doc, (Mapping, list)) or (isinstance(doc, Mapping) and not doc) or (isinstance(doc, list) and not doc):
                self.log.add("row_review_operator_audit_invalid", "operator audit JSON must be a non-empty object or array")
                return
            info["valid_json"] = True
            for code, message, example in _automated_success_issues(doc):
                self.log.add(
                    "row_review_operator_audit_masquerades_execution_success",
                    message,
                    example=example,
                )

    def _validate_sample_review(self, cfg: Mapping[str, Any], section: dict[str, Any]) -> None:
        raw_sr = cfg.get("sample_review")
        sr_file: Any = cfg.get("sample_review_file")
        sr_sha: Any = cfg.get("sample_review_sha256", cfg.get("sample_review_file_sha256"))
        threshold: Any = None
        for key in (
            "sample_pass_rate_threshold",
            "sample_review_pass_rate_threshold",
            "min_sample_pass_rate",
            "sample_review_threshold",
            "pass_rate_threshold",
            "min_pass_rate",
            "sample_pass_rate",
        ):
            if key in cfg and cfg.get(key) is not None:
                threshold = cfg.get(key)
                break
        inline_records: Any = None
        if isinstance(raw_sr, Mapping):
            file_val = raw_sr.get("file", raw_sr.get("path", raw_sr.get("manifest_file")))
            if file_val is not None:
                if sr_file is None:
                    sr_file = file_val
                if sr_sha is None:
                    sr_sha = raw_sr.get("sha256", raw_sr.get("file_sha256"))
            if threshold is None:
                for key in (
                    "pass_rate_threshold",
                    "min_pass_rate",
                    "sample_pass_rate_threshold",
                    "sample_pass_rate",
                    "threshold",
                ):
                    if key in raw_sr and raw_sr.get(key) is not None:
                        threshold = raw_sr.get(key)
                        break
            for key in ("records", "samples", "sample_reviews", "batches"):
                if key in raw_sr:
                    inline_records = raw_sr.get(key)
                    break
        elif isinstance(raw_sr, (str, os.PathLike)) and str(raw_sr).strip():
            if sr_file is None:
                sr_file = raw_sr
        elif isinstance(raw_sr, (list, tuple)):
            inline_records = list(raw_sr)
        if threshold is None:
            threshold = DEFAULT_SAMPLE_PASS_RATE_THRESHOLD
        sr_rec: dict[str, Any] | None = None
        records: Any = inline_records
        metadata: dict[str, Any] = {}
        if sr_file is not None and str(sr_file).strip():
            sr_rec = self.verify_evidence_file(
                role="row_review:sample_review",
                path_value=sr_file,
                expected_sha=sr_sha,
                code_prefix="row_review_sample_review",
                label="row review sample review",
            )
            if sr_rec is not None:
                try:
                    records, metadata = _load_sample_review_file(Path(str(sr_rec["path"])))
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    self.log.add("row_review_sample_review_invalid", f"cannot parse sample review file: {exc}")
                    records = []
        if records is None:
            self.log.add("row_review_sample_review_missing", "batch-sampled admission requires sample_review sign-off records")
            records = []
        required_sources = [str(s["id"]) for s in self.sources]
        source_row_counts = Counter(self.row_source_ids.values())
        errors, stats = validate_sample_review_records(
            records,
            required_sources,
            pass_rate_threshold=threshold,
            row_by_id=self.row_by_id,
            row_source_ids=self.row_source_ids,
            source_row_counts=dict(source_row_counts),
        )
        for item in errors:
            self.log.add(item["code"], item["message"], example=item.get("example"))
        section["sample_review"] = {
            **stats,
            "bound": sr_rec is not None or inline_records is not None,
            "path": sr_rec.get("path") if sr_rec else None,
            "sha256": sr_rec.get("sha256") if sr_rec else None,
            "file_metadata_keys": sorted(metadata.keys()),
        }

    def validate_row_review(self) -> None:
        cfg = self.spec.get("row_review")
        section: dict[str, Any] = {
            "configured": bool(cfg),
            "mode": None,
            "method": None,
            "batch_sampled": False,
            "manifest_rows": 0,
            "matched_rows": 0,
            "missing_review_ids": 0,
            "unreviewed_extra_ids": 0,
            "image_hash_mismatches": 0,
            "prev_image_hash_mismatches": 0,
            "ownership_conflicts": 0,
            "row_hash_mismatches": 0,
            "train_sha_bound": False,
        }
        self.report["checks"]["row_review"] = section
        if not isinstance(cfg, Mapping):
            self.log.add("row_review_missing", "spec.row_review audit configuration and evidence are required")
            return
        method_raw = cfg.get("method", cfg.get("review_method"))
        method = _normalise_scalar_text(method_raw).lower()
        if method in ALLOWED_LINE_BY_LINE_ROW_REVIEW_METHODS:
            self.review_mode = "line_by_line_human_review"
        elif method in ALLOWED_BATCH_ROW_REVIEW_METHODS:
            self.review_mode = BATCH_SAMPLED_ROW_REVIEW_METHOD
        else:
            self.review_mode = "invalid"
            self.log.add(
                "row_review_method_not_human",
                "row review must be approved human line-by-line or batch-sampled operator admission, not format/model approval",
                example=str(method_raw),
            )
        section["method"] = method
        section["mode"] = self.review_mode
        section["batch_sampled"] = self.review_mode == BATCH_SAMPLED_ROW_REVIEW_METHOD
        self.check_reviewer(cfg.get("reviewer"), "row_review_reviewer_not_human", "row_review.reviewer")
        self.check_date(cfg.get("reviewed_at"), "row_review_date_invalid", "row_review.reviewed_at")
        self.verify_evidence_file(
            role="row_review:evidence",
            path_value=cfg.get("evidence_file", cfg.get("evidence")),
            expected_sha=cfg.get("evidence_sha256"),
            code_prefix="row_review:evidence",
            label="row review",
        )
        if self.review_mode == BATCH_SAMPLED_ROW_REVIEW_METHOD:
            self._validate_operator_audit(cfg, section)
            self._validate_sample_review(cfg, section)
        manifest_path = cfg.get("manifest_file", cfg.get("manifest"))
        if manifest_path is None or not str(manifest_path).strip():
            self.log.add("row_review_manifest_missing", "row review manifest_file is required")
            return
        mpath = _resolve_relative(self.spec_dir, manifest_path)
        if not mpath.is_file():
            self.log.add("row_review_manifest_missing", "row review manifest does not exist", example=str(manifest_path))
            return
        rec = self.add_file("row_review_manifest", mpath)
        if rec is None:
            return
        self.check_expected_hash(
            expected=cfg.get("manifest_sha256"),
            actual=rec["sha256"],
            code_prefix="row_review_manifest",
            label="row review manifest",
            example=str(manifest_path),
        )
        try:
            entries, metadata = _load_review_manifest(mpath)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.log.add("row_review_manifest_invalid", f"cannot parse row review manifest: {exc}")
            return
        for key, allowed in (
            ("method", ALLOWED_ROW_REVIEW_METHODS),
            ("review_method", ALLOWED_ROW_REVIEW_METHODS),
        ):
            if key in metadata and _normalise_scalar_text(metadata.get(key)).lower() not in allowed:
                self.log.add("row_review_manifest_method_not_human", "manifest metadata method is not an approved human/operator review method")
        if "reviewer" in metadata:
            self.check_reviewer(metadata.get("reviewer"), "row_review_reviewer_not_human", "row review metadata reviewer")
        if "reviewed_at" in metadata:
            self.check_date(metadata.get("reviewed_at"), "row_review_date_invalid", "row review metadata date")

        train_sha_expected = (
            cfg.get("train_sha256")
            or cfg.get("train_file_sha256")
            or metadata.get("train_sha256")
            or metadata.get("train_file_sha256")
        )

        train_sha_actual = self.files.get("train", {}).get("sha256")
        if train_sha_expected is not None and str(train_sha_expected).strip():
            self.check_expected_hash(
                expected=train_sha_expected,
                actual=train_sha_actual or "",
                code_prefix="row_review_train",
                label="reviewed train file",
                example=str(self.spec.get("train_file", "train.jsonl")),
            )
            section["train_sha_bound"] = bool(train_sha_actual and str(train_sha_expected).strip().lower() == train_sha_actual)

        section["manifest_rows"] = len(entries)
        review_by_id: dict[str, Mapping[str, Any]] = {}
        duplicate_review_ids = 0
        for idx, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                self.log.add("row_review_entry_invalid", "row review entry must be an object", example=f"row {idx + 1}")
                continue
            rid = _normalise_scalar_text(entry.get("id", ""))
            if not rid:
                self.log.add("row_review_entry_missing_id", "row review entry is missing id", example=f"row {idx + 1}")
                continue
            if rid in review_by_id:
                duplicate_review_ids += 1
                self.log.add("row_review_duplicate_id", "row review contains duplicate ids", example=rid)
                continue
            review_by_id[rid] = entry
        if duplicate_review_ids:
            section["duplicate_review_ids"] = duplicate_review_ids

        train_ids = set(self.row_by_id)
        replay_ids = {
            rid for rid, row in self.row_by_id.items() if is_general_qa_row(row)
        }
        action_train_ids = train_ids - replay_ids
        review_ids = set(review_by_id)
        missing_ids = sorted(action_train_ids - review_ids)
        extra_ids = sorted(review_ids - train_ids)
        section["missing_review_ids"] = len(missing_ids)
        section["unreviewed_extra_ids"] = len(extra_ids)
        section["replay_rows_validated_separately"] = len(replay_ids)
        for rid in missing_ids[:10]:
            self.log.add("row_review_missing_id", "train row has no line-by-line reviewed entry", example=rid, count=len(missing_ids))
        if len(missing_ids) > 10:
            self.log.add("row_review_missing_id", "train row has no line-by-line reviewed entry", count=len(missing_ids) - 10)
        if extra_ids:
            for rid in extra_ids[:10]:
                self.log.add("row_review_extra_id", "row review manifest contains id not in train file", example=rid, count=len(extra_ids))

        all_entries_have_row_sha = bool(review_by_id) and all(
            _is_hex64(e.get("row_sha256")) for e in review_by_id.values()
        )
        if train_sha_expected is None and not all_entries_have_row_sha:
            self.log.add(
                "row_review_unbound",
                "review manifest must bind train content via row_review.train_sha256 or per-row row_sha256",
            )
        if train_sha_expected is None and review_by_id and not all_entries_have_row_sha:
            # already recorded above
            pass

        ownership: dict[str, str] = {}
        for rid in sorted(train_ids & review_ids):
            row = self.row_by_id[rid]
            if is_general_qa_row(row):
                # Action row-review gates remain strict for action rows; replay
                # rows are validated by the replay schema/license/image gates.
                continue
            entry = review_by_id[rid]
            source_id = _normalise_scalar_text(entry.get("source_id", ""))
            row_source = self.row_source_ids.get(rid)
            if not source_id:
                self.log.add("row_review_source_missing", "review entry must declare source_id ownership", example=rid)
            elif row_source is not None and source_id != row_source:
                self.log.add(
                    "row_review_source_mismatch",
                    "review entry source_id does not match row source",
                    example=f"{rid}:{source_id}!={row_source}",
                )
            decision_raw = entry.get("decision", entry.get("review_status"))
            decision = _normalise_scalar_text(decision_raw).lower() if decision_raw is not None else ""
            if decision not in APPROVED_STATUSES:
                self.log.add(
                    "row_review_not_approved",
                    "reviewed row must have explicit approved decision",
                    example=f"{rid}:{decision_raw}",
                )
            for key, allowed in (("method", ALLOWED_ROW_REVIEW_METHODS), ("review_method", ALLOWED_ROW_REVIEW_METHODS)):
                if key in entry and _normalise_scalar_text(entry.get(key)).lower() not in allowed:
                    self.log.add("row_review_entry_method_not_human", "row review entry method is not an approved human/operator review method", example=rid)
            if "reviewer" in entry:
                self.check_reviewer(entry.get("reviewer"), "row_review_reviewer_not_human", "row review entry reviewer")
            if "reviewed_at" in entry:
                self.check_date(entry.get("reviewed_at"), "row_review_date_invalid", "row review entry reviewed_at")

            image_sha = _normalise_scalar_text(entry.get("image_sha256", "")).lower()
            actual_image_sha = self.row_current_hashes.get(rid)
            if not _is_hex64(image_sha):
                self.log.add("row_review_image_hash_missing", "review entry needs current image_sha256", example=rid)
                section["image_hash_mismatches"] += 1
            elif actual_image_sha is None or image_sha != actual_image_sha:
                self.log.add(
                    "row_review_image_hash_mismatch",
                    "current observation hash does not match reviewed image_sha256",
                    example=rid,
                )
                section["image_hash_mismatches"] += 1

            if source_id and image_sha:
                prev_owner = ownership.get(image_sha)
                if prev_owner is not None and prev_owner != source_id:
                    self.log.add(
                        "image_ownership_conflict",
                        "same image hash is attributed to multiple sources",
                        example=f"{image_sha[:12]}:{prev_owner}!={source_id}",
                    )
                    section["ownership_conflicts"] += 1
                else:
                    ownership[image_sha] = source_id

            prev_expected_raw = entry.get("prev_image_sha256")
            prev_expected = (
                _normalise_scalar_text(prev_expected_raw).lower()
                if prev_expected_raw is not None and str(prev_expected_raw).strip()
                else None
            )
            actual_prev_sha = self.row_prev_hashes.get(rid)
            if actual_prev_sha is not None:
                if not prev_expected or not _is_hex64(prev_expected):
                    self.log.add("row_review_prev_hash_missing", "review entry must bind previous observation hash", example=rid)
                    section["prev_image_hash_mismatches"] += 1
                elif prev_expected != actual_prev_sha:
                    self.log.add(
                        "row_review_prev_image_hash_mismatch",
                        "previous observation hash does not match reviewed prev_image_sha256",
                        example=rid,
                    )
                    section["prev_image_hash_mismatches"] += 1
                if prev_expected and source_id:
                    prev_owner = ownership.get(prev_expected)
                    if prev_owner is not None and prev_owner != source_id:
                        self.log.add(
                            "image_ownership_conflict",
                            "previous image hash is attributed to multiple sources",
                            example=f"{prev_expected[:12]}:{prev_owner}!={source_id}",
                        )
                        section["ownership_conflicts"] += 1
                    else:
                        ownership[prev_expected] = source_id
            elif prev_expected:
                self.log.add("row_review_unexpected_prev_hash", "review entry has prev hash but train row has no prev_image", example=rid)
                section["prev_image_hash_mismatches"] += 1

            row_sha_expected = entry.get("row_sha256")
            batch_mode = self.review_mode == BATCH_SAMPLED_ROW_REVIEW_METHOD
            if row_sha_expected is None and batch_mode:
                self.log.add(
                    "row_review_row_hash_missing",
                    "batch-sampled operator review requires per-row row_sha256 anti-tamper binding",
                    example=rid,
                )
                section["row_hash_mismatches"] += 1
            elif row_sha_expected is not None:
                if not _is_hex64(row_sha_expected):
                    self.log.add("row_review_row_hash_invalid", "row_sha256 must be a 64-hex digest", example=rid)
                    section["row_hash_mismatches"] += 1
                elif str(row_sha_expected).strip().lower() != canonical_row_sha256(row):
                    self.log.add(
                        "row_review_row_hash_mismatch",
                        "train row content changed after row review (canonical row_sha256 mismatch)",
                        example=rid,
                    )
                    section["row_hash_mismatches"] += 1
            section["matched_rows"] += 1

        if train_sha_expected is None and not all_entries_have_row_sha:
            # also require binding even if review manifest empty
            pass


    # --------------------------------------------------------- frozen evals
    def _collect_eval_image_hashes(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        roots: Sequence[Path],
        containment_roots: Sequence[Path] | None = None,
        source_file: Path,
        role: str,
        missing_code: str,
        outside_code: str,
    ) -> tuple[list[str], str, list[str]]:
        hashes: list[str] = []
        missing: list[str] = []
        allowed_containment = list(containment_roots) if containment_roots is not None else list(roots)
        for row in rows:
            for ref in row_image_refs(row):
                path = resolve_image_path(ref, roots=roots, source_file=source_file)
                if path is None or not path.is_file():
                    missing.append(str(ref))
                    self.log.add(missing_code, "frozen/eval image does not exist", example=str(ref))
                    hashes.append("")
                    continue
                resolved = path.resolve()
                if not any(_path_within(resolved, root) for root in allowed_containment):
                    self.log.add(outside_code, "frozen/eval image escapes allowed roots", example=str(ref))
                    hashes.append("")
                    continue
                sha = self.record_image(resolved, role)
                if sha is None:
                    hashes.append("")
                    missing.append(str(ref))
                else:
                    hashes.append(sha)
        digest = canonical_json_sha256(hashes)
        return hashes, digest, missing

    def _train_image_paths(self, row: Mapping[str, Any]) -> list[Path]:
        """Use the exact same package-relative paths as verification and training."""
        return [_resolve_relative(self.package_dir, ref) for ref in row_image_refs(row)]

    def validate_frozen_evals(self) -> None:
        raw = self.spec.get("frozen_evals")
        section: dict[str, Any] = {"configured": 0, "sets": []}
        self.report["checks"]["frozen_evals"] = section
        if not isinstance(raw, list) or not raw:
            self.log.add("frozen_evals_missing", "spec.frozen_evals must list every frozen evaluation set")
            return
        seen_ids: set[str] = set()
        pixel_cache: dict[str, str | None] = {}
        for idx, entry in enumerate(raw):
            if not isinstance(entry, Mapping):
                self.log.add("frozen_eval_entry_invalid", "frozen_evals entry must be an object", example=str(idx))
                continue
            eid = _normalise_scalar_text(entry.get("id", f"frozen_eval_{idx}"))
            if eid in seen_ids:
                self.log.add("frozen_eval_duplicate_id", "frozen eval ids must be unique", example=eid)
            seen_ids.add(eid)
            path_raw = entry.get("path", entry.get("file"))
            if path_raw is None or not str(path_raw).strip():
                self.log.add("frozen_eval_path_missing", "frozen eval entry needs path", example=eid)
                continue
            eval_path = _resolve_relative(self.spec_dir, path_raw)
            rec = self.add_file(f"frozen_eval:{eid}", eval_path)
            if rec is None:
                continue
            self.check_expected_hash(
                expected=entry.get("sha256"),
                actual=rec["sha256"],
                code_prefix=f"frozen_eval:{eid}",
                label=f"frozen eval {eid}",
                example=str(path_raw),
            )
            try:
                rows = load_dataset(eval_path)
            except Exception as exc:
                self.log.add("frozen_eval_unreadable", f"cannot load frozen eval {eid}: {exc}", example=str(path_raw))
                continue
            if not isinstance(rows, list) or any(not isinstance(r, Mapping) for r in rows):
                self.log.add("frozen_eval_invalid_rows", f"frozen eval {eid} rows must be objects", example=str(path_raw))
                continue
            if not rows:
                self.log.add("frozen_eval_empty", "frozen eval must contain records", example=eid)
                continue
            expected_rows = entry.get("rows")
            if expected_rows is not None and (
                isinstance(expected_rows, bool) or not isinstance(expected_rows, int) or expected_rows != len(rows)
            ):
                self.log.add(
                    "frozen_eval_row_count_mismatch",
                    f"frozen eval {eid} row count does not match expected rows",
                    example=f"{expected_rows}!={len(rows)}",
                )
            eval_roots = list(self.allowed_roots)
            extra_roots = entry.get("image_roots")
            if isinstance(extra_roots, list):
                for item in extra_roots:
                    rp = _resolve_relative(self.spec_dir, item)
                    try:
                        rr = rp.resolve(strict=True)
                    except (OSError, RuntimeError):
                        self.log.add("frozen_eval_image_root_missing", "frozen eval image root missing", example=str(item))
                        continue
                    if rr.is_dir():
                        eval_roots.append(rr)
            image_hashes, image_digest, missing = self._collect_eval_image_hashes(
                rows,
                roots=eval_roots,
                source_file=eval_path,
                role=f"frozen_eval:{eid}",
                missing_code="frozen_eval_missing_image",
                outside_code="frozen_eval_image_outside_allowed_roots",
            )
            if entry.get("image_hashes_sha256") is not None:
                self.check_expected_hash(
                    expected=entry.get("image_hashes_sha256"),
                    actual=image_digest,
                    code_prefix=f"frozen_eval:{eid}:images",
                    label=f"frozen eval {eid} image hashes",
                    example=str(path_raw),
                )
            resolver = lambda r, ev_path=eval_path, roots=eval_roots: resolve_row_images(
                r, roots=roots, source_file=ev_path
            )
            try:
                audit = audit_isolation(
                    self.train_rows,
                    rows,
                    resolve_images=self._train_image_paths,
                    resolve_eval_images=resolver,
                    ignore_task_text=False,
                    _pixel_cache=pixel_cache,
                )
            except Exception as exc:
                self.log.add("frozen_eval_audit_failed", f"isolation audit failed for {eid}: {exc}", example=eid)
                audit = None
            audit_counts: dict[str, int] = {}
            if isinstance(audit, Mapping):
                audit_counts = {k: int(audit.get("overlap_counts", {}).get(k, 0)) for k in ("image", "id", "base_task_id", "task_text")}
                if not audit.get("ok"):
                    self.log.add("frozen_eval_audit_not_ok", f"independent strict audit failed for {eid}", example=eid)
                for dim, count in audit_counts.items():
                    if count:
                        self.log.add(
                            f"frozen_eval_leakage_{dim}",
                            f"train leaks into frozen eval {eid} on {dim}",
                            example=str(audit.get("overlap_ids", {}).get(dim, [])[:3]),
                            count=count,
                        )
                train_missing = int(audit.get("train_missing_image_count", 0) or 0)
                eval_missing = int(audit.get("eval_missing_image_count", 0) or 0)
                if train_missing or eval_missing:
                    self.log.add(
                        "frozen_eval_missing_images",
                        f"isolation audit found missing images for {eid}",
                        example=f"train={train_missing},eval={eval_missing}",
                    )
            set_report = {
                "id": eid,
                "path": rec["path"],
                "sha256": rec["sha256"],
                "rows": len(rows),
                "image_count": len(image_hashes),
                "missing_images": len(missing),
                "image_hashes_sha256": image_digest,
                "audit": audit,
                "overlap_counts": audit_counts,
            }
            section["sets"].append(set_report)
            self.frozen_eval_entries.append(
                {
                    "id": eid,
                    "path": Path(rec["path"]),
                    "sha256": rec["sha256"],
                    "rows": rows,
                    "expected_rows": expected_rows,
                    "image_hashes_sha256": image_digest,
                }
            )
        section["configured"] = len(section["sets"])
        if self.isolation_report is not None:
            self._validate_isolation_report()

    def validate_eval_file_audit(self) -> None:
        if not self.eval_rows:
            return
        eval_path = Path(self.files["eval"]["path"])
        roots = [eval_path.parent, *self.allowed_roots]
        image_hashes, digest, missing = self._collect_eval_image_hashes(
            self.eval_rows,
            roots=roots,
            containment_roots=self.allowed_roots,
            source_file=eval_path,
            role="eval_file",
            missing_code="eval_file_missing_image",
            outside_code="eval_file_image_outside_allowed_roots",
        )
        resolver = lambda r: resolve_row_images(r, roots=roots, source_file=eval_path)
        try:
            audit = audit_isolation(
                self.train_rows,
                self.eval_rows,
                resolve_images=self._train_image_paths,
                resolve_eval_images=resolver,
                ignore_task_text=False,
            )
        except Exception as exc:
            self.log.add("eval_file_audit_failed", f"eval.jsonl isolation audit failed: {exc}")
            return
        self.report["checks"]["frozen_evals"]["eval_file_audit"] = {
            "rows": len(self.eval_rows),
            "image_count": len(image_hashes),
            "image_hashes_sha256": digest,
            "missing_images": len(missing),
            "audit": audit,
        }
        if not audit.get("ok"):
            self.log.add("eval_file_audit_not_ok", "eval.jsonl failed strict zero-leakage audit")
        for dim in ("image", "id", "base_task_id", "task_text"):
            cnt = int(audit.get("overlap_counts", {}).get(dim, 0) or 0)
            if cnt:
                self.log.add(
                    f"eval_file_leakage_{dim}",
                    f"train leaks into eval.jsonl on {dim}",
                    example=str(audit.get("overlap_ids", {}).get(dim, [])[:3]),
                    count=cnt,
                )

    def _validate_isolation_report(self) -> None:
        rep = self.isolation_report
        section: dict[str, Any] = {"present": isinstance(rep, Mapping)}
        self.report["checks"].setdefault("reports_binding", {})["isolation_report"] = section
        if not isinstance(rep, Mapping):
            self.log.add("isolation_report_missing", "isolation_report.json is required")
            return
        if rep.get("ok") is not True:
            self.log.add("isolation_report_not_ok", "isolation_report.ok is not true")
        if rep.get("ignore_task_text") is not False:
            self.log.add(
                "isolation_report_not_strict",
                "isolation_report must use ignore_task_text:false (strict task text)",
                example=str(rep.get("ignore_task_text")),
            )
        if rep.get("blocking_overlap_total", 1) != 0:
            self.log.add("isolation_report_not_ok", "isolation_report.blocking_overlap_total is not zero")
        if rep.get("blocking_missing_total", 1) != 0:
            self.log.add("isolation_report_not_ok", "isolation_report.blocking_missing_total is not zero")
        if rep.get("train_rows_audited", rep.get("train_rows")) != len(self.train_rows):
            self.log.add(
                "isolation_report_stale",
                "isolation_report train_rows_audited does not equal actual train rows",
                example=f"{rep.get('train_rows_audited', rep.get('train_rows'))}!={len(self.train_rows)}",
            )
        if rep.get("train_rows", len(self.train_rows)) != len(self.train_rows):
            self.log.add(
                "isolation_report_stale",
                "isolation_report train_rows does not equal actual train rows",
                example=f"{rep.get('train_rows')}!={len(self.train_rows)}",
            )
        eval_sets = rep.get("eval_sets")
        if not isinstance(eval_sets, list):
            self.log.add("isolation_report_missing_eval_sets", "isolation_report.eval_sets must be a list")
            return
        if len(eval_sets) != len(self.frozen_eval_entries):
            self.log.add(
                "isolation_report_eval_set_count_mismatch",
                "isolation_report eval_sets count does not match spec.frozen_evals",
                example=f"{len(eval_sets)}!={len(self.frozen_eval_entries)}",
            )
        by_path: dict[str, Mapping[str, Any]] = {}
        for item in eval_sets:
            if not isinstance(item, Mapping):
                continue
            p = item.get("path")
            if p:
                by_path[os.path.normcase(os.path.abspath(str(p)))] = item
        for entry in self.frozen_eval_entries:
            key = os.path.normcase(os.path.abspath(str(entry["path"])))
            item = by_path.get(key)
            if item is None:
                self.log.add(
                    "isolation_report_missing_eval_set",
                    "frozen eval is absent from isolation_report eval_sets",
                    example=str(entry["path"]),
                )
                continue
            if item.get("ignore_task_text") is not False:
                self.log.add(
                    "isolation_report_not_strict",
                    "isolation report eval set does not enforce strict task text",
                    example=str(entry["path"]),
                )
            if item.get("ok") is not True:
                self.log.add("isolation_report_eval_not_ok", "isolation report eval set is not ok", example=str(entry["path"]))
            if item.get("rows") is not None and item.get("rows") != len(entry["rows"]):
                self.log.add(
                    "isolation_report_stale",
                    "isolation report eval rows count is stale",
                    example=f"{entry['id']}:{item.get('rows')}!={len(entry['rows'])}",
                )
            counts = item.get("overlap_counts", {})
            if isinstance(counts, Mapping):
                for dim in ("image", "id", "base_task_id", "task_text"):
                    if dim not in counts:
                        self.log.add(
                            "isolation_report_missing_overlap_counts",
                            "isolation report eval set missing overlap dimension",
                            example=f"{entry['id']}:{dim}",
                        )
                    elif int(counts.get(dim, 0) or 0) != 0:
                        self.log.add(
                            "isolation_report_overlap_nonzero",
                            "isolation report shows nonzero overlap",
                            example=f"{entry['id']}:{dim}:{counts.get(dim)}",
                        )
            else:
                self.log.add("isolation_report_missing_overlap_counts", "isolation report eval set missing overlap_counts", example=entry["id"])
            if int(item.get("train_missing_image_count", 0) or 0) or int(item.get("eval_missing_image_count", 0) or 0):
                self.log.add("isolation_report_missing_images", "isolation report lists missing images", example=entry["id"])

    def _validate_mix_report_replay_stats(
        self, rep: Mapping[str, Any], metrics: Mapping[str, Any]
    ) -> dict[str, Any]:
        replay = metrics.get("replay") or {}
        actual_rows = int(replay.get("rows", 0))
        total_rows = int(metrics.get("rows", 0))
        section: dict[str, Any] = {
            "required": actual_rows > 0,
            "reported": False,
            "rows": actual_rows,
            "sample_share": replay.get("sample_share", 0.0),
            "tokens_est": replay.get("tokens_est", 0),
            "token_share": replay.get("token_share", 0.0),
        }
        raw = rep.get("replay_stats")
        stats: dict[str, Any] | None = None
        if isinstance(raw, Mapping):
            stats = dict(raw)
        elif raw is not None and not isinstance(raw, list):
            self.log.add(
                "mix_report_replay_stats_mismatch",
                "mix_report.replay_stats must be an object",
            )
        elif any(k in rep for k in ("selected_rows", "sample_share_actual", "replay_rows")):
            # replay_sampler mix_report fields merged into the v2 mix_report.
            candidates = {
                "rows": rep.get("selected_rows", rep.get("replay_rows")),
                "total_rows": rep.get("total_rows"),
                "sample_share": rep.get("sample_share_actual"),
                "tokens_est": rep.get("selected_tokens"),
                "token_share": rep.get("token_share_estimated"),
                "by_source": rep.get("selected_by_source"),
                "by_bucket": rep.get("selected_by_bucket"),
            }
            stats = {k: v for k, v in candidates.items() if v is not None}
        if stats is None:
            if actual_rows > 0:
                self.log.add(
                    "mix_report_replay_stats_missing",
                    "mix_report must include replay_stats (or replay_sampler selected_* fields) when train rows include general_qa replay",
                )
            return section
        section["reported"] = True
        if "rows" not in stats:
            self.log.add(
                "mix_report_replay_stats_missing",
                "mix_report replay stats must report rows",
            )
        elif stats.get("rows") != actual_rows:
            self.log.add(
                "mix_report_replay_stats_mismatch",
                "mix_report replay rows does not match actual general_qa rows",
                example=f"{stats.get('rows')}!={actual_rows}",
            )
        if "total_rows" in stats and stats.get("total_rows") != total_rows:
            self.log.add(
                "mix_report_replay_stats_mismatch",
                "mix_report replay total_rows does not match actual train rows",
                example=f"{stats.get('total_rows')}!={total_rows}",
            )
        if "sample_share" not in stats:
            if actual_rows > 0:
                self.log.add(
                    "mix_report_replay_stats_missing",
                    "mix_report replay stats must report sample_share",
                )
        else:
            got_share = _number(stats.get("sample_share"))
            exp_share = float(replay.get("sample_share", 0.0))
            if got_share is None or abs(got_share - exp_share) > 1e-4:
                self.log.add(
                    "mix_report_replay_stats_mismatch",
                    "mix_report replay sample_share does not match actual train rows",
                    example=f"{stats.get('sample_share')}!={exp_share:.6f}",
                )
        for field in ("by_bucket", "by_source", "by_license"):
            if field not in stats:
                continue
            got = stats.get(field)
            expected = dict(replay.get(field) or {})
            if not isinstance(got, Mapping):
                self.log.add(
                    "mix_report_replay_stats_mismatch",
                    f"mix_report replay {field} must be an object",
                )
                continue
            normalized = {
                str(k): (int(v) if isinstance(v, int) and not isinstance(v, bool) else v)
                for k, v in got.items()
            }
            if normalized != expected:
                self.log.add(
                    "mix_report_replay_stats_mismatch",
                    f"mix_report replay {field} does not match actual replay rows",
                    example=f"{normalized}!={expected}",
                )
        if "tokens_est" in stats:
            got_tokens = _number(stats.get("tokens_est"))
            exp_tokens = float(replay.get("tokens_est", 0))
            if got_tokens is None or (
                exp_tokens <= 0 and got_tokens != 0
            ) or (
                exp_tokens > 0
                and abs(got_tokens - exp_tokens) > max(1.0, 0.05 * exp_tokens)
            ):
                self.log.add(
                    "mix_report_replay_stats_mismatch",
                    "mix_report replay tokens_est does not match verified estimate",
                    example=f"{stats.get('tokens_est')}!={int(exp_tokens)}",
                )
        if "token_share" in stats and stats.get("token_share") is not None:
            got_lex = _number(stats.get("token_share"))
            exp_lex = float(replay.get("token_share", 0.0))
            if got_lex is None or abs(got_lex - exp_lex) > 0.05:
                self.log.add(
                    "mix_report_replay_stats_mismatch",
                    "mix_report replay token_share estimate deviates from verified estimate",
                    example=f"{stats.get('token_share')}!={exp_lex:.4f}",
                )
        if "schema_view" in stats and stats.get("schema_view") != REPLAY_QA_SCHEMA_VIEW:
            self.log.add(
                "mix_report_replay_stats_mismatch",
                "mix_report replay schema_view mismatch",
                example=str(stats.get("schema_view")),
            )
        if stats.get("no_action_targets") is False:
            self.log.add(
                "mix_report_replay_stats_mismatch",
                "mix_report replay no_action_targets must not be false",
            )
        return section

    def _validate_mix_report(self) -> None:
        section: dict[str, Any] = {"present": isinstance(self.mix_report, Mapping)}
        self.report["checks"]["reports_binding"]["mix_report"] = section
        rep = self.mix_report
        if not isinstance(rep, Mapping):
            self.log.add("mix_report_missing", "mix_report.json is required")
            return
        if rep.get("protocol") != PROTOCOL:
            self.log.add("mix_report_mismatch", "mix_report.protocol does not match v2 protocol", example=str(rep.get("protocol")))
        if rep.get("action_schema") != ACTION_SCHEMA:
            self.log.add("mix_report_mismatch", "mix_report.action_schema does not match actions.v3", example=str(rep.get("action_schema")))
        if rep.get("coord_space") != COORD_SPACE:
            self.log.add("mix_report_mismatch", "mix_report.coord_space does not match norm1000", example=str(rep.get("coord_space")))
        n_total = len(self.train_rows)
        metrics = self.compute_dataset_metrics()
        n = int(metrics["action_rows"])
        actual_domain_counts = Counter(
            _normalise_scalar_text(r.get("domain", ""))
            for r in self.train_rows
            if isinstance(r, Mapping) and not is_general_qa_row(r)
        )
        valid_counts = rep.get("valid_counts", {})
        if isinstance(valid_counts, Mapping):
            for key in ("train_after_mixture", "mixture_size_actual"):
                if key in valid_counts and valid_counts.get(key) != n:
                    self.log.add(
                        "mix_report_row_count_mismatch",
                        f"mix_report.valid_counts.{key} does not match action rows",
                        example=f"{valid_counts.get(key)}!={n}",
                    )
            if "eval_output" in valid_counts and valid_counts.get("eval_output") != len(self.eval_rows):
                self.log.add(
                    "mix_report_eval_counts_mismatch",
                    "mix_report.valid_counts.eval_output does not match eval.jsonl rows",
                    example=f"{valid_counts.get('eval_output')}!={len(self.eval_rows)}",
                )
        else:
            self.log.add("mix_report_mismatch", "mix_report.valid_counts missing/not object")
        if rep.get("mixture_size_actual") != n:
            self.log.add(
                "mix_report_row_count_mismatch",
                "mix_report.mixture_size_actual does not equal action rows",
                example=f"{rep.get('mixture_size_actual')}!={n}",
            )
        eval_filter = rep.get("eval_filter")
        if not isinstance(eval_filter, Mapping):
            self.log.add("mix_report_eval_filter_not_strict", "mix_report.eval_filter is missing")
        else:
            if eval_filter.get("strict") is not True:
                self.log.add("mix_report_eval_filter_not_strict", "mix_report.eval_filter.strict must be true")
            by_dim = eval_filter.get("by_dimension")
            if not isinstance(by_dim, Mapping) or "task_text" not in by_dim:
                self.log.add(
                    "mix_report_eval_filter_not_strict",
                    "mix_report.eval_filter.by_dimension must explicitly include task_text",
                )
            else:
                for dim in ("image", "prev_image", "original_id", "base_task_id", "task_text"):
                    if dim not in by_dim:
                        self.log.add("mix_report_eval_filter_not_strict", f"mix_report.eval_filter missing dimension {dim}")
            before = valid_counts.get("train_before_eval_filter") if isinstance(valid_counts, Mapping) else None
            after = valid_counts.get("train_after_eval_filter") if isinstance(valid_counts, Mapping) else None
            removed = eval_filter.get("removed")
            if isinstance(before, int) and isinstance(after, int) and isinstance(removed, int):
                if before - after != removed:
                    self.log.add(
                        "mix_report_eval_filter_mismatch",
                        "mix_report eval_filter removed count inconsistent with before/after",
                        example=f"{before}-{after}!={removed}",
                    )

        mixt = rep.get("mixture")
        if isinstance(mixt, Mapping):
            if "actual_size" in mixt and mixt.get("actual_size") != n:
                self.log.add("mix_report_row_count_mismatch", "mix_report.mixture.actual_size mismatch", example=str(mixt.get("actual_size")))
            allocations = mixt.get("allocations")
            if isinstance(allocations, Mapping):
                for domain in ALLOWED_DOMAINS:
                    if domain in allocations and allocations.get(domain) != actual_domain_counts.get(domain, 0):
                        self.log.add(
                            "mix_report_domain_stats_mismatch",
                            f"mix_report.mixture.allocations[{domain}] mismatch",
                            example=f"{allocations.get(domain)}!={actual_domain_counts.get(domain, 0)}",
                        )
            elif allocations is not None:
                self.log.add("mix_report_mismatch", "mix_report.mixture.allocations must be an object")

        chunk_stats = rep.get("chunk_stats")
        expected_chunk = metrics["chunk_stats"]
        if not isinstance(chunk_stats, Mapping):
            self.log.add("mix_report_chunk_stats_mismatch", "mix_report.chunk_stats missing")
        else:
            for key, expected_val in expected_chunk.items():
                if key not in chunk_stats:
                    self.log.add("mix_report_chunk_stats_mismatch", f"mix_report.chunk_stats missing {key}")
                    continue
                actual_val = chunk_stats.get(key)
                if isinstance(expected_val, float):
                    ok = _number(actual_val) is not None and abs(float(actual_val) - expected_val) <= 1e-6
                else:
                    ok = actual_val == expected_val
                if not ok:
                    self.log.add(
                        "mix_report_chunk_stats_mismatch",
                        f"mix_report.chunk_stats.{key} does not match actual train data",
                        example=f"{actual_val}!={expected_val}",
                    )

        domain_stats = rep.get("domain_stats")
        if not isinstance(domain_stats, Mapping):
            self.log.add("mix_report_domain_stats_mismatch", "mix_report.domain_stats missing")
        else:
            for domain in ALLOWED_DOMAINS:
                actual_count = actual_domain_counts.get(domain, 0)
                ds = domain_stats.get(domain)
                if not isinstance(ds, Mapping):
                    self.log.add("mix_report_domain_stats_mismatch", f"mix_report.domain_stats missing {domain}")
                    continue
                for field in ("sampled_count", "target_count"):
                    if field in ds and ds.get(field) != actual_count:
                        self.log.add(
                            "mix_report_domain_stats_mismatch",
                            f"mix_report.domain_stats.{domain}.{field} mismatch",
                            example=f"{ds.get(field)}!={actual_count}",
                        )
                actual_reuse = metrics["domain_reuse"].get(domain, {})
                avail_unique = _int_value(ds.get("unique_available", ds.get("available_unique")))
                for field in (
                    "unique_sampled_count",
                    "sampled_count",
                    "duplicate_copies",
                    "reuse_rate",
                    "repeated_row_share",
                ):
                    if field in ds and field in actual_reuse:
                        exp = actual_reuse[field]
                        if (
                            field == "reuse_rate"
                            and avail_unique is not None
                            and avail_unique > actual_reuse.get("unique_sampled_count", 0)
                            and actual_reuse.get("duplicate_copies", 0) == 0
                        ):
                            exp = actual_reuse["sampled_count"] / float(avail_unique)
                        got = ds.get(field)
                        if isinstance(exp, float):
                            ok = _number(got) is not None and abs(float(got) - exp) <= 1e-6
                        else:
                            ok = got == exp
                        if not ok:
                            self.log.add(
                                "mix_report_domain_stats_mismatch",
                                f"mix_report.domain_stats.{domain}.{field} mismatch",
                                example=f"{got}!={exp}",
                            )

        domain_reuse = rep.get("domain_reuse")
        if isinstance(domain_reuse, Mapping):
            for domain in ALLOWED_DOMAINS:
                actual_reuse = metrics["domain_reuse"].get(domain, {})
                dr = domain_reuse.get(domain)
                if dr is None:
                    continue
                if not isinstance(dr, Mapping):
                    self.log.add("mix_report_domain_stats_mismatch", f"mix_report.domain_reuse.{domain} not object")
                    continue
                avail_unique = _int_value(dr.get("unique_available", dr.get("available_unique")))
                for field in ("unique_sampled_count", "sampled_count", "duplicate_copies", "reuse_rate", "repeated_row_share"):
                    if field in dr and field in actual_reuse:
                        exp = actual_reuse[field]
                        if (
                            field == "reuse_rate"
                            and avail_unique is not None
                            and avail_unique > actual_reuse.get("unique_sampled_count", 0)
                            and actual_reuse.get("duplicate_copies", 0) == 0
                        ):
                            exp = actual_reuse["sampled_count"] / float(avail_unique)
                        got = dr.get(field)
                        if isinstance(exp, float):
                            ok = _number(got) is not None and abs(float(got) - exp) <= 1e-6
                        else:
                            ok = got == exp
                        if not ok:
                            self.log.add(
                                "mix_report_domain_stats_mismatch",
                                f"mix_report.domain_reuse.{domain}.{field} mismatch",
                                example=f"{got}!={exp}",
                            )
        elif domain_reuse is not None:
            self.log.add("mix_report_domain_stats_mismatch", "mix_report.domain_reuse must be an object")

        rlcd_stats = rep.get("rlcd_stats")
        rlcd_actual_negatives = 0
        rlcd_rows_with_negatives = 0
        for row in self.train_rows:
            if not isinstance(row, Mapping) or is_general_qa_row(row):
                continue
            negs = row.get("rlcd_negatives")
            if isinstance(negs, list) and negs:
                rlcd_rows_with_negatives += 1
                rlcd_actual_negatives += len(negs)
        metrics["rlcd_stats_actual"] = {
            "pairs_written": len(self.rlcd_rows),
            "total_negatives": rlcd_actual_negatives,
            "rows_with_negatives": rlcd_rows_with_negatives,
        }
        if isinstance(rlcd_stats, Mapping):
            if "pairs_written" in rlcd_stats and rlcd_stats.get("pairs_written") != len(self.rlcd_rows):
                self.log.add(
                    "mix_report_rlcd_stats_mismatch",
                    "mix_report.rlcd_stats.pairs_written does not match rlcd_pairs.jsonl rows",
                    example=f"{rlcd_stats.get('pairs_written')}!={len(self.rlcd_rows)}",
                )
            if "total_negatives" in rlcd_stats and rlcd_stats.get("total_negatives") != rlcd_actual_negatives:
                self.log.add(
                    "mix_report_rlcd_stats_mismatch",
                    "mix_report.rlcd_stats.total_negatives does not match train row negatives",
                    example=f"{rlcd_stats.get('total_negatives')}!={rlcd_actual_negatives}",
                )
            if "rows_with_negatives" in rlcd_stats and rlcd_stats.get("rows_with_negatives") != rlcd_rows_with_negatives:
                self.log.add(
                    "mix_report_rlcd_stats_mismatch",
                    "mix_report.rlcd_stats.rows_with_negatives does not match train rows",
                    example=f"{rlcd_stats.get('rows_with_negatives')}!={rlcd_rows_with_negatives}",
                )
        elif rlcd_stats is not None:
            self.log.add("mix_report_rlcd_stats_mismatch", "mix_report.rlcd_stats must be an object")

        eval_counts = rep.get("eval_counts")
        if isinstance(eval_counts, Mapping):
            if "rows" in eval_counts and eval_counts.get("rows") != len(self.eval_rows):
                self.log.add(
                    "mix_report_eval_counts_mismatch",
                    "mix_report.eval_counts.rows does not match eval.jsonl",
                    example=f"{eval_counts.get('rows')}!={len(self.eval_rows)}",
                )
            if "frozen_eval_sets" in eval_counts and eval_counts.get("frozen_eval_sets") != len(self.frozen_eval_entries):
                self.log.add(
                    "mix_report_eval_counts_mismatch",
                    "mix_report.eval_counts.frozen_eval_sets does not match spec frozen_evals",
                    example=f"{eval_counts.get('frozen_eval_sets')}!={len(self.frozen_eval_entries)}",
                )
        elif eval_counts is not None:
            self.log.add("mix_report_eval_counts_mismatch", "mix_report.eval_counts must be an object")
        iso_summary = rep.get("isolation")
        if isinstance(iso_summary, Mapping):
            if iso_summary.get("ok") is not True:
                self.log.add("mix_report_isolation_summary_mismatch", "mix_report.isolation.ok is not true")
            if iso_summary.get("blocking_overlap_total", 0) != 0:
                self.log.add("mix_report_isolation_summary_mismatch", "mix_report.isolation overlap total nonzero")
            if iso_summary.get("blocking_missing_total", 0) != 0:
                self.log.add("mix_report_isolation_summary_mismatch", "mix_report.isolation missing total nonzero")
            if "eval_sets" in iso_summary and iso_summary.get("eval_sets") != len(self.frozen_eval_entries):
                self.log.add(
                    "mix_report_isolation_summary_mismatch",
                    "mix_report.isolation.eval_sets does not match frozen eval count",
                    example=f"{iso_summary.get('eval_sets')}!={len(self.frozen_eval_entries)}",
                )
        elif iso_summary is not None:
            self.log.add("mix_report_isolation_summary_mismatch", "mix_report.isolation must be an object")
        section["row_count"] = n_total
        section["action_row_count"] = n
        section["replay_row_count"] = int(metrics["replay_rows"])
        section["domain_counts"] = dict(actual_domain_counts)
        section["replay_stats"] = self._validate_mix_report_replay_stats(rep, metrics)


    # ------------------------------------------------------- dataset metrics
    def compute_dataset_metrics(self) -> dict[str, Any]:
        if self._metrics_cache is not None:
            return self._metrics_cache
        rows = [r for r in self.train_rows if isinstance(r, Mapping)]
        n = len(rows)
        action_rows = [r for r in rows if not is_general_qa_row(r)]
        replay_rows = [r for r in rows if is_general_qa_row(r)]
        n_action = len(action_rows)

        replay_bucket_counts: Counter[str] = Counter()
        replay_source_counts: Counter[str] = Counter()
        replay_license_counts: Counter[str] = Counter()
        replay_tokens_est = 0

        domain_counts: Counter[str] = Counter()
        target_kind_counts: Counter[str] = Counter()
        chunk_len_counts: Counter[str] = Counter()
        chunk_kind_counts: Counter[str] = Counter()
        total_actions = 0
        three_action_rows = 0
        chunk_rows = 0
        single_rows = 0

        domain_base_ids: dict[str, set[str]] = defaultdict(set)
        domain_repeated: Counter[str] = Counter()
        repeated_rows_total = 0
        duplicate_ids = 0
        seen_ids: set[str] = set()

        input_groups: dict[tuple[Any, ...], list[tuple[str, str]]] = defaultdict(list)
        confidence_present = 0
        confidence_missing = 0
        confidence_invalid = 0
        confidence_mismatch = 0
        confidence_values: list[float] = []
        confidence_by_len: dict[str, dict[str, float]] = defaultdict(
            lambda: {"present": 0, "missing": 0, "sum": 0.0, "min": 100.0, "max": 0.0}
        )
        missing_conf_ids: list[str] = []
        label_source_counts: Counter[str] = Counter()
        missing_label_ids: list[str] = []
        invalid_label_ids: list[str] = []
        extraction_rows: list[str] = []
        missing_task_ids: list[str] = []
        maybe_confidence_issues: list[str] = []

        def parse_conf(value: Any) -> tuple[str, float | None]:
            if value is None:
                return "null", None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return "invalid", None
            f = float(value)
            if not math.isfinite(f):
                return "invalid", None
            if f < 0 or f > 100:
                return "out_of_range", f
            return "value", f

        allowed_label_sources = {
            str(x).lower() for x in self.policy.get("allowed_label_sources", DEFAULT_ALLOWED_LABEL_SOURCES)
        }
        if self.review_mode != BATCH_SAMPLED_ROW_REVIEW_METHOD:
            allowed_label_sources -= BATCH_ONLY_LABEL_SOURCES
        confidence_without_source_ids: list[str] = []

        for row in rows:
            rid = _normalise_scalar_text(row.get("id", ""))
            if rid in seen_ids:
                duplicate_ids += 1
            seen_ids.add(rid)
            is_replay = is_general_qa_row(row)
            meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
            raw_task = row.get("task", row.get("instruction", ""))
            if is_replay and not raw_task:
                raw_task = row.get("prompt", "")
            task_norm = normalize_task_text(raw_task)
            if not task_norm:
                missing_task_ids.append(rid)
            if is_replay:
                bucket = _normalise_scalar_text(
                    row.get("replay_bucket") or meta.get("replay_bucket") or "?"
                ) or "?"
                replay_bucket_counts[bucket] += 1
                source = _normalise_scalar_text(row.get("source_dataset") or "?") or "?"
                replay_source_counts[source] += 1
                lic = _normalise_scalar_text(row.get("license") or "?") or "?"
                replay_license_counts[lic] += 1
                replay_tokens_est += _replay_answer_tokens_est(row)
                # Replay rows are excluded from every action-row metric/gate.
                continue

            domain = _normalise_scalar_text(row.get("domain", ""))
            domain_counts[domain] += 1
            meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
            repeat_of = meta.get("repeat_of") if isinstance(meta, Mapping) else None
            if (isinstance(meta, Mapping) and meta.get("upsampled") is True) or repeat_of:
                domain_repeated[domain] += 1
                repeated_rows_total += 1
                base_key = _normalise_scalar_text(repeat_of) if repeat_of else rid
            else:
                base_key = rid
            domain_base_ids[domain].add(base_key)

            target = row.get("target") if isinstance(row.get("target"), Mapping) else {}
            target_kind = _normalise_scalar_text(row.get("target_kind", ""))
            target_kind_counts[target_kind] += 1
            chunk_len = row.get("chunk_len")
            if isinstance(chunk_len, int) and not isinstance(chunk_len, bool):
                clen = chunk_len
            else:
                clen = len(target.get("actions", [])) if target_kind == "chunk" and isinstance(target.get("actions"), list) else 1
            chunk_len_counts[clen] += 1
            chunk_kind = _normalise_scalar_text(row.get("chunk_kind", "single" if target_kind == "single" else ""))
            chunk_kind_counts[chunk_kind] += 1
            if target_kind == "chunk":
                chunk_rows += 1
            if target_kind == "single":
                single_rows += 1
            if clen == 3:
                three_action_rows += 1
            actions = self.row_actions.get(rid)
            if actions is not None:
                total_actions += len(actions)
            elif target_kind == "chunk" and isinstance(target.get("actions"), list):
                total_actions += len(target["actions"])
            elif target_kind == "single":
                total_actions += 1

            image_sha = self.row_current_hashes.get(rid) or (
                _normalise_scalar_text(meta.get("image_sha256")).lower() if isinstance(meta, Mapping) else ""
            )
            history_val = row.get("history")
            try:
                history_key = canonical_json_sha256(history_val if history_val is not None else [])
            except Exception:
                history_key = str(history_val)
            input_key = (
                image_sha,
                self.row_prev_hashes.get(rid),
                task_norm,
                history_key,
                target_kind,
                clen,
                chunk_kind,
            )
            action_sig = self.row_action_sigs.get(rid, "")
            input_groups[input_key].append((rid, action_sig))

            # One response-level confidence only, consistent across fields;
            # missing values are reported, never imputed to 100.
            states: list[tuple[str, str, float | None]] = []
            if "confidence" in row:
                st, val = parse_conf(row.get("confidence"))
                states.append(("row.confidence", st, val))
            if "confidence" in target:
                st, val = parse_conf(target.get("confidence"))
                states.append(("target.confidence", st, val))
            ts = row.get("target_structured")
            if isinstance(ts, Mapping) and "confidence" in ts:
                st, val = parse_conf(ts.get("confidence"))
                states.append(("target_structured.confidence", st, val))
            if isinstance(target, Mapping) and "confidences" in target:
                self.log.add("per_action_confidence_not_allowed", "response-level scalar confidence only; confidences array is forbidden", example=rid)
            if isinstance(target, Mapping) and isinstance(target.get("actions"), list):
                for a in target["actions"]:
                    if isinstance(a, Mapping) and "confidence" in a:
                        self.log.add("per_action_confidence_not_allowed", "action-level confidence is forbidden", example=rid)
                        break
            any_invalid = any(st in {"invalid", "out_of_range"} for _, st, _ in states)
            if any_invalid:
                confidence_invalid += 1
                self.log.add("invalid_confidence_value", "confidence must be finite number in 0..100 or null", example=rid)
            numeric_values = [(name, val) for name, st, val in states if st == "value" and val is not None]
            non_value_present = [(name, st) for name, st, _ in states if st != "value"]
            unique_num = sorted({round(v, 6) for _, v in numeric_values})
            if len(unique_num) > 1 or (numeric_values and non_value_present):
                confidence_mismatch += 1
                self.log.add(
                    "confidence_field_mismatch",
                    "row.confidence and target.confidence must agree or both be missing",
                    example=rid,
                )
            if numeric_values and not any_invalid and len(unique_num) <= 1:
                conf_val = numeric_values[0][1]
                confidence_present += 1
                confidence_values.append(conf_val)
                bucket = confidence_by_len[str(clen)]
                bucket["present"] += 1
                bucket["sum"] += conf_val
                bucket["min"] = min(bucket["min"], conf_val)
                bucket["max"] = max(bucket["max"], conf_val)
                has_conf = True
            else:
                has_conf = False
                if not numeric_values:
                    confidence_missing += 1
                    missing_conf_ids.append(rid)
                    confidence_by_len[str(clen)]["missing"] += 1

            # Collect explicit response-level label provenance.
            source_values: list[tuple[str, str]] = []
            for container, path in (
                (row, "row"),
                (target, "target"),
                (meta, "meta"),
            ):
                if not isinstance(container, Mapping):
                    continue
                for key in SOURCE_KEYS:
                    if key in container and container.get(key) is not None:
                        val = _normalise_scalar_text(container.get(key))
                        if val:
                            source_values.append((val.lower(), f"{path}.{key}"))
            unique_sources = sorted({v for v, _ in source_values})
            if len(unique_sources) > 1:
                self.log.add(
                    "label_source_conflict",
                    "row contains conflicting label/confidence sources",
                    example=f"{rid}:{','.join(unique_sources)}",
                )
            chosen_source = unique_sources[0] if unique_sources else ""
            if not chosen_source:
                missing_label_ids.append(rid)
            else:
                label_source_counts[chosen_source] += 1
                banned = any(tok in chosen_source for tok in BANNED_APPROVAL_TOKENS)
                if banned or chosen_source not in allowed_label_sources:
                    invalid_label_ids.append(rid)
                    self.log.add(
                        "label_source_not_verified",
                        "label/confidence source is not an approved human/verifier outcome source",
                        example=f"{rid}:{chosen_source}",
                    )

            extraction_hit = []
            for container in (row, meta, target):
                if not isinstance(container, Mapping):
                    continue
                for key in EXTRACTION_SCORE_KEYS:
                    if key in container:
                        extraction_hit.append(key)
            if extraction_hit:
                extraction_rows.append(rid)
                if has_conf and not chosen_source:
                    self.log.add(
                        "extraction_score_used_as_confidence",
                        "confidence without verified label source cannot come from extraction scores",
                        example=f"{rid}:{','.join(sorted(set(extraction_hit)))}",
                    )
                elif has_conf and chosen_source in {"", "extraction", "heuristic", "rule", "fit_score"}:
                    self.log.add(
                        "extraction_score_used_as_confidence",
                        "extraction scores are not true success rates",
                        example=f"{rid}:{chosen_source}",
                    )
            if has_conf and not chosen_source:
                maybe_confidence_issues.append(rid)
                confidence_without_source_ids.append(rid)

        # Duplicate/conflict inputs.
        conflicting_groups = 0
        conflicting_rows = 0
        duplicate_input_groups = 0
        duplicate_input_rows = 0
        exact_unique_pairs = 0
        conflict_examples: list[str] = []
        duplicate_examples: list[str] = []
        for key, entries in input_groups.items():
            sigs = {sig for _, sig in entries}
            if len(sigs) > 1:
                conflicting_groups += 1
                conflicting_rows += len(entries)
                if len(conflict_examples) < 10:
                    conflict_examples.append(",".join(rid for rid, _ in entries[:3]))
            else:
                exact_unique_pairs += 1
                if len(entries) > 1:
                    duplicate_input_groups += 1
                    duplicate_input_rows += len(entries) - 1
                    if len(duplicate_examples) < 10:
                        duplicate_examples.append(entries[0][0])
        duplicate_input_share = (duplicate_input_rows / n_action) if n_action else 0.0
        repeated_share = (repeated_rows_total / n_action) if n_action else 0.0

        domain_reuse: dict[str, dict[str, Any]] = {}
        for domain in ALLOWED_DOMAINS:
            total = domain_counts.get(domain, 0)
            unique = len(domain_base_ids.get(domain, set()))
            dup = max(0, total - unique)
            domain_reuse[domain] = {
                "unique_sampled_count": unique,
                "sampled_count": total,
                "duplicate_copies": dup,
                "reuse_rate": (total / unique) if unique else 0.0,
                "repeated_row_share": (dup / total) if total else 0.0,
            }

        chunk_share = (chunk_rows / n_action) if n_action else 0.0
        three_share = (three_action_rows / n_action) if n_action else 0.0
        three_share_of_chunks = (three_action_rows / chunk_rows) if chunk_rows else 0.0
        chunk_stats = {
            "chunk_rows": chunk_rows,
            "single_rows": single_rows,
            "chunk_share": chunk_share,
            "target_kind_counts": dict(sorted(target_kind_counts.items())),
            "chunk_len_counts": {str(k): v for k, v in sorted(chunk_len_counts.items(), key=lambda kv: str(kv[0]))},
            "chunk_kind_counts": dict(sorted(chunk_kind_counts.items())),
            "total_actions": total_actions,
            "three_action_rows": three_action_rows,
            "three_action_share": three_share,
            "three_action_share_of_chunks": three_share_of_chunks,
        }
        conf_summary = {
            "present": confidence_present,
            "missing": confidence_missing,
            "invalid": confidence_invalid,
            "mismatch": confidence_mismatch,
            "coverage": (confidence_present / n_action) if n_action else 0.0,
            "mean_present_only": (sum(confidence_values) / len(confidence_values)) if confidence_values else None,
            "min_present_only": min(confidence_values) if confidence_values else None,
            "max_present_only": max(confidence_values) if confidence_values else None,
            "by_chunk_len": {
                k: {
                    "present": int(v["present"]),
                    "missing": int(v["missing"]),
                    "mean_present_only": (v["sum"] / v["present"]) if v["present"] else None,
                    "min_present_only": v["min"] if v["present"] else None,
                    "max_present_only": v["max"] if v["present"] else None,
                }
                for k, v in sorted(confidence_by_len.items())
            },
            "missing_ids_sample": missing_conf_ids[:10],
            "missing_confidence_never_imputed": True,
        }
        labels_summary = {
            "source_counts": dict(sorted(label_source_counts.items())),
            "missing_count": len(missing_label_ids),
            "missing_ids_sample": missing_label_ids[:10],
            "invalid_count": len(invalid_label_ids),
            "invalid_ids_sample": invalid_label_ids[:10],
            "confidence_without_source_count": len(confidence_without_source_ids),
            "confidence_without_source_ids_sample": confidence_without_source_ids[:10],
            "extraction_score_rows": len(extraction_rows),
            "extraction_score_ids_sample": extraction_rows[:10],
        }
        action_output_format = ""
        if isinstance(self.mix_report, Mapping):
            action_output_format = str(self.mix_report.get("output_format") or "")
        action_tokens_est = sum(
            _action_row_tokens_est(r, action_output_format) for r in action_rows
        )
        replay_tokens_total = int(replay_tokens_est)
        replay_sample_share = (len(replay_rows) / n) if n else 0.0
        total_supervised_tokens = action_tokens_est + replay_tokens_total
        replay_token_share = (
            (replay_tokens_total / total_supervised_tokens)
            if total_supervised_tokens
            else 0.0
        )
        replay_summary = {
            "rows": len(replay_rows),
            "total_rows": n,
            "action_rows": n_action,
            "sample_share": replay_sample_share,
            "tokens_est": replay_tokens_total,
            "action_tokens_est": int(action_tokens_est),
            "token_share": replay_token_share,
            "by_bucket": dict(sorted(replay_bucket_counts.items())),
            "by_source": dict(sorted(replay_source_counts.items())),
            "by_license": dict(sorted(replay_license_counts.items())),
            "schema_view": REPLAY_QA_SCHEMA_VIEW,
            "no_action_targets": True,
        }
        metrics = {
            "rows": n,
            "action_rows": n_action,
            "replay_rows": len(replay_rows),
            "unique_ids": len(seen_ids),
            "duplicate_row_ids": duplicate_ids,
            "domain_counts": {d: domain_counts.get(d, 0) for d in ALLOWED_DOMAINS},
            "domain_shares": {d: (domain_counts.get(d, 0) / n_action if n_action else 0.0) for d in ALLOWED_DOMAINS},
            "domain_reuse": domain_reuse,
            "replay": replay_summary,
            "repeated_rows": repeated_rows_total,
            "repeated_row_share": repeated_share,
            "chunk_stats": chunk_stats,
            "duplicate_input_groups": duplicate_input_groups,
            "duplicate_input_rows": duplicate_input_rows,
            "duplicate_input_share": duplicate_input_share,
            "duplicate_input_ids_sample": duplicate_examples,
            "conflicting_input_groups": conflicting_groups,
            "conflicting_input_rows": conflicting_rows,
            "conflicting_input_ids_sample": conflict_examples,
            "confidence": conf_summary,
            "labels": labels_summary,
            "missing_task_ids_sample": missing_task_ids[:10],
            "missing_task_count": len(missing_task_ids),
            "rlcd_actual": {
                "pairs_written": len(self.rlcd_rows),
                "total_negatives": sum(
                    len(r.get("rlcd_negatives") or [])
                    for r in action_rows
                    if isinstance(r.get("rlcd_negatives"), list)
                ),
                "rows_with_negatives": sum(
                    1
                    for r in action_rows
                    if isinstance(r.get("rlcd_negatives"), list) and r.get("rlcd_negatives")
                ),
            },
        }
        self._metrics_cache = metrics
        return metrics

    def audit_and_policy(self) -> None:
        metrics = self.compute_dataset_metrics()
        self.metrics = metrics
        p = self.policy
        n = metrics["rows"]
        chunk = metrics["chunk_stats"]
        conf = metrics["confidence"]
        labels = metrics["labels"]

        # Confidence and label provenance policy gates.
        if metrics["missing_task_count"]:
            for rid in metrics["missing_task_ids_sample"]:
                self.log.add("missing_task_text", "every train row needs strict non-empty task text", example=rid)
        if conf["coverage"] + 1e-9 < float(p["min_confidence_coverage"]):
            self.log.add(
                "confidence_coverage_below_min",
                f"response-level confidence coverage {conf['coverage']:.4f} is below policy min {p['min_confidence_coverage']}",
                example=",".join(conf["missing_ids_sample"][:3]),
                count=max(1, conf["missing"]),
            )
        allow_unlabeled = bool(p.get("allow_unlabeled_confidence_for_s2"))
        min_cov = float(p["min_confidence_coverage"])
        if allow_unlabeled and abs(min_cov) > 1e-12:
            self.log.add(
                "unlabeled_confidence_requires_zero_coverage",
                "policy.allow_unlabeled_confidence_for_s2=true is only valid when min_confidence_coverage == 0.0",
                example=str(min_cov),
            )
        if conf["missing"] > 0 and not allow_unlabeled:
            self.log.add(
                "unlabeled_confidence_not_allowed",
                "confidence:null requires explicit policy.allow_unlabeled_confidence_for_s2=true and min_confidence_coverage=0.0",
                example=",".join(conf["missing_ids_sample"][:3]),
                count=max(1, conf["missing"]),
            )
        if labels.get("confidence_without_source_count", 0):
            self.log.add(
                "confidence_missing_label_source",
                "non-null response confidence requires an explicit approved label/confidence source",
                example=",".join(labels.get("confidence_without_source_ids_sample", [])[:3]),
                count=labels["confidence_without_source_count"],
            )
        if p.get("require_label_source") and labels["missing_count"]:
            self.log.add(
                "missing_label_source",
                "every response needs an explicit approved label/confidence source",
                example=",".join(labels["missing_ids_sample"][:3]),
                count=labels["missing_count"],
            )
        restricted_active = sorted(
            {str(x).lower() for x in p.get("allowed_label_sources", [])} & BATCH_ONLY_LABEL_SOURCES
        )
        if restricted_active and self.review_mode != BATCH_SAMPLED_ROW_REVIEW_METHOD:
            self.log.add(
                "batch_only_label_source_not_active",
                "operator_verified_source_log/grounding_bbox_verified label sources are only active in batch_sampled_operator_review",
                example=",".join(restricted_active),
            )
        if metrics["conflicting_input_groups"] > int(p["max_conflicting_inputs"]):
            self.log.add(
                "conflicting_inputs",
                f"found {metrics['conflicting_input_groups']} conflicting input groups (same observation/task/history/kind with different actions)",
                example="|".join(metrics["conflicting_input_ids_sample"][:3]),
                count=metrics["conflicting_input_groups"],
            )
        if metrics["repeated_row_share"] > float(p["max_repeated_row_share"]) + 1e-12:
            self.log.add(
                "repeated_row_share_above_max",
                f"repeated/upsampled row share {metrics['repeated_row_share']:.4f} exceeds policy max {p['max_repeated_row_share']}",
            )
        if metrics["duplicate_input_share"] > float(p["max_duplicate_input_share"]) + 1e-12:
            self.log.add(
                "duplicate_input_share_above_max",
                f"duplicate input share {metrics['duplicate_input_share']:.4f} exceeds policy max {p['max_duplicate_input_share']}",
                example=",".join(metrics["duplicate_input_ids_sample"][:3]),
            )
        if metrics["duplicate_row_ids"] > 0:
            self.log.add("duplicate_row_ids", "duplicate train row ids found")
        if chunk["single_rows"] < int(p["min_single_rows"]):
            self.log.add("single_rows_below_min", f"single-step rows {chunk['single_rows']} below policy min {p['min_single_rows']}")
        if chunk["three_action_rows"] < int(p["min_three_action_rows"]):
            self.log.add(
                "three_action_rows_below_min",
                f"3-action MTP chunk rows {chunk['three_action_rows']} below policy min {p['min_three_action_rows']}",
            )
        if chunk["three_action_share"] + 1e-12 < float(p["min_three_action_share"]):
            self.log.add(
                "three_action_share_below_min",
                f"3-action chunk share {chunk['three_action_share']:.4f} below policy min {p['min_three_action_share']}",
            )

        # Replay general-QA share tracking and optional 15-25% mix gates.
        replay = metrics["replay"]
        replay_sample_share = float(replay["sample_share"])
        replay_token_share = float(replay["token_share"])
        replay_gate_specs = (
            ("min_replay_sample_share", replay_sample_share, True, "replay_sample_share_below_min", "replay row share"),
            ("max_replay_sample_share", replay_sample_share, False, "replay_sample_share_above_max", "replay row share"),
            ("min_replay_token_share", replay_token_share, True, "replay_token_share_below_min", "replay supervised-token share"),
            ("max_replay_token_share", replay_token_share, False, "replay_token_share_above_max", "replay supervised-token share"),
        )
        for key, actual, is_min, code, label in replay_gate_specs:
            limit = p.get(key)
            if limit is None:
                continue
            if is_min and actual + 1e-12 < float(limit):
                self.log.add(
                    code,
                    f"{label} {actual:.4f} is below policy min {float(limit):.4f}",
                    example=f"{actual:.4f}<{float(limit):.4f}",
                )
            elif (not is_min) and actual > float(limit) + 1e-12:
                self.log.add(
                    code,
                    f"{label} {actual:.4f} exceeds policy max {float(limit):.4f}",
                    example=f"{actual:.4f}>{float(limit):.4f}",
                )

        # Domain mixture audit and required-domain gate.
        domain_targets: dict[str, float] = {}
        domain_stats = self.mix_report.get("domain_stats") if isinstance(self.mix_report, Mapping) else None
        if isinstance(domain_stats, Mapping):
            for domain in ALLOWED_DOMAINS:
                ds = domain_stats.get(domain)
                if isinstance(ds, Mapping):
                    tw = _number(ds.get("target_weight"))
                    if tw is not None:
                        domain_targets[domain] = tw
        required = p.get("required_domains")
        allow_missing = set(p.get("allow_missing_target_domains") or [])
        if required is None:
            required_list = [
                d for d in ALLOWED_DOMAINS if domain_targets.get(d, 0.0) > 0 and d not in allow_missing
            ]
        else:
            required_list = [d for d in required if d not in allow_missing]
        for domain in required_list:
            if metrics["domain_counts"].get(domain, 0) == 0:
                self.log.add(
                    "required_domain_empty",
                    f"required domain {domain} has zero rows in final train data",
                    example=domain,
                )
        max_dev = p.get("max_domain_share_deviation")
        deviations = {}
        for domain in ALLOWED_DOMAINS:
            target_share = domain_targets.get(domain, 0.0)
            actual_share = metrics["domain_shares"].get(domain, 0.0)
            deviations[domain] = actual_share - target_share
            if max_dev is not None and abs(actual_share - target_share) > float(max_dev) + 1e-12:
                self.log.add(
                    "domain_share_deviation",
                    f"domain {domain} share {actual_share:.4f} deviates from target {target_share:.4f} beyond {max_dev}",
                    example=domain,
                )
        self.report["checks"]["dataset_audit"] = {
            "rows": n,
            "action_rows": metrics["action_rows"],
            "replay_rows": metrics["replay_rows"],
            "domain_counts": metrics["domain_counts"],
            "domain_shares": metrics["domain_shares"],
            "domain_target_weights": domain_targets,
            "domain_share_deviation": deviations,
            "required_domains": required_list,
            "repeated_rows": metrics["repeated_rows"],
            "repeated_row_share": metrics["repeated_row_share"],
            "duplicate_input_groups": metrics["duplicate_input_groups"],
            "duplicate_input_rows": metrics["duplicate_input_rows"],
            "duplicate_input_share": metrics["duplicate_input_share"],
            "conflicting_input_groups": metrics["conflicting_input_groups"],
            "conflicting_input_rows": metrics["conflicting_input_rows"],
            "conflicting_input_ids_sample": metrics["conflicting_input_ids_sample"],
            "chunk_stats": metrics["chunk_stats"],
            "unique_ids": metrics["unique_ids"],
            "duplicate_row_ids": metrics["duplicate_row_ids"],
            "rlcd_actual": metrics["rlcd_actual"],
        }
        self.report["checks"]["confidence_labels"] = {
            "confidence": conf,
            "labels": labels,
            "response_level_scalar_only": True,
            "missing_confidence_not_imputed": True,
            "allow_unlabeled_confidence_for_s2": allow_unlabeled,
        }
        raw_allowed_sources = {str(x).lower() for x in p.get("allowed_label_sources", [])}
        if self.review_mode == BATCH_SAMPLED_ROW_REVIEW_METHOD:
            effective_allowed = sorted(raw_allowed_sources)
        else:
            effective_allowed = sorted(raw_allowed_sources - BATCH_ONLY_LABEL_SOURCES)
        self.report["checks"]["policy"] = {
            "applied": dict(p),
            "allowed_label_sources": p.get("allowed_label_sources"),
            "effective_allowed_label_sources": effective_allowed,
            "batch_only_label_sources_active": bool(
                restricted_active and self.review_mode == BATCH_SAMPLED_ROW_REVIEW_METHOD
            ),
            "review_mode": self.review_mode,
        }
        self.report["checks"]["replay"] = {
            **replay,
            "policy_gates": {
                key: p.get(key)
                for key in (
                    "min_replay_sample_share",
                    "min_replay_token_share",
                    "max_replay_sample_share",
                    "max_replay_token_share",
                )
            },
            "mix_report_stats_required": metrics["replay_rows"] > 0,
        }
        self.report["summary"] = {
            "rows": n,
            "action_rows": metrics["action_rows"],
            "replay_rows": metrics["replay_rows"],
            "replay_sample_share": replay_sample_share,
            "replay_tokens_est": replay["tokens_est"],
            "replay_token_share": replay_token_share,
            "unique_ids": metrics["unique_ids"],
            "single_rows": chunk["single_rows"],
            "chunk_rows": chunk["chunk_rows"],
            "three_action_rows": chunk["three_action_rows"],
            "three_action_share": chunk["three_action_share"],
            "domains": metrics["domain_counts"],
            "repeated_row_share": metrics["repeated_row_share"],
            "duplicate_input_share": metrics["duplicate_input_share"],
            "conflicting_input_groups": metrics["conflicting_input_groups"],
            "confidence_present": conf["present"],
            "confidence_missing": conf["missing"],
            "confidence_coverage": conf["coverage"],
            "label_source_missing": labels["missing_count"],
            "label_source_invalid": labels["invalid_count"],
            "extraction_score_rows": labels["extraction_score_rows"],
            "rlcd_pairs": len(self.rlcd_rows),
            "frozen_evals": len(self.frozen_eval_entries),
        }


    # ------------------------------------------------------------ run/finish
    def run(self) -> dict[str, Any]:
        if not self.load_spec():
            return self.finish()
        if not self.load_core_files():
            return self.finish()
        self.load_sources()
        self.validate_train_rows()
        self.match_row_sources()
        self.validate_row_review()
        self.validate_rlcd_rows()
        self.validate_frozen_evals()
        self.validate_eval_file_audit()
        if self.isolation_report is not None and "isolation_report" not in self.report["checks"].get("reports_binding", {}):
            self._validate_isolation_report()
        self._validate_mix_report()
        self.audit_and_policy()
        return self.finish()

    def finish(self) -> dict[str, Any]:
        blockers = self.log.to_list()
        self.report["blockers"] = blockers
        self.report["ok"] = len(blockers) == 0
        spec_mock = bool(
            self.spec
            and (
                self.spec.get("mock") is True
                or self.spec.get("integration_only") is True
                or str(self.spec.get("delivery", "")).strip().lower() == "mock"
                or str(self.spec.get("mode", "")).strip().lower() == "mock"
            )
        )
        self.report["mock"] = bool(self.mock_mode or spec_mock)
        self.report["delivery_eligible"] = bool(
            self.report["ok"] and not self.mock_mode and not spec_mock
        )
        self.report["warnings"] = list(dict.fromkeys(self.warnings))
        file_list = sorted(self.files.values(), key=lambda r: (str(r.get("role", "")), str(r.get("path", ""))))
        self.report["files"] = {r["role"]: r for r in file_list}
        image_entries = []
        for key in sorted(self.images):
            rec = self.images[key]
            image_entries.append(
                {
                    "path": rec["path"],
                    "sha256": rec["sha256"],
                    "roles": sorted(rec.get("roles", [])),
                }
            )
        self.report["image_files"] = image_entries
        merkle_basis = "\n".join(f"{e['sha256']}  {e['path']}" for e in image_entries)
        self.report["image_merkle_root"] = _file_bytes_sha256(merkle_basis.encode("utf-8")) if image_entries else None
        self.report["blocking_codes"] = [b["code"] for b in blockers]
        return self.report


def verify_release(
    spec_path: Path | str,
    *,
    package_dir: Path | str | None = None,
    mock_mode: bool = False,
) -> dict[str, Any]:
    """Verify a release package and return a structured report.

    A formal manifest is only written by :func:`write_release_manifest` when
    ``ok`` and ``delivery_eligible`` are true and ``mock`` is false.
    """
    verifier = ReleaseVerifier(spec_path, package_dir_override=package_dir, mock_mode=mock_mode)
    return verifier.run()


# --------------------------------------------------------------- manifest I/O
def write_release_manifest(report: Mapping[str, Any], manifest_path: Path | str) -> Path:
    if report.get("mock") or not report.get("ok") or not report.get("delivery_eligible"):
        raise ValueError("refusing to write a formal release manifest for a failed or mock verification")
    if report.get("blockers"):
        raise ValueError("refusing to write a formal release manifest with blocking reasons")
    # Fail closed if anything changed between verification and manifest emission.
    for rec in report.get("files", {}).values():
        p = Path(str(rec["path"]))
        if not p.is_file():
            raise ValueError(f"bound file disappeared before manifest write: {p}")
        if file_sha256(p) != rec["sha256"]:
            raise ValueError(f"bound file changed after verification: {p}")
        if rec.get("size") is not None and p.stat().st_size != rec["size"]:
            raise ValueError(f"bound file size changed after verification: {p}")
    for rec in report.get("image_files", []):
        p = Path(str(rec["path"]))
        if not p.is_file():
            raise ValueError(f"bound image disappeared before manifest write: {p}")
        if file_sha256(p) != rec["sha256"]:
            raise ValueError(f"bound image changed after verification: {p}")
    target = Path(manifest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "created_at": _utc_now(),
        "ok": True,
        "delivery_eligible": True,
        "mock": False,
        "release_id": report.get("release_id"),
        "image_merkle_root": report.get("image_merkle_root"),
        "files": sorted(
            [
                {
                    "role": rec["role"],
                    "path": rec["path"],
                    "sha256": rec["sha256"],
                    "size": rec.get("size"),
                }
                for rec in report.get("files", {}).values()
            ],
            key=lambda r: (str(r["role"]), str(r["path"])),
        ),
        "image_files": report.get("image_files", []),
        "verification_report_sha256": canonical_json_sha256(report),
        "verification": report,
    }
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def verify_release_manifest(
    manifest_path: Path | str, *, training_path: Path | str | None = None,
) -> dict[str, Any]:
    """Recompute all file/image hashes recorded in a formal manifest."""
    log = _BlockerLog()
    path = Path(manifest_path)
    result: dict[str, Any] = {
        "schema": "openskydive.v2_release_manifest_check.v1",
        "ok": False,
        "mock": False,
        "manifest_path": str(path),
        "files_verified": 0,
        "images_verified": 0,
        "blockers": [],
    }
    if not path.is_file():
        log.add("manifest_missing", "release manifest does not exist", example=str(path))
        result["blockers"] = log.to_list()
        return result
    try:
        manifest = _safe_load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        log.add("manifest_invalid", f"release manifest is invalid JSON: {exc}")
        result["blockers"] = log.to_list()
        return result
    if not isinstance(manifest, Mapping):
        log.add("manifest_invalid", "release manifest root must be an object")
        result["blockers"] = log.to_list()
        return result
    if manifest.get("schema") != SCHEMA_MANIFEST:
        log.add("manifest_schema_mismatch", f"expected manifest schema {SCHEMA_MANIFEST}")
    if manifest.get("ok") is not True:
        log.add("manifest_not_ok", "manifest ok is not true")
    if manifest.get("delivery_eligible") is not True:
        log.add("manifest_not_deliverable", "manifest is not marked delivery_eligible")
    if manifest.get("mock") is not False:
        log.add("manifest_mock_not_allowed", "mock manifest cannot be verified as a formal release")

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        log.add("manifest_files_missing", "manifest must list bound files")
        files = []
    seen_roles: set[str] = set()
    for item in files:
        if not isinstance(item, Mapping) or not item.get("path") or not item.get("sha256"):
            log.add("manifest_file_entry_invalid", "manifest file entry needs path and sha256")
            continue
        seen_roles.add(str(item.get("role", "")))
        p = Path(str(item["path"]))
        if not p.is_file():
            log.add("manifest_file_missing", "file bound by manifest is missing", example=str(p))
            continue
        try:
            actual = file_sha256(p)
            size = p.stat().st_size
        except OSError:
            log.add("manifest_file_unreadable", "file bound by manifest is unreadable", example=str(p))
            continue
        if str(item["sha256"]).lower() != actual:
            log.add("manifest_file_swapped", "file contents changed after manifest", example=str(p))
        expected_size = item.get("size")
        if expected_size is not None and expected_size != size:
            log.add("manifest_file_size_changed", "file size changed after manifest", example=str(p))
        result["files_verified"] += 1
    for required_role in ("spec", "train", "rlcd", "mix_report", "isolation_report"):
        if required_role not in seen_roles:
            log.add("manifest_required_role_missing", "manifest missing required bound file role", example=required_role)

    images = manifest.get("image_files")
    if not isinstance(images, list) or not images:
        log.add("manifest_images_missing", "manifest must list bound image files")
        images = []
    recompute_entries: list[tuple[str, str]] = []
    for item in images:
        if not isinstance(item, Mapping) or not item.get("path") or not item.get("sha256"):
            log.add("manifest_image_entry_invalid", "manifest image entry needs path and sha256")
            continue
        p = Path(str(item["path"]))
        if not p.is_file():
            log.add("manifest_image_missing", "image bound by manifest is missing", example=str(p))
            continue
        try:
            actual = file_sha256(p)
        except OSError:
            log.add("manifest_image_unreadable", "image bound by manifest is unreadable", example=str(p))
            continue
        if str(item["sha256"]).lower() != actual:
            log.add("manifest_image_swapped", "image bytes changed after manifest", example=str(p))
        recompute_entries.append((str(p.resolve()), actual))
        result["images_verified"] += 1
    recompute_basis = [
        f"{sha}  {path}" for path, sha in sorted(recompute_entries, key=lambda item: item[0])
    ]
    recomputed_root = (
        _file_bytes_sha256("\n".join(recompute_basis).encode("utf-8"))
        if recompute_basis
        else None
    )
    if manifest.get("image_merkle_root") != recomputed_root:
        log.add("manifest_image_root_mismatch", "image merkle/root digest changed after manifest")
    embedded = manifest.get("verification")
    if isinstance(embedded, Mapping):
        actual_report_hash = canonical_json_sha256(embedded)
        if manifest.get("verification_report_sha256") != actual_report_hash:
            log.add("manifest_report_hash_mismatch", "embedded verification report hash mismatch")
        if embedded.get("ok") is not True or embedded.get("delivery_eligible") is not True or embedded.get("mock") is not False:
            log.add("manifest_embedded_report_invalid", "embedded verification report is not a formal passing report")
        bound = embedded.get("files")
        if (
            not isinstance(bound, Mapping)
            or len(files) != len(bound)
            or len(seen_roles) != len(files)
            or any(not isinstance(item, Mapping) or bound.get(str(item.get("role"))) != item for item in files)
            or images != embedded.get("image_files")
            or manifest.get("image_merkle_root") != embedded.get("image_merkle_root")
        ):
            log.add("manifest_bindings_mismatch", "manifest and verification report bind different files")
        if training_path is not None and not log.to_list():
            if Path(training_path).resolve() != Path(bound["train"]["path"]).resolve():
                log.add("manifest_train_path_mismatch", "training input is not the released train file")
            else:
                # Reapply current checks even when an older manifest still hashes correctly.
                current = verify_release(bound["spec"]["path"], package_dir=embedded.get("package_dir"))
                if not current["ok"] or not current["delivery_eligible"] or current["mock"]:
                    codes = ", ".join(b["code"] for b in current["blockers"])
                    log.add("release_recheck_failed", f"current release checks failed: {codes}")
                elif current["files"] != bound or current["image_files"] != images:
                    log.add("release_recheck_changed", "current release binds different files or images")
                else:
                    result["package_dir"] = current["package_dir"]
                    result["train_sha256"] = bound["train"]["sha256"]
    else:
        log.add("manifest_embedded_report_missing", "manifest verification report is missing")
    blockers = log.to_list()
    result["blockers"] = blockers
    result["ok"] = len(blockers) == 0
    return result


# ------------------------------------------------------------ mock fixture
def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    lines = [json.dumps(dict(r), ensure_ascii=False, sort_keys=True) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_mock_image(path: Path, index: int) -> str:
    from PIL import Image

    # Each fixture needs distinct visible pixels even if re-encoded.
    Image.new("RGB", (1, 1), (index, 0, 0)).save(path)
    return file_sha256(path)


def _mock_action(x: int, y: int) -> dict[str, Any]:
    return {"type": "click", "x": int(x), "y": int(y)}


def _mock_chunk_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    target_kind_counts: Counter[str] = Counter()
    chunk_len_counts: Counter[str] = Counter()
    chunk_kind_counts: Counter[str] = Counter()
    chunk_rows = 0
    single_rows = 0
    three_action_rows = 0
    total_actions = 0
    for row in rows:
        kind = str(row.get("target_kind", ""))
        target_kind_counts[kind] += 1
        if kind == "single":
            single_rows += 1
            clen = 1
            actions = [row["target"]["action"]]
        else:
            chunk_rows += 1
            actions = list(row["target"]["actions"])
            clen = len(actions)
        if clen == 3:
            three_action_rows += 1
        chunk_len_counts[str(clen)] += 1
        chunk_kind_counts[str(row.get("chunk_kind", "single" if kind == "single" else ""))] += 1
        total_actions += len(actions)
    return {
        "chunk_rows": chunk_rows,
        "single_rows": single_rows,
        "chunk_share": (chunk_rows / n) if n else 0.0,
        "target_kind_counts": dict(sorted(target_kind_counts.items())),
        "chunk_len_counts": dict(sorted(chunk_len_counts.items())),
        "chunk_kind_counts": dict(sorted(chunk_kind_counts.items())),
        "total_actions": total_actions,
        "three_action_rows": three_action_rows,
        "three_action_share": (three_action_rows / n) if n else 0.0,
        "three_action_share_of_chunks": (three_action_rows / chunk_rows) if chunk_rows else 0.0,
    }


def build_mock_release_package(root: Path | str, *, mock: bool = True) -> Path:
    """Create a self-contained tiny legal-format fixture for mock integration.

    When ``mock=True`` the spec is explicitly marked mock, so formal
    verification rejects it as non-deliverable while ``--mock`` can run the
    full verifier logic.  When ``mock=False`` the same fixture is usable as a
    synthetic passing-input unit-test package only; it is not a real dataset.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    images_dir = root / "images"
    evidence_dir = root / "evidence"
    images_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    image_hashes: dict[str, str] = {}
    for i in range(1, 8):
        image_hashes[f"image_{i}"] = _write_mock_image(images_dir / f"image_{i}.png", i)
    for i in range(2):
        image_hashes[f"eval_{i}"] = _write_mock_image(images_dir / f"eval_{i}.png", 100 + i)

    base_rows: list[dict[str, Any]] = []
    row_specs = [
        ("mock-row-1", "Mock grounding task one", "grounding", "single", 1, None, 92.0),
        ("mock-row-2", "Mock multistep task two", "multistep_gui", "single", 1, "image_1", 81.0),
        ("mock-row-3", "Mock drawing ink task three", "drawing_ink", "single", 1, None, 88.0),
        ("mock-row-4", "Mock vector annotate task four", "vector_annotation", "single", 1, None, 79.0),
        ("mock-row-5", "Mock game task five", "game_action", "single", 1, None, 75.0),
        ("mock-row-6", "Mock chunked multistep task six", "multistep_gui", "chunk", 3, None, 70.0),
    ]
    for idx, (rid, task, domain, kind, clen, prev_key, conf) in enumerate(row_specs, 1):
        image_key = f"image_{idx}"
        image_path = images_dir / f"{image_key}.png"
        actions = [_mock_action(100 * idx + j * 10, 200 + j * 20) for j in range(1 if kind == "single" else clen)]
        target: dict[str, Any] = {
            "confidence": conf, "compact": "\n".join(json.dumps(a) for a in actions),
        }
        if kind == "single":
            target["action"] = actions[0]
        else:
            target["actions"] = actions
        meta: dict[str, Any] = {
            "image_sha256": image_hashes[image_key],
            "source_label": "fixture_public_source",
        }
        prev_path_value = None
        if prev_key:
            prev_path_value = str((images_dir / f"{prev_key}.png").resolve())
            meta["prev_image_sha256"] = image_hashes[prev_key]
        row = {
            "id": rid,
            "task_id": rid,
            "task": task,
            "instruction": task,
            "domain": domain,
            "source_dataset": "fixture_public_source",
            "source_id": rid,
            "image": str(image_path.resolve()),
            "prev_image": prev_path_value,
            "history": [],
            "screen_size": [1280, 720],
            "target_kind": kind,
            "chunk_len": clen,
            "chunk_kind": "single" if kind == "single" else "next_actions",
            "target": target,
            "confidence": conf,
            "label_source": "human_verified",
            "reward": 1.0,
            "is_positive": True,
            "quality": 1.0,
            "rlcd_negatives": [],
            "meta": meta,
        }
        base_rows.append(row)

    # One explicitly marked upsample copy exercises repeated-row accounting.
    repeated = json.loads(json.dumps(base_rows[0]))
    repeated["id"] = "mock-row-1:r1"
    repeated["task_id"] = "mock-row-1"
    repeated["meta"]["upsampled"] = True
    repeated["meta"]["repeat_of"] = "mock-row-1"
    rows = [base_rows[0], repeated, *base_rows[1:]]

    # One RLCD pair for the first row.
    neg_action = _mock_action(901, 902)
    pos = base_rows[0]
    pair = {
        "pair_id": "mock-rlcd-1",
        "positive_id": pos["id"],
        "image": pos["image"],
        "task": pos["task"],
        "n_actions": 1,
        "positive": {
            "target": {"action": pos["target"]["action"], "compact_v2": pos["target"]["compact"]},
            "compact_v2": pos["target"]["compact"],
            "reward": 1.0,
            "is_positive": True,
        },
        "negative": {
            "neg_type": "coord_offset",
            "raw_action": neg_action,
            "compact_v2": "click(901,902)",
            "target": {"action": neg_action, "compact_v2": "click(901,902)"},
            "reward": 0.0,
            "is_positive": False,
        },
    }
    rows[0]["rlcd_negatives"] = [
        {
            "neg_type": "coord_offset",
            "raw_action": neg_action,
            "target": pair["negative"]["target"],
            "reward": 0.0,
            "is_positive": False,
        }
    ]
    rlcd_rows = [pair]

    frozen_rows = [
        {
            "id": "mock-eval-1",
            "task_id": "mock-eval-1",
            "task": "Mock frozen evaluation task alpha",
            "instruction": "Mock frozen evaluation task alpha",
            "domain": "grounding",
            "image": str((images_dir / "eval_0.png").resolve()),
            "prev_image": None,
            "screen_size": [1280, 720],
        }
    ]

    train_file = root / "train.jsonl"
    rlcd_file = root / "rlcd_pairs.jsonl"
    eval_file = root / "eval.jsonl"
    frozen_file = root / "frozen_eval.jsonl"
    _write_jsonl(train_file, rows)
    _write_jsonl(rlcd_file, rlcd_rows)
    _write_jsonl(eval_file, [])
    _write_jsonl(frozen_file, frozen_rows)
    frozen_image_hash = image_hashes["eval_0"]
    frozen_image_digest = canonical_json_sha256([frozen_image_hash])

    license_file = evidence_dir / "source_license.md"
    private_file = evidence_dir / "source_private_use.md"
    row_review_file = evidence_dir / "row_review.md"
    license_file.write_text("Fixture license review: MIT license verified.\n", encoding="utf-8")
    private_file.write_text("Fixture private training use review: approved by human reviewer.\n", encoding="utf-8")
    row_review_file.write_text("Fixture line-by-line row review: reviewed every row and image hash.\n", encoding="utf-8")

    review_entries = []
    for row in rows:
        meta = row["meta"]
        review_entries.append(
            {
                "id": row["id"],
                "source_id": "fixture_public_source",
                "image_sha256": meta["image_sha256"],
                "prev_image_sha256": meta.get("prev_image_sha256"),
                "decision": "approved",
                "row_sha256": canonical_row_sha256(row),
            }
        )
    review_manifest = evidence_dir / "reviewed_rows.jsonl"
    _write_jsonl(review_manifest, review_entries)

    train_sha = file_sha256(train_file)
    review_manifest_sha = file_sha256(review_manifest)
    license_sha = file_sha256(license_file)
    private_sha = file_sha256(private_file)
    row_review_sha = file_sha256(row_review_file)
    frozen_sha = file_sha256(frozen_file)

    chunk_stats = _mock_chunk_stats(rows)
    n = len(rows)
    domain_counts = Counter(str(r["domain"]) for r in rows)
    domain_base: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        meta = r.get("meta") or {}
        domain_base[str(r["domain"])].add(
            str(meta.get("repeat_of") or r["id"]) if meta.get("upsampled") else str(r["id"])
        )
    domain_stats: dict[str, Any] = {}
    domain_reuse: dict[str, Any] = {}
    target_weights = {
        "grounding": 0.25,
        "multistep_gui": 0.30,
        "drawing_ink": 0.18,
        "vector_annotation": 0.12,
        "game_action": 0.15,
    }
    for domain in ALLOWED_DOMAINS:
        total = domain_counts.get(domain, 0)
        unique = len(domain_base.get(domain, set()))
        dup = max(0, total - unique)
        reuse = {
            "unique_sampled_count": unique,
            "sampled_count": total,
            "duplicate_copies": dup,
            "reuse_rate": (total / unique) if unique else 0.0,
            "repeated_row_share": (dup / total) if total else 0.0,
        }
        domain_reuse[domain] = reuse
        domain_stats[domain] = {
            **reuse,
            "target_count": total,
            "target_weight": target_weights[domain],
            "effective_target_share": (total / n) if n else 0.0,
        }

    mix_report = {
        "protocol": PROTOCOL,
        "action_schema": ACTION_SCHEMA,
        "coord_space": COORD_SPACE,
        "out_dir": str(root.resolve()),
        "mixture_size_actual": n,
        "valid_counts": {
            "train_raw": n,
            "train_after_eval_filter": n,
            "train_after_mixture": n,
            "mixture_size_actual": n,
            "eval_output": 0,
            "train_before_eval_filter": n,
        },
        "eval_filter": {
            "strict": True,
            "before": n,
            "after": n,
            "removed": 0,
            "by_dimension": {
                "image": 0,
                "prev_image": 0,
                "original_id": 0,
                "base_task_id": 0,
                "task_text": 0,
            },
            "by_source": {},
        },
        "chunk_stats": chunk_stats,
        "domain_stats": domain_stats,
        "domain_reuse": domain_reuse,
        "mixture": {
            "requested_size": n,
            "actual_size": n,
            "max_upsample_factor": 2.0,
            "allocations": {d: domain_counts.get(d, 0) for d in ALLOWED_DOMAINS},
        },
        "rlcd_stats": {
            "enabled": True,
            "rows_with_negatives": 1,
            "rows_without_negatives": n - 1,
            "total_negatives": 1,
            "pairs_written": 1,
        },
        "eval_counts": {"rows": 0, "frozen_eval_sets": 1},
        "isolation": {
            "ok": True,
            "eval_sets": 1,
            "blocking_overlap_total": 0,
            "blocking_missing_total": 0,
        },
    }
    (root / "mix_report.json").write_text(json.dumps(mix_report, ensure_ascii=False, indent=2), encoding="utf-8")

    isolation_report = {
        "ok": True,
        "ignore_task_text": False,
        "strict_dimensions": ["image", "id", "base_task_id", "task_text"],
        "blocking_overlap_total": 0,
        "blocking_missing_total": 0,
        "train_rows_audited": n,
        "train_rows": n,
        "eval_sets": [
            {
                "path": str(frozen_file.resolve()),
                "kind": "frozen_eval",
                "rows": len(frozen_rows),
                "ok": True,
                "overlap_counts": {"image": 0, "id": 0, "base_task_id": 0, "task_text": 0},
                "overlap_ids": {"image": [], "id": [], "base_task_id": [], "task_text": []},
                "train_missing_image_count": 0,
                "eval_missing_image_count": 0,
                "train_rows": n,
                "eval_rows": len(frozen_rows),
                "ignore_task_text": False,
                "images_hashed": {"train": len({r["meta"]["image_sha256"] for r in rows}), "eval": 1},
                "error": None,
            }
        ],
    }
    (root / "isolation_report.json").write_text(json.dumps(isolation_report, ensure_ascii=False, indent=2), encoding="utf-8")

    source_record = {
        "id": "fixture_public_source",
        "match": {"source_dataset": ["fixture_public_source"]},
        "status": "approved",
        "synthetic": False,
        "provenance_kind": "public_dataset",
        "source_url": "https://example.invalid/fixture",
        "license": "MIT",
        "license_url": "https://opensource.org/license/mit",
        "license_evidence_file": "evidence/source_license.md",
        "license_evidence_sha256": license_sha,
        "private_training_use": {
            "approved": True,
            "scope": ["private_training_use"],
            "method": "human_legal_review",
            "reviewer": "fixture-reviewer",
            "reviewed_at": "2026-12-22",
            "evidence_file": "evidence/source_private_use.md",
            "evidence_sha256": private_sha,
        },
    }
    spec = {
        "schema": SCHEMA_SPEC,
        "release_id": "mock-fixture" if mock else "fixture-synthetic-pass",
        "package_dir": ".",
        "train_file": "train.jsonl",
        "rlcd_file": "rlcd_pairs.jsonl",
        "eval_file": "eval.jsonl",
        "mix_report": "mix_report.json",
        "isolation_report": "isolation_report.json",
        "allowed_image_roots": ["images"],
        "sources": [source_record],
        "row_review": {
            "method": "line_by_line_human_review",
            "reviewer": "fixture-reviewer",
            "reviewed_at": "2026-12-22",
            "evidence_file": "evidence/row_review.md",
            "evidence_sha256": row_review_sha,
            "manifest_file": "evidence/reviewed_rows.jsonl",
            "manifest_sha256": review_manifest_sha,
            "train_sha256": train_sha,
        },
        "frozen_evals": [
            {
                "id": "mock_frozen_eval",
                "path": "frozen_eval.jsonl",
                "sha256": frozen_sha,
                "rows": len(frozen_rows),
                "image_hashes_sha256": frozen_image_digest,
            }
        ],
        "policy": {},
    }
    if mock:
        spec["mock"] = True
    spec_path = root / "release_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec_path


# ------------------------------------------------------------------- CLI
def _print_report(report: Mapping[str, Any], pretty: bool = False) -> None:
    print(json.dumps(report, ensure_ascii=False, indent=2 if pretty else None, sort_keys=True))


def _write_report_file(path: Path | str, report: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify an OpenSkydive v2 training release package on CPU and emit a "
            "hashed manifest only when all formal gates pass."
        )
    )
    parser.add_argument("--spec", help="path to release_spec.json")
    parser.add_argument("--package-dir", help="optional override for spec.package_dir")
    parser.add_argument("--manifest-out", help="formal manifest output path (never allowed with --mock)")
    parser.add_argument("--report-out", help="optional path to write the verification report JSON")
    parser.add_argument("--verify-manifest", help="recompute hashes bound by an existing release manifest")
    parser.add_argument("--mock", action="store_true", help="run built-in mock integration; never deliverable")
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON output")
    args = parser.parse_args(argv)

    if args.verify_manifest:
        result = verify_release_manifest(args.verify_manifest)
        _print_report(result, args.pretty)
        return 0 if result.get("ok") else 1

    if args.mock:
        if args.manifest_out:
            result = {
                "ok": False,
                "mock": True,
                "delivery_eligible": False,
                "blockers": [
                    {
                        "code": "mock_manifest_forbidden",
                        "message": "--mock cannot write a formal release manifest",
                        "count": 1,
                        "examples": [],
                    }
                ],
            }
            _print_report(result, args.pretty)
            print("BLOCKER mock_manifest_forbidden: --mock cannot write a formal release manifest", file=sys.stderr)
            return 2
        with tempfile.TemporaryDirectory(prefix="openskydive_mock_release_") as td:
            spec_path = build_mock_release_package(Path(td) / "mock_package", mock=True)
            report = verify_release(spec_path, mock_mode=True)
        report["manifest_path"] = None
        if args.report_out:
            _write_report_file(args.report_out, report)
        _print_report(report, args.pretty)
        for blocker in report.get("blockers", []):
            print(f"BLOCKER {blocker.get('code')}: {blocker.get('message')}", file=sys.stderr)
        return 0 if report.get("ok") else 1

    if not args.spec:
        parser.error("--spec is required unless --mock or --verify-manifest is used")
    report = verify_release(args.spec, package_dir=args.package_dir, mock_mode=False)
    manifest_path: Path | None = None
    if report.get("ok") and report.get("delivery_eligible") and not report.get("mock"):
        out = args.manifest_out
        if out is None:
            out = str(Path(args.spec).resolve().parent / "release_manifest.json")
        try:
            manifest_path = write_release_manifest(report, out)
        except (OSError, ValueError) as exc:
            report["ok"] = False
            report["delivery_eligible"] = False
            report.setdefault("blockers", []).append(
                {
                    "code": "manifest_write_failed",
                    "message": f"could not write release manifest: {exc}",
                    "count": 1,
                    "examples": [str(out)],
                }
            )
    report["manifest_path"] = str(manifest_path) if manifest_path is not None else None
    if args.report_out:
        _write_report_file(args.report_out, report)
    _print_report(report, args.pretty)
    for blocker in report.get("blockers", []):
        print(f"BLOCKER {blocker.get('code')}: {blocker.get('message')}", file=sys.stderr)
    return 0 if report.get("ok") and report.get("delivery_eligible") else 1


if __name__ == "__main__":
    raise SystemExit(main())






