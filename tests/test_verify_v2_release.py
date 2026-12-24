"""CPU-only regression tests for training/verify_v2_release.py."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from training import verify_v2_release as v


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _save_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows)
        + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _codes(report) -> set[str]:
    return {str(b.get("code")) for b in report.get("blockers", [])}


def _assert_fails(report, *expected_codes: str) -> None:
    assert report["ok"] is False, report.get("summary")
    assert report["delivery_eligible"] is False
    assert report.get("blockers"), "failure must list blocking reasons"
    codes = _codes(report)
    for code in expected_codes:
        assert code in codes, f"expected blocker {code!r}, got {sorted(codes)}"


def _make_pkg(tmp_path: Path, mock: bool = False, name: str = "pkg") -> Path:
    return v.build_mock_release_package(tmp_path / name, mock=mock)


def _mutate_spec(spec_path: Path, fn) -> None:
    spec = _load_json(spec_path)
    fn(spec)
    _save_json(spec_path, spec)


def _refresh_review_manifest_hash(spec_path: Path) -> None:
    pkg = spec_path.parent
    spec = _load_json(spec_path)
    manifest = pkg / spec["row_review"]["manifest_file"]
    spec["row_review"]["manifest_sha256"] = v.file_sha256(manifest)
    _save_json(spec_path, spec)


def _refresh_train_sha(spec_path: Path, rows: list[dict]) -> None:
    pkg = spec_path.parent
    train = pkg / "train.jsonl"
    _save_jsonl(train, rows)
    spec = _load_json(spec_path)
    spec["row_review"]["train_sha256"] = v.file_sha256(train)
    _save_json(spec_path, spec)


def _all_codes(result) -> set[str]:
    return _codes(result)


# ------------------------------------------------------- replay general_qa fixtures
def _make_replay_row(
    pkg: Path,
    *,
    rid: str = "replay-test-1",
    index: int = 1,
    bucket: str = "general_vqa_knowledge",
    license: str = "Apache-2.0",
    source_dataset: str = "fixture_replay_source",
) -> dict:
    from PIL import Image

    images_dir = pkg / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    img_path = images_dir / f"{rid}.png"
    Image.new("RGB", (4, 4), ((index * 17) % 255, 40, 90)).save(img_path)
    sha = v.file_sha256(img_path)
    prompt = f"Replay fixture question {index}: what is shown?"
    answer = f"Fixture answer {index}."
    attribution = f"Fixture replay attribution {index}."
    return {
        "id": rid,
        "record_type": "general_qa",
        "schema_view": v.REPLAY_QA_SCHEMA_VIEW,
        "replay_bucket": bucket,
        "source_dataset": source_dataset,
        "license": license,
        "license_class": "permissive",
        "license_risk": "low",
        "attribution": attribution,
        "source_url": "https://example.invalid/replay",
        "prompt": prompt,
        "answer": answer,
        "task": prompt,
        "image": f"images/{img_path.name}",
        "image_sha256": sha,
        "screen_size": [4, 4],
        "target_kind": "general_qa",
        "confidence": None,
        "rlcd_negatives": [],
        "meta": {
            "schema_view": v.REPLAY_QA_SCHEMA_VIEW,
            "record_type": "general_qa",
            "replay_bucket": bucket,
            "license": license,
            "attribution": attribution,
            "source_dataset": source_dataset,
            "image_sha256": sha,
            "not_action_target": True,
            "is_replay": True,
            "answer_tokens_est": 6,
        },
    }


def _mix_pkg_with_replay(
    spec_path: Path,
    replay_rows: list[dict],
    *,
    action_mutate=None,
    mix_mutate=None,
    spec_mutate=None,
) -> Path:
    pkg = spec_path.parent
    action_rows = _load_jsonl(pkg / "train.jsonl")
    if action_mutate is not None:
        action_mutate(action_rows)
    rows = [*action_rows, *replay_rows]
    train = pkg / "train.jsonl"
    _save_jsonl(train, rows)

    spec = _load_json(spec_path)
    spec["row_review"]["train_sha256"] = v.file_sha256(train)

    iso_path = pkg / spec.get("isolation_report", "isolation_report.json")
    iso = _load_json(iso_path)
    iso["train_rows_audited"] = len(rows)
    iso["train_rows"] = len(rows)
    _save_json(iso_path, iso)

    mix_path = pkg / spec.get("mix_report", "mix_report.json")
    rep = _load_json(mix_path)
    action_tokens_est = sum(v._action_row_tokens_est(r, "") for r in action_rows)
    replay_tokens_est = sum(v._replay_answer_tokens_est(r) for r in replay_rows)
    total_tokens = action_tokens_est + replay_tokens_est
    rep["replay_stats"] = {
        "rows": len(replay_rows),
        "total_rows": len(rows),
        "action_rows": len(action_rows),
        "sample_share": (len(replay_rows) / len(rows)) if rows else 0.0,
        "tokens_est": replay_tokens_est,
        "action_tokens_est": action_tokens_est,
        "token_share": (replay_tokens_est / total_tokens) if total_tokens else 0.0,
        "by_bucket": dict(
            Counter(str(r.get("replay_bucket") or "?") for r in replay_rows)
        ),
        "by_source": dict(
            Counter(str(r.get("source_dataset") or "?") for r in replay_rows)
        ),
        "by_license": dict(Counter(str(r.get("license") or "?") for r in replay_rows)),
        "schema_view": v.REPLAY_QA_SCHEMA_VIEW,
        "no_action_targets": True,
    }
    if mix_mutate is not None:
        mix_mutate(rep)
    _save_json(mix_path, rep)
    if spec_mutate is not None:
        spec_mutate(spec)
    _save_json(spec_path, spec)
    return spec_path


# ------------------------------------------------------------------ mock/formal
def test_mock_cli_is_non_deliverable_and_never_writes_manifest(tmp_path: Path, capsys):
    rc = v.main(["--mock"])
    out, _err = capsys.readouterr()
    assert rc == 0, out
    report = json.loads(out)
    assert report["ok"] is True, report.get("blockers")
    assert report["mock"] is True
    assert report["delivery_eligible"] is False
    assert report["manifest_path"] is None

    target = tmp_path / "forbidden_manifest.json"
    rc2 = v.main(["--mock", "--manifest-out", str(target)])
    out2, err2 = capsys.readouterr()
    assert rc2 != 0
    assert not target.exists()
    parsed = json.loads(out2)
    assert parsed["ok"] is False
    assert parsed["delivery_eligible"] is False
    assert "mock_manifest_forbidden" in _codes(parsed)
    assert "BLOCKER" in err2


def test_mock_spec_rejected_in_formal_mode(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=True)
    report = v.verify_release(spec)
    _assert_fails(report, "mock_not_allowed_for_delivery")
    assert report["mock"] is True
    assert report["delivery_eligible"] is False

    manifest = tmp_path / "m.json"
    rc = v.main(["--spec", str(spec), "--manifest-out", str(manifest)])
    assert rc != 0
    assert not manifest.exists()


def test_training_uses_released_file_and_current_rules(tmp_path, monkeypatch):
    from training import train_omni_v2 as trainer

    spec = _make_pkg(tmp_path)
    path = spec.parent / "train.jsonl"
    manifest = v.write_release_manifest(v.verify_release(spec), spec.parent / "release_manifest.json")
    records, _, root = trainer._load_records(path, 1, release_manifest=manifest)
    assert len(records) == 1 and root == spec.parent
    other = tmp_path / "copy.jsonl"
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="manifest_train_path_mismatch"):
        trainer._load_records(other, release_manifest=manifest)
    data = _load_json(manifest)
    next(f for f in data["files"] if f["role"] == "train")["path"] = str(other)
    edited = tmp_path / "substituted.json"
    _save_json(edited, data)
    assert "manifest_bindings_mismatch" in _codes(v.verify_release_manifest(edited))
    monkeypatch.setattr(v, "verify_release", lambda *a, **kw: {"ok": False, "blockers": [{"code": "new_rule"}]})
    with pytest.raises(ValueError, match="release_recheck_failed"):
        trainer._load_records(path, release_manifest=manifest)


@pytest.mark.parametrize("missing_deps", [False, True])
def test_training_blocks_unreleased_real_input_before_model_load(tmp_path, capsys, monkeypatch, missing_deps):
    from training import train_omni_v2 as trainer

    if missing_deps:
        monkeypatch.setattr(trainer, "_TORCH_IMPORT_ERROR", ImportError("optional training stack is absent"))
    monkeypatch.setattr(trainer, "resolve_device", lambda *_: pytest.fail("Device selected before approval"))
    _save_jsonl(tmp_path / "train.jsonl", [{"id": "pending", "not_approved": True}])
    with pytest.raises(ValueError, match="unapproved"):
        trainer._load_records(tmp_path)
    out = tmp_path / "output"
    code = trainer.main(["--data", str(tmp_path), "--model", "unreleased", "--device", "cpu", "--output", str(out)])
    assert code == 2 and not out.exists()
    assert "manifest_missing" in capsys.readouterr().err


def test_formal_gate_blocks_exclusions_empty_eval_and_inconsistent_tokens(tmp_path):
    spec_path = _make_pkg(tmp_path)
    spec = _load_json(spec_path)
    entry = spec["frozen_evals"][0]
    frozen = spec_path.parent / entry["path"]
    frozen.write_text("[]" if frozen.suffix == ".json" else "", encoding="utf-8")
    entry.update(sha256=v.file_sha256(frozen), rows=0)
    _save_json(spec_path, spec)
    rows = _load_jsonl(spec_path.parent / "train.jsonl")
    rows[0]["formal_corpus"] = False
    rows[1]["meta"]["obs_images"] = [rows[1]["image"], "missing-middle.png"]
    rows[2]["action_tokens"] = ["<|act_key|>"]
    _refresh_train_sha(spec_path, rows)
    _assert_fails(v.verify_release(spec_path), "row_review_not_approved", "frozen_eval_empty",
                  "missing_chunk_observation", "inconsistent_training_target")


def test_formal_pass_writes_hashed_manifest_and_detects_post_audit_swap(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    pkg = spec.parent
    report = v.verify_release(spec)
    assert report["ok"] is True, report.get("blockers")
    assert report["delivery_eligible"] is True
    assert report["mock"] is False
    assert report["blockers"] == []
    assert report["summary"]["rows"] == 7
    assert report["summary"]["single_rows"] == 6
    assert report["summary"]["chunk_rows"] == 1
    assert report["summary"]["three_action_rows"] == 1
    assert report["summary"]["confidence_missing"] == 0
    assert report["checks"]["confidence_labels"]["missing_confidence_not_imputed"] is True
    assert report["checks"]["dataset_audit"]["conflicting_input_groups"] == 0

    manifest = tmp_path / "release_manifest.json"
    v.write_release_manifest(report, manifest)
    assert manifest.is_file()
    manifest_doc = _load_json(manifest)
    assert manifest_doc["schema"] == v.SCHEMA_MANIFEST
    assert manifest_doc["ok"] is True
    assert manifest_doc["delivery_eligible"] is True
    assert manifest_doc["mock"] is False
    assert manifest_doc["image_files"]
    assert manifest_doc["image_merkle_root"]

    check = v.verify_release_manifest(manifest)
    assert check["ok"] is True, check.get("blockers")

    # Image bytes replaced after the audit and after manifest creation.
    img = pkg / "images" / "image_1.png"
    original = img.read_bytes()
    img.write_bytes(original + b"tampered-after-audit")
    swapped = v.verify_release_manifest(manifest)
    assert swapped["ok"] is False
    assert "manifest_image_swapped" in _codes(swapped)
    recheck = v.verify_release(spec)
    assert recheck["ok"] is False
    assert "row_review_image_hash_mismatch" in _codes(recheck)
    assert "row_meta_image_hash_mismatch" in _codes(recheck)
    img.write_bytes(original)

    # Train file replaced/changed after the review audit.
    train = pkg / "train.jsonl"
    train.write_text(train.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    swapped_file = v.verify_release_manifest(manifest)
    assert swapped_file["ok"] is False
    assert "manifest_file_swapped" in _codes(swapped_file)
    recheck2 = v.verify_release(spec)
    assert recheck2["ok"] is False
    assert "row_review_train_hash_mismatch" in _codes(recheck2)


def test_cli_failure_nonzero_no_manifest_and_blocking_reason(tmp_path: Path, capsys):
    spec = _make_pkg(tmp_path, mock=False)
    _mutate_spec(spec, lambda s: s["sources"][0].__setitem__("status", "pending"))
    manifest = tmp_path / "out" / "manifest.json"
    rc = v.main(["--spec", str(spec), "--manifest-out", str(manifest)])
    out, err = capsys.readouterr()
    assert rc != 0
    assert not manifest.exists()
    report = json.loads(out)
    _assert_fails(report, "source_status_not_approved")
    assert "BLOCKER" in err
    with pytest.raises(ValueError):
        v.write_release_manifest(report, manifest)


# ------------------------------------------------------- source/license/review
def _src_status_pending(spec):
    spec["sources"][0]["status"] = "pending"


def _src_synthetic_true(spec):
    spec["sources"][0]["synthetic"] = True


def _src_provenance_synthetic(spec):
    spec["sources"][0]["provenance_kind"] = "synthetic_generation"


def _src_license_not_declared(spec):
    spec["sources"][0]["license"] = "not-declared"


def _src_license_evidence_sha_bad(spec):
    spec["sources"][0]["license_evidence_sha256"] = "0" * 64


def _src_private_not_approved(spec):
    spec["sources"][0]["private_training_use"]["approved"] = False


def _src_private_method_format(spec):
    spec["sources"][0]["private_training_use"]["method"] = "format_check"


def _src_private_reviewer_model(spec):
    spec["sources"][0]["private_training_use"]["reviewer"] = "model score gpt-5"


def _src_private_evidence_sha_bad(spec):
    spec["sources"][0]["private_training_use"]["evidence_sha256"] = "f" * 64


def _src_only_format_and_model_score(spec):
    spec["sources"][0]["private_training_use"] = {
        "approved": True,
        "scope": ["private_training_use"],
        "format_valid": True,
        "model_score": 0.99,
    }


def _src_id_synthetic_marker(spec):
    spec["sources"][0]["id"] = "desktop_game_v2"
    spec["sources"][0]["match"] = {"source_dataset": ["fixture_public_source"]}


def _row_review_format_method(spec):
    spec["row_review"]["method"] = "format_check"


def _row_review_evidence_sha_bad(spec):
    spec["row_review"]["evidence_sha256"] = "a" * 64


@pytest.mark.parametrize(
    "name,mutator,expected",
    [
        ("source_pending", _src_status_pending, "source_status_not_approved"),
        ("source_synthetic", _src_synthetic_true, "source_is_synthetic"),
        ("source_provenance", _src_provenance_synthetic, "source_provenance_not_allowed"),
        ("source_synthetic_id", _src_id_synthetic_marker, "source_excluded_simulation_or_pending"),
        ("license_not_declared", _src_license_not_declared, "source_license_invalid"),
        ("license_evidence_sha", _src_license_evidence_sha_bad, "source:fixture_public_source:license_evidence_hash_mismatch"),
        ("private_not_approved", _src_private_not_approved, "private_training_use_not_approved"),
        ("private_method_format", _src_private_method_format, "private_training_use_method_not_human"),
        ("private_reviewer_model", _src_private_reviewer_model, "private_training_use_reviewer_not_human"),
        (
            "private_evidence_sha",
            _src_private_evidence_sha_bad,
            "source:fixture_public_source:private_training_use_evidence_hash_mismatch",
        ),
        ("only_format_model_score", _src_only_format_and_model_score, "private_training_use_method_not_human"),
        ("row_review_method_format", _row_review_format_method, "row_review_method_not_human"),
        ("row_review_evidence_sha", _row_review_evidence_sha_bad, "row_review:evidence_hash_mismatch"),
    ],
)
def test_source_license_private_use_and_review_evidence_gates(tmp_path: Path, name, mutator, expected):
    spec = _make_pkg(tmp_path, mock=False, name=f"pkg_{name}")
    _mutate_spec(spec, mutator)
    report = v.verify_release(spec)
    _assert_fails(report, expected)


def test_format_or_model_score_never_counts_as_approval(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    _mutate_spec(spec, _src_only_format_and_model_score)
    report = v.verify_release(spec)
    codes = _codes(report)
    assert report["ok"] is False
    assert "private_training_use_method_not_human" in codes
    assert "private_training_use_reviewer_not_human" in codes


# ------------------------------------------------------------- row review
def _row_review_mutator(kind):
    def mutate(spec_path: Path) -> None:
        pkg = spec_path.parent
        spec = _load_json(spec_path)
        review_path = pkg / spec["row_review"]["manifest_file"]
        entries = _load_jsonl(review_path)
        if kind == "drop_one":
            entries = entries[:-1]
        elif kind == "image_hash_mismatch":
            entries[0]["image_sha256"] = "0" * 64
        elif kind == "decision_pending":
            entries[0]["decision"] = "pending"
        elif kind == "wrong_source":
            entries[0]["source_id"] = "some_other_source"
        elif kind == "ownership_conflict":
            # The repeated row shares row 1's image hash; attribute it to another source.
            for e in entries:
                if e["id"] == "mock-row-1:r1":
                    e["source_id"] = "second_source"
                    break
        elif kind == "unbound":
            for e in entries:
                e.pop("row_sha256", None)
            spec["row_review"].pop("train_sha256", None)
        elif kind == "missing_prev_hash":
            for e in entries:
                if e["id"] == "mock-row-2":
                    e["prev_image_sha256"] = None
                    break
        elif kind == "extra_id":
            entries.append(
                {
                    "id": "not-in-train",
                    "source_id": "fixture_public_source",
                    "image_sha256": entries[0]["image_sha256"],
                    "decision": "approved",
                    "row_sha256": entries[0]["row_sha256"],
                }
            )
        elif kind == "duplicate_id":
            entries.append(dict(entries[0]))
        else:
            raise AssertionError(kind)
        _save_jsonl(review_path, entries)
        spec["row_review"]["manifest_sha256"] = v.file_sha256(review_path)
        _save_json(spec_path, spec)

    return mutate


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("drop_one", "row_review_missing_id"),
        ("image_hash_mismatch", "row_review_image_hash_mismatch"),
        ("decision_pending", "row_review_not_approved"),
        ("wrong_source", "row_review_source_mismatch"),
        ("ownership_conflict", "image_ownership_conflict"),
        ("unbound", "row_review_unbound"),
        ("missing_prev_hash", "row_review_prev_hash_missing"),
        ("extra_id", "row_review_extra_id"),
        ("duplicate_id", "row_review_duplicate_id"),
    ],
)
def test_row_review_manifest_gates(tmp_path: Path, kind, expected):
    spec = _make_pkg(tmp_path, mock=False, name=f"pkg_rr_{kind}")
    _row_review_mutator(kind)(spec)
    report = v.verify_release(spec)
    _assert_fails(report, expected)


def test_train_content_change_after_row_review_is_blocked(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    rows = _load_jsonl(spec.parent / "train.jsonl")
    rows[0]["target"]["action"]["x"] = 321
    _save_jsonl(spec.parent / "train.jsonl", rows)
    report = v.verify_release(spec)
    _assert_fails(report, "row_review_row_hash_mismatch")
    assert "row_review_train_hash_mismatch" in _codes(report)
    assert "inconsistent_training_target" in _codes(report)


# ------------------------------------------------------------------ paths
def test_missing_prev_observation_and_path_escape_are_blocked(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    rows = _load_jsonl(spec.parent / "train.jsonl")
    rows[2]["prev_image"] = str(spec.parent / "images" / "missing_prev.png")
    _save_jsonl(spec.parent / "train.jsonl", rows)
    report = v.verify_release(spec)
    _assert_fails(report, "missing_previous_observation")


def test_path_traversal_and_outside_roots_are_blocked(tmp_path: Path):
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside-image-bytes")
    spec = _make_pkg(tmp_path, mock=False)
    rows = _load_jsonl(spec.parent / "train.jsonl")
    rows[2]["image"] = "../outside.png"
    _save_jsonl(spec.parent / "train.jsonl", rows)
    report = v.verify_release(spec)
    _assert_fails(report, "current_observation_outside_allowed_roots")


def test_rlcd_missing_and_outside_images_are_blocked(tmp_path: Path):
    outside = tmp_path / "outside_rlcd.png"
    outside.write_bytes(b"outside-rlcd")
    spec = _make_pkg(tmp_path, mock=False)
    pairs = _load_jsonl(spec.parent / "rlcd_pairs.jsonl")
    pairs[0]["image"] = str(outside)
    _save_jsonl(spec.parent / "rlcd_pairs.jsonl", pairs)
    report = v.verify_release(spec)
    _assert_fails(report, "rlcd_image_outside_allowed_roots")

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_rlcd_missing")
    pairs2 = _load_jsonl(spec2.parent / "rlcd_pairs.jsonl")
    pairs2[0]["image"] = str(spec2.parent / "images" / "nope.png")
    _save_jsonl(spec2.parent / "rlcd_pairs.jsonl", pairs2)
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "missing_rlcd_image")


# -------------------------------------------------------------- frozen eval
def test_frozen_eval_hash_and_row_count_integrity(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    frozen = spec.parent / "frozen_eval.jsonl"
    rows = _load_jsonl(frozen)
    rows[0]["task"] = "Changed frozen eval task"
    _save_jsonl(frozen, rows)
    report = v.verify_release(spec)
    _assert_fails(report, "frozen_eval:mock_frozen_eval_hash_mismatch")

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_frozen_rows")
    _mutate_spec(spec2, lambda s: s["frozen_evals"][0].__setitem__("rows", 99))
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "frozen_eval_row_count_mismatch")


def test_zero_leakage_strict_task_text_not_ignored(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    pkg = spec.parent
    train_rows = _load_jsonl(pkg / "train.jsonl")
    frozen_rows = _load_jsonl(pkg / "frozen_eval.jsonl")
    frozen_rows[0]["task"] = train_rows[0]["task"]
    frozen_rows[0]["instruction"] = train_rows[0]["task"]
    _save_jsonl(pkg / "frozen_eval.jsonl", frozen_rows)
    _mutate_spec(
        spec,
        lambda s: s["frozen_evals"][0].__setitem__(
            "sha256", v.file_sha256(pkg / "frozen_eval.jsonl")
        ),
    )
    report = v.verify_release(spec)
    _assert_fails(report, "frozen_eval_leakage_task_text")


def test_isolation_report_must_be_strict_and_bound_to_actual_data(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    iso_path = spec.parent / "isolation_report.json"

    iso = _load_json(iso_path)
    iso["ignore_task_text"] = True
    _save_json(iso_path, iso)
    report = v.verify_release(spec)
    _assert_fails(report, "isolation_report_not_strict")

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_iso_stale")
    iso2_path = spec2.parent / "isolation_report.json"
    iso2 = _load_json(iso2_path)
    iso2["train_rows"] = 999
    iso2["train_rows_audited"] = 999
    _save_json(iso2_path, iso2)
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "isolation_report_stale")

    spec3 = _make_pkg(tmp_path, mock=False, name="pkg_iso_empty_sets")
    iso3_path = spec3.parent / "isolation_report.json"
    iso3 = _load_json(iso3_path)
    iso3["eval_sets"] = []
    _save_json(iso3_path, iso3)
    report3 = v.verify_release(spec3)
    _assert_fails(report3, "isolation_report_eval_set_count_mismatch")


def test_missing_or_empty_task_text_is_blocked(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    rows = _load_jsonl(spec.parent / "train.jsonl")
    rows[0]["task"] = ""
    _save_jsonl(spec.parent / "train.jsonl", rows)
    report = v.verify_release(spec)
    _assert_fails(report, "missing_task_text")


# ----------------------------------------------------------------- reports
def _mix_report_mutator(kind):
    def mutate(spec_path: Path) -> None:
        path = spec_path.parent / "mix_report.json"
        rep = _load_json(path)
        if kind == "rows":
            rep["valid_counts"]["train_after_mixture"] = 999
        elif kind == "chunks":
            rep["chunk_stats"]["three_action_rows"] = 0
        elif kind == "domains":
            rep["domain_stats"]["grounding"]["sampled_count"] = 99
        elif kind == "eval_filter_strict":
            rep["eval_filter"]["strict"] = False
        elif kind == "eval_filter_task_text":
            rep["eval_filter"]["by_dimension"].pop("task_text", None)
        elif kind == "rlcd":
            rep["rlcd_stats"]["pairs_written"] = 99
        elif kind == "isolation_summary":
            rep["isolation"]["ok"] = False
        else:
            raise AssertionError(kind)
        _save_json(path, rep)

    return mutate


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("rows", "mix_report_row_count_mismatch"),
        ("chunks", "mix_report_chunk_stats_mismatch"),
        ("domains", "mix_report_domain_stats_mismatch"),
        ("eval_filter_strict", "mix_report_eval_filter_not_strict"),
        ("eval_filter_task_text", "mix_report_eval_filter_not_strict"),
        ("rlcd", "mix_report_rlcd_stats_mismatch"),
        ("isolation_summary", "mix_report_isolation_summary_mismatch"),
    ],
)
def test_reports_are_bound_to_actual_data(tmp_path: Path, kind, expected):
    spec = _make_pkg(tmp_path, mock=False, name=f"pkg_mix_{kind}")
    _mix_report_mutator(kind)(spec)
    report = v.verify_release(spec)
    _assert_fails(report, expected)


# ------------------------------------------- confidence, labels, policy gates
def test_missing_confidence_is_reported_and_never_imputed_to_100(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    rows = _load_jsonl(spec.parent / "train.jsonl")
    rows[0]["confidence"] = None
    rows[0]["target"]["confidence"] = None
    _save_jsonl(spec.parent / "train.jsonl", rows)
    report = v.verify_release(spec)
    _assert_fails(report, "confidence_coverage_below_min")
    conf = report["checks"]["confidence_labels"]["confidence"]
    assert conf["missing"] == 1
    assert conf["present"] == 6
    assert conf["missing_confidence_never_imputed"] is True
    assert "mock-row-1" in conf["missing_ids_sample"]
    assert report["summary"]["confidence_missing"] == 1
    assert report["summary"]["confidence_coverage"] < 1.0


def test_confidence_field_consistency_and_scalar_only(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    rows = _load_jsonl(spec.parent / "train.jsonl")
    rows[0]["confidence"] = 95.0
    # target.confidence stays 92.0 -> mismatch
    _save_jsonl(spec.parent / "train.jsonl", rows)
    report = v.verify_release(spec)
    _assert_fails(report, "confidence_field_mismatch")

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_conf_array")
    rows2 = _load_jsonl(spec2.parent / "train.jsonl")
    rows2[0]["target"]["confidences"] = [92.0]
    rows2[0]["confidence"] = 101.0
    rows2[0]["target"]["confidence"] = 101.0
    _save_jsonl(spec2.parent / "train.jsonl", rows2)
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "per_action_confidence_not_allowed", "invalid_confidence_value")


def test_label_source_and_extraction_scores_are_not_true_success_rates(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    rows = _load_jsonl(spec.parent / "train.jsonl")
    rows[0]["label_source"] = "extraction"
    rows[0]["meta"]["fit_score"] = 0.98
    rows[0]["meta"]["color_delta"] = 0.01
    _save_jsonl(spec.parent / "train.jsonl", rows)
    report = v.verify_release(spec)
    _assert_fails(report, "label_source_not_verified")
    labels = report["checks"]["confidence_labels"]["labels"]
    assert labels["extraction_score_rows"] >= 1

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_label_missing")
    rows2 = _load_jsonl(spec2.parent / "train.jsonl")
    rows2[0].pop("label_source", None)
    _save_jsonl(spec2.parent / "train.jsonl", rows2)
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "missing_label_source")


def test_policy_chunk_repeat_domain_and_conflicting_input_gates(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    _mutate_spec(spec, lambda s: s["policy"].__setitem__("max_repeated_row_share", 0.0))
    report = v.verify_release(spec)
    _assert_fails(report, "repeated_row_share_above_max")

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_dup_policy")
    _mutate_spec(
        spec2,
        lambda s: (
            s["policy"].__setitem__("max_duplicate_input_share", 0.0),
            s["policy"].__setitem__("min_three_action_rows", 5),
        ),
    )
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "duplicate_input_share_above_max", "three_action_rows_below_min")

    spec3 = _make_pkg(tmp_path, mock=False, name="pkg_conflict")
    rows = _load_jsonl(spec3.parent / "train.jsonl")
    # Make the repeated row conflict with row 1: same observation/task/history/kind, different action.
    rows[1]["target"]["action"]["x"] = 333
    _save_jsonl(spec3.parent / "train.jsonl", rows)
    report3 = v.verify_release(spec3)
    _assert_fails(report3, "conflicting_inputs")

    # The same current frame with different temporal context is a distinct
    # model input. The modified fixture still fails its independent hash checks.
    rows[1]["prev_image"] = str(spec3.parent / "images" / "image_7.png")
    _save_jsonl(spec3.parent / "train.jsonl", rows)
    different_prev = v.verify_release(spec3)
    assert different_prev["checks"]["dataset_audit"]["conflicting_input_groups"] == 0
    assert not different_prev["ok"]

    spec4 = _make_pkg(tmp_path, mock=False, name="pkg_domain_empty")
    rows4 = _load_jsonl(spec4.parent / "train.jsonl")
    rows4 = [r for r in rows4 if r.get("domain") != "drawing_ink"]
    _save_jsonl(spec4.parent / "train.jsonl", rows4)
    report4 = v.verify_release(spec4)
    _assert_fails(report4, "required_domain_empty")


def test_empty_rlcd_is_blocked(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False)
    (spec.parent / "rlcd_pairs.jsonl").write_text("", encoding="utf-8")
    report = v.verify_release(spec)
    _assert_fails(report, "rlcd_empty", "rlcd_pairs_below_min")


# --------------------------------------- batch-sampled operator admission
def _make_batch_pkg(tmp_path: Path, name: str = "pkg_batch") -> Path:
    spec_path = _make_pkg(tmp_path, mock=False, name=name)
    pkg = spec_path.parent
    rows = _load_jsonl(pkg / "train.jsonl")
    for row in rows:
        row["confidence"] = None
        if isinstance(row.get("target"), dict):
            row["target"]["confidence"] = None
        row["label_source"] = (
            "grounding_bbox_verified"
            if row.get("domain") == "grounding"
            else "operator_verified_source_log"
        )
    _save_jsonl(pkg / "train.jsonl", rows)
    manifest_path = pkg / "evidence" / "reviewed_rows.jsonl"
    by_id = {row["id"]: row for row in rows}
    entries = _load_jsonl(manifest_path)
    for entry in entries:
        entry["decision"] = "approved"
        entry["row_sha256"] = v.canonical_row_sha256(by_id[entry["id"]])
    _save_jsonl(manifest_path, entries)

    audit_path = pkg / "evidence" / "operator_audit.json"
    _save_json(
        audit_path,
        {
            "schema": "openskydive.operator_audit.v1",
            "review_mode": "batch_sampled_operator_review",
            "method": "deterministic_source_log_and_bbox_operator_audit",
            "checks": {
                "manifest_bound": True,
                "strict_frozen_isolation": True,
                "source_actions_verified": True,
            },
        },
    )
    sample_path = pkg / "evidence" / "sample_review.jsonl"
    _save_jsonl(
        sample_path,
        [
            {
                "batch_id": "batch-1",
                "source_id": "fixture_public_source",
                "sample_ids": [rows[0]["id"], rows[1]["id"]],
                "sample_size": 2,
                "passed_count": 2,
                "reviewer": "human reviewer",
                "reviewed_at": "2026-12-22",
                "decision": "approved",
                "method": "human_visual_review",
            }
        ],
    )
    spec = _load_json(spec_path)
    spec["sources"][0]["private_training_use"]["scope"] = ["private_research_training"]
    spec["row_review"].update(
        {
            "method": "batch_sampled_operator_review",
            "operator_audit_file": "evidence/operator_audit.json",
            "operator_audit_sha256": v.file_sha256(audit_path),
            "sample_review_file": "evidence/sample_review.jsonl",
            "sample_review_sha256": v.file_sha256(sample_path),
            "sample_pass_rate_threshold": 0.95,
            "manifest_sha256": v.file_sha256(manifest_path),
            "train_sha256": v.file_sha256(pkg / "train.jsonl"),
        }
    )
    spec["policy"] = {
        "min_confidence_coverage": 0.0,
        "allow_unlabeled_confidence_for_s2": True,
        "require_label_source": True,
        "require_rlcd": True,
        "min_rlcd_pairs": 1,
        "allowed_label_sources": [
            "human_verified",
            "operator_verified_source_log",
            "grounding_bbox_verified",
        ],
    }
    _save_json(spec_path, spec)
    return spec_path


def _refresh_batch_hashes(spec_path: Path) -> None:
    pkg = spec_path.parent
    spec = _load_json(spec_path)
    rr = spec["row_review"]
    if rr.get("manifest_file") and (pkg / rr["manifest_file"]).is_file():
        rr["manifest_sha256"] = v.file_sha256(pkg / rr["manifest_file"])
    if rr.get("operator_audit_file") and (pkg / rr["operator_audit_file"]).is_file():
        rr["operator_audit_sha256"] = v.file_sha256(pkg / rr["operator_audit_file"])
    if rr.get("sample_review_file") and (pkg / rr["sample_review_file"]).is_file():
        rr["sample_review_sha256"] = v.file_sha256(pkg / rr["sample_review_file"])
    _save_json(spec_path, spec)


def test_batch_sampled_operator_review_pass_with_null_s2_confidence(tmp_path: Path):
    spec = _make_batch_pkg(tmp_path)
    report = v.verify_release(spec)
    assert report["ok"] is True, report.get("blockers")
    assert report["delivery_eligible"] is True
    rr = report["checks"]["row_review"]
    assert rr["mode"] == "batch_sampled_operator_review"
    assert rr["batch_sampled"] is True
    assert rr["operator_audit"]["bound"] is True
    assert rr["sample_review"]["covered_sources"] == ["fixture_public_source"]
    assert rr["sample_review"]["records"] == 1
    assert report["summary"]["confidence_present"] == 0
    assert report["summary"]["confidence_missing"] == 7
    conf = report["checks"]["confidence_labels"]["confidence"]
    assert conf["present"] == 0 and conf["missing"] == 7
    assert conf["missing_confidence_never_imputed"] is True
    assert report["checks"]["confidence_labels"]["allow_unlabeled_confidence_for_s2"] is True
    labels = report["checks"]["confidence_labels"]["labels"]
    assert labels["invalid_count"] == 0
    assert set(labels["source_counts"]) == {
        "grounding_bbox_verified",
        "operator_verified_source_log",
    }
    pol = report["checks"]["policy"]
    assert pol["batch_only_label_sources_active"] is True
    assert "grounding_bbox_verified" in pol["effective_allowed_label_sources"]
    assert "operator_verified_source_log" in pol["effective_allowed_label_sources"]


def test_batch_private_research_scope_only(tmp_path: Path):
    spec = _make_batch_pkg(tmp_path, name="pkg_batch_scope_bad")
    _mutate_spec(
        spec,
        lambda s: s["sources"][0]["private_training_use"].__setitem__("scope", ["research_only"]),
    )
    report = v.verify_release(spec)
    _assert_fails(report, "private_training_use_scope_missing")


def test_batch_operator_audit_missing_and_tamper_blocked(tmp_path: Path):
    spec = _make_batch_pkg(tmp_path, name="pkg_batch_audit_missing")
    _mutate_spec(spec, lambda s: s["row_review"].pop("operator_audit_file", None))
    report = v.verify_release(spec)
    _assert_fails(report, "row_review_operator_audit_missing")

    spec2 = _make_batch_pkg(tmp_path, name="pkg_batch_audit_bad_sha")
    _mutate_spec(
        spec2,
        lambda s: s["row_review"].__setitem__("operator_audit_sha256", "0" * 64),
    )
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "row_review_operator_audit_hash_mismatch")

    spec3 = _make_batch_pkg(tmp_path, name="pkg_batch_audit_tamper")
    audit = spec3.parent / "evidence" / "operator_audit.json"
    doc = _load_json(audit)
    doc["extra"] = "changed after signing"
    _save_json(audit, doc)
    report3 = v.verify_release(spec3)
    _assert_fails(report3, "row_review_operator_audit_hash_mismatch")


def test_batch_sample_review_missing_source_signature_and_tamper(tmp_path: Path):
    spec = _make_batch_pkg(tmp_path, name="pkg_batch_sr_missing_source")
    sample = spec.parent / "evidence" / "sample_review.jsonl"
    records = _load_jsonl(sample)
    records[0]["source_id"] = "some_unknown_source"
    _save_jsonl(sample, records)
    _refresh_batch_hashes(spec)
    report = v.verify_release(spec)
    _assert_fails(report, "sample_review_source_missing", "sample_review_unknown_source")

    spec2 = _make_batch_pkg(tmp_path, name="pkg_batch_sr_no_reviewer")
    sample2 = spec2.parent / "evidence" / "sample_review.jsonl"
    records2 = _load_jsonl(sample2)
    records2[0].pop("reviewer")
    _save_jsonl(sample2, records2)
    _refresh_batch_hashes(spec2)
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "sample_review_reviewer_not_human")

    spec3 = _make_batch_pkg(tmp_path, name="pkg_batch_sr_no_decision")
    sample3 = spec3.parent / "evidence" / "sample_review.jsonl"
    records3 = _load_jsonl(sample3)
    records3[0]["decision"] = "pending"
    _save_jsonl(sample3, records3)
    _refresh_batch_hashes(spec3)
    report3 = v.verify_release(spec3)
    _assert_fails(report3, "sample_review_not_approved")

    spec4 = _make_batch_pkg(tmp_path, name="pkg_batch_sr_tamper")
    sample4 = spec4.parent / "evidence" / "sample_review.jsonl"
    records4 = _load_jsonl(sample4)
    records4[0]["passed_count"] = 2
    records4[0]["note"] = "changed after sign-off"
    _save_jsonl(sample4, records4)
    report4 = v.verify_release(spec4)
    _assert_fails(report4, "row_review_sample_review_hash_mismatch")


def test_batch_sample_review_threshold_and_automated_scores_rejected(tmp_path: Path):
    spec = _make_batch_pkg(tmp_path, name="pkg_batch_sr_low_rate")
    sample = spec.parent / "evidence" / "sample_review.jsonl"
    records = _load_jsonl(sample)
    records[0]["passed_count"] = 1
    _save_jsonl(sample, records)
    _refresh_batch_hashes(spec)
    report = v.verify_release(spec)
    _assert_fails(report, "sample_review_pass_rate_below_threshold")

    spec2 = _make_batch_pkg(tmp_path, name="pkg_batch_sr_ocr")
    sample2 = spec2.parent / "evidence" / "sample_review.jsonl"
    records2 = _load_jsonl(sample2)
    records2[0]["outcome_source"] = "ocr_score"
    records2[0]["ocr_score"] = 0.99
    _save_jsonl(sample2, records2)
    _refresh_batch_hashes(spec2)
    report2 = v.verify_release(spec2)
    _assert_fails(
        report2,
        "sample_review_automated_metric_not_execution_success",
    )

    spec3 = _make_batch_pkg(tmp_path, name="pkg_batch_sr_model_reviewer")
    sample3 = spec3.parent / "evidence" / "sample_review.jsonl"
    records3 = _load_jsonl(sample3)
    records3[0]["reviewer"] = "model teacher score reviewer"
    records3[0]["review_method"] = "extraction_model_score"
    _save_jsonl(sample3, records3)
    _refresh_batch_hashes(spec3)
    report3 = v.verify_release(spec3)
    _assert_fails(
        report3,
        "sample_review_reviewer_not_human",
        "sample_review_method_not_human",
    )

    spec4 = _make_batch_pkg(tmp_path, name="pkg_batch_audit_ocr")
    audit4 = spec4.parent / "evidence" / "operator_audit.json"
    _save_json(audit4, {"execution_success_from_ocr": True})
    _refresh_batch_hashes(spec4)
    report4 = v.verify_release(spec4)
    _assert_fails(report4, "row_review_operator_audit_masquerades_execution_success")


def test_batch_row_manifest_full_binding_required(tmp_path: Path):
    spec = _make_batch_pkg(tmp_path, name="pkg_batch_rowhash_missing")
    manifest = spec.parent / "evidence" / "reviewed_rows.jsonl"
    entries = _load_jsonl(manifest)
    entries[0].pop("row_sha256")
    _save_jsonl(manifest, entries)
    _refresh_batch_hashes(spec)
    report = v.verify_release(spec)
    _assert_fails(report, "row_review_row_hash_missing")

    spec2 = _make_batch_pkg(tmp_path, name="pkg_batch_imagehash_missing")
    manifest2 = spec2.parent / "evidence" / "reviewed_rows.jsonl"
    entries2 = _load_jsonl(manifest2)
    entries2[0].pop("image_sha256")
    _save_jsonl(manifest2, entries2)
    _refresh_batch_hashes(spec2)
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "row_review_image_hash_missing")

    spec3 = _make_batch_pkg(tmp_path, name="pkg_batch_row_tamper")
    rows = _load_jsonl(spec3.parent / "train.jsonl")
    rows[0]["target"]["action"]["x"] = 321
    _save_jsonl(spec3.parent / "train.jsonl", rows)
    report3 = v.verify_release(spec3)
    _assert_fails(report3, "row_review_row_hash_mismatch")


def test_unlabeled_s2_confidence_policy_gates(tmp_path: Path):
    spec = _make_batch_pkg(tmp_path, name="pkg_s2_no_optin")
    _mutate_spec(
        spec,
        lambda s: s["policy"].__setitem__("allow_unlabeled_confidence_for_s2", False),
    )
    report = v.verify_release(spec)
    _assert_fails(report, "unlabeled_confidence_not_allowed")

    spec2 = _make_batch_pkg(tmp_path, name="pkg_s2_bad_coverage")
    _mutate_spec(
        spec2,
        lambda s: s["policy"].__setitem__("min_confidence_coverage", 1.0),
    )
    report2 = v.verify_release(spec2)
    _assert_fails(
        report2,
        "unlabeled_confidence_requires_zero_coverage",
        "confidence_coverage_below_min",
    )

    spec3 = _make_batch_pkg(tmp_path, name="pkg_s2_invalid_value")
    rows = _load_jsonl(spec3.parent / "train.jsonl")
    rows[0]["confidence"] = 101.0
    rows[0]["target"]["confidence"] = 101.0
    _save_jsonl(spec3.parent / "train.jsonl", rows)
    report3 = v.verify_release(spec3)
    _assert_fails(report3, "invalid_confidence_value")

    spec4 = _make_batch_pkg(tmp_path, name="pkg_s2_conf_no_source")
    rows4 = _load_jsonl(spec4.parent / "train.jsonl")
    rows4[0]["confidence"] = 88.0
    rows4[0]["target"]["confidence"] = 88.0
    rows4[0].pop("label_source", None)
    _save_jsonl(spec4.parent / "train.jsonl", rows4)
    report4 = v.verify_release(spec4)
    _assert_fails(report4, "confidence_missing_label_source")


def test_batch_only_label_sources_inactive_in_strict_review(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False, name="pkg_strict_restricted_listed")
    _mutate_spec(
        spec,
        lambda s: s["policy"].update(
            {
                "allowed_label_sources": ["human_verified", "grounding_bbox_verified"],
            }
        ),
    )
    report = v.verify_release(spec)
    _assert_fails(report, "batch_only_label_source_not_active")
    assert "grounding_bbox_verified" not in report["checks"]["policy"]["effective_allowed_label_sources"]

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_strict_restricted_row")
    rows = _load_jsonl(spec2.parent / "train.jsonl")
    rows[0]["label_source"] = "grounding_bbox_verified"
    _save_jsonl(spec2.parent / "train.jsonl", rows)
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "label_source_not_verified")


def test_batch_sampled_package_supports_all_ten_frozen_style_sets_zero_overlap(tmp_path: Path):
    spec = _make_batch_pkg(tmp_path, name="pkg_batch_frozen_zero")
    report = v.verify_release(spec)
    assert report["ok"] is True, report.get("blockers")
    frozen = report["checks"]["frozen_evals"]["sets"]
    assert frozen
    for item in frozen:
        assert item["overlap_counts"] == {
            "image": 0,
            "id": 0,
            "base_task_id": 0,
            "task_text": 0,
        }
        audit = item["audit"]
        assert audit["ignore_task_text"] is False
        assert audit["ok"] is True
        assert audit["train_missing_image_count"] == 0
        assert audit["eval_missing_image_count"] == 0


# ------------------------------------------------------- general_qa replay rows
def test_mixed_replay_package_passes_with_separate_action_gates(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False, name="pkg_replay_pass")
    row = _make_replay_row(spec.parent, index=1)

    def policy(spec_doc):
        spec_doc["policy"].update(
            {
                "min_replay_sample_share": 0.10,
                "max_replay_sample_share": 0.15,
                "min_replay_token_share": 0.005,
            }
        )

    _mix_pkg_with_replay(spec, [row], spec_mutate=policy)
    report = v.verify_release(spec)
    assert report["ok"] is True, report.get("blockers")
    assert report["delivery_eligible"] is True
    assert report["summary"]["rows"] == 8
    assert report["summary"]["action_rows"] == 7
    assert report["summary"]["replay_rows"] == 1
    assert report["summary"]["replay_sample_share"] == pytest.approx(1 / 8)
    assert report["summary"]["confidence_missing"] == 0
    assert report["checks"]["replay"]["rows"] == 1
    assert report["checks"]["replay"]["by_bucket"] == {"general_vqa_knowledge": 1}
    assert report["checks"]["replay"]["by_source"] == {"fixture_replay_source": 1}
    assert report["checks"]["replay"]["by_license"] == {"Apache-2.0": 1}
    assert report["checks"]["sources"]["replay_rows_validated_separately"] == 1
    assert report["checks"]["row_review"]["replay_rows_validated_separately"] == 1
    assert (
        report["checks"]["reports_binding"]["mix_report"]["replay_stats"]["reported"]
        is True
    )
    assert (
        report["checks"]["reports_binding"]["mix_report"]["action_row_count"] == 7
    )
    assert (
        report["checks"]["reports_binding"]["mix_report"]["replay_row_count"] == 1
    )
    assert report["checks"]["dataset_audit"]["chunk_stats"]["single_rows"] == 6
    assert report["checks"]["dataset_audit"]["replay_rows"] == 1
    assert report["checks"]["dataset_audit"]["domain_counts"]["grounding"] == 2
    assert report["checks"]["dataset_audit"]["conflicting_input_groups"] == 0

    manifest = v.write_release_manifest(report, spec.parent / "release_manifest.json")
    assert manifest.is_file()
    check = v.verify_release_manifest(manifest)
    assert check["ok"] is True, check["blockers"]


def test_mixed_replay_accepts_replay_sampler_mix_fields(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False, name="pkg_replay_sampler_fields")
    row = _make_replay_row(spec.parent, index=1)

    def to_sampler_fields(rep):
        stats = rep.pop("replay_stats")
        rep.update(
            {
                "selected_rows": stats["rows"],
                "total_rows": stats["total_rows"],
                "sample_share_actual": round(stats["sample_share"], 4),
                "selected_tokens": stats["tokens_est"],
                "token_share_estimated": round(stats["token_share"], 4),
                "selected_by_source": stats["by_source"],
                "selected_by_bucket": stats["by_bucket"],
            }
        )

    _mix_pkg_with_replay(spec, [row], mix_mutate=to_sampler_fields)
    report = v.verify_release(spec)
    assert report["ok"] is True, report.get("blockers")
    assert report["summary"]["replay_rows"] == 1
    assert (
        report["checks"]["reports_binding"]["mix_report"]["replay_stats"]["reported"]
        is True
    )


def _replay_row_mutator(kind):
    def mutate(row):
        if kind == "schema_view":
            row["schema_view"] = "openskydive.actions.v3"
        elif kind == "record_type":
            row["record_type"] = "action"
        elif kind == "target_kind":
            row["target_kind"] = "single"
        elif kind == "not_action_target":
            row["meta"]["not_action_target"] = False
        elif kind == "action_key":
            row["target"] = {"action": {"type": "click", "x": 1, "y": 1}}
        elif kind == "image_sha_top":
            row["image_sha256"] = "0" * 64
        elif kind == "image_sha_meta":
            row["meta"]["image_sha256"] = "0" * 64
        elif kind == "license":
            row["license"] = "GPL-3.0"
            row["meta"]["license"] = "GPL-3.0"
        elif kind == "attribution":
            row["attribution"] = ""
            row["meta"]["attribution"] = ""
        elif kind == "confidence":
            row["confidence"] = 88.0
        elif kind == "rlcd":
            row["rlcd_negatives"] = [{"compact_v2": "click 1 2"}]
        elif kind == "answer":
            row["answer"] = "   "
        elif kind == "prompt":
            row["prompt"] = ""
            row["task"] = ""
        else:
            raise AssertionError(kind)
        return row

    return mutate


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("schema_view", "replay_invalid_schema_view"),
        ("record_type", "replay_invalid_record_type"),
        ("target_kind", "replay_invalid_target_kind"),
        ("not_action_target", "replay_not_action_target_missing"),
        ("action_key", "replay_forbidden_action_keys"),
        ("image_sha_top", "replay_image_sha_mismatch"),
        ("image_sha_meta", "replay_meta_image_sha_mismatch"),
        ("license", "replay_invalid_license"),
        ("attribution", "replay_attribution_missing"),
        ("confidence", "replay_confidence_not_allowed"),
        ("rlcd", "replay_rlcd_negatives_not_allowed"),
        ("answer", "replay_missing_answer"),
        ("prompt", "replay_missing_prompt"),
    ],
)
def test_replay_row_validation_rejects_bad_schema_fields(
    tmp_path: Path, kind, expected
):
    spec = _make_pkg(tmp_path, mock=False, name=f"pkg_replay_bad_{kind}")
    row = _make_replay_row(spec.parent, index=1)
    _replay_row_mutator(kind)(row)
    _mix_pkg_with_replay(spec, [row])
    report = v.verify_release(spec)
    _assert_fails(report, expected)


def test_mixed_replay_mix_report_and_share_gates(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False, name="pkg_replay_mix_missing")
    row = _make_replay_row(spec.parent, index=1)
    _mix_pkg_with_replay(
        spec, [row], mix_mutate=lambda rep: rep.pop("replay_stats", None)
    )
    _assert_fails(v.verify_release(spec), "mix_report_replay_stats_missing")

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_replay_mix_rows")
    row2 = _make_replay_row(spec2.parent, index=1)

    def bad_rows(rep):
        rep["replay_stats"]["rows"] = 5
        rep["replay_stats"]["sample_share"] = 0.5

    _mix_pkg_with_replay(spec2, [row2], mix_mutate=bad_rows)
    _assert_fails(v.verify_release(spec2), "mix_report_replay_stats_mismatch")

    spec3 = _make_pkg(tmp_path, mock=False, name="pkg_replay_mix_bucket")
    row3 = _make_replay_row(spec3.parent, index=1)
    _mix_pkg_with_replay(
        spec3,
        [row3],
        mix_mutate=lambda rep: rep["replay_stats"]["by_bucket"].update(
            {"wrong_bucket": 1}
        ),
    )
    _assert_fails(v.verify_release(spec3), "mix_report_replay_stats_mismatch")

    spec4 = _make_pkg(tmp_path, mock=False, name="pkg_replay_share_min")
    row4 = _make_replay_row(spec4.parent, index=1)

    def policy_min(spec_doc):
        spec_doc["policy"].update(
            {
                "min_replay_sample_share": 0.2,
                "min_replay_token_share": 0.99,
            }
        )

    _mix_pkg_with_replay(spec4, [row4], spec_mutate=policy_min)
    _assert_fails(
        v.verify_release(spec4),
        "replay_sample_share_below_min",
        "replay_token_share_below_min",
    )

    spec5 = _make_pkg(tmp_path, mock=False, name="pkg_replay_share_max")
    row5 = _make_replay_row(spec5.parent, index=1)

    def policy_max(spec_doc):
        spec_doc["policy"].update(
            {
                "max_replay_sample_share": 0.01,
                "max_replay_token_share": 0.01,
            }
        )

    _mix_pkg_with_replay(spec5, [row5], spec_mutate=policy_max)
    _assert_fails(
        v.verify_release(spec5),
        "replay_sample_share_above_max",
        "replay_token_share_above_max",
    )


def test_mixed_replay_does_not_weaken_action_row_gates(tmp_path: Path):
    spec = _make_pkg(tmp_path, mock=False, name="pkg_replay_action_conf")
    row = _make_replay_row(spec.parent, index=1)

    def drop_action_conf(rows):
        rows[0]["confidence"] = None
        rows[0]["target"]["confidence"] = None

    _mix_pkg_with_replay(spec, [row], action_mutate=drop_action_conf)
    report = v.verify_release(spec)
    _assert_fails(
        report,
        "confidence_coverage_below_min",
        "unlabeled_confidence_not_allowed",
    )
    conf = report["checks"]["confidence_labels"]["confidence"]
    assert conf["missing"] == 1 and conf["present"] == 6
    assert report["summary"]["replay_rows"] == 1

    spec2 = _make_pkg(tmp_path, mock=False, name="pkg_replay_action_label")
    row2 = _make_replay_row(spec2.parent, index=1)

    def drop_label(rows):
        rows[0].pop("label_source", None)

    _mix_pkg_with_replay(spec2, [row2], action_mutate=drop_label)
    report2 = v.verify_release(spec2)
    _assert_fails(report2, "missing_label_source")

    spec3 = _make_pkg(tmp_path, mock=False, name="pkg_replay_action_review")
    pkg3 = spec3.parent
    manifest = pkg3 / "evidence" / "reviewed_rows.jsonl"
    entries = _load_jsonl(manifest)
    _save_jsonl(manifest, entries[1:])
    row3 = _make_replay_row(pkg3, index=1)
    _mix_pkg_with_replay(spec3, [row3])
    _refresh_review_manifest_hash(spec3)
    report3 = v.verify_release(spec3)
    _assert_fails(report3, "row_review_missing_id")
