"""CPU-only regression tests for training/verify_v2_release.py."""

from __future__ import annotations

import json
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
