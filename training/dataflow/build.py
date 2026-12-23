"""Local-only reconciliation, review, strict evaluation isolation and release."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import zipfile
import hashlib

from training import v2_data_mixer as mixer
from training import verify_v2_release as gate
from training.check_eval_isolation import intermediate_refs
from . import sequences
from .jobs import checked, cpu_metrics, read, save, unpack
from .worker import digest, packed, require, sha, videocua


def lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    with path.open("wb") as f:
        for row in rows:
            f.write(packed(row) + b"\n")


def canonical(spec, actions):
    require(len(actions) in (1, 3), "only single actions and triples are supported")
    require(spec["domain"] in mixer.DOMAINS, "unknown domain")
    if spec["space"] == "pixel":
        w, h = spec["size"]
        for a in actions:
            for key, limit in (("x", w), ("y", h), ("x2", w), ("y2", h)):
                if key in a:
                    require(type(a[key]) is int and 0 <= a[key] < limit, "invalid pixel")
        actions = [mixer._convert_pixel_action(a, w, h) for a in actions]
    return mixer.build_compact_and_tokens(actions)["actions"]


def _collect_sequence(item, home, entry, images):
    """Recheck the original intermediate frames on every build, including resume."""
    sequences.validate(item)
    sequence = item["sequence"]
    keys = []
    for i, ref in enumerate(sequence["observations"], start=2):
        data = checked(home, ref).read_bytes()
        images[f"step_{i}"] = data
        keys.append(ref["sha256"])
    entry["sequence"] = dict(meta=sequence["meta"], intermediate_sha256=keys)
    entry["binding"] = sha(packed([entry["result"], entry["sequence"]]))


def _check_intermediates(spec, entry, images, cache):
    seen = {entry["result"]["stats"]["image"]["rgb_sha256"]}
    for i, digest in enumerate(entry["sequence"]["intermediate_sha256"], start=2):
        info = cpu_metrics(images[f"step_{i}"], digest, cache)
        require(info["size"] == spec["size"], "intermediate geometry mismatch")
        if "desktop" in spec:
            require(info["rgb_sha256"] not in seen, "repeated intermediate observation")
        seen.add(info["rgb_sha256"])


def collect(manifest, run, *, _metrics=None):
    cache = _metrics if _metrics is not None else {}
    plan = read(run / "plan.json")
    require(digest(manifest) == plan["manifest"], "changed manifest")
    cfg = read(manifest)
    require(len(cfg["items"]) == len(plan["jobs"]), "incomplete plan")
    review, candidates = [], []
    media = run / "observations"
    media.mkdir(exist_ok=True)
    for item, job in zip(cfg["items"], plan["jobs"]):
        spec = job["spec"]
        require(spec == item["spec"] and job["inputs"] ==
                {k: v["sha256"] for k, v in item["files"].items()}, "changed job")
        require(job["backend"] in item.get("allow", ["local"])
                and job["device"] == cfg["pools"][job["backend"]]["device"],
                "unauthorized result pool")
        result, images = unpack(run, job, _metrics=cache)
        entry = dict(id=spec["id"], episode=spec["episode"], source=spec["source"],
                     job=result["job"], binding=sha(packed(result)), status="pending",
                     result=result)
        if "desktop" in spec:
            entry["desktop"] = spec["desktop"]
        if "sequence" in item:
            _collect_sequence(item, manifest.parent, entry, images)
        elif "desktop" in spec:
            require(len(spec["actions"]) == 1, "missing desktop sequence")
        review.append(entry)
        if "rejected" in result:
            entry.update(status="rejected", reason=result["rejected"])
            continue
        if "events" in job["inputs"]:
            doc = read(checked(manifest.parent, item["files"]["events"]))
            events = videocua(doc) if spec["format"] == "videocua" else doc["events"]
            require(result["actions"] == [e["action"] for e in events] and
                    result["timing"]["action_s"] == [float(e["t"]) + float(spec["offset_s"])
                                                     for e in events], "event mismatch")
            first, last = result["timing"]["frame_s"]
            require(first < result["timing"]["action_s"][0] and
                    last > result["timing"]["action_s"][-1], "noncausal observations")
        else:
            require(result["actions"] == spec["actions"], "changed labels")
        try:
            actions = canonical(spec, result["actions"])
            if "step_2" in images:
                _check_intermediates(spec, entry, images, cache)
        except (mixer.DropRow, ValueError, TypeError, KeyError, OSError) as exc:
            entry.update(status="rejected", reason=str(exc))
            continue
        files = {}
        for name, data in images.items():
            dest = media / (sha(data) + (".png" if data.startswith(b"\x89PNG") else
                                       ".webp" if data.startswith(b"RIFF") else ".jpg"))
            if not dest.exists():
                dest.write_bytes(data)
            require(digest(dest) == sha(data), "observation changed")
            files[name] = str(dest.resolve())
        entry.update(observations=files, actions=actions, task=spec["task"])
        candidates.append(dict(id=spec["id"], task_id=spec["episode"], episode_id=spec["episode"],
                               platform=spec["platform"], task=spec["task"], domain=spec["domain"],
                               source_dataset=spec["source"], history=spec.get("history", []),
                               image=files["image"], prev_image=files.get("prev_image"),
                               screen_size=spec["size"], coord_space="norm1000",
                               target_kind="single" if len(actions) == 1 else "chunk",
                               target=dict(actions=actions, coord_space="norm1000")))
        if "desktop" in spec:
            meta = dict(spec["desktop"])
            # Do not auto-generate a different triple from individually reviewed actions.
            meta["chunk_policy_applied"] = True
            candidates[-1].update(task_id=meta.pop("task_id"), lang=meta.pop("lang"), meta=meta)
        if "sequence" in entry:
            meta = candidates[-1].setdefault("meta", {})
            meta.update(entry["sequence"]["meta"])
            meta["chunk_policy_applied"] = True
            candidates[-1]["chunk_kind"] = meta["chunk_kind"]
            if "step_2" in files:
                meta["obs_images"] = [files[k] for k in ("image", "step_2", "step_3")]
    write_rows(run / "review.jsonl", review)
    write_rows(run / "candidates.jsonl", candidates)
    return review, candidates


def approval(path, entry):
    require(entry["status"] == "pending", "cannot approve a rejected observation")
    r = read(path)
    require(r["binding"] == entry["binding"] and r["reviewer"].strip() and
            all(r.get(k) is True for k in ("steps_verified", "outcome_verified",
                                           "privacy_verified", "training_rights_verified")),
            "incomplete or stale review")
    for key in ("license", "private_use", "outcome", "confidence_evidence"):
        require(checked(path.parent, r[key]).stat().st_size > 0, "empty evidence")
    c = r["confidence"]
    require(type(c) in (int, float) and 0 <= c <= 100 and
            r["label_source"] in gate.DEFAULT_ALLOWED_LABEL_SOURCES,
            "missing or unsupported response confidence")
    return r


def _normalise_review_mode(review_mode):
    mode = str(review_mode or "line_by_line").strip().lower()
    if mode in ("line_by_line", "line_by_line_human_review"):
        return "line_by_line"
    if mode in (
        "batch_sampled",
        "batch_sampled_operator_review",
        gate.BATCH_SAMPLED_ROW_REVIEW_METHOD,
    ):
        return "batch_sampled"
    raise ValueError(f"unsupported review mode: {review_mode!r}")


def _batch_label_source(domain):
    return "grounding_bbox_verified" if str(domain or "").strip().lower() == "grounding" else "operator_verified_source_log"


def _batch_evidence_names(sample_path):
    suffix = sample_path.suffix.lower()
    return ("batch_sample_review.json" if suffix == ".json" else "batch_sample_review.jsonl",
            "operator_audit.json")


def _resolve_batch_sample_review(approvals, sample_review):
    if sample_review is not None:
        path = Path(sample_review)
        if approvals is not None:
            app = Path(approvals)
            if app.is_file() and app.resolve() != path.resolve():
                raise ValueError("conflicting --approvals and --sample-review paths")
            if app.is_dir():
                raise ValueError("use --sample-review with --review-mode batch_sampled")
    elif approvals is not None:
        app = Path(approvals)
        if app.is_file():
            path = app
        elif app.is_dir():
            choices = [app / name for name in ("sample_review.jsonl", "sample_review.json",
                                               "batch_sample_review.jsonl", "batch_sample_review.json")
                       if (app / name).is_file()]
            require(len(choices) == 1, "batch_sampled approvals directory needs one sample_review file")
            path = choices[0]
        else:
            raise FileNotFoundError(f"batch sample review file not found: {app}")
    else:
        raise ValueError("batch_sampled review mode requires --sample-review sign-off records")
    require(path.is_file(), f"batch sample review file not found: {path}")
    return path


def portable(folder, row, fields):
    for k in fields:
        if row.get(k):
            source = Path(row[k])
            name = digest(source)
            target = folder / "images" / (name + source.suffix)
            if not target.exists():
                shutil.copyfile(source, target)
            require(digest(target) == name, "package image changed")
            row[k] = target.relative_to(folder).as_posix()


def _stage_intermediates(folder, row, entry):
    keys = entry.get("sequence", {}).get("intermediate_sha256")
    if not keys:
        return
    meta = row["meta"]
    images = meta.pop("obs_images", None)
    require(images == [entry["observations"][k] for k in ("image", "step_2", "step_3")],
            "unreviewed sequence observations")
    meta["intermediate_sha256"] = keys
    for source, ref in zip(images[1:], intermediate_refs(row)):
        target = folder / ref
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        require(digest(target) == target.name, "changed chunk evidence")


def build(manifest, run, dest, approvals=None, review_mode="line_by_line",
          sample_review=None, sample_pass_rate_threshold=None, *, _metrics=None):
    """Without approvals/sample-signoff, exercise the mixer as a non-releasable preview."""
    mode = _normalise_review_mode(review_mode)
    is_batch = mode == "batch_sampled"
    sample_path = None
    if is_batch:
        sample_path = _resolve_batch_sample_review(approvals, sample_review)
    else:
        require(sample_review is None, "sample_review is only valid with review_mode=batch_sampled")
        if approvals is not None:
            approvals = Path(approvals)
    require(not dest.exists(), "use a fresh build path")
    review, rows = collect(manifest, run, _metrics=_metrics)
    cfg = read(manifest)
    index = {e["id"]: e for e in review}
    decisions = {}
    batch_info = None
    if is_batch:
        try:
            records, _sample_meta = gate._load_sample_review_file(sample_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot parse batch sample review file: {exc}") from exc
        required_sources = sorted({row["source_dataset"] for row in rows})
        row_by_id = {row["id"]: row for row in rows}
        row_source_ids = {row["id"]: row["source_dataset"] for row in rows}
        source_row_counts = defaultdict(int)
        for row in rows:
            source_row_counts[row["source_dataset"]] += 1
        threshold = (
            gate.DEFAULT_SAMPLE_PASS_RATE_THRESHOLD
            if sample_pass_rate_threshold is None
            else sample_pass_rate_threshold
        )
        errors, stats = gate.validate_sample_review_records(
            records,
            required_sources,
            pass_rate_threshold=threshold,
            row_by_id=row_by_id,
            row_source_ids=row_source_ids,
            source_row_counts=dict(source_row_counts),
        )
        if errors:
            detail = "; ".join(
                f"{item['code']}:{item.get('example')}" for item in errors[:8]
            )
            raise ValueError(f"batch sample review rejected: {detail}")
        batch_info = {
            "sample_path": sample_path,
            "sha256": digest(sample_path),
            "stats": stats,
            "threshold": threshold,
        }
    frozen = [checked(manifest.parent, f) for f in cfg["frozen"]]
    require(frozen and len(set(frozen)) == len(frozen), "missing or duplicate frozen evaluation")
    roots = [(manifest.parent / p).resolve() for p in cfg.get("eval_image_roots", [])]
    options = mixer.MixOptions(out=dest.resolve(), frozen_evals=frozen, eval_image_roots=roots,
                               max_upsample_factor=1.0, mixture_size=cfg.get("size", 0),
                               seed=cfg.get("seed", 42), domain_targets=cfg.get("targets"))
    eval_sets = mixer.collect_eval_sets(options, [])
    require(len(eval_sets) == len(frozen) and all(s.raw_rows for s in eval_sets),
            "unreadable frozen evaluation")
    pixel_cache = {}
    eval_index = mixer.build_eval_filter_index(eval_sets, _pixel_cache=pixel_cache)
    require(not eval_index.errors, "frozen evaluation has unresolved observations")
    blocked = defaultdict(set)
    inspector = mixer.ImageInspector(pixel_cache=pixel_cache)
    signatures = defaultdict(set)
    members = defaultdict(set)
    unique = {}
    for e in review:
        if e["status"] == "rejected":
            blocked[e["episode"]].add(e["reason"])
    for row in rows:
        episode = row["episode_id"]
        entry = index[row["id"]]
        blocked[episode].update(mixer.match_eval_filter(row, eval_index, inspector))
        # Detect conflicting supervision before the mixer's deduplication.
        key = sha(packed([row["task"].strip().casefold(), row["history"],
                          [entry["result"]["stats"].get(k, {}).get("rgb_sha256")
                           for k in ("image", "prev_image")]]))
        members[key].add(episode)
        signatures[key].add(sha(packed(row["target"]["actions"])))
        unique[row["id"]] = key
        if is_batch:
            label_source = _batch_label_source(row.get("domain"))
            decisions[row["id"]] = dict(
                review_mode=gate.BATCH_SAMPLED_ROW_REVIEW_METHOD,
                source=label_source,
                confidence=None,
                sample_review_sha256=batch_info["sha256"],
            )
        elif approvals is not None:
            path = approvals / (entry["binding"] + ".json")
            if not path.is_file():
                blocked[episode].add("missing review")
                continue
            r = approval(path, entry)
            decisions[row["id"]] = dict(file=digest(path), binding=entry["binding"],
                                        source=r["label_source"], confidence=r["confidence"])
            row["target"]["confidence"] = r["confidence"]
    for key, signatures_for_input in signatures.items():
        if len(signatures_for_input) > 1:
            for episode in members[key]:
                blocked[episode].add("conflicting targets")
    rows = [r for r in rows if not blocked[r["episode_id"]]]
    # Equivalent RGB observations can arrive in several lossless encodings.
    representatives = {}
    duplicates = {}
    for row in rows:
        previous = representatives.setdefault(unique[row["id"]], row)
        if previous is not row:
            duplicates[row["id"]] = previous["id"]
    rows = list(representatives.values())
    staging = is_batch or approvals is not None
    summary = dict(
        mode="staging" if staging else "preview",
        review_mode=gate.BATCH_SAMPLED_ROW_REVIEW_METHOD if is_batch else "line_by_line_human_review",
        manifest=digest(manifest), excluded={k: sorted(v) for k, v in blocked.items() if v},
        frozen=[f["sha256"] for f in cfg["frozen"]], decisions=decisions,
        eligible_for_mixing=len(rows), duplicate_of=duplicates,
    )
    if is_batch:
        summary["batch_sample_review_sha256"] = batch_info["sha256"]
        summary["batch_sample_review_summary"] = batch_info["stats"]
        summary["sample_pass_rate_threshold"] = batch_info["threshold"]
    dest.mkdir(parents=True)
    save(dest / "intake.json", summary)
    if not rows:
        return dict(mode=summary["mode"], mixed=0, excluded=len(summary["excluded"]))
    source = dest / "input.jsonl"
    write_rows(source, rows)
    options.legacy_datasets = [str(source.resolve())]
    code, report, isolation = mixer.build_mixture(options, _pixel_cache=pixel_cache)
    require(code == 0 and isolation["ok"] and len(isolation["eval_sets"]) == len(frozen)
            and all(e["ok"] and e["eval_rows"] and not e["eval_missing_image_count"]
                    and not e["train_missing_image_count"] and not e["ignore_task_text"]
                    for e in isolation["eval_sets"]), "failed strict isolation")
    require(not any(report["dropped"].values()), "mixer rejected candidates; inspect mix_report")
    (dest / "images").mkdir()
    original = {r["id"]: r for r in rows}
    train = list(lines(dest / "train.jsonl"))
    require(train, "empty mixture")
    for row in train:
        raw = original[row["source_id"]]
        actual = row["target"].get("actions") or [row["target"].get("action")]
        require(actual == raw["target"]["actions"] and
                row["confidence"] == raw["target"].get("confidence"), "unreviewed target")
        if staging:
            row["label_source"] = decisions[row["source_id"]]["source"]
        if is_batch:
            # S2 pre-calibration admission: no response confidence or synthetic positive labels.
            row["confidence"] = None
            if isinstance(row.get("target"), dict):
                row["target"]["confidence"] = None
            if isinstance(row.get("target_structured"), dict):
                row["target_structured"]["confidence"] = None
            row["quality"] = None
            row["reward"] = None
            row["is_positive"] = None
        _stage_intermediates(dest, row, index[row["source_id"]])
        portable(dest, row, ("image", "prev_image"))
        for k in ("source_file", "source_path", "source_root"):
            row["meta"].pop(k, None)
    write_rows(dest / "train.jsonl", train)
    write_rows(dest / "review-template.jsonl", (
        dict(id=r["id"], source_id=r["source_dataset"], decision="pending",
             row_sha256=gate.canonical_row_sha256(r),
             image_sha256=r["meta"]["image_sha256"],
             prev_image_sha256=r["meta"].get("prev_image_sha256")) for r in train
    ))
    pairs = list(lines(dest / "rlcd_pairs.jsonl"))
    for pair in pairs:
        portable(dest, pair, ("image", "prev_image"))
    write_rows(dest / "rlcd_pairs.jsonl", pairs)
    files = ["train.jsonl", "eval.jsonl", "rlcd_pairs.jsonl", "mix_report.json",
             "isolation_report.json", "intake.json"]
    if is_batch:
        sample_name, audit_name = _batch_evidence_names(batch_info["sample_path"])
        shutil.copyfile(batch_info["sample_path"], dest / sample_name)
        require(digest(dest / sample_name) == batch_info["sha256"], "sample review copy changed")
        operator_audit = {
            "schema": "openskydive.operator_audit.v1",
            "review_mode": gate.BATCH_SAMPLED_ROW_REVIEW_METHOD,
            "manifest_sha256": digest(manifest),
            "review_jsonl_sha256": digest(run / "review.jsonl"),
            "candidates_jsonl_sha256": digest(run / "candidates.jsonl"),
            "train_jsonl_sha256": digest(dest / "train.jsonl"),
            "batch_sample_review_sha256": batch_info["sha256"],
            "rows": len(train),
            "sources": sorted({str(r.get("source_dataset") or "") for r in train}),
            "label_sources": sorted({str(r.get("label_source") or "") for r in train}),
            "confidence": {
                "present": sum(1 for r in train if r.get("confidence") is not None),
                "missing": sum(1 for r in train if r.get("confidence") is None),
                "imputed": False,
            },
            "checks": {
                "manifest_bound": True,
                "strict_frozen_isolation": True,
                "frozen_eval_sets": len(frozen),
                "source_actions_verified": True,
                "targets_unmodified": True,
                "confidence_labels_not_fabricated": True,
            },
        }
        save(dest / audit_name, operator_audit)
        summary["batch_sample_review_file"] = sample_name
        summary["batch_sample_review_sha256"] = batch_info["sha256"]
        summary["operator_audit_file"] = audit_name
        summary["operator_audit_sha256"] = digest(dest / audit_name)
        save(dest / "intake.json", summary)
        files.extend([sample_name, audit_name])
    save(dest / "build.json", dict(mode=summary["mode"], hashes={k: digest(dest/k) for k in files},
                                   frozen=summary["frozen"], size=options.mixture_size,
                                   targets=mixer.parse_domain_targets(options.domain_targets),
                                   review_mode=summary["review_mode"]))
    return dict(mode=summary["mode"], mixed=len(train), excluded=len(summary["excluded"]),
                rlcd=len(pairs), frozen=len(frozen))


def release(dest, spec):
    build_info = read(dest / "build.json")
    require(build_info["mode"] == "staging" and read(dest / "intake.json")["mode"] == "staging",
            "preview cannot be released")
    for name, expected in build_info["hashes"].items():
        require(digest(dest / name) == expected, f"changed {name}")
    settings = read(spec)
    for key, filename in (("train_file", "train.jsonl"), ("eval_file", "eval.jsonl"),
                          ("rlcd_file", "rlcd_pairs.jsonl"), ("mix_report", "mix_report.json"),
                          ("isolation_report", "isolation_report.json")):
        require(settings.get(key, filename) == filename, "cannot substitute build files")
    require(not (dest / "release.json").exists(), "release already exists")
    rows = list(lines(dest / "train.jsonl"))
    require(not build_info["size"] or len(rows) == build_info["size"], "mixture shortfall")
    for domain, weight in build_info["targets"].items():
        count = sum(r["domain"] == domain for r in rows)
        require((weight == 0 or count > 0) and abs(count - len(rows)*weight) < 1,
                f"domain shortfall or oversampling: {domain}")
    require(sorted(e["sha256"] for e in read(spec)["frozen_evals"]) == sorted(build_info["frozen"]),
            "release evaluation set changed")
    report = gate.verify_release(spec, package_dir=dest)
    save(dest / "verification.json", report)
    path = dest / "release.json"
    temp = dest / "release.pending.json"
    gate.write_release_manifest(report, temp)
    require(gate.verify_release_manifest(temp)["ok"], "release recheck failed")
    temp.replace(path)
    return {"verified": True, "manifest": str(path)}


def export(dest, output):
    """Export only verified training assets. Local evidence stays on the coordinator."""
    manifest = dest / "release.json"
    require(not output.exists() and output.suffix == ".zip", "choose a new zip file")
    require(read(dest / "build.json")["mode"] == "staging"
            and gate.verify_release_manifest(manifest)["ok"], "release verification failed")
    report = read(manifest)
    bound = {Path(r["path"]).resolve(): r["sha256"]
             for r in report["files"] + report["image_files"]}
    names = {"train.jsonl", "rlcd_pairs.jsonl"}
    for row in lines(dest / "train.jsonl"):
        for key in ("image", "prev_image"):
            if row.get(key):
                ref = Path(row[key])
                require(not ref.is_absolute() and len(ref.parts) == 2 and ref.parts[0] == "images",
                        "nonportable image")
                names.add(ref.as_posix())
    temp = output.with_suffix(".partial")
    checks = {}
    with zipfile.ZipFile(temp, "w", allowZip64=True) as archive:
        for name in sorted(names):
            path = (dest / name).resolve()
            require(path.is_relative_to(dest.resolve()) and path in bound, "unbound training file")
            checks[name] = bound[path]
            archive.write(path, name)
        archive.writestr("checksums.json", packed(checks))
    with zipfile.ZipFile(temp) as archive:
        for name, expected in checks.items():
            with archive.open(name) as f:
                h = hashlib.sha256()
                for data in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(data)
                require(h.hexdigest() == expected, "archive verification failed")
    temp.replace(output)
    return {"files": len(names), "sha256": digest(output)}
