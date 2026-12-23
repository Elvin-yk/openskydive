"""One coordinator CLI, with separate preview and reviewed builds."""
import argparse
import json
import math
from pathlib import Path

from training.check_eval_isolation import source_task_hashes
from training.v2_labels import has_negative_outcome, has_review_blocker
from training.video_pipeline import CATEGORIES
from . import build, jobs, sequences
from .worker import digest, packed, require, sha


def entry(path):
    return {"path": str(path.resolve()), "sha256": digest(path)}


def pin(config, manifest):
    """Resolve simple local file names once, without implicitly granting remote access."""
    require(not manifest.exists(), "refusing to overwrite pinned inputs")
    root = config.resolve().parent
    data = jobs.read(config)
    for item in data["items"]:
        item["files"] = {k: entry(root / v) for k, v in item["files"].items()}
    data["frozen"] = [entry(root / v) for v in data["frozen"]]
    data["eval_image_roots"] = [str((root / p).resolve()) for p in data.get("eval_image_roots", [])]
    jobs.save(manifest, data)
    return {"items": len(data["items"]), "sha256": digest(manifest)}


def run_pipeline(manifest, run, dest, approvals=None, review_mode="line_by_line",
                 sample_review=None, sample_pass_rate_threshold=None):
    if not (run / "plan.json").exists():
        jobs.prepare(manifest, run)
    plan = jobs.read(run / "plan.json")
    require(plan["manifest"] == digest(manifest), "use a new run for changed inputs")
    # Reconciliation still checks all input bytes and returned statistics.
    metrics = {}
    stats = jobs.local(run, _metrics=metrics)
    outstanding = [j["backend"] for j in plan["jobs"]
                   if not (run / "results" / (jobs.sha(jobs.packed(j)) + ".zip")).exists()]
    if outstanding:
        return dict(stats, waiting={k: outstanding.count(k) for k in set(outstanding)})
    return dict(stats, **build.build(
        manifest,
        run,
        dest,
        approvals,
        review_mode=review_mode,
        sample_review=sample_review,
        sample_pass_rate_threshold=sample_pass_rate_threshold,
        _metrics=metrics,
    ))


def _desktop_meta(row):
    """Keep the evidence lineage of a desktop draft, without post-action media."""
    meta = row.get("meta") or {}
    require(isinstance(meta, dict) and row.get("split") == "train" and row.get("domain") in build.mixer.DOMAINS
            and row.get("category") in CATEGORIES
            and row["category"] == meta.get("category"), "invalid desktop scene or domain")
    source = meta.get("action_source")
    require((source == "supplied_label" and meta.get("operator") in ("input_label", "box_label")) or
            (source == "manual_review" and meta.get("review_decision") in ("approve", "correct")),
            "expected a labelled or individually reviewed desktop draft")
    require(row.get("task") == row.get("instruction") and row.get("episode_id") and row.get("task_id"),
            "missing desktop task or episode")
    require(type(row.get("step")) is int and row["step"] >= 0 and isinstance(row.get("history", []), list)
            and isinstance(meta.get("history_ids", []), list), "invalid desktop step or history")
    if "source_task_hashes" in meta:
        require(isinstance(meta["source_task_hashes"], list)
                and len(source_task_hashes(row)) == len(meta["source_task_hashes"]), "invalid task digests")
    if meta.get("media_kind") == "video":
        before, event = meta.get("obs_timestamp_s"), meta.get("timestamp_s")
        require(all(type(t) in (int, float) and math.isfinite(t) for t in (before, event))
                and 0 <= before < event, "noncausal desktop observation")
    build.mixer.validate_roundtrips(row)
    fields = {k: meta[k] for k in sorted(jobs.DESKTOP_FIELDS) if k in meta}
    fields.update(task_id=row["task_id"], step=row["step"], lang=row["lang"])
    return fields


def _source_rows(folder, desktop, kind):
    for row in build.lines(folder / "train.jsonl"):
        require(row.get("split", "train") == "train" and not has_review_blocker(row) and not has_negative_outcome(row),
                "blocked operator row in train split")
        if desktop:
            require(row["target_kind"] == "single", "desktop drafts require individual actions")
            row["desktop"] = _desktop_meta(row)
        elif row["target_kind"] != kind:
            continue
        require(row["coord_space"] == "norm1000", "unexpected operator coordinate space")
        yield row


def import_video(folder, config, manifest, domain, source, kind, local_pool=None):
    """Import specialist exports or preserve mixed desktop domains with --domain auto."""
    data = jobs.read(config)
    require(not manifest.exists(), "refusing to replace a manifest")
    require(config.resolve().parent == manifest.resolve().parent, "keep relative paths stable")
    desktop = domain == "auto"
    require(kind == "single" or kind == ("auto" if desktop else "chunk"), "invalid grouping mode for this source")
    require(all(p in jobs.LOCAL and p in data["pools"] for p in local_pool or []), "unknown local pool")
    heldout = folder / "eval.jsonl"
    require(heldout.is_file(), "no held-out split")
    if heldout.stat().st_size:
        data["frozen"].append(entry(heldout))
        data.setdefault("eval_image_roots", []).append(str(folder.resolve()))
    else:
        # Desktop imports deliberately never manufacture their own evaluation examples.
        require(desktop and data.get("frozen"), "an independent pinned evaluation set is required")
        for frozen in data["frozen"]:
            path = jobs.checked(config.parent, frozen)
            require(build.mixer.load_dataset(path), "empty frozen evaluation")
    items = data.setdefault("items", [])
    before = len(items)
    root = folder.resolve()
    pinned = {}

    def observation(ref):
        path = (folder / ref).resolve()
        require(path.is_relative_to(root), "observation outside dataset")
        if desktop:
            require(path.parent == root / "images", "expected a desktop observation")
        if path not in pinned:
            pinned[path] = entry(path)
        return pinned[path]

    rows = _source_rows(folder, desktop, kind)
    batches = sequences.groups(rows) if kind == "auto" else ([row] for row in rows)
    triples = 0
    for group in batches:
        row = group[0]
        actions = row["target"]["actions"] if kind == "chunk" else [r["target"]["action"] for r in group]
        spec = dict(id=row["id"], task=row["instruction"], domain=domain, source=source,
                    size=row["screen_size"], episode=row["task_id"], space="norm1000",
                    actions=actions, history=row.get("history", []), platform=row.get("platform") or source)
        if desktop:
            spec.update(desktop=row["desktop"], domain=row["domain"], episode=row["episode_id"])
        files = {k: observation(row[k]) for k in ("image", "prev_image") if row.get(k)}
        require("image" in files, "missing observation")
        item = dict(spec=spec, files=files)
        if len(group) == 3:
            meta = sequences.provenance(group)
            spec["id"] = "desktop-triple-" + sha(packed(meta["member_single_ids"]))[:32]
            item["sequence"] = dict(meta=meta, observations=[observation(r["image"]) for r in group[1:]])
            triples += 1
        elif kind == "chunk":
            original = row.get("meta") or {}
            meta = {k: original[k] for k in sequences.FIELDS if k in original}
            meta["chunk_kind"] = row.get("chunk_kind") or meta.get("chunk_kind", "next_actions")
            refs = original.get("obs_images")
            count = 1 if meta["chunk_kind"] == "low_level_ink" else 3
            require(len(actions) == 3 and isinstance(refs, list) and len(refs) == count
                    and refs[0] == row["image"], "invalid chunk observations")
            item["sequence"] = dict(meta=meta, observations=[observation(ref) for ref in refs[1:]])
        if "sequence" in item:
            sequences.validate(item)
        if local_pool:
            item["allow"] = local_pool
        items.append(item)
    require(len(items) > before, "no matching observations")
    jobs.save(manifest, data)
    result = {"imported": len(items) - before}
    if kind == "auto":
        result.update(triples=triples, singles=result["imported"] - triples, actions=result["imported"] + 2 * triples)
    return result


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    for name, func, paths in [
        ("pin", pin, ["config", "manifest"]),
        ("run", run_pipeline, ["manifest", "run", "dest"]),
        ("prepare", jobs.prepare, ["manifest", "out"]),
        ("local", jobs.local, ["out"]),
        ("receive", jobs.receive, ["out", "incoming"]),
        ("build", build.build, ["manifest", "run", "dest"]),
        ("release", build.release, ["dest", "spec"]),
        ("export", build.export, ["dest", "output"]),
        ("import-video", import_video, ["folder", "config", "manifest"]),
    ]:
        cmd = sub.add_parser(name)
        for arg in paths:
            cmd.add_argument(arg, type=Path)
        if name in ("build", "run"):
            cmd.add_argument("--approvals", type=Path)
            cmd.add_argument("--review-mode", choices=["line_by_line", "batch_sampled"],
                             default="line_by_line")
            cmd.add_argument(
                "--sample-review",
                "--sample-review-file",
                "--batch-sample-review",
                dest="sample_review",
                type=Path,
            )
            cmd.add_argument("--sample-pass-rate-threshold", type=float, default=None)
        if name == "receive":
            cmd.add_argument("--backend", required=True, choices=jobs.REMOTE)
        if name == "import-video":
            cmd.add_argument("--domain", required=True, choices=(*build.mixer.DOMAINS, "auto"),
                             help="Use auto for mixed desktop drafts")
            cmd.add_argument("--local-pool", action="append", choices=jobs.LOCAL,
                             help="Repeat to allow multiple local pools (default: local)")
            cmd.add_argument("--source", required=True)
            cmd.add_argument("--kind", choices=["single", "chunk", "auto"], required=True,
                             help="With --domain auto, use auto for causal triples and remaining singles")
        cmd.set_defaults(func=func)
    params = vars(parser.parse_args())
    func = params.pop("func")
    print(json.dumps(func(**params), ensure_ascii=False))


if __name__ == "__main__":
    main()
