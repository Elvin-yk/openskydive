"""One coordinator CLI, with separate preview and reviewed builds."""
import argparse
import json
from pathlib import Path

from . import build, jobs
from .worker import digest, require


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
    stats = jobs.local(run)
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
    ))


def import_video(folder, config, manifest, domain, source, kind):
    """Ingest outputs of the original drawing, vector and game operators."""
    data = jobs.read(config)
    require(not manifest.exists(), "refusing to replace a manifest")
    require(config.resolve().parent == manifest.resolve().parent, "keep relative paths stable")
    require((folder / "eval.jsonl").is_file(), "no held-out split")
    data["frozen"].append(entry(folder / "eval.jsonl"))
    data.setdefault("eval_image_roots", []).append(str(folder.resolve()))
    items = data.setdefault("items", [])
    before = len(items)
    for row in build.lines(folder / "train.jsonl"):
        if row["target_kind"] != kind:
            continue
        require(row["coord_space"] == "norm1000", "unexpected operator coordinate space")
        target = row["target"]
        actions = target["actions"] if kind == "chunk" else [target["action"]]
        spec = dict(id=row["id"], task=row["instruction"], domain=domain, source=source,
                    size=row["screen_size"], episode=row["task_id"], space="norm1000",
                    actions=actions, history=row.get("history", []), platform=row.get("platform") or source)
        files = {}
        for key in ("image", "prev_image"):
            if row.get(key):
                path = (folder / row[key]).resolve()
                require(path.is_relative_to(folder.resolve()), "observation outside dataset")
                files[key] = entry(path)
        items.append(dict(spec=spec, files=files))
    require(len(items) > before, "no matching observations")
    jobs.save(manifest, data)
    return {"imported": len(items) - before}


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
            cmd.add_argument("--domain", required=True, choices=build.mixer.DOMAINS)
            cmd.add_argument("--source", required=True)
            cmd.add_argument("--kind", choices=["single", "chunk"], required=True)
        cmd.set_defaults(func=func)
    params = vars(parser.parse_args())
    func = params.pop("func")
    print(json.dumps(func(**params), ensure_ascii=False))


if __name__ == "__main__":
    main()
