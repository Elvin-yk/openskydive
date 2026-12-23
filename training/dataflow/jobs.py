"""A plan is private to the coordinator. Each portable shard has one explicit destination."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import zipfile

from . import sequences, worker
from .worker import digest, packed, require, sha

LOCAL = ("local", "local_cuda")
REMOTE = ("instabox", "kaggle", "colab")
BACKENDS = LOCAL + REMOTE
MEDIA = {"video", "events", "audio", "image", "prev_image", "outcome"}
FIELDS = {"id", "task", "episode", "source", "domain", "format", "space", "size",
          "platform", "offset_s", "before_s", "after_s", "min_fps", "actions", "history", "desktop"}
DESKTOP_FIELDS = {"task_id", "step", "lang", "category", "category_source", "action_source",
                  "operator", "source_sha256", "media_kind", "obs_timestamp_s", "timestamp_s",
                  "obs_frame_index", "history_ids", "review_decision", "source_task_hashes", "timestamp_source"}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_bytes(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False).encode())


def checked(folder, entry):
    path = (folder / entry["path"]).resolve()
    require(path.is_file() and digest(path) == entry["sha256"], f"missing or changed input {path.name}")
    return path


def prepare(manifest, out):
    cfg = read(manifest)
    require(cfg["version"] == 1 and cfg["items"], "empty or unsupported plan")
    home = manifest.resolve().parent
    require(not out.exists(), "use a new run directory")
    pools = cfg["pools"]
    loads = dict.fromkeys(pools, 0)
    jobs = {}
    for item in cfg["items"]:
        spec = item["spec"]
        key = spec["id"]
        require(re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", key) and key.lower() not in jobs,
                "invalid or duplicate id")
        require(spec.keys() <= FIELDS and all(isinstance(spec[k], str) and spec[k].strip() for k in
                ("episode", "task", "source", "platform", "domain")), "incomplete metadata")
        if "desktop" in spec:
            require(isinstance(spec["desktop"], dict) and spec["desktop"].keys() <= DESKTOP_FIELDS
                    and {"task_id", "lang", "category", "step"} <= spec["desktop"].keys(),
                    "invalid desktop metadata")
        require(spec["space"] in ("pixel", "norm1000"), "undeclared coordinate space")
        require(len(spec["size"]) == 2 and all(type(n) is int and n > 1 for n in spec["size"]),
                "invalid input size")
        require(isinstance(spec.get("history", []), list)
                and all(isinstance(h, str) for h in spec.get("history", [])), "invalid history")
        files = item["files"]
        require(files.keys() <= MEDIA and (("video" in files) != ("image" in files))
                and ("events" in files) == ("video" in files), "inconsistent media")
        require(("video" not in files or ("outcome" not in files and "actions" not in spec))
                and (spec.get("format") != "videocua" or spec["space"] == "pixel"),
                "ambiguous video labels")
        paths = {k: checked(home, v) for k, v in files.items()}
        if "sequence" in item:
            sequences.validate(item)
            for ref in item["sequence"]["observations"]:
                checked(home, ref)
        elif "desktop" in spec:
            require(len(spec.get("actions", [])) == 1, "missing desktop sequence")
        options = []
        for name in item.get("allow", ["local"]):
            require(name in BACKENDS and name in pools, "unknown execution pool")
            pool = pools[name]
            require(pool["device"] in ("cpu", "cuda") and type(pool["slots"]) is int
                    and 0 < pool["slots"] <= 64, "invalid pool")
            require(name != "local_cuda" or pool["device"] == "cuda", "invalid CUDA pool")
            if item.get("requires_cuda") and pool["device"] != "cuda":
                continue
            options.append(name)
        require(options, "no authorized compatible resource")
        name = min(options, key=lambda k: loads[k] / pools[k]["slots"])
        if name in REMOTE:
            permit = item.get("remote_review", {}).get(name)
            require(permit is not None, "remote review missing")
            require(permit["approved"] is True and permit["reviewer"].strip()
                    and permit["binding"] == sha(packed([name, spec, files])),
                    "unapproved remote processing")
            require(checked(home, permit["evidence"]).stat().st_size, "empty remote review")
        loads[name] += sum(p.stat().st_size for p in paths.values())
        job = dict(spec=spec, worker=digest(Path(worker.__file__)), backend=name,
                   device=pools[name]["device"], inputs={k: v["sha256"] for k, v in files.items()})
        jobs[key.lower()] = (job, paths)
    out.mkdir(parents=True)
    for job, paths in jobs.values():
        folder = out / "jobs" / job["backend"]
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / (sha(packed(job)) + ".zip")
        with zipfile.ZipFile(dest, "x", allowZip64=True) as z:
            z.writestr("job.json", packed(job))
            for key, path in paths.items():
                z.write(path, key)
    for pool in (out / "jobs").iterdir():
        shutil.copyfile(worker.__file__, pool / "worker.py")
        shutil.copyfile(Path(__file__).with_name("batch.py"), pool / "batch.py")
    plan = dict(manifest=digest(manifest), pools=pools, jobs=[job for job, _ in jobs.values()])
    save(out / "plan.json", plan)
    return {name: {"bytes": n, "shards": sum(j["backend"] == name for j in plan["jobs"])}
            for name, n in loads.items()}


def cpu_metrics(data, expected, cache):
    """Only reuse locally computed metrics after verifying the incoming bytes."""
    require(sha(data) == expected, "media changed")
    if cache is None:
        return worker.metrics(data, "cpu")
    if expected not in cache:
        cache[expected] = worker.metrics(data, "cpu")
    return cache[expected]


def local(out, *, _metrics=None):
    plan = read(out / "plan.json")
    todo = [j for j in plan["jobs"] if j["backend"] in LOCAL]
    if not todo:
        return {"local": 0}

    def process(job):
        key = sha(packed(job))
        target = out / "results" / (key + ".zip")
        if target.exists():
            unpack(out, job, _metrics=_metrics)
            return 0
        worker.run(out / "jobs" / job["backend"] / target.name, target, job["device"])
        return 1

    def dispatch(name):
        with ThreadPoolExecutor(max_workers=plan["pools"][name]["slots"]) as pool:
            return sum(pool.map(process, [j for j in todo if j["backend"] == name]))

    with ThreadPoolExecutor(max_workers=len(LOCAL)) as pools:
        count = sum(pools.map(dispatch, {j["backend"] for j in todo}))
    return {"processed": count, "resumed": len(todo) - count}


def unpack(out, job, *, incoming=None, _metrics=None):
    key = sha(packed(job))
    directory = incoming if incoming is not None else out / "results"
    with zipfile.ZipFile(directory / (key + ".zip")) as z:
        require(len(set(z.namelist())) == len(z.namelist()) <= 4 and
                sum(i.file_size for i in z.infolist()) <= 256 * 1024**2, "unsafe result")
        result = json.loads(z.read("result.json"))
        require(result["job"] == key and result["device"] == job["device"], "stale job")
        images = {}
        if "rejected" not in result:
            expected = {"image", "outcome"} if "video" in job["inputs"] else {"image"}
            expected.update(k for k in ("prev_image", "outcome") if k in job["inputs"])
            require(set(result["images"]) == expected, "missing observation")
            for k, value in result["images"].items():
                data = z.read(k)
                require(job["inputs"].get(k, value) == value, "media changed")
                info = cpu_metrics(data, value, _metrics)
                require(info["size"] == job["spec"]["size"] and
                        info["rgb_sha256"] == result["stats"][k]["rgb_sha256"], "wrong observation")
                images[k] = data
        return result, images


def receive(out, backend, incoming):
    """Accept partial, out-of-order deliveries. Never replace an accepted result."""
    require(backend in REMOTE, "expected remote pool")
    plan = read(out / "plan.json")
    expected = [j for j in plan["jobs"] if j["backend"] == backend]
    require(expected and incoming.is_dir(), "no matching pool or delivery")
    complete = 0
    directory = out / "results"
    directory.mkdir(exist_ok=True)
    for job in expected:
        name = sha(packed(job)) + ".zip"
        src, dest = incoming / name, directory / name
        if src.exists():
            unpack(out, job, incoming=incoming)
            if dest.exists():
                require(digest(dest) == digest(src), "conflicting delivery")
            else:
                temp = dest.with_suffix(".partial")
                shutil.copyfile(src, temp)
                require(digest(temp) == digest(src), "incomplete copy")
                temp.replace(dest)
        if dest.exists():
            unpack(out, job)
            complete += 1
    return {"complete": complete, "outstanding": len(expected) - complete}
