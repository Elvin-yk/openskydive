"""Run inside an attached private compute environment with pre-staged jobs."""
import argparse
import json
from pathlib import Path
import zipfile

if __package__:
    from . import worker
else:
    import worker


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=["instabox", "colab", "kaggle"])
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    shards = sorted(args.jobs.glob("*.zip"))
    worker.require(shards, "no staged jobs")
    args.output.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        with zipfile.ZipFile(shard) as z:
            job = json.loads(z.read("job.json"))
        worker.require(job["backend"] == args.backend and shard.stem == worker.sha(worker.packed(job)),
                       "job does not belong to this pool")
        target = args.output / shard.name
        if target.exists():
            with zipfile.ZipFile(target) as z:
                worker.require(json.loads(z.read("result.json"))["job"] == shard.stem and
                               z.testzip() is None, "bad checkpoint")
        else:
            worker.run(shard, target, job["device"])
        print(shard.name, worker.digest(target), flush=True)


if __name__ == "__main__":
    main()
