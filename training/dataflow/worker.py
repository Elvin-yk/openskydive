"""Portable media worker. No credentials, network access or approval logic."""
import argparse
import hashlib
import io
import json
import math
import subprocess
import tempfile
import wave
import zipfile
from pathlib import Path

from PIL import Image, ImageStat


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def frame(video, t):
    require(math.isfinite(t) and t >= 0, "invalid frame timestamp")
    data = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
        "-ss", f"{t:.6f}", "-i", str(video), "-frames:v", "1",
        "-f", "image2pipe", "-vcodec", "png", "pipe:1"
    ], check=True, capture_output=True, timeout=120).stdout
    require(data, "no frame at timestamp")
    return data


def videocua(doc):
    events = []
    last = -1
    for item in doc["action_log"]:
        kind = item["action_type"]
        p = item["action_params"]
        t = float(item["timestamp"])
        require(math.isfinite(t) and t >= 0 and t >= last, "unordered event log")
        last = t
        if kind == "MOVE_TO":
            continue  # VideoCUA cursor positioning, never drop held mouse events.
        if kind == "CLICK":
            clicks = p.get("numClicks", 1)
            require(type(clicks) is int and clicks in (1, 2), f"invalid numClicks={clicks}")
            require(p.get("text", "Left").lower() == "left" and
                    str(p.get("button", "left")).lower() == "left", "unsupported button")
            a = dict(type="click" if clicks == 1 else "double_click", x=p["x"], y=p["y"])
        elif kind == "TYPING":
            a = dict(type="type", text=p["text"])
        elif kind == "PRESS":
            a = dict(type="key", keys=p.get("key") or p["text"])
        else:
            raise ValueError(f"unsupported event {kind}")
        events.append({"t": t, "action": a})
    return events


def metrics(data, device):
    with Image.open(io.BytesIO(data)) as im:
        require(im.format in ("PNG", "JPEG", "WEBP") and not getattr(im, "is_animated", False),
                "expected a still image")
        rgb = im.convert("RGB")
    gray = rgb.convert("L")
    if device == "cuda":
        import torch
        x = torch.frombuffer(bytearray(gray.tobytes()), dtype=torch.uint8).to("cuda").float()
        contrast = x.std(unbiased=False).item()
    else:
        contrast = ImageStat.Stat(gray).stddev[0]
    require(contrast >= 2, "near-blank observation")
    return {"size": list(rgb.size), "contrast": round(contrast, 3), "rgb_sha256": sha(rgb.tobytes())}


def change(before, after, device):
    """Report visible change for review. Pixel differences cannot certify task success."""
    a, b = [Image.open(io.BytesIO(x)).convert("RGB") for x in (before, after)]
    if device == "cuda":
        import torch
        x, y = [torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
                .to("cuda").reshape(-1, 3).short() for im in (a, b)]
        n = ((x - y).abs().amax(dim=1) > 16).sum().item()
    else:
        from PIL import ImageChops
        r, g, b = ImageChops.difference(a, b).split()
        n = sum(ImageChops.lighter(ImageChops.lighter(r, g), b).histogram()[17:])
    return n / (a.width * a.height)


def process(job, paths, device):
    spec = job["spec"]
    audio = None
    if "audio" in paths:
        with wave.open(str(paths["audio"]), "rb") as wav:
            n, rate = wav.getnframes(), wav.getframerate()
            require(n > 0 and rate >= 8000 and wav.getnchannels() in (1, 2), "invalid WAV")
            require(len(wav.readframes(n)) == n * wav.getsampwidth() * wav.getnchannels(), "short WAV")
            audio = {"rate": rate, "seconds": n / rate, "sha256": digest(paths["audio"])}
    images = {}
    if "video" in paths:
        doc = json.loads(paths["events"].read_bytes())
        if spec["format"] == "videocua":
            require(doc["task_instruction"] == spec["task"], "instruction mismatch")
            events = videocua(doc)
        else:
            require(spec["format"] == "timeline", "unknown log type")
            events = doc["events"]
        times = [float(e["t"]) + float(spec["offset_s"]) for e in events]
        before, after = float(spec["before_s"]), float(spec["after_s"])
        require(len(times) in (1, 3), "expected a single action or a causal triple")
        require(all(a < b for a, b in zip([before] + times, times + [after])),
                "frame/action ordering")
        fps = float(spec["min_fps"])
        require(fps > 0 and times[0] - before >= 1 / fps, "pre-action frame too close")
        # Use presentation timestamps of the decoded observations, not a nominal frame index.
        pts = subprocess.run([
            "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
            "-show_entries", "frame=best_effort_timestamp_time:stream=start_time",
            "-of", "json", str(paths["video"])], capture_output=True, check=True, timeout=300)
        meta = json.loads(pts.stdout)
        origin = float(meta["streams"][0]["start_time"])
        require(abs(origin) < 1e-6, "rebase non-zero stream origin before use")
        stamps = [float(x["best_effort_timestamp_time"]) for x in meta["frames"]]
        require(all(a < b for a, b in zip(stamps, stamps[1:])), "nonmonotonic PTS")
        actual = [next((x for x in stamps if x >= round(t, 6)), None) for t in (before, after)]
        require(None not in actual and actual[0] < times[0] and actual[1] > times[-1],
                "missing or noncausal PTS")
        images["image"] = frame(paths["video"], before)
        images["outcome"] = frame(paths["video"], after)
        actions = [e["action"] for e in events]
        timing = {"action_s": times, "frame_s": actual}
    else:
        images["image"] = paths["image"].read_bytes()
        actions = spec["actions"]
        timing = None
    for k in ("prev_image", "outcome"):
        if k in paths:
            images[k] = paths[k].read_bytes()
    stats = {k: metrics(data, device) for k, data in images.items()}
    require(all(a["size"] == spec["size"] for a in stats.values()), "native geometry mismatch")
    delta = None
    if "outcome" in images:
        delta = change(images["image"], images["outcome"], device)
        require(delta > 0, "no observable outcome change")
    return dict(actions=actions, timing=timing, audio=audio, stats=stats, changed_fraction=delta,
                images={k: sha(v) for k, v in images.items()}), images


def run(shard, output, device):
    require(device in ("cpu", "cuda"), "unknown device")
    if device == "cuda":
        import torch
        require(torch.cuda.is_available(), "CUDA requested but unavailable")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(shard) as z, tempfile.TemporaryDirectory() as tmp:
        job = json.loads(z.read("job.json"))
        require(job["worker"] == digest(Path(__file__)), "worker version mismatch")
        require(job["device"] == device, "wrong execution device")
        paths = {}
        for name, expected in job["inputs"].items():
            require(name in ("video", "image", "prev_image", "audio", "events", "outcome"), "unknown input")
            path = Path(tmp) / name
            with z.open(name) as src, path.open("wb") as dst:
                import shutil
                shutil.copyfileobj(src, dst)
            require(digest(path) == expected, "input hash mismatch")
            paths[name] = path
        try:
            result, images = process(job, paths, device)
        except (ValueError, KeyError, TypeError, IndexError, wave.Error, EOFError,
                Image.UnidentifiedImageError) as exc:
            result, images = {"rejected": str(exc)}, {}
        result["job"] = sha(packed(job))
        result["device"] = device
        temp = output.with_suffix(".partial")
        with zipfile.ZipFile(temp, "w") as dst:
            dst.writestr("result.json", packed(result))
            for k, data in images.items():
                dst.writestr(k, data)
        temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    run(args.shard, args.output, args.device)
