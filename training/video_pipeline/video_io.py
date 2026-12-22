"""ffmpeg/ffprobe helpers for the video pipeline (CPU)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .config import PipelineError


def _which(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise PipelineError(f"missing required executable: {name}")
    return path


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    """Run ffprobe and return video/audio/container metadata."""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"video not found: {path}")
    exe = _which("ffprobe")
    cmd = [exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise PipelineError(f"ffprobe failed for {path}: {proc.stderr.strip()[:400]}")
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"ffprobe returned invalid JSON for {path}") from exc

    streams = raw.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise PipelineError(f"no video stream in {path}")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def _num(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _fps(stream: dict[str, Any]) -> float:
        # WebM/MKV often reports a bogus avg_frame_rate (e.g. 1000/1); prefer the
        # first plausible rate <= 240 fps.
        candidates: list[float] = []
        for key in ("avg_frame_rate", "r_frame_rate"):
            rate = str(stream.get(key) or "")
            if "/" in rate:
                num, den = rate.split("/", 1)
                try:
                    n, d = float(num), float(den)
                    if d > 0 and n > 0:
                        candidates.append(n / d)
                except ValueError:
                    continue
        candidates.append(_num(stream.get("fps"), 0.0))
        for rate in candidates:
            if 1.0 <= rate <= 240.0:
                return rate
        return next((r for r in candidates if r > 0), 0.0)

    duration = _num(video.get("duration")) or _num(raw.get("format", {}).get("duration"))
    info = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "duration_s": round(duration, 3),
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": round(_fps(video), 3),
        "nb_frames": int(_num(video.get("nb_frames"))),
        "video_codec": video.get("codec_name"),
        "pix_fmt": video.get("pix_fmt"),
        "bit_rate": int(_num(raw.get("format", {}).get("bit_rate"))),
        "container": raw.get("format", {}).get("format_name"),
        "audio_codec": audio.get("codec_name") if audio else None,
        "has_audio": audio is not None,
    }
    if info["width"] <= 0 or info["height"] <= 0:
        raise PipelineError(f"invalid video dimensions in {path}: {info['width']}x{info['height']}")
    if info["duration_s"] <= 0:
        raise PipelineError(f"invalid video duration in {path}: {info['duration_s']}")
    return info


def _read_exact(stream: Any, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def iter_rgb_frames(
    path: Path,
    fps: float,
    width: int,
    height: int,
    *,
    max_frames: int | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield ``(index, timestamp_s, rgb_uint8[H, W, 3])`` decoded by ffmpeg.

    Frames are resampled with ffmpeg's ``fps`` filter and uniformly scaled to
    ``width x height`` (the caller keeps the source aspect ratio, satisfying the
    ``openskydive.vision.v1`` frame contract within 1%).
    """
    if fps <= 0:
        raise PipelineError("fps must be positive")
    if width <= 0 or height <= 0:
        raise PipelineError("frame size must be positive")
    exe = _which("ffmpeg")
    vf = f"fps={fps},scale={width}:{height}"
    cmd = [
        exe, "-v", "error", "-i", str(path), "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1 << 20)
    frame_bytes = width * height * 3
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            raw = _read_exact(proc.stdout, frame_bytes)
            if raw is None:
                break
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
            yield idx, idx / float(fps), arr
            idx += 1
            if max_frames is not None and idx >= max_frames:
                break
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        stderr = b""
        try:
            if proc.stderr:
                stderr = proc.stderr.read()
                proc.stderr.close()
        except Exception:
            pass
        if proc.returncode not in (0, None) and idx == 0:
            raise PipelineError(f"ffmpeg decode failed: {stderr.decode('utf-8', 'replace')[:400]}")
