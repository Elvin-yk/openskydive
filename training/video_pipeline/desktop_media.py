"""Read only named local files. Keep observations strictly before actions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Iterator

import cv2
import numpy as np
from PIL import Image, ImageOps

from training.v2_data_mixer import _review_exclusions
from training.v2_labels import has_negative_outcome, has_review_blocker
from . import CATEGORIES

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEOS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}


def publish(stage: Path, out: Path) -> None:
    """A newly closed file can briefly prevent renaming its directory on Windows."""
    for delay in (0.05, 0.15, 0.35):
        try:
            stage.rename(out)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or out.exists():
                raise
            time.sleep(delay)
    stage.rename(out)


class UnreadableVideo(ValueError):
    """A file has no usable frames. Later timing errors abort publication."""


@dataclass
class Frame:
    rgb: np.ndarray
    index: int = 0
    seconds: float = 0.

    @cached_property
    def document(self):
        """Each immutable decoded frame can belong to three drawing windows."""
        from .clean import detect_canvas_rect

        return detect_canvas_rect(self.rgb, margin=0)

    @cached_property
    def filename(self) -> str:
        sha = hashlib.sha256(str(self.rgb.shape).encode())
        sha.update(self.rgb)
        return sha.hexdigest()[:32] + ".png"


@dataclass
class Item:
    source: str
    step: int
    kind: str
    frame: Frame | None = None
    label: dict | None = None
    future: tuple[Frame, ...] = ()
    error: str = ""

    @property
    def unlabelled(self) -> bool:
        if self.label is None:
            return True
        return self.kind in ("image", "sequence") and not (
            {"action", "actions", "box_coordinates", "target", "target_kind"} & self.label.keys()
        )


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8-sig") as src:
        for number, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError
            except ValueError:
                raise ValueError(f"expected a JSON object on line {number}") from None
            yield row


def _image(path: Path) -> Frame:
    with Image.open(path) as img:
        if getattr(img, "is_animated", False):
            raise ValueError("animated image")
        return Frame(np.asarray(ImageOps.exif_transpose(img).convert("RGB")))


def local_image(base: Path, name: str) -> Frame:
    if not isinstance(name, str) or Path(name).anchor or ".." in Path(name).parts:
        raise ValueError("expected a relative screenshot")
    path = (base / name).resolve()
    if not path.is_relative_to(base) or path.suffix.lower() not in IMAGES:
        raise ValueError("expected a local screenshot")
    return _image(path)


def manifest(path: Path, source: str) -> Iterator[Item]:
    """Read image annotations or a structured OSWorld trajectory in recorded order."""
    base = path.parent.resolve()
    rows = list(records(path))
    # The mixer normally does this before canonicalization. Apply it here too:
    # the original IDs and image paths disappear when we re-encode the frames.
    for row in rows:
        if "image" not in row and "image_path" in row:
            row["image"] = row["image_path"]
        if row.get("split", "train") != "train":
            row["pending_review"] = True
    excluded = _review_exclusions(rows)
    prior = None
    header = None
    number = 0
    for index, row in enumerate(rows):
        if "initial_state" in row:
            if header is not None or number:
                raise ValueError("expected one initial state at start of trajectory")
            header, prior = row, row["initial_state"]
            continue
        number += 1
        label = dict(row)
        if header is not None:
            name, prior = prior, row.get("screenshot_file")
            if row.get("step_num") != number:
                raise ValueError("non-contiguous OSWorld trajectory")
            label["instruction"] = header.get("instruction")
            label.setdefault("task_id", header.get("task_id", header.get("id")))
            kind = "trajectory"
        else:
            name, kind = row.get("image", row.get("image_path")), "image"
            if isinstance(row.get("target"), dict):
                # Older dataset categories describe tasks or sources, not necessarily scenes.
                if label.get("category") not in CATEGORIES:
                    label.pop("category", None)
        item = Item(source, number, kind, label=label)
        if kind == "image" and "step" in label and ("episode_id" in label or "task_id" in label):
            group = label.get("episode_id", label.get("task_id"))
            step = label.get("step")
            if type(group) not in (int, str) or not str(group).strip() or type(step) is not int or step < 0:
                item.error = "invalid_episode"
            else:
                item.kind, item.step = "sequence", step
        if row.get("split", "train") != "train" or (header and header.get("split", "train") != "train"):
            item.error = "reserved_split"
        elif index in excluded or (header and has_review_blocker(header)):
            item.error = "source_excluded"
        elif header and has_negative_outcome(header):
            item.error = "negative_outcome"
        elif has_negative_outcome(row):
            item.error = "negative_outcome"
        elif header is None and row.get("target_kind") == "chunk":
            # Derived targets may overlap the singles. Never treat them as new events.
            item.error = "prebuilt_chunk"
        elif not item.error:
            try:
                item.frame = local_image(base, name)
            except (OSError, ValueError, TypeError):
                item.error = "invalid_image"
        yield item
    if not number:
        raise ValueError("empty manifest")


def _video(path: Path, sample_fps: float | None) -> Iterator[Frame]:
    # Prefer the same file decoder and timestamp convention across workers.
    backend = cv2.CAP_FFMPEG if cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG) else cv2.CAP_ANY
    capture = cv2.VideoCapture(str(path), backend)
    try:
        if not capture.isOpened():
            raise UnreadableVideo("video could not be opened")
        previous = -1.
        index = 0
        next_time = 0.
        shape = None
        while capture.grab():
            seconds = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.
            if not math.isfinite(seconds) or seconds < 0 or seconds <= previous:
                raise ValueError("decoder must provide increasing presentation timestamps")
            previous = seconds
            index += 1
            if sample_fps and seconds + 1e-7 < next_time:
                continue
            ok, bgr = capture.retrieve()
            if not ok or (shape and shape != bgr.shape):
                raise ValueError("invalid frame or resolution change")
            shape = bgr.shape
            yield Frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), index - 1, seconds)
            if sample_fps:
                next_time = (math.floor(seconds * sample_fps + 1e-7) + 1) / sample_fps
        if not index:
            raise UnreadableVideo("empty video")
    finally:
        capture.release()


def video_items(path: Path, source: str, events: Path | None, fps: float) -> Iterator[Item]:
    if events is None:
        window = deque(maxlen=3)
        for sample in _video(path, fps):
            window.append(sample)
            if len(window) == 3:
                yield Item(source, window[0].index, "video", window[0], future=(window[1], window[2]))
        if len(window) < 3:
            yield Item(source, 0, "video", error="too_short")
        return

    # Decode at native timestamps for input logs, independently of sampling cadence.
    frames = _video(path, None)
    before, current = None, next(frames, None)
    previous_time = -1.
    count = 0
    try:
        for count, label in enumerate(records(events), 1):
            when = label.get("timestamp_s")
            item = Item(source, count, "video", label=label)
            if type(when) not in (float, int) or not math.isfinite(when) or when < 0:
                item.error = "invalid_timestamp"
            elif when <= previous_time:
                item.error = "non_increasing_timestamp"
            else:
                while current is not None and current.seconds + 1e-8 < when:
                    before, current = current, next(frames, None)
                if before is None or current is None or when - before.seconds > .5:
                    item.error = "no_aligned_observation"
                elif previous_time + 1e-8 >= before.seconds:
                    item.error = "no_intervening_frame"
                else:
                    item.frame = before
                previous_time = when
            yield item
    finally:
        frames.close()
    if not count:
        raise ValueError("empty event log")


def sources(path: Path) -> Iterator[Path]:
    if path.is_dir():
        for file in sorted(path.rglob("*")):
            if file.is_file() and file.suffix.lower() in IMAGES | VIDEOS and file.resolve().is_relative_to(path):
                yield file
    elif path.is_file() and path.suffix.lower() in IMAGES | VIDEOS | {".jsonl"}:
        yield path
    else:
        raise ValueError("expected a local image, video, media directory or JSONL manifest")


def read(path: Path, source: str, events: Path | None, fps: float) -> Iterator[Item]:
    if path.suffix.lower() in IMAGES:
        labels = list(records(events)) if events else [None]
        if not labels:
            raise ValueError("empty image labels")
        try:
            frame = _image(path)
        except (OSError, ValueError):
            yield Item(source, 1, "image", error="invalid_image")
            return
        for i, label in enumerate(labels, 1):
            yield Item(source, i, "image", frame, label)
    elif path.suffix.lower() in VIDEOS:
        try:
            yield from video_items(path, source, events, fps)
        except UnreadableVideo:
            yield Item(source, 0, "video", error="invalid_video")
    else:
        yield from manifest(path, source)
