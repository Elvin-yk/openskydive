"""One offline entry point for screenshots, screen recordings and desktop labels."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import cv2
from PIL import Image

from training.v2_labels import OUTCOME_KEYS, has_review_blocker
from .config import PipelineConfig
from .desktop_labels import build_sample, normalize_label
from .desktop_media import Frame, Item, digest, local_image, read, records, sources
from .desktop_vision import (
    CATEGORIES, ChangeMask, TextReader, classify, ground, hint, propose_change,
)


@dataclass
class Options:
    input: Path
    out: Path
    category: str = "auto"
    instruction: str = ""
    events: Path | None = None
    decisions: Path | None = None
    device: str = "auto"
    ocr: str = "auto"
    fps: float = 5.


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _identifier(key: dict) -> str:
    return "desktop-" + hashlib.sha256(_json(key).encode()).hexdigest()[:32]


def _frame_name(frame: Frame) -> str:
    data = frame.rgb
    sha = hashlib.sha256(str(data.shape).encode())
    sha.update(data)
    return sha.hexdigest()[:32] + ".png"


def _save(frame: Frame, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame.rgb).save(path, compress_level=2)


def _decisions(path: Path | None) -> dict:
    result = {}
    if path:
        for row in records(path):
            key, choice = row.get("id"), row.get("decision")
            if not isinstance(key, str) or key in result or choice not in ("approve", "correct", "reject"):
                raise ValueError("invalid or duplicate decision")
            if choice != "reject" and has_review_blocker(row):
                raise ValueError("contradictory decision")
            if (choice == "correct") != ("action" in row or "box_coordinates" in row):
                raise ValueError("only a correction supplies a replacement action")
            result[key] = row
    return result


class Pipeline:
    def __init__(self, options: Options, directory: Path, streams: dict):
        self.options = options
        self.directory = directory
        self.streams = streams
        self.reader = TextReader(options.ocr, options.device)
        self.mask = None
        self.decisions = _decisions(options.decisions)
        self.stats = {key: Counter() for key in (
            "counts", "categories", "operators", "skipped_windows", "rejections", "actions",
            "train_by_category", "review_by_category", "category_source",
        )}
        self.last = None
        self.header = None
        self.seen = set()

    def emit(self, name: str, record: dict) -> None:
        self.streams[name].write(_json(record) + "\n")
        self.stats["counts"][name] += 1
        if name in ("train", "review"):
            self.stats[name + "_by_category"][record["category"]] += 1

    def reject(self, item: Item, reason: str) -> None:
        self.stats["rejections"][reason] += 1
        self.emit("rejections", {"source_sha256": item.source, "step": item.step, "reason": reason})
        self.last = None

    def scene(self, item: Item, name: str) -> tuple[str, str, list]:
        label = item.label or {}
        rgb = item.frame.rgb
        requested = self.options.category if self.options.category != "auto" else label.get("category", "auto")
        words = self.reader(rgb) if item.unlabelled and item.kind in ("image", "sequence") else []
        if requested != "auto":
            return requested, "explicit", words
        app = label.get("application", "")
        if hint(app):
            return hint(app), "application", words
        if item.kind == "video":
            top = rgb[:max(1, rgb.shape[0] // 6)]
            signature = cv2.resize(top, (128, 16), interpolation=cv2.INTER_AREA)
            if self.header is not None:
                delta = cv2.absdiff(self.header[0], signature)
                # A short title can change while most of the toolbar stays put.
                if delta.mean() < 3 and (delta > 24).mean() < .01:
                    return (*self.header[1], [])
            words = self.reader(top)
        category, reason = classify(rgb, words, name, app)
        if item.kind == "video":
            self.header = signature, (category, reason)
        return category, reason, words

    def process(self, item: Item, cfg: PipelineConfig, name: str) -> None:
        label = item.label or {}
        if item.error:
            return self.reject(item, item.error)
        if has_review_blocker(label) or label.get("split", "train") != "train":
            return self.reject(item, "source_excluded")
        if any(part.get(k) is False for part in (label, label.get("meta"), label.get("target"))
               if isinstance(part, dict) for k in (*OUTCOME_KEYS, "is_positive")):
            return self.reject(item, "negative_outcome")
        task = label.get("instruction", label.get("task", self.options.instruction))
        if not all(isinstance(v, str) for v in (task, label.get("application", ""), label.get("platform", ""))):
            return self.reject(item, "invalid_metadata")
        task = task.strip()
        obs = item.frame
        h, w = obs.rgb.shape[:2]
        category, route, words = self.scene(item, name)
        if category not in CATEGORIES:
            return self.reject(item, "invalid_category")
        self.stats["categories"][category] += 1
        self.stats["category_source"][route] += 1
        meta = {"source_sha256": item.source, "media_kind": item.kind, "category_source": route}
        if item.kind == "sequence":
            group = label.get("episode_id", label.get("task_id"))
            meta["source_episode"] = _identifier({"source": item.source, "group": group})
        if item.kind == "video":
            meta.update(source_video=item.source, obs_timestamp_s=obs.seconds, obs_frame_index=obs.index)
        if not item.unlabelled:
            try:
                action = normalize_label(label, w, h)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                return self.reject(item, "invalid_label")
            operator = "box_label" if "box_coordinates" in label else "input_label"
            if item.kind == "trajectory":
                operator = "osworld_trajectory"
            elif item.kind == "video":
                meta["timestamp_s"] = label["timestamp_s"]
        else:
            if item.future:
                self.stats["counts"]["windows"] += 1
                if self.mask is None:
                    self.mask = ChangeMask(self.options.device)
                frames = (obs.rgb, *(f.rgb for f in item.future))
                mask = self.mask(*frames)
                proposal = propose_change(frames, mask, category, cfg)
                if proposal.action is None:
                    self.stats["skipped_windows"][proposal.operator] += 1
                    self.emit("skipped", {"source_sha256": item.source, "category": category,
                                          "obs_timestamp_s": obs.seconds, "timestamp_s": item.future[0].seconds,
                                          "reason": proposal.operator})
                    return
                meta["timestamp_s"] = item.future[0].seconds
            else:
                proposal = ground(obs.rgb, words, task)
            operator = proposal.operator
            task = task or proposal.task
            action = proposal.action
            if action and action["type"] == "click":
                action = normalize_label({"action": action, "coord_space": "pixel"}, w, h)
            if proposal.box:
                meta["evidence_xywh"] = list(proposal.box)
        self.stats["operators"][operator] += 1
        meta["operator"] = operator
        filename = _frame_name(obs)
        review = item.unlabelled or item.kind == "trajectory" or not task
        image = ("review/" if review else "images/") + filename
        key = {"image": image, "screen_size": [w, h], "instruction": task, "step": item.step,
               "platform": label.get("platform", "unknown"),
               "category": category, "action": action, "coord_space": "norm1000", "meta": meta}
        if review:
            key["verification_images"] = ["review/" + _frame_name(f) for f in item.future]
            key["verification_timestamps_s"] = [f.seconds for f in item.future]
        self.finish(item, key, review)

    def resume(self, path: Path) -> None:
        """Export decided rows without rerunning OCR, decoding a video or inferring actions."""
        for key in records(path):
            rid = key.pop("id", None)
            if key.pop("pending_review", None) is not True or has_review_blocker(key) or rid != _identifier(key):
                raise ValueError("invalid or changed review row")
            if rid not in self.decisions:
                self.stats["counts"]["deferred"] += 1
                self.last = None
                continue
            frames = []
            for name in [key["image"], *key["verification_images"]]:
                if not re.fullmatch(r"review/[0-9a-f]{32}\.png", name):
                    raise ValueError("invalid review image name")
                frame = local_image(path.parent, name)
                if name != "review/" + _frame_name(frame) or list(frame.rgb.shape[1::-1]) != key["screen_size"]:
                    raise ValueError("review image changed")
                frames.append(frame)
            meta = key["meta"]
            self.stats["categories"][key["category"]] += 1
            self.stats["category_source"][meta["category_source"]] += 1
            self.stats["operators"][meta["operator"]] += 1
            item = Item(meta["source_sha256"], key["step"], meta["media_kind"], frame=frames[0])
            self.finish(item, key, True)

    def finish(self, item: Item, key: dict, review: bool) -> None:
        rid = _identifier(key)
        image, meta, task = key["image"], key["meta"], key["instruction"]
        category, action = key["category"], key["action"]
        w, h = key["screen_size"]
        episode = meta.get("source_episode", "desktop-" + item.source[:24])
        if review:
            decision = self.decisions.pop(rid, None)
            if decision is None:
                _save(item.frame, self.directory / image)
                for frame, path in zip(item.future, key["verification_images"]):
                    _save(frame, self.directory / path)
                self.emit("review", {**key, "id": rid, "pending_review": True})
                self.last = None
                return
            if decision["decision"] == "reject":
                return self.reject(item, "review_rejected")
            if decision["decision"] == "correct":
                try:
                    action = normalize_label(decision, w, h)
                except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                    raise ValueError(f"invalid action correction for {rid}") from None
            category = decision.get("category", category)
            task = decision.get("instruction", task)
            if not action or category not in CATEGORIES or not isinstance(task, str) or not task.strip():
                raise ValueError("review needs a category, instruction and valid action")
            task = task.strip()
            meta["review_decision"] = decision["decision"]
            image = "images/" + Path(image).name
        meta["action_source"] = "manual_review" if review else "supplied_label"
        meta["history_ids"] = []
        prev, history = None, []
        if item.kind == "image":
            episode = rid
        elif (self.last and self.last["episode_id"] == episode and self.last["step"] + 1 == item.step
              and self.last["task"] == task and self.last["screen_size"] == [w, h]):
            prev = self.last["image"] if self.last["image"] != image else None
            history = [*self.last["history"], self.last["compact_v2"]][-8:]
            meta["history_ids"] = [*self.last["meta"]["history_ids"], self.last["id"]][-8:]
        identity = (image, task, tuple(history))
        if identity in self.seen:
            return self.reject(item, "duplicate_input")
        try:
            row = build_sample(
                sample_id=rid, episode=episode, step=item.step, task=task, category=category,
                image=image, size=[w, h], action=action, meta=meta,
                platform=key["platform"], history=history, prev_image=prev,
            )
        except (ValueError, TypeError):
            return self.reject(item, "serialization_failed")
        if item.kind == "video":
            row["task_id"] = _identifier({"episode": episode, "task": task})
        self.seen.add(identity)
        _save(item.frame, self.directory / image)
        self.emit("train", row)
        self.stats["actions"][action["type"]] += 1
        self.last = row


def run(options: Options) -> dict:
    """Publish only a complete directory. A failed run or stale review leaves no training set."""
    src, out = options.input.resolve(), options.out.resolve()
    if not math.isfinite(options.fps) or not 0 < options.fps <= 60:
        raise ValueError("fps must be in (0, 60]")
    if not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", options.device):
        raise ValueError("device must be auto, cpu or cuda[:index]")
    if options.events and (src.is_dir() or src.suffix.lower() == ".jsonl"):
        raise ValueError("--events requires one video or screenshot")
    if src.is_dir() and (src / "review.jsonl").exists():
        raise ValueError("pass review.jsonl and --decisions to export reviewed samples")
    if out.exists() or out.is_relative_to(src):
        raise ValueError("choose a new output directory outside the input")
    files = list(sources(src))
    if not files:
        raise ValueError("no supported local media")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".vp-") as tmp:
        stage = Path(tmp) / "d"
        (stage / "images").mkdir(parents=True)
        with ExitStack() as stack:
            streams = {name: stack.enter_context((stage / f"{name}.jsonl").open("w", encoding="utf-8"))
                       for name in ("train", "eval", "review", "rejections", "skipped")}
            pipeline = Pipeline(options, stage, streams)
            pipeline.stats["counts"].update(files=len(files), train=0, review=0, rejections=0)
            visited = set()
            for path in files:
                if options.decisions and path.name == "review.jsonl":
                    pipeline.resume(path)
                    continue
                source = digest(path)
                if source in visited:
                    pipeline.stats["counts"]["duplicate_files"] += 1
                    continue
                visited.add(source)
                pipeline.header = pipeline.last = None
                cfg = PipelineConfig(video=path, out_dir=stage)
                name = path.stem if src.is_file() else str(path.relative_to(src).with_suffix(""))
                for item in read(path, source, options.events, options.fps):
                    pipeline.process(item, cfg, name)
            if pipeline.decisions:
                raise ValueError("unknown or stale review ID, rerun with the original inputs and options")
        if pipeline.stats["counts"]["review"]:
            template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
            # OCR and instructions are untrusted data, including literal HTML.
            data = _json(list(records(stage / "review.jsonl"))).replace("<", "\\u003c")
            (stage / "review.html").write_text(template.replace("__ROWS__", data), encoding="utf-8")
        report = {
            **pipeline.stats, "change_device": pipeline.mask.device if pipeline.mask else "unused",
            "ocr": "rapidocr" if pipeline.reader.engine else "off", "ocr_device": pipeline.reader.device,
            "sample_fps": options.fps,
        }
        (stage / "report.json").write_text(_json(report) + "\n", encoding="utf-8")
        stage.rename(out)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Image, video, directory or JSONL manifest")
    parser.add_argument("--out", type=Path, required=True, help="New local dataset directory")
    parser.add_argument("--category", choices=("auto", *CATEGORIES), default="auto")
    parser.add_argument("--events", type=Path, help="JSONL labels for a single input file")
    parser.add_argument("--instruction", default="", help="Task when the source supplies none")
    parser.add_argument("--decisions", type=Path, help="Review decisions bound to generated candidate IDs")
    parser.add_argument("--device", default="auto", help="Change masks and optional OCR: auto, cpu, cuda or cuda:N")
    parser.add_argument("--ocr", choices=("auto", "off", "rapidocr"), default="auto")
    parser.add_argument("--fps", type=float, default=5., help="Unlabelled video samples per second")
    try:
        result = run(Options(**vars(parser.parse_args(argv))))
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))
    print(_json(result))
    return 0
