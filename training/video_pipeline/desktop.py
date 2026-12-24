"""One offline entry point for screenshots, screen recordings and desktop labels."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import cv2
from PIL import Image

from openskydive.protocol.actions_v3 import TERMINAL_ACTION_TYPES
from training.check_eval_isolation import task_hashes
from training.v2_labels import has_negative_outcome, has_review_blocker
from . import CATEGORIES
from .config import PipelineConfig
from .desktop_labels import MissingCoordinateSpace, build_sample, normalize_label
from .desktop_media import Frame, Item, digest, local_image, publish, read, records, sources
from .desktop_vision import (
    ChangeMask, TextReader, classify, ground, hint, propose_change,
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
    label_space: str | None = None
    review_missed: int = 0
    describe: str | None = None
    vlm_model: Path | None = None
    include_typed_text: bool = False


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _identifier(key: dict) -> str:
    return "desktop-" + hashlib.sha256(_json(key).encode()).hexdigest()[:32]


def _save(frame: Frame, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame.rgb).save(path, compress_level=2)


@contextmanager
def _image_writer():
    """Overlap PNG compression with decoding. Drain failures before publication."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {}

        def enqueue(frame, path):
            if path in pending or path.exists():
                return
            # Bound resident full-resolution frames, even on slow storage.
            if len(pending) == 4:
                pending.pop(next(iter(pending))).result()
            pending[path] = pool.submit(_save, frame, path)

        yield enqueue
        for future in pending.values():
            future.result()


def _decisions(path: Path | None) -> dict:
    result = {}
    if path:
        for row in records(path):
            key, choice = row.get("id"), row.get("decision")
            if not isinstance(key, str) or key in result or choice not in ("approve", "correct", "reject"):
                raise ValueError("invalid or duplicate decision")
            if choice != "reject" and (has_review_blocker(row) or has_negative_outcome(row)):
                raise ValueError("contradictory decision")
            if (choice == "correct") != ("action" in row or "box_coordinates" in row):
                raise ValueError("only a correction supplies a replacement action")
            result[key] = row
    return result


class Pipeline:
    def __init__(self, options: Options, directory: Path, streams: dict, save=_save):
        self.options = options
        self.directory = directory
        self.streams = streams
        self.save = save
        self.reader = TextReader(options.ocr, options.device)
        self.ocr_cache = {}
        self.review_decisions = {}
        self.mask = None
        self.decisions = _decisions(options.decisions)
        self.stats = {key: Counter() for key in (
            "counts", "categories", "operators", "skipped_windows", "rejections", "actions",
            "train_by_category", "review_by_category", "category_source", "review_actions",
        )}
        self.last = None
        self.header = None
        self.seen = set()
        self.unresolved = set()

    def emit(self, name: str, record: dict) -> None:
        self.streams[name].write(_json(record) + "\n")
        self.stats["counts"][name] += 1
        if name in ("train", "review"):
            self.stats[name + "_by_category"][record["category"]] += 1
        if name == "review":
            action = record["action"]
            self.stats["review_actions"][action["type"] if action else "needs_label"] += 1

    def reject(self, item: Item, reason: str) -> None:
        self.stats["rejections"][reason] += 1
        self.emit("rejections", {"source_sha256": item.source, "step": item.step, "reason": reason})
        self.last = None

    def scene(self, item: Item, name: str, task: str = "") -> tuple[str, str, list]:
        label = item.label or {}
        rgb = item.frame.rgb
        requested = self.options.category if self.options.category != "auto" else label.get("category", "auto")
        words = []
        if item.unlabelled and item.kind in ("image", "sequence") and self.options.ocr != "off":
            # Repeated screenshots may have different instructions. Reuse only the
            # exact pixels' OCR, never the chosen point, scene or review decision.
            key = item.frame.filename
            if key not in self.ocr_cache:
                if len(self.ocr_cache) >= 32:
                    self.ocr_cache.pop(next(iter(self.ocr_cache)))
                self.ocr_cache[key] = self.reader(rgb)
            words = self.ocr_cache[key]
        if requested != "auto":
            return requested, "explicit", words
        app = label.get("application") or label.get("platform", "")
        if category := hint(app):
            return category, "application", words
        if item.kind == "video":
            top = rgb[:max(1, rgb.shape[0] // 6)]
            signature = cv2.resize(top, (128, 16), interpolation=cv2.INTER_AREA)
            if self.header is not None:
                delta = cv2.absdiff(self.header[0], signature)
                # A short title can change while most of the toolbar stays put.
                if delta.mean() < 3 and (delta > 24).mean() < .01:
                    if self.header[2] == task:
                        return (*self.header[1], [])
                    return (*classify(rgb, self.header[3], name, app, task), [])
            words = self.reader(top)
        category, reason = classify(rgb, words, name, app, task)
        if item.kind == "video":
            self.header = signature, (category, reason), task, words
        return category, reason, words

    def process(self, item: Item, cfg: PipelineConfig, name: str) -> None:
        label = item.label or {}
        if item.error == "prebuilt_chunk":
            self.stats["counts"]["skipped_prebuilt_chunks"] += 1
            return
        if item.error:
            return self.reject(item, item.error)
        if has_review_blocker(label) or label.get("split", "train") != "train":
            return self.reject(item, "source_excluded")
        if has_negative_outcome(label):
            return self.reject(item, "negative_outcome")
        if item.kind == "video" and not item.unlabelled:
            step = label.get("step", item.step)
            if type(step) is not int or step < 0:
                return self.reject(item, "invalid_episode")
            item.step = step
        if item.kind in ("video", "sequence") and any(
            type(label[k]) not in (str, int) or not str(label[k]).strip()
            for k in ("task_id", "episode_id") if k in label
        ):
            return self.reject(item, "invalid_episode")
        task = label.get("instruction", label.get("task", self.options.instruction))
        if not all(isinstance(v, str) for v in (task, label.get("application", ""), label.get("platform", ""))):
            return self.reject(item, "invalid_metadata")
        task = task.strip()
        obs = item.frame
        h, w = obs.rgb.shape[:2]
        category, route, words = self.scene(item, name, task)
        if category not in CATEGORIES:
            return self.reject(item, "invalid_category")
        self.stats["categories"][category] += 1
        self.stats["category_source"][route] += 1
        meta = {"source_sha256": item.source, "media_kind": item.kind, "category_source": route}
        if label.get("application") and label["application"] != label.get("platform"):
            meta["application_id"] = _identifier({"app": label["application"].strip().casefold()})
        if keys := task_hashes(label):
            meta["source_task_hashes"] = sorted(keys)
        if item.kind == "video" and ("episode_id" in label or "task_id" in label):
            # Keep one recording in one split, even when it contains several independent tasks.
            meta["source_task"] = _identifier({"source": item.source, "episode_id": label.get("episode_id"),
                                               "task_id": label.get("task_id")})
        elif "task_id" in label and "episode_id" in label:
            meta["source_task"] = _identifier({"source": item.source, "task_id": label["task_id"]})
        if item.kind == "sequence":
            group = label.get("episode_id", label.get("task_id"))
            meta["source_episode"] = _identifier({"source": item.source, "group": group})
        if item.kind == "video":
            meta.update(source_video=item.source, obs_timestamp_s=obs.seconds, obs_frame_index=obs.index)
        if not item.unlabelled:
            try:
                action = normalize_label(label, w, h, label_space=self.options.label_space)
            except MissingCoordinateSpace:
                return self.reject(item, "missing_coord_space")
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
                frames = (obs, *item.future)
                mask = self.mask(*(f.rgb for f in frames), reuse=True)
                proposal = propose_change(frames, mask, category, cfg)
                if proposal.action is None:
                    if (not proposal.can_request_label or len(self.unresolved) >= self.options.review_missed
                            or obs.filename in self.unresolved):
                        self.stats["skipped_windows"][proposal.operator] += 1
                        self.emit("skipped", {"source_sha256": item.source, "category": category,
                                              "obs_timestamp_s": obs.seconds, "timestamp_s": item.future[0].seconds,
                                              "reason": proposal.operator})
                        return
                    self.unresolved.add(obs.filename)
                    self.stats["counts"]["unresolved_windows"] += 1
                    meta["timestamp_source"] = "visual_window"
                meta["timestamp_s"] = item.future[0].seconds
            else:
                proposal = ground(obs.rgb, words, task)
            operator = proposal.operator
            task = task or proposal.task
            action = proposal.action
            if action and action["type"] in ("click", "right_click", "double_click", "move"):
                action = normalize_label({"action": action, "coord_space": "pixel"}, w, h)
            if proposal.box:
                meta["evidence_xywh"] = list(proposal.box)
        self.stats["operators"][operator] += 1
        meta["operator"] = operator
        filename = obs.filename
        review = item.unlabelled or item.kind == "trajectory" or not task
        image = ("review/" if review else "images/") + filename
        key = {"image": image, "screen_size": [w, h], "instruction": task, "step": item.step,
               "platform": label.get("platform", "unknown"),
               "category": category, "action": action, "coord_space": "norm1000", "meta": meta}
        if review:
            key["verification_images"] = ["review/" + f.filename for f in item.future]
            key["verification_timestamps_s"] = [f.seconds for f in item.future]
        self.finish(item, key, review)

    def resume(self, path: Path) -> None:
        """Export decided rows without rerunning OCR, decoding a video or inferring actions."""
        for key in records(path):
            rid = key.pop("id", None)
            if (key.pop("pending_review", None) is not True or has_review_blocker(key)
                    or has_negative_outcome(key) or rid != _identifier(key)):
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
                if name != "review/" + frame.filename or list(frame.rgb.shape[1::-1]) != key["screen_size"]:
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
                self.save(item.frame, self.directory / image)
                for frame, path in zip(item.future, key["verification_images"]):
                    self.save(frame, self.directory / path)
                self.emit("review", {**key, "id": rid, "pending_review": True})
                self.last = None
                return
            # Count decisions separately from the samples that survive validation.
            outcome = "added_label" if action is None and decision["decision"] == "correct" else decision["decision"]
            self.review_decisions.setdefault(meta["operator"], Counter())[outcome] += 1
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
            if category != key["category"]:
                meta["category_source"] = "manual_review"
            image = "images/" + Path(image).name
        meta["action_source"] = "manual_review" if review else "supplied_label"
        meta["history_ids"] = []
        task_id = meta.get("source_task", episode)
        if item.kind == "video":
            task_id = _identifier({"episode": task_id, "task": task})
        prev, history = None, []
        if item.kind == "image":
            episode = task_id = rid
        elif (self.last and self.last["episode_id"] == episode and self.last["step"] + 1 == item.step
              and self.last["target"]["action"]["type"] not in TERMINAL_ACTION_TYPES
              and self.last["task_id"] == task_id and self.last["task"] == task
              and self.last["screen_size"] == [w, h]):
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
        row["task_id"] = task_id
        self.seen.add(identity)
        self.save(item.frame, self.directory / image)
        self.emit("train", row)
        self.stats["actions"][action["type"]] += 1
        self.last = row


def run(options: Options) -> dict:
    """Publish only a complete directory. A failed run or stale review leaves no training set."""
    src, out = options.input.resolve(), options.out.resolve()
    if not math.isfinite(options.fps) or not 0 < options.fps <= 60:
        raise ValueError("fps must be in (0, 60]")
    if type(options.review_missed) is not int or options.review_missed < 0:
        raise ValueError("review-missed must be a non-negative integer")
    if options.describe not in (None, "zh", "en"):
        raise ValueError("description language must be zh or en")
    if not options.describe and (options.vlm_model is not None or options.include_typed_text):
        raise ValueError("--vlm-model and --include-typed-text require --describe")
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
            pipeline = Pipeline(options, stage, streams, save=stack.enter_context(_image_writer()))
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
                pipeline.unresolved.clear()
                cfg = PipelineConfig(video=path, out_dir=stage)
                name = path.stem if src.is_file() else str(path.relative_to(src).with_suffix(""))
                for item in read(path, source, options.events, options.fps):
                    pipeline.process(item, cfg, name)
            if pipeline.decisions:
                raise ValueError("unknown or stale review ID, rerun with the original inputs and options")
        if options.describe:
            from .descriptions import describe
            pipeline.stats["descriptions"] = describe(
                stage, options.describe, model=options.vlm_model, device=options.device,
                include_typed_text=options.include_typed_text,
            )
        if pipeline.stats["counts"]["review"]:
            template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
            # OCR and instructions are untrusted data, including literal HTML.
            reviews = list(records(stage / "review.jsonl"))
            if options.describe:
                hints = {r["id"]: r for r in records(stage / "descriptions.jsonl") if r["split"] == "review"}
                for row in reviews:
                    note = hints[row["id"]]
                    row.update(description=note["description"], description_source=note["description_source"])
            data = _json(reviews).replace("<", "\\u003c")
            (stage / "review.html").write_text(template.replace("__ROWS__", data), encoding="utf-8")
        report = {
            **pipeline.stats, "review_decisions": pipeline.review_decisions,
            "change_device": pipeline.mask.device if pipeline.mask else "unused",
            "ocr": "rapidocr" if pipeline.reader.engine else "off", "ocr_device": pipeline.reader.device,
            "sample_fps": options.fps,
        }
        (stage / "report.json").write_text(_json(report) + "\n", encoding="utf-8")
        publish(stage, out)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Image, video, directory or JSONL manifest")
    parser.add_argument("--out", type=Path, required=True, help="New local dataset directory")
    parser.add_argument("--category", choices=("auto", *CATEGORIES), default="auto")
    parser.add_argument("--events", type=Path, help="JSONL labels for a single input file")
    parser.add_argument("--label-space", choices=("pixel", "norm1000"),
                        help="Declare units for supplied actions. Conflicting row units are rejected.")
    parser.add_argument("--instruction", default="", help="Task when the source supplies none")
    parser.add_argument("--decisions", type=Path, help="Review decisions bound to generated candidate IDs")
    parser.add_argument("--device", default="auto", help="Change masks and optional OCR: auto, cpu, cuda or cuda:N")
    parser.add_argument("--ocr", choices=("auto", "off", "rapidocr"), default="auto")
    parser.add_argument("--fps", type=float, default=5., help="Unlabelled video samples per second")
    parser.add_argument("--review-missed", type=int, default=0, metavar="N",
                        help="Keep up to N additional unresolved UI changes per video for manual labels")
    parser.add_argument("--describe", choices=("zh", "en"), help="Write private action descriptions in this language")
    parser.add_argument("--vlm-model", type=Path, help="Local Qwen2.5-VL or Qwen3-VL directory for --describe")
    parser.add_argument("--include-typed-text", action="store_true",
                        help="Include short literal input in descriptions. Use only with redacted data.")
    try:
        result = run(Options(**vars(parser.parse_args(argv))))
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))
    print(_json(result))
    return 0
