"""Fail-closed train/eval isolation checker for JSON / JSONL dataset builds.

Checks exact sample-level overlap on four dimensions:

1. image SHA-256 (actual bytes or identical decoded RGB and size) across
   all image fields (``image``, ``image_path``, ``prev_image``,
   ``prev_image_path``, ``meta.obs_images``, ``meta.intermediate_sha256`` and multi-frame
   ``images`` lists of strings or dicts with ``path`` / ``image`` /
   ``image_path`` / ``file``)
2. record ``id``
3. base task id (strip trailing ``-sN`` / ``-chunkN`` suffixes)
4. normalized task text (``task`` / ``instruction`` / ``prompt``; strip
   everything from ``\\nPrevious actions`` onward)

Relative image paths are resolved against explicit roots (``--root``,
``--image-root``, ``--eval-image-root``), then the source dataset file's
directory and its ancestors, then the current working directory.  The first
existing file wins.  Any row whose image cannot be resolved or read, or which
has no image reference at all, is recorded as a missing image and makes the
audit fail closed (``ok=False``).

Usage::

    python training/check_eval_isolation.py \
        --train data/v6_real/train_structured.clean.jsonl \
        --eval ombench/videocua120.jsonl \
        --root data/v6_real --root ombench

Dataset files may be JSONL or JSON arrays (auto-detected).  Exit code is 1
when any blocking overlap exists or any train/eval image is missing.  Use
``--ignore-task-text`` when identical instruction templates across distinct
images (e.g. grounding templates) should be reported but not fail the check.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

_SUFFIX_RE = re.compile(r"(?:-chunk\d+|-s\d+|-[cl]\d{4,})+$", re.I)
_IMAGE_REF_KEYS = ("image", "image_path", "prev_image", "prev_image_path")
_IMAGE_ENTRY_KEYS = ("path", "image", "image_path", "file")
_ANCESTOR_LEVELS = 3


def normalize_task_text(value: Any) -> str:
    """Normalize task/instruction text for leak comparison."""
    text = str(value or "").strip()
    marker = "\nPrevious actions"
    if marker in text:
        text = text.split(marker, 1)[0]
    return " ".join(text.split())


def base_task_id(value: Any) -> str:
    """Strip single, sequence and low-level ink suffixes from a task id."""
    return _SUFFIX_RE.sub("", str(value or "").strip())


def file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def pixel_identity(path: Path | io.BytesIO) -> str | None:
    """Match the importer's display orientation and RGB conversion, including geometry."""
    try:
        with Image.open(path) as image:
            oriented = ImageOps.exif_transpose(image) if image.getexif().get(274, 1) != 1 else image
            rgb = oriented if oriented.mode == "RGB" else oriented.convert("RGB")
            return f"{rgb.width}x{rgb.height}:" + hashlib.sha256(rgb.tobytes()).hexdigest()
    except UnidentifiedImageError:
        # The byte-level checker also supports opaque assets. Keep their
        # original digests distinct and do not assign a shared pixel identity.
        return None


def image_identity(path: Path, cache: dict[str, str | None]) -> tuple[str, str | None]:
    """Bind the pixel hash to the same bytes we checked, across paths and stages."""
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest not in cache:
        cache[digest] = pixel_identity(io.BytesIO(data))
    return digest, cache[digest]


def _row_task_text(row: Mapping[str, Any]) -> str:
    for key in ("task", "instruction", "prompt"):
        if row.get(key):
            return normalize_task_text(row.get(key))
    return ""


def _image_refs_from_value(value: Any) -> list[str]:
    """Extract one or more image path strings from a nested field value."""
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        text = os.fspath(value).strip()
        return [text] if text else []
    if isinstance(value, Mapping):
        for key in _IMAGE_ENTRY_KEYS:
            candidate = value.get(key)
            if isinstance(candidate, (str, os.PathLike)):
                text = os.fspath(candidate).strip()
                if text:
                    return [text]
        return []
    if isinstance(value, (list, tuple)):
        refs: list[str] = []
        for item in value:
            refs.extend(_image_refs_from_value(item))
        return refs
    return []


def row_dependency_ids(row: Mapping[str, Any]) -> set[str]:
    """Original actions referenced by a chunk or its input history."""
    meta = row.get("meta")
    if not isinstance(meta, Mapping):
        return set()
    ids = {str(meta["source_single_id"])} if meta.get("source_single_id") else set()
    for key in ("source_single_ids", "member_single_ids", "history_ids"):
        if isinstance(meta.get(key), list):
            ids.update(str(value) for value in meta[key] if value)
    return ids


def _base_ids(row: Mapping[str, Any]) -> set[str]:
    ids = row_dependency_ids(row)
    for field in ("id", "task_id", "source_id"):
        if row.get(field) is not None:
            ids.add(str(row[field]))
    return {base_task_id(value) for value in ids if value}


def source_task_hashes(row: Mapping[str, Any]) -> set[str]:
    """Read the source keys retained by importers when a sample ID changes."""
    meta = row.get("meta")
    values = meta.get("source_task_hashes") if isinstance(meta, Mapping) else None
    if not isinstance(values, list):
        return set()
    return {v for v in values if isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)}


def task_hashes(row: Mapping[str, Any], *, base_ids: set[str] | None = None) -> set[str]:
    """Compare source task identities even after an importer replaces the IDs."""
    if base_ids is None:
        base_ids = _base_ids(row)
    values = {hashlib.sha256(value.encode()).hexdigest() for value in base_ids if value}
    return values | source_task_hashes(row)


def intermediate_refs(row: Mapping[str, Any]) -> list[str]:
    """Locate coordinator-only observations using the ordered digests of a triple."""
    meta = row.get("meta")
    hashes = meta.get("intermediate_sha256") if isinstance(meta, Mapping) else None
    if not (isinstance(hashes, list) and len(hashes) == 2
            and all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in hashes)):
        return []
    return [f"chunk-evidence/{v}" for v in hashes]


def row_image_refs(row: Mapping[str, Any]) -> list[str]:
    """Return all unique image references in a row, preserving field order."""
    refs: list[str] = []
    for key in (*_IMAGE_REF_KEYS, "images"):
        refs.extend(_image_refs_from_value(row.get(key)))
    meta = row.get("meta")
    if isinstance(meta, Mapping):
        refs.extend(_image_refs_from_value(meta.get("obs_images")))
        refs.extend(intermediate_refs(row))
    deduped: list[str] = []
    seen: set[str] = set()
    for ref in refs:
        if ref not in seen:
            seen.add(ref)
            deduped.append(ref)
    return deduped


def candidate_image_paths(
    reference: str | os.PathLike[str],
    *,
    roots: Iterable[str | os.PathLike[str] | None] = (),
    source_file: str | os.PathLike[str] | None = None,
) -> list[Path]:
    """Build candidate paths for ``reference`` in documented search order."""
    ref_path = Path(os.fspath(reference))
    if ref_path.is_absolute():
        return [ref_path]

    bases: list[Path] = []
    seen: set[str] = set()

    def add_base(base: str | os.PathLike[str] | None) -> None:
        if base is None:
            return
        path = Path(os.fspath(base))
        key = str(path)
        if key not in seen:
            seen.add(key)
            bases.append(path)

    for root in roots or ():
        add_base(root)
    if source_file is not None:
        source_path = Path(os.fspath(source_file))
        try:
            source_path = source_path.resolve()
        except OSError:
            pass
        directory = source_path.parent
        for _ in range(_ANCESTOR_LEVELS):
            add_base(directory)
            if directory.parent == directory:
                break
            directory = directory.parent
    add_base(Path.cwd())
    return [base / ref_path for base in bases]


def resolve_image_path(
    reference: str | os.PathLike[str],
    *,
    roots: Iterable[str | os.PathLike[str] | None] = (),
    source_file: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Resolve one image reference to the first existing file, or ``None``."""
    try:
        candidates = candidate_image_paths(
            reference,
            roots=roots,
            source_file=source_file,
        )
    except (OSError, ValueError):
        return None
    for candidate in candidates:
        try:
            if candidate.is_file():
                try:
                    return candidate.resolve()
                except OSError:
                    return candidate
        except OSError:
            continue
    return None


def resolve_row_images(
    row: Mapping[str, Any],
    *,
    roots: Iterable[str | os.PathLike[str] | None] = (),
    source_file: str | os.PathLike[str] | None = None,
) -> list[Path]:
    """Resolve every image reference in a row.

    Unresolved references are returned as their original relative paths so the
    manifest can report them as missing and fail closed.
    """
    effective_source = source_file if source_file is not None else row.get("_source_file")
    resolved: list[Path] = []
    for ref in row_image_refs(row):
        path = resolve_image_path(ref, roots=roots, source_file=effective_source)
        if path is not None:
            resolved.append(path)
            continue
        try:
            candidates = candidate_image_paths(
                ref, roots=roots, source_file=effective_source
            )
            resolved.append(candidates[0] if candidates else Path(ref))
        except (OSError, ValueError):
            try:
                resolved.append(Path(ref))
            except (OSError, ValueError):
                resolved.append(Path("<invalid image path>"))
    return resolved


def _normalize_resolver_result(result: Any) -> list[Path | None]:
    """Normalize a single/multi image resolver return value to paths/None."""
    if result is None:
        return []
    if isinstance(result, (str, os.PathLike)):
        return [Path(os.fspath(result))]
    if isinstance(result, Mapping):
        return [Path(ref) for ref in _image_refs_from_value(result)]
    try:
        iterator = iter(result)
    except TypeError:
        return []
    entries: list[Path | None] = []
    for item in iterator:
        if item is None:
            entries.append(None)
        elif isinstance(item, (str, os.PathLike)):
            entries.append(Path(os.fspath(item)))
        elif isinstance(item, Mapping):
            refs = _image_refs_from_value(item)
            if refs:
                entries.extend(Path(ref) for ref in refs)
            else:
                entries.append(None)
        else:
            entries.append(None)
    return entries


def _missing_row_marker(index: int, rid: str) -> str:
    suffix = f" (id={rid})" if rid else ""
    return f"row {index}: no image reference{suffix}"


def _iter_row_features(
    rows: Iterable[Mapping[str, Any]],
    *,
    resolve_image: Callable[[Mapping[str, Any]], Any] | None = None,
    resolve_images: Callable[[Mapping[str, Any]], Any] | None = None,
    digest_cache: dict[str, tuple[str | None, str | None]] | None = None,
    pixel_cache: dict[str, str | None] | None = None,
) -> Iterable[dict[str, Any]]:
    cache = digest_cache if digest_cache is not None else {}
    decoded = pixel_cache if pixel_cache is not None else {}
    for index, row in enumerate(rows):
        rid_raw = row.get("id")
        rid = str(rid_raw) if rid_raw is not None else ""
        base_ids = _base_ids(row)
        text = _row_task_text(row)

        raw_refs = row_image_refs(row)
        intermediate = set(intermediate_refs(row))
        if resolve_images is not None:
            result = resolve_images(row)
        elif resolve_image is not None:
            result = resolve_image(row)
        else:
            result = resolve_row_images(row)

        result_is_none = result is None
        entries = _normalize_resolver_result(result)
        digests: list[str] = []
        pixels: list[str] = []
        missing: list[str] = []
        image_references = 0

        if result_is_none and raw_refs:
            # A resolver that declines a row with image fields must not make
            # the missing image disappear silently.
            missing.extend(raw_refs)
            image_references += len(raw_refs)
        elif not entries:
            if raw_refs:
                missing.extend(raw_refs)
                image_references += len(raw_refs)
            else:
                missing.append(_missing_row_marker(index, rid))
        else:
            for entry_index, entry in enumerate(entries):
                image_references += 1
                if entry is None:
                    if entry_index < len(raw_refs):
                        missing.append(raw_refs[entry_index])
                    else:
                        missing.append(_missing_row_marker(index, rid))
                    continue
                try:
                    key = str(entry)
                except (OSError, ValueError):
                    missing.append("<invalid image path>")
                    continue
                if key not in cache:
                    try:
                        cache[key] = image_identity(entry, decoded)
                    except (OSError, ValueError, Image.DecompressionBombError):
                        cache[key] = None, None
                digest, pixel_key = cache[key]
                if digest is None:
                    missing.append(key)
                else:
                    if entry_index < len(raw_refs) and raw_refs[entry_index] in intermediate:
                        if digest == Path(raw_refs[entry_index]).name:
                            intermediate.remove(raw_refs[entry_index])
                    digests.append(digest)
                    if pixel_key:
                        pixels.append(pixel_key)

        meta = row.get("meta")
        if isinstance(meta, Mapping) and "intermediate_sha256" in meta:
            if intermediate or not intermediate_refs(row):
                missing.append(f"invalid chunk evidence for {rid or index}")

        yield {
            "index": index,
            "id": rid,
            "base_ids": base_ids,
            "task_hashes": task_hashes(row, base_ids=base_ids),
            "text": text,
            "digests": digests,
            "pixels": pixels,
            "missing": missing,
            "image_references": image_references,
        }


def build_manifest(
    rows: Iterable[Mapping[str, Any]],
    *,
    resolve_image: Callable[[Mapping[str, Any]], Any] | None = None,
    resolve_images: Callable[[Mapping[str, Any]], Any] | None = None,
    _digest_cache: dict[str, tuple[str | None, str | None]] | None = None,
    _pixel_cache: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    images: set[str] = set()
    pixels: set[str] = set()
    ids: set[str] = set()
    base_ids: set[str] = set()
    task_keys: set[str] = set()
    texts: set[str] = set()
    missing: list[str] = []
    missing_references = 0
    image_references = 0
    hashed_instances = 0
    n_rows = 0
    for row_features in _iter_row_features(
        rows,
        resolve_image=resolve_image,
        resolve_images=resolve_images,
        digest_cache=_digest_cache,
        pixel_cache=_pixel_cache,
    ):
        n_rows += 1
        if row_features["id"]:
            ids.add(row_features["id"])
        base_ids.update(row_features["base_ids"])
        task_keys.update(row_features["task_hashes"])
        if row_features["text"]:
            texts.add(row_features["text"])
        images.update(row_features["digests"])
        pixels.update(row_features["pixels"])
        hashed_instances += len(row_features["digests"])
        missing.extend(row_features["missing"])
        missing_references += len(row_features["missing"])
        image_references += row_features["image_references"]
    missing_unique = sorted(set(missing))
    return {
        "images": images,
        "pixels": pixels,
        "ids": ids,
        "base_ids": base_ids,
        "task_hashes": task_keys,
        "texts": texts,
        "missing_images": missing_unique,
        "missing_image_references": missing_references,
        "counts": {
            "rows": n_rows,
            "image_references": image_references,
            "images_hashed": len(images),
            "hashed_image_instances": hashed_instances,
            "missing_images": len(missing_unique),
            "missing_image_references": missing_references,
        },
        "n_rows": n_rows,
    }


def audit_isolation(
    train_rows: Iterable[Mapping[str, Any]],
    eval_rows: Iterable[Mapping[str, Any]],
    *,
    resolve_image: Callable[[Mapping[str, Any]], Any] | None = None,
    resolve_eval_image: Callable[[Mapping[str, Any]], Any] | None = None,
    resolve_images: Callable[[Mapping[str, Any]], Any] | None = None,
    resolve_eval_images: Callable[[Mapping[str, Any]], Any] | None = None,
    ignore_task_text: bool = False,
    _pixel_cache: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Return overlap counts and offending ids; ``ok`` requires zero leaks.

    ``ok`` is False when eval is empty, any train or eval image is missing/unreadable,
    any row has no image reference, or any blocking overlap exists.  Task-text
    overlaps are blocking unless ``ignore_task_text=True``; they are still
    counted and reported in ``overlap_counts`` / ``overlap_ids``.
    """
    train_list = list(train_rows)
    eval_list = list(eval_rows)
    digest_cache: dict[str, tuple[str | None, str | None]] = {}
    pixel_cache = _pixel_cache if _pixel_cache is not None else {}

    eval_image_resolver = (
        resolve_eval_image if resolve_eval_image is not None else resolve_image
    )
    eval_manifest = build_manifest(
        eval_list,
        resolve_image=eval_image_resolver,
        resolve_images=resolve_eval_images,
        _digest_cache=digest_cache,
        _pixel_cache=pixel_cache,
    )

    counts = {"image": 0, "id": 0, "base_task_id": 0, "task_text": 0}
    offending: dict[str, list[str]] = {key: [] for key in counts}

    train_ids: set[str] = set()
    train_base_ids: set[str] = set()
    train_texts: set[str] = set()
    train_images: set[str] = set()
    train_missing: list[str] = []
    train_missing_references = 0
    train_image_references = 0
    train_hashed_instances = 0

    for row_features in _iter_row_features(
        train_list,
        resolve_image=resolve_image,
        resolve_images=resolve_images,
        digest_cache=digest_cache,
        pixel_cache=pixel_cache,
    ):
        rid = row_features["id"]
        row_label = rid or f"row {row_features['index']}"
        if rid:
            train_ids.add(rid)
        train_base_ids.update(row_features["base_ids"])
        if row_features["text"]:
            train_texts.add(row_features["text"])
        train_images.update(row_features["digests"])
        train_hashed_instances += len(row_features["digests"])
        train_missing.extend(row_features["missing"])
        train_missing_references += len(row_features["missing"])
        train_image_references += row_features["image_references"]

        if rid and rid in eval_manifest["ids"]:
            counts["id"] += 1
            offending["id"].append(rid)
        matching_base_ids = sorted(
            base_id
            for base_id in row_features["base_ids"]
            if base_id in eval_manifest["base_ids"]
        )
        if matching_base_ids or not eval_manifest["task_hashes"].isdisjoint(row_features["task_hashes"]):
            counts["base_task_id"] += 1
            offending["base_task_id"].append(rid or (matching_base_ids[0] if matching_base_ids else row_label))
        text = row_features["text"]
        if text and text in eval_manifest["texts"]:
            counts["task_text"] += 1
            offending["task_text"].append(row_label)
        if (
            not eval_manifest["images"].isdisjoint(row_features["digests"])
            or not eval_manifest["pixels"].isdisjoint(row_features["pixels"])
        ):
            counts["image"] += 1
            offending["image"].append(row_label)

    train_missing_unique = sorted(set(train_missing))
    eval_missing = eval_manifest["missing_images"]
    blocking_count_keys = (
        ("image", "id", "base_task_id")
        if ignore_task_text
        else ("image", "id", "base_task_id", "task_text")
    )
    has_blocking_overlap = any(counts[key] for key in blocking_count_keys)

    return {
        "ok": (
            bool(eval_list)
            and not train_missing_unique
            and not eval_missing
            and not has_blocking_overlap
        ),
        "ignore_task_text": ignore_task_text,
        "train_rows": len(train_list),
        "eval_rows": len(eval_list),
        "counts": {
            "train": {
                "rows": len(train_list),
                "image_references": train_image_references,
                "images_hashed": len(train_images),
                "hashed_image_instances": train_hashed_instances,
                "missing_images": len(train_missing_unique),
                "missing_image_references": train_missing_references,
            },
            "eval": {
                "rows": len(eval_list),
                "image_references": eval_manifest["counts"]["image_references"],
                "images_hashed": len(eval_manifest["images"]),
                "hashed_image_instances": eval_manifest["counts"][
                    "hashed_image_instances"
                ],
                "missing_images": len(eval_missing),
                "missing_image_references": eval_manifest[
                    "missing_image_references"
                ],
            },
        },
        "train_images_hashed": len(train_images),
        "eval_images_hashed": len(eval_manifest["images"]),
        "train_missing_images": train_missing_unique,
        "eval_missing_images": eval_missing,
        "train_missing_image_count": len(train_missing_unique),
        "eval_missing_image_count": len(eval_missing),
        "train_unique": {
            "images": len(train_images),
            "ids": len(train_ids),
            "base_task_ids": len(train_base_ids),
            "task_texts": len(train_texts),
        },
        "eval_unique": {
            "images": len(eval_manifest["images"]),
            "ids": len(eval_manifest["ids"]),
            "base_task_ids": len(eval_manifest["base_ids"]),
            "task_texts": len(eval_manifest["texts"]),
        },
        "overlap_counts": counts,
        "overlap_ids": {key: values[:50] for key, values in offending.items()},
    }


def _coerce_rows(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, list):
        raise ValueError("dataset JSON root must be an array")
    return [dict(item) for item in data if isinstance(item, Mapping)]


def load_dataset(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Load a dataset file, auto-detecting a JSON array or JSONL records."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if not stripped:
        return []

    if file_path.suffix.lower() == ".json" or stripped.startswith("["):
        data: Any
        parsed = True
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            parsed = False
        if parsed:
            if isinstance(data, list):
                return _coerce_rows(data)
            if isinstance(data, Mapping):
                for key in ("data", "rows", "records", "samples", "items"):
                    if isinstance(data.get(key), list):
                        return _coerce_rows(data[key])
                raise ValueError(f"JSON dataset is not an array: {file_path}")
            raise ValueError(f"unsupported JSON dataset root: {file_path}")

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if isinstance(item, Mapping):
            rows.append(dict(item))
        elif isinstance(item, list):
            rows.extend(
                dict(entry) for entry in item if isinstance(entry, Mapping)
            )
        else:
            raise ValueError(
                f"{file_path}:{line_number}: expected JSON object per line"
            )
    return rows


def _load_rows_for_cli(path: Path) -> list[dict[str, Any]]:
    rows = load_dataset(path)
    source = str(path.resolve())
    for row in rows:
        row["_source_file"] = source
    return rows


def _make_resolver(
    roots: list[Path],
) -> Callable[[Mapping[str, Any]], list[Path]]:
    def resolve(row: Mapping[str, Any]) -> list[Path]:
        return resolve_row_images(row, roots=roots)

    return resolve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        action="append",
        required=True,
        help="Training dataset JSON/JSONL (repeatable)",
    )
    parser.add_argument(
        "--eval",
        action="append",
        required=True,
        help="Evaluation dataset JSON/JSONL (repeatable)",
    )
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        help="Additional image root searched for train and eval paths (repeatable)",
    )
    parser.add_argument(
        "--image-root",
        action="append",
        default=None,
        help="Image root for train paths (repeatable; also used for eval unless "
        "--eval-image-root is given)",
    )
    parser.add_argument(
        "--eval-image-root",
        action="append",
        default=None,
        help="Image root for eval paths (repeatable; defaults to --image-root)",
    )
    parser.add_argument(
        "--ignore-task-text",
        action="store_true",
        help="Report task-text overlaps without failing on them (image/id/base "
        "overlaps and missing images still fail)",
    )
    parser.add_argument("--report", default="", help="Optional JSON report output path")
    args = parser.parse_args(argv)

    general_roots = [Path(root) for root in args.root]
    train_specific_roots = [Path(root) for root in (args.image_root or [])]
    eval_specific_roots = [Path(root) for root in (args.eval_image_root or [])]
    train_roots = [*train_specific_roots, *general_roots]
    eval_roots = [*eval_specific_roots, *train_specific_roots, *general_roots]

    try:
        eval_rows: list[dict[str, Any]] = []
        for path_text in args.eval:
            eval_rows.extend(_load_rows_for_cli(Path(path_text)))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR loading eval data: {exc}", file=sys.stderr)
        return 1

    train_resolver = _make_resolver(train_roots)
    eval_resolver = _make_resolver(eval_roots)

    reports: dict[str, Any] = {}
    ok = True
    for path_text in args.train:
        try:
            rows = _load_rows_for_cli(Path(path_text))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"ERROR loading train data {path_text}: {exc}", file=sys.stderr)
            return 1
        report = audit_isolation(
            rows,
            eval_rows,
            resolve_image=train_resolver,
            resolve_eval_image=eval_resolver,
            ignore_task_text=args.ignore_task_text,
        )
        reports[path_text] = report
        ok = ok and report["ok"]
        train_counts = report["counts"]["train"]
        eval_counts = report["counts"]["eval"]
        status = "OK" if report["ok"] else "FAIL"
        print(
            f"{status} {path_text}: "
            f"train_rows={report['train_rows']} "
            f"train_images_hashed={train_counts['images_hashed']} "
            f"train_missing={train_counts['missing_images']} "
            f"eval_rows={report['eval_rows']} "
            f"eval_images_hashed={eval_counts['images_hashed']} "
            f"eval_missing={eval_counts['missing_images']} "
            f"overlaps={report['overlap_counts']}"
        )
        if report["train_missing_images"]:
            print(
                f"  missing train images ({len(report['train_missing_images'])}): "
                f"{report['train_missing_images'][:5]}",
                file=sys.stderr,
            )
        if report["eval_missing_images"]:
            print(
                f"  missing eval images ({len(report['eval_missing_images'])}): "
                f"{report['eval_missing_images'][:5]}",
                file=sys.stderr,
            )

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ok": ok,
            "ignore_task_text": args.ignore_task_text,
            "train_roots": [str(root) for root in train_roots],
            "eval_roots": [str(root) for root in eval_roots],
            "files": reports,
        }
        report_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
