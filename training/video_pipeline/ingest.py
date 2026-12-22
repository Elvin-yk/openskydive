"""Stage 1 (CPU): validate raw video, hash it, attach provenance, write source.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .config import PipelineConfig, PipelineError
from .dataset import slugify
from .video_io import probe_video, sha256_file

SUPPORTED_DOMAINS = {"drawing", "vector_annotation", "vector", "vector-shapes", "annotation"}


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger is not None:
        logger(message)


def ingest_source(
    cfg: PipelineConfig,
    out_dir: Path,
    *,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if cfg.domain not in SUPPORTED_DOMAINS:
        raise PipelineError(
            f"domain '{cfg.domain}' has no adapter yet (supported: {sorted(SUPPORTED_DOMAINS)}); "
            "the drawing/artist screencast adapter is the pilot implementation"
        )
    video = Path(cfg.video)
    info = probe_video(video)
    sha = sha256_file(video)
    provenance: dict[str, Any] = {}
    if cfg.provenance:
        prov_path = Path(cfg.provenance)
        if not prov_path.is_file():
            raise PipelineError(f"provenance sidecar not found: {prov_path}")
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
        if not isinstance(provenance, dict):
            raise PipelineError("provenance sidecar must be a JSON object")

    # Quality gates before spending GPU/CPU work.
    if info["width"] < 320 or info["height"] < 180:
        raise PipelineError(f"video too small: {info['width']}x{info['height']}")
    if info["duration_s"] < 1.0:
        raise PipelineError(f"video too short: {info['duration_s']}s")
    if info["fps"] <= 0:
        raise PipelineError("video has no usable fps")

    source_id = str(provenance.get("id") or slugify(video.stem))
    source = {
        "id": source_id,
        "video": str(video.resolve()),
        "sha256": sha,
        "probe": info,
        "provenance": provenance,
        "gates": {
            "min_width": 320,
            "min_duration_s": 1.0,
            "passed": True,
        },
    }
    (out_dir / "source.json").write_text(json.dumps(source, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(logger, f"  [ingest] {video.name}: {info['width']}x{info['height']}@{info['fps']:.2f}fps "
                 f"{info['duration_s']:.1f}s sha256={sha[:12]} id={source_id}")
    if provenance:
        _log(logger, f"  [ingest] provenance: {provenance.get('title', '')!r} / "
                     f"license={provenance.get('license') or provenance.get('license_url')}")
    return source
