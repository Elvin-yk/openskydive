"""Group recorded actions before review. Intermediate observations stay on the coordinator."""

from openskydive.protocol.actions_v3 import TERMINAL_ACTION_TYPES
from training.check_eval_isolation import source_task_hashes
from training.video_pipeline.config import PipelineConfig
from training.video_pipeline.temporal import can_chain
from .worker import require

FIELDS = {"chunk_kind", "member_single_ids", "source_single_ids", "source_single_id", "history_ids",
          "source_task_hashes", "steps", "timestamps_s", "obs_timestamps_s", "frame_indices"}


def _follows(group, row):
    prev = group[-1]
    a, b = prev["meta"], row["meta"]
    kind = a.get("media_kind")
    if kind not in ("sequence", "trajectory", "video") or not a.get("source_sha256"):
        return False
    if any(a.get(k) != b.get(k) for k in ("media_kind", "source_sha256", "action_source", "application_id")):
        return False
    if any(prev.get(k) != row.get(k) for k in (
        "episode_id", "task_id", "task", "domain", "category", "platform", "screen_size", "lang",
    )):
        return False
    if prev["target"]["action"]["type"] in TERMINAL_ACTION_TYPES:
        return False
    if (row["step"] != prev["step"] + 1 or row.get("prev_image") != prev["image"]
            or any(r["image"] == row["image"] or r["id"] == row["id"] for r in group)):
        return False
    if (b.get("history_ids") != [*a.get("history_ids", []), prev["id"]][-8:]
            or row.get("history") != [*prev.get("history", []), prev["compact_v2"]][-8:]):
        return False
    if kind == "video":
        return can_chain(PipelineConfig, prev, row, logged_events=True)
    return True


def groups(rows):
    """One response per input prefix. Never sort across a cut or drop a partial tail."""
    pending = []
    for row in rows:
        if pending and not _follows(pending, row):
            for single in pending:
                yield [single]
            pending = []
        pending.append(row)
        if len(pending) == 3:
            yield pending
            pending = []
    for single in pending:
        yield [single]


def provenance(group):
    meta = dict(chunk_kind="next_actions", member_single_ids=[r["id"] for r in group],
                steps=[r["step"] for r in group])
    keys = {key for r in group for key in source_task_hashes(r)}
    if keys:
        meta["source_task_hashes"] = sorted(keys)
    if group[0]["meta"]["media_kind"] == "video":
        meta.update(timestamps_s=[r["meta"]["timestamp_s"] for r in group],
                    obs_timestamps_s=[r["meta"]["obs_timestamp_s"] for r in group],
                    frame_indices=[r["meta"]["obs_frame_index"] for r in group])
    return meta


def validate(item):
    """Validate the coordinator sidecar separately from worker inputs."""
    spec, sequence = item["spec"], item["sequence"]
    require(isinstance(sequence, dict) and set(sequence) == {"meta", "observations"}
            and "image" in item["files"] and len(spec.get("actions", [])) == 3,
            "invalid sequence")
    meta, refs = sequence["meta"], sequence["observations"]
    require(isinstance(meta, dict) and meta.keys() <= FIELDS and isinstance(refs, list),
            "invalid sequence metadata")
    if meta.get("chunk_kind") == "low_level_ink":
        require("desktop" not in spec and not refs and meta.get("source_single_id")
                and [a.get("type") for a in spec["actions"]] == ["ink_down", "append", "ink_up"],
                "invalid low-level ink sequence")
    else:
        require(meta.get("chunk_kind") == "next_actions" and len(refs) == 2,
                "missing intermediate observations")
        if "desktop" in spec:
            ids = meta.get("member_single_ids")
            step = spec["desktop"]["step"]
            require(isinstance(ids, list) and len(ids) == 3 and all(isinstance(i, str) and i for i in ids)
                    and len(set(ids)) == 3 and meta.get("steps") == [step, step + 1, step + 2],
                    "invalid desktop sequence")
