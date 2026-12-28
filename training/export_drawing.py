"""Export explicitly reviewed local drawing turns as normalized Compact examples."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from openskydive.backends.overlay_engine import OverlayEngine
from openskydive.drawing import MAX_DRAWING_ACTIONS, additive_marks, mark_receipt
from openskydive.protocol import ACTIONS_SCHEMA_VERSION, COORDINATE_SPACE, action_v3_to_pixel
from openskydive.protocol.client_v2 import DEFAULT_MAX_ACTIONS
from training.v2_data_mixer import build_compact_and_tokens, validate_roundtrips


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _receipts(turn: dict, steps: dict[int, dict], revision: int) -> list[dict]:
    """A model claim alone cannot establish that any mark was delivered."""
    if (turn["revision"] != revision or turn["interrupted"] or turn["spoken"] or turn.get("rejection")
            or turn["outcome"] not in ("done", "continue") or not turn["task"].strip()
            or turn["action_schema"] != ACTIONS_SCHEMA_VERSION or turn["coordinate_space"] != COORDINATE_SPACE):
        raise ValueError("Expected an uninterrupted text or final-transcript turn from the latest task revision.")
    proposed = turn["proposal"]
    if not proposed:
        raise ValueError("No validated drawing proposal for this turn.")
    receipts = []
    for index, action in enumerate(proposed):
        step = steps.get(turn["first_step"] + index)
        done = action.get("type") == "done" and index == len(proposed) - 1
        if not done and not additive_marks([action]):
            raise ValueError("Only additive drawing marks and a final done can be exported.")
        if (not step or step["action"] != action or step["result"]["ok"] is not True or step["interrupted"]
                or step["coordinate_space"] != COORDINATE_SPACE
                or step.get("safety", {}).get("decision") in ("block", "deny")
                or step["frame_seq"] != turn["frame_seq"] + index // MAX_DRAWING_ACTIONS):
            raise ValueError("Missing, mismatched or unsuccessful execution receipt.")
        receipts.append(step)
    return receipts


def _example(turn: dict, actions: list[dict], history: list[str], count: int, limit: int,
             image: str, *, replayed: bool, step: int) -> dict:
    payload = build_compact_and_tokens(actions)
    if any(fmt != "dsl" for fmt in payload["formats"]):
        raise ValueError("The reviewed actions cannot be represented losslessly in plain Compact.")
    single = len(actions) == 1
    target = {"action": actions[0]} if single else {"actions": actions}
    target.update(compact=payload["compact"], coord_space=COORDINATE_SPACE)
    row = {
        "id": f"{turn['episode_id']}-{step}", "episode_id": turn["episode_id"], "domain": "drawing_ink",
        "task": turn["task"], "image": image, "screen_size": turn["screen_size"],
        "history": history[-10:], "coord_space": COORDINATE_SPACE,
        "drawing_context": {
            "drawing": True, "drawing_marks": count, "drawing_targets": turn["drawing_targets"],
            "drawing_action_limit": limit, "corrections": turn["corrections"],
        },
        "target": target, "target_kind": "single" if single else "chunk", "chunk_len": len(actions),
        "compact_v2": payload["compact_v2"], "action_tokens": payload["action_tokens"],
        "meta": {"source": "reviewed_drawing", "source_codec": turn["codec"], "source_model": turn.get("model"),
                 "revision": turn["revision"], "replayed": replayed},
    }
    validate_roundtrips(row)
    return row


def _write_examples(session: Path, output: Path, turn: dict, receipts: list[dict], limit: int):
    history = list(turn["history"])
    count = turn["drawing_marks"]
    # Each new recorded frame already contains the preceding live overlay.
    # Only replay marks inside that frame when the training group is smaller.
    for seq, group in groupby(receipts, key=lambda step: step["frame_seq"]):
        group = list(group)
        relative = f"frames/frame_{seq:05d}.jpg"
        source = (session / relative).resolve()
        if source.parent != session / "frames" or any(s["image"] != relative for s in group):
            raise ValueError("Frame does not belong to this recording.")
        with Image.open(source) as captured:
            base = captured.convert("RGB")
        overlay = OverlayEngine(base.size)
        overlay.begin_drawing()
        for start in range(0, len(group), limit):
            chunk = group[start:start + limit]
            first = chunk[0]["step"]
            image_path = f"frames/step_{first:05d}.png"
            frame = overlay.drawing_frame(base) if start else base
            frame.save(output / image_path, "PNG")
            actions = [step["action"] for step in chunk]
            yield _example(turn, actions, history, count, limit, image_path, replayed=bool(start), step=first)
            for action in actions:
                if action["type"] == "done":
                    continue
                if not overlay.apply(action_v3_to_pixel(action, *base.size)).ok:
                    raise ValueError("Could not project a recorded annotation.")
                command = mark_receipt(action, base.size, None, norm_action=action)
                if not command:
                    raise ValueError("Missing Compact history for a delivered mark.")
                history.append(command)
                count += 1


def export_drawing(session: Path, output: Path, *, approved_turns: list[int],
                   max_actions: int = DEFAULT_MAX_ACTIONS) -> int:
    """Convert only selected first-frame numbers. Never contact an inference or training service."""
    if type(max_actions) is not int or not 1 <= max_actions <= MAX_DRAWING_ACTIONS:
        raise ValueError("max_actions must be an integer in 1..8.")
    if not approved_turns or len(set(approved_turns)) != len(approved_turns):
        raise ValueError("Select each reviewed turn once by its initial frame number.")
    session = session.resolve(strict=True)
    meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
    if (meta["status"] != "done" or meta["action_schema"] != ACTIONS_SCHEMA_VERSION
            or meta["coordinate_space"] != COORDINATE_SPACE):
        raise ValueError("A completed, non-revoked current recording is required.")
    turns = _read(session / "drawing_turns.jsonl")
    selected = [turn for turn in turns if turn["frame_seq"] in approved_turns]
    if sorted(t["frame_seq"] for t in selected) != sorted(approved_turns):
        raise ValueError("Unknown or ambiguous drawing turn.")
    receipts = _read(session / "trajectory.jsonl")
    steps = {row["step"]: row for row in receipts}
    if len(steps) != len(receipts) or any(r["session_id"] != meta["session_id"] for r in receipts):
        raise ValueError("Ambiguous execution receipts.")
    revision = max(t["revision"] for t in turns)
    episode = "drawing-" + hashlib.sha256(meta["session_id"].encode("utf-8")).hexdigest()[:20]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with TemporaryDirectory(dir=output.parent) as staging:
        bundle = Path(staging) / "bundle"
        (bundle / "frames").mkdir(parents=True, mode=0o700)
        with (bundle / "examples.jsonl").open("x", encoding="utf-8") as dest:
            for turn in selected:
                checked = _receipts(turn, steps, revision)
                for example in _write_examples(session, bundle, {**turn, "episode_id": episode}, checked, max_actions):
                    dest.write(json.dumps(example, ensure_ascii=False) + "\n")
                    total += 1
        bundle.rename(output)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Path to one reviewed local session")
    parser.add_argument("output", type=Path, help="New local output directory")
    parser.add_argument("--approve-turn", type=int, action="append", required=True,
                        help="Reviewed frame_seq from drawing_turns.jsonl. Repeat for each approved proposal.")
    parser.add_argument("--max-actions", type=int, default=DEFAULT_MAX_ACTIONS, choices=range(1, MAX_DRAWING_ACTIONS + 1))
    args = parser.parse_args()
    count = export_drawing(args.session, args.output, approved_turns=args.approve_turn, max_actions=args.max_actions)
    print(f"Wrote {count} local Compact examples.")


if __name__ == "__main__":
    main()
