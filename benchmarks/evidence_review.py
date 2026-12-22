"""Join a single authorized local evidence index to independent checks. No writes or uploads."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from openskydive.client.evidence import EVIDENCE_SCHEMA
from openskydive.protocol.actions_v3 import ACTIONS_SCHEMA_VERSION, CANONICAL_ACTION_SET, COORDINATE_SPACE

_VERDICTS = ("matched", "mismatch", "unknown")
_FAILURES = ("transcription", "decision", "target", "focus", "execution", "confirmation", "safety",
             "service", "verification", "unknown")
_RECEIPTS = ("acknowledged", "failed", "cancelled")


def _require(ok):
    if not ok:
        raise ValueError("Invalid, stale or incomplete evidence or independent check")


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs))
    return result


def _read(path: Path) -> dict:
    _require(path.is_file() and not path.is_symlink())
    doc = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    _require(isinstance(doc, dict))
    return doc


def _number(value):
    _require(type(value) is int and value >= 0)
    return value


def _action(action):
    if action is not None:
        _require(isinstance(action, dict) and isinstance(action.get("type"), str)
                 and action["type"] in CANONICAL_ACTION_SET)
        for key, value in action.items():
            if key != "type":
                _require(key in ("x", "y", "to_x", "to_y") and _number(value) <= 1000)
    return action


def _source(root):
    meta = _read(root / "meta.json")
    _require(meta.get("status") in ("done", "stopped", "error")
             and meta.get("evidence") == "evidence.json"
             and isinstance(meta.get("session_id"), str) and meta["session_id"]
             and _number(meta["ended_at_ms"]) >= _number(meta["started_at_ms"]))
    data = _read(root / "evidence.json")
    for item in (meta, data):
        _require(item["action_schema"] == ACTIONS_SCHEMA_VERSION and item["coordinate_space"] == COORDINATE_SPACE)
    _require(data["schema"] == EVIDENCE_SCHEMA and data["terminal"]["status"] == meta["status"]
             and data["terminal"]["verification"] == "unknown" and isinstance(data["steps"], list)
             and isinstance(data["corrections"], list))
    identity = json.dumps([meta["session_id"], meta["ended_at_ms"], data], sort_keys=True, allow_nan=False)
    return data, hashlib.sha256(identity.encode()).hexdigest()


def _frames(root, row):
    before, after = row["before_frame"], row["after_frame"]
    if after is not None:
        _require(row["receipt"] is not None and before is not None and _number(after) > _number(before))
    folder = root / "frames"
    for n in (before, after):
        if n is not None:
            frame = folder / f"frame_{_number(n):05d}.jpg"
            if (frame.is_symlink() or frame.resolve().parent != root / "frames"
                    or not frame.is_file() or not frame.stat().st_size):
                return "missing"
    return "paired" if after is not None else "before_only" if before is not None else "none"


def _prepare(root):
    data, binding = _source(root)
    revision = _number(data["revision"])
    changes = data["corrections"]
    last_change = last_revision = 0
    markers = []
    for change in changes:
        _require(last_change <= _number(change["after"]) <= len(data["steps"])
                 and last_revision <= _number(change["revision"]) <= revision
                 and change["kind"] in ("guidance", "point", "text_edited", "text_accepted", "text_declined"))
        last_change, last_revision = change["after"], change["revision"]
        markers.append({"after": last_change, "revision": last_revision, "kind": change["kind"]})

    keys, attempts = [], []
    last_revision = 0
    for ordinal, row in enumerate(data["steps"], 1):
        _require(last_revision <= _number(row["revision"]) <= revision
                 and type(row["model_completion"]) is bool and row["verification"] in _VERDICTS)
        last_revision = row["revision"]
        proposed, attempted = _action(row["proposal"]), _action(row["attempted"])
        _action(row["selected"])
        receipt = row["receipt"]
        if receipt is None:
            _require(attempted is None)
            continue
        _require(receipt in _RECEIPTS and attempted is not None and row["failure"] in _FAILURES
                 and row["effect"] in ("unknown", "toggled", "selected", "control_unchanged"))
        key = {"ordinal": ordinal, "step": _number(row["step"]), "revision": last_revision}
        keys.append({**key, "verification": "unknown"})
        attempts.append({
            **key, "receipt": receipt, "frames": _frames(root, row), "local": row["verification"],
            "client_failure": row["failure"], "local_effect": row["effect"],
            "proposed": proposed["type"] if proposed else None, "attempted": attempted["type"],
            "before_correction": ordinal <= last_change,
            "proposal_changed": proposed != attempted if proposed else None,
        })
    template = {"binding": binding, "revision": revision, "source": "unknown",
                "attempts": keys, "terminal": "unknown", "failure": "unknown"}
    return data, template, attempts, markers


def reconcile(root: Path, checks: dict | None = None) -> dict:
    """Without checks return a private blank form. With checks return only bounded diagnostics."""
    data, blank, attempts, markers = _prepare(root.resolve(strict=True))
    if checks is None:
        return blank
    _require(isinstance(checks, dict) and checks.keys() == blank.keys()
             and checks["binding"] == blank["binding"] and _number(checks["revision"]) == blank["revision"]
             and checks["source"] in ("operator", "verifier") and checks["terminal"] in _VERDICTS
             and checks["failure"] in _FAILURES and isinstance(checks["attempts"], list))
    for row, key, item in zip(attempts, blank["attempts"], checks["attempts"], strict=True):
        _require(isinstance(item, dict) and item.keys() == key.keys() and item["verification"] in _VERDICTS)
        _require(all(_number(item[k]) == key[k] for k in ("ordinal", "step", "revision")))
        row["independent"] = item["verification"]
        row["disagreement"] = {row["local"], row["independent"]} == {"matched", "mismatch"}

    def false_completion(claimed):
        return checks["terminal"] == "mismatch" if claimed and checks["terminal"] != "unknown" else None

    terminal = data["terminal"]
    _require(terminal["failure"] in _FAILURES)
    current_claim = any(r["model_completion"] and r["revision"] == blank["revision"] for r in data["steps"])
    return {
        "source": checks["source"], "proposals": len(data["steps"]), "corrections": markers,
        "attempts": attempts, "effects": dict(Counter(r["independent"] for r in attempts)),
        "receipts": dict(Counter(r["receipt"] for r in attempts)),
        "terminal": {"controller": terminal["status"], "independent": checks["terminal"], "model_claim": current_claim,
                     "client_failure": terminal["failure"], "review_failure": checks["failure"],
                     "client_false_done": false_completion(terminal["status"] == "done"),
                     "model_false_done": false_completion(current_claim)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("checks", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        result = reconcile(args.recording, _read(args.checks) if args.checks else None)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, IndexError, OverflowError):
        parser.error("Could not verify the recording and checks. Use a completed local recording and its matching form.")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
