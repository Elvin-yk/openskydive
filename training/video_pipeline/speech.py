"""Prepare spoken descriptions or instructions for a private desktop preview."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit
import wave

from training.check_eval_isolation import intermediate_refs
from training.dataflow import sequences
from training.v2_data_mixer import validate_roundtrips
from training.v2_labels import has_negative_outcome, has_review_blocker
from .descriptions import fingerprint, short_text
from .desktop_media import publish, records

MAX_WAV = 16 * 1024 * 1024
DESCRIPTION_SOURCES = ("action", "supplied_role", "vlm_target")


def request(text: str, language: str, field: str) -> dict:
    if not short_text(text, 512) or language not in ("zh", "en"):
        raise ValueError("expected a nonempty single-line utterance of at most 512 characters")
    payload = dict(text=text, language=language, field=field)
    key = fingerprint(payload)
    # Match the desktop PNG naming length on Windows. Keep the full ID in the manifest.
    return dict(id=key, **payload, filename=key[:32] + ".wav")


def _json(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"


def _read(base, name, max_size):
    path = (base / name).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(f"missing or nonlocal file: {name}")
    with path.open("rb") as f:
        content = f.read(max_size + 1)
    if not content or len(content) > max_size:
        raise ValueError(f"empty or oversized file: {name}")
    return content


def _png(folder, name, subdir="images"):
    if not isinstance(name, str) or not re.fullmatch(subdir + r"/(?:[a-f0-9]{32}|[a-f0-9]{64})\.png", name):
        raise ValueError("expected a desktop observation")
    data = _read(folder, name, 64 * 1024 * 1024)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("expected a PNG observation")
    return data, hashlib.sha256(data).hexdigest()


def _paired(folder, split):
    notes = {}
    for note in records(folder / "descriptions.jsonl"):
        if note["split"] != split:
            continue
        binding = note.pop("binding", None)
        if binding != fingerprint(note):
            raise ValueError("changed description")
        note["binding"] = binding
        if note["id"] in notes:
            raise ValueError("duplicate description")
        notes[note["id"]] = note
    for row in records(folder / f"{split}.jsonl"):
        rid = row["id"]
        note = notes.pop(rid, None)
        if (not note or note["row_sha256"] != fingerprint(row) or note["image"] != row["image"]
                or note.get("pending_review") is not True):
            raise ValueError("unmatched or stale description")
        yield row, note
    if notes:
        raise ValueError("unmatched description")


def _step(note):
    return {k: note[k] for k in ("id", "step", "binding", "description", "description_source",
                                  "action_type", "point_norm1000", "obs_timestamp_s", "timestamp_s", "timestamp_source")
            if k in note}


def _proposals(folder, stage):
    """Let reviewers listen to candidate descriptions without promoting them to targets."""
    for row, note in _paired(folder, "review"):
        if row.get("pending_review") is not True or has_negative_outcome(row):
            raise ValueError("expected a pending proposal")
        if not row["action"] or not note["description"]:
            continue
        if (note["action_type"] != row["action"]["type"]
                or note["description_source"] not in DESCRIPTION_SOURCES):
            raise ValueError("missing action evidence")
        data, sha = _png(folder, row["image"], "review")
        if note["image_sha256"] != sha:
            raise ValueError("changed review observation")
        image = "images/" + sha[:32] + ".png"
        (stage / image).write_bytes(data)
        yield dict(id=row["id"], image=image, proposal=row["action"], category=row["category"], pending_review=True,
                   source_sha256=note["source_sha256"], description_language=note["language"], steps=[_step(note)],
                   screen_size=row["screen_size"], coord_space="norm1000")


def _drafts(folder):
    drafts = {}
    for row, note in _paired(folder, "train"):
        if (row.get("split") != "train" or row.get("target_kind") != "single"
                or has_review_blocker(row) or has_negative_outcome(row)
                or row["meta"].get("action_source") not in ("manual_review", "supplied_label")
                or (row["meta"]["action_source"] == "manual_review"
                    and row["meta"].get("review_decision") not in ("approve", "correct"))
                or row["task"] != row["instruction"]
                or note["description_source"] not in (*DESCRIPTION_SOURCES, "unresolved")
                or note["action_type"] != row["target"]["action"]["type"]):
            raise ValueError("ineligible draft")
        validate_roundtrips(row)
        drafts[row["id"]] = row, note
    return drafts


def _aligned(folder, dataset, stage):
    """Keep only surviving response IDs. Preserve member order without exporting intermediate frames."""
    drafts = _drafts(folder)
    seen, used = set(), set()
    source = records(dataset / "train.jsonl") if dataset else (r for r, _ in drafts.values())
    for row in source:
        meta, target = row["meta"], row["target"]
        if (row.get("split") != "train" or has_review_blocker(row) or has_negative_outcome(row)
                or row["id"] in seen or row.get("audio") or row["instruction"] != row["task"]):
            raise ValueError("invalid or duplicate response")
        seen.add(row["id"])
        validate_roundtrips(row)
        if row["target_kind"] == "chunk":
            ids = meta.get("member_single_ids")
            actions = target["actions"]
            if not isinstance(ids, list) or len(ids) != 3 or len(actions) != 3:
                raise ValueError("missing member IDs for a triple")
        else:
            ids = [meta.get("original_id") if dataset else row["id"]]
            actions = [target["action"]]
        notes = []
        for rid, action in zip(ids, actions):
            if rid in used or rid not in drafts:
                raise ValueError("unknown or repeated member")
            used.add(rid)
            draft, note = drafts[rid]
            if (draft["target"]["action"] != action
                    or any(draft[k] != row[k] for k in ("task", "task_id", "episode_id", "lang", "coord_space"))
                    or draft["step"] != meta.get("step", row.get("step")) + len(notes)
                    or draft["meta"]["source_sha256"] != meta["source_sha256"]):
                raise ValueError("changed action or response order")
            notes.append(note)
        first = drafts[ids[0]][0]
        if row.get("history") != first["history"] or row["screen_size"] != first["screen_size"]:
            raise ValueError("changed observation history")
        if any(meta.get(k) != first["meta"].get(k) for k in ("timestamp_s", "obs_timestamp_s", "obs_frame_index")):
            raise ValueError("changed observation time")
        if [n["image_sha256"] for n in notes[1:]] != meta.get("intermediate_sha256", []):
            raise ValueError("changed intermediate observations")
        if dataset and len(notes) > 1:
            members = [drafts[rid][0] for rid in ids]
            if (len(next(sequences.groups(members))) != 3
                    or any(meta.get(k) != v for k, v in sequences.provenance(members).items()
                           if k != "source_task_hashes")):
                raise ValueError("changed sequence or timing")
            refs = intermediate_refs(row)
            if len(refs) != 2 or any(hashlib.sha256(_read(dataset, ref, 64 * 1024 * 1024)).hexdigest()
                                     != n["image_sha256"] for ref, n in zip(refs, notes[1:])):
                raise ValueError("changed intermediate evidence")
        sample = {k: row[k] for k in (
            "id", "task_id", "episode_id", "task", "instruction", "lang", "domain", "history",
            "screen_size", "target_kind", "target", "coord_space", "compact_v2", "action_tokens",
        )}
        for key in ("image", "prev_image"):
            if not first.get(key) and not row.get(key):
                continue
            data, sha = _png(dataset or folder, row.get(key))
            expected = notes[0].get(f"{key}_sha256")
            if sha != expected or (dataset and meta.get(f"{key}_sha256") != sha):
                raise ValueError("changed observation")
            sample[key] = "images/" + sha[:32] + ".png"
            dest = stage / sample[key]
            if not dest.exists():
                dest.write_bytes(data)
        lang = notes[0]["language"]
        if not all(n["language"] == lang for n in notes):
            raise ValueError("mixed description languages")
        sample.update(steps=[_step(n) for n in notes], category=first["category"], source_sha256=meta["source_sha256"],
                      description_language=lang, pending_review=True)
        yield sample


def _edits(path):
    result = {}
    for edit in records(path):
        if (set(edit) != {"id", "binding", "description"} or edit["id"] in result
                or not short_text(edit["description"], 160)):
            raise ValueError("invalid or duplicate description edit")
        result[edit["id"]] = edit
    return result


def _utterance(sample, field, edits):
    for step in sample["steps"]:
        edit = edits.pop(step["id"], None)
        if edit:
            if edit["binding"] != step["binding"]:
                raise ValueError("stale description edit")
            step.update(original_description=step["description"], description=edit["description"],
                        description_source="manual")
        if field == "description" and not step["description"]:
            raise ValueError("missing action description")
    lang = sample["description_language"]
    sample["description"] = (" " if lang == "en" else "").join(s["description"] for s in sample["steps"])
    return request(sample[field], lang if field == "description" else sample["lang"], field)


def _normalize(raw: bytes) -> bytes:
    """Reject malformed, truncated or silent speech. The transcript still needs listening review."""
    from openskydive.gateway.streaming_asr import wav_bytes_to_float32_16k

    try:
        with wave.open(io.BytesIO(raw)) as f:
            n, channels, rate = f.getnframes(), f.getnchannels(), f.getframerate()
            if (len(raw) > MAX_WAV or channels not in (1, 2) or not 8000 <= rate <= 96000
                    or not .08 <= n / rate <= 60 or f.getsampwidth() != 2
                    or len(f.readframes(n)) != n * channels * 2):
                raise ValueError("expected a complete mono or stereo PCM16 WAV (0.08 to 60 seconds)")
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid WAV response") from exc
    audio = wav_bytes_to_float32_16k(raw)
    if audio is None or not audio.any():
        raise ValueError("unreadable or silent speech")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes((audio * 32768).clip(-32768, 32767).round().astype("<i2").tobytes())
    return buf.getvalue()


def _local_renderer(url, model, voice):
    """Operator-selected loopback service only. No proxies, redirects, credentials or automatic retries."""
    endpoint = urlsplit(url)
    if (endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "::1")
            or not endpoint.port or endpoint.username is not None or endpoint.password is not None
            or endpoint.query or endpoint.fragment or endpoint.path != "/v1/audio/speech"):
        raise ValueError("use an explicit loopback HTTP URL including port and /v1/audio/speech")
    if not short_text(model, 128) or not short_text(voice, 128):
        raise ValueError("select both --tts-model and --voice for local synthesis")

    def render(job):
        body = json.dumps(dict(model=model, voice=voice, input=job["text"], response_format="wav"))
        client = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=90)
        try:
            client.request("POST", endpoint.path, body, {"Content-Type": "application/json"})
            response = client.getresponse()
            if response.status != 200:
                raise ValueError(f"local speech request failed with HTTP {response.status}")
            return response.read(MAX_WAV + 1)
        finally:
            client.close()
    return render


def export(folder: Path, out: Path, *, dataset: Path | None = None, field: str = "description",
           wav_dir: Path | None = None, tts_url: str | None = None, tts_model: str | None = None,
           voice: str | None = None, proposals: bool = False, edits: Path | None = None) -> dict:
    """Build a plan or an aligned preview with one synthetic clip per distinct utterance."""
    folder, out = folder.resolve(), out.resolve()
    dataset = dataset.resolve() if dataset else None
    if field not in ("description", "instruction"):
        raise ValueError("unknown speech field")
    if proposals and (dataset or field != "description"):
        raise ValueError("proposals are separate from training inputs and instruction speech")
    if edits and field != "description":
        raise ValueError("edits apply to descriptions only")
    changes = _edits(edits) if edits else {}
    if out.exists() or any(out.is_relative_to(p.resolve()) for p in (folder, dataset, wav_dir) if p):
        raise ValueError("choose a fresh directory outside the inputs")
    if (tts_url and wav_dir) or (not tts_url and (tts_model or voice)):
        raise ValueError("select just one speech source")
    render = _local_renderer(tts_url, tts_model, voice) if tts_url else None
    if wav_dir:
        base = wav_dir.resolve()
        render = lambda job: _read(base, job["filename"], MAX_WAV)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".speech-") as tmp:
        stage = Path(tmp) / "preview"
        (stage / "images").mkdir(parents=True)
        jobs = {}
        # Validate the entire join before sending any text to a selected renderer.
        aligned = _proposals(folder, stage) if proposals else _aligned(folder, dataset, stage)
        with (Path(tmp) / "aligned.jsonl").open("w", encoding="utf8") as f:
            for sample in aligned:
                job = _utterance(sample, field, changes)
                jobs[job["id"]] = job
                sample["speech_id"] = job["id"]
                sample["speech_field"] = field
                f.write(_json(sample))
        if changes:
            raise ValueError("unmatched description edits")
        if not jobs:
            raise ValueError("no eligible actions to speak. Check review.jsonl for missing labels")
        with (stage / "speech-requests.jsonl").open("w", encoding="utf8") as f:
            for job in jobs.values():
                f.write(_json(job))
        if render:
            (stage / "audio").mkdir()
            for job in jobs.values():
                data = _normalize(render(job))
                path = "audio/" + job["filename"]
                (stage / path).write_bytes(data)
                job.update(path=path, sha256=hashlib.sha256(data).hexdigest(),
                           duration_s=(len(data) - 44) / 32000)
        count = 0
        before, after = Path(__file__).with_name("listen.html").read_text("utf8").split("__SAMPLES__")
        with (stage / "samples.jsonl").open("w", encoding="utf8") as f, (stage / "listen.html").open(
            "w", encoding="utf8"
        ) as page:
            page.write(before + "[")
            for sample in records(Path(tmp) / "aligned.jsonl"):
                job = jobs[sample["speech_id"]]
                if render:
                    sample["audio" if field == "instruction" else "narration_audio"] = job["path"]
                    sample["speech"] = dict(field=field, synthetic=True, sha256=job["sha256"],
                                            duration_s=job["duration_s"], sample_rate=16000)
                if not proposals:
                    sample["modality"] = "audio" if sample.get("audio") else "text"
                f.write(_json(sample))
                display = {k: sample[k] for k in ("category", "image", "steps", "speech_field",
                                                 "instruction", "narration_audio", "audio") if k in sample}
                page.write(("," if count else "") + _json(display).replace("<", "\\u003c"))
                count += 1
            page.write("]" + after)
        report = dict(samples=count, utterances=len(jobs), clips=len(jobs) if render else 0,
                      field=field, source="loopback" if tts_url else "files" if wav_dir else "plan",
                      proposals=proposals, pending_review=True)
        (stage / "report.json").write_text(_json(report), encoding="utf8")
        publish(stage, out)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, dest="folder", help="Desktop draft made with --describe")
    parser.add_argument("--dataset", type=Path, help="Restrict and group by a desktop dataflow preview")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--field", choices=("description", "instruction"), default="description")
    parser.add_argument("--proposals", action="store_true", help="Listen to pending visual suggestions separately")
    parser.add_argument("--edits", type=Path, help="Description corrections exported from listen.html")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--wav-dir", type=Path, help="Local PCM16 files named by speech-requests.jsonl")
    sources.add_argument("--tts-url", help="Explicit loopback speech endpoint, sends the selected text")
    parser.add_argument("--tts-model")
    parser.add_argument("--voice")
    try:
        print(_json(export(**vars(parser.parse_args(argv)))), end="")
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
