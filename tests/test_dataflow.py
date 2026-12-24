import shutil
import subprocess
import sys
import wave
import zipfile

import pytest
from PIL import Image, ImageDraw

from training.check_eval_isolation import audit_isolation, intermediate_refs, resolve_row_images
from training.dataflow import build, jobs, sequences, worker
from training.dataflow.__main__ import entry, import_video, pin, run_pipeline


def fixture(root):
    for i in range(3):
        image = Image.new("RGB", (1280, 720), "black")
        ImageDraw.Draw(image).rectangle((30, 40, 120 + 50 * i, 150), fill="white")
        image.save(root / f"{i}.png")
    frozen = root / "heldout.jsonl"
    build.write_rows(frozen, [dict(id="eval", task="hold out", image=str(root / "0.png"))])
    items = []
    for i in (1, 2):
        spec = dict(id=f"item{i}", episode=f"task{i}", source="fixture_public_source", platform="test",
                    task=f"test task {i}", domain="multistep_gui", size=[1280, 720], space="pixel",
                    actions=[dict(type="click", x=x, y=40) for x in range(1 if i == 1 else 3)])
        items.append(dict(spec=spec, files={"image": entry(root / f"{i}.png")}))
    return dict(version=1, items=items, targets="multistep_gui=1", frozen=[entry(frozen)],
                pools={"local": dict(device="cpu", slots=2)})


def run(root, cfg):
    m, out = root / "plan-source.json", root / "work"
    jobs.save(m, cfg)
    jobs.prepare(m, out)
    jobs.local(out)
    return m, out


def test_preview_and_resume(tmp_path):
    cfg = fixture(tmp_path)
    wav_file = tmp_path / "spoken.wav"
    with wave.open(str(wav_file), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(b"\x00" * 3200)
    cfg["items"][0]["files"]["audio"] = entry(wav_file)
    m, out = run(tmp_path, cfg)
    assert jobs.local(out)["resumed"] == 2
    dest = tmp_path / "preview"
    assert build.build(m, out, dest)["mixed"] == 2
    assert next(build.lines(out / "review.jsonl"))["result"]["audio"]["rate"] == 16000
    assert all((dest / r["image"]).exists() and r["confidence"] is None
               for r in build.lines(dest / "train.jsonl"))
    with pytest.raises(ValueError, match="preview"):
        build.release(dest, dest / "spec.json")
    assert not (dest / "release.json").exists()
    assert build.build(m, out, tmp_path / "stage", tmp_path / "no-reviews")["mixed"] == 0


def test_conflict_and_eval_exclude_whole_episode(tmp_path):
    cfg = fixture(tmp_path)
    cfg["items"][0]["spec"]["task"] = "hold out"
    cfg["items"][1]["spec"]["episode"] = "task1"
    m, out = run(tmp_path, cfg)
    assert build.build(m, out, tmp_path / "preview")["mixed"] == 0
    assert "task_text" in jobs.read(tmp_path / "preview/intake.json")["excluded"]["task1"]


def test_input_conflict(tmp_path):
    cfg = fixture(tmp_path)
    cfg["items"][1]["spec"]["task"] = "test task 1"
    cfg["items"][1]["files"] = cfg["items"][0]["files"]
    m, out = run(tmp_path, cfg)
    assert build.build(m, out, tmp_path / "preview")["excluded"] == 2


@pytest.mark.parametrize("backend", ["colab", "kaggle", "instabox"])
def test_staged_backend_offline(tmp_path, backend):
    cfg = fixture(tmp_path)
    item = cfg["items"][1]
    item["allow"] = [backend]
    cfg["pools"][backend] = dict(device="cpu", slots=1)
    with pytest.raises((KeyError, ValueError)):
        run(tmp_path, cfg)
    item["remote_review"] = {backend: dict(approved=True, reviewer="test",
        evidence=cfg["frozen"][0], binding=worker.sha(worker.packed([backend, item["spec"], item["files"]])))}
    m, out = run(tmp_path, cfg)
    with pytest.raises(FileNotFoundError):
        build.collect(m, out)
    script = out / "jobs" / backend / "batch.py"
    delivery = tmp_path / "remote"
    subprocess.run([sys.executable, str(script), backend, str(delivery)], check=True)
    assert jobs.receive(out, backend, delivery)["outstanding"] == 0
    assert jobs.receive(out, backend, delivery)["complete"] == 1
    assert len(build.collect(m, out)[1]) == 2
    a, b = list((out / "results").glob("*.zip"))
    a.write_bytes(b.read_bytes())
    with pytest.raises(ValueError, match="stale"):
        build.collect(m, out)


def test_bad_source_and_log(tmp_path):
    cfg = fixture(tmp_path)
    (tmp_path / "1.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        run(tmp_path, cfg)
    event = dict(timestamp=1.1, action_type="CLICK", action_params=dict(x=1, y=2, numClicks=50))
    with pytest.raises(ValueError, match="numClicks"):
        worker.videocua({"action_log": [event]})
    event["action_params"]["numClicks"] = 2
    assert worker.videocua({"action_log": [event]})[0]["action"]["type"] == "double_click"


def test_existing_video_operator_and_pin(tmp_path):
    cfg = fixture(tmp_path)
    cfg["items"] = []
    cfg["frozen"] = []
    jobs.save(tmp_path / "base.json", cfg)
    shutil.copyfile(tmp_path / "heldout.jsonl", tmp_path / "eval.jsonl")
    build.write_rows(tmp_path / "train.jsonl", [dict(
        id="task-s1", task_id="task", instruction="Open notebook", screen_size=[1280, 720],
        image="1.png", coord_space="norm1000", target_kind="single",
        target=dict(action=dict(type="click", x=500, y=200)))])
    m = tmp_path / "import.json"
    import_video(tmp_path, tmp_path / "base.json", m, "multistep_gui", "source", "single")
    run_pipeline(m, tmp_path / "run", tmp_path / "preview")
    assert next(build.lines(tmp_path / "preview/train.jsonl"))["target"]["action"]["x"] == 500
    cfg = jobs.read(m)
    cfg["frozen"] = ["eval.jsonl"]
    cfg["items"][0]["files"]["image"] = "1.png"
    jobs.save(tmp_path / "local.json", cfg)
    pin(tmp_path / "local.json", tmp_path / "pinned.json")
    assert jobs.read(tmp_path / "pinned.json") == jobs.read(m)


@pytest.mark.parametrize("kind", ["next_actions", "low_level_ink"])
def test_specialist_chunks_preserve_their_actual_observations(tmp_path, kind):
    config = fixture(tmp_path)
    base, manifest = tmp_path / "base.json", tmp_path / "import.json"
    jobs.save(base, dict(config, items=[], frozen=[], targets="drawing_ink=1"))
    shutil.copyfile(tmp_path / "heldout.jsonl", tmp_path / "eval.jsonl")
    first = "1.png"
    if kind == "next_actions":
        with Image.open(tmp_path / first) as im:
            im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "3.png")
        actions = [dict(type="ink", tool="pen", points=[[i, 40], [255, 120]]) for i in (34, 50, 60)]
        meta = dict(obs_images=[first, "2.png", "3.png"], member_single_ids=["a", "b", "c"])
    else:
        actions = [dict(type="ink_down", tool="pen", x=34, y=40), dict(type="append", points=[[60, 50]]),
                   dict(type="ink_up", x=255, y=120)]
        meta = dict(obs_images=[first], source_single_id="stroke")
    row = dict(id="drawing-c0001", task_id="drawing", instruction="Draw", screen_size=[1280, 720],
               image=first, coord_space="norm1000", target_kind="chunk", chunk_kind=kind,
               target=dict(actions=actions), meta=meta)
    build.write_rows(tmp_path / "train.jsonl", [row])
    import_video(tmp_path, base, manifest, "drawing_ink", "example", "chunk")
    dest = tmp_path / "preview"
    assert run_pipeline(manifest, tmp_path / "run", dest)["mixed"] == 1
    mixed = next(build.lines(dest / "train.jsonl"))
    assert mixed["chunk_kind"] == kind and mixed["target"]["actions"] == actions
    assert [worker.digest(dest / ref) for ref in intermediate_refs(mixed)] == [
        worker.digest(tmp_path / name) for name in meta["obs_images"][1:]]
    assert "obs_images" not in mixed["meta"]
    if kind == "next_actions":
        assert mixed["meta"]["member_single_ids"] == ["a", "b", "c"]
        meta["obs_images"] = [first]
        build.write_rows(tmp_path / "train.jsonl", [row])
        with pytest.raises(ValueError, match="chunk observations"):
            import_video(tmp_path, base, tmp_path / "missing.json", "drawing_ink", "example", "chunk")
    else:
        assert mixed["meta"]["source_single_id"] == "stroke"


def _desktop_draft(tmp_path):
    pytest.importorskip("cv2")
    from training.video_pipeline.desktop import Options, run

    cfg = fixture(tmp_path)
    cfg.update(items=[], targets="grounding=1,drawing_ink=1")
    cfg["pools"]["local_cuda"] = {"device": "cuda", "slots": 1}
    base = tmp_path / "base.json"
    jobs.save(base, cfg)
    source, draft = tmp_path / "labels.jsonl", tmp_path / "draft"
    build.write_rows(source, [
        dict(image="1.png", instruction="打开订单", application="Firefox", coord_space="pixel",
             action=dict(type="click", x=125, y=120)),
        dict(image="2.png", task_id="sketch-s2", instruction="Draw a stroke", category="drawing", coord_space="norm1000",
             action=dict(type="ink", tool="pen", points=[[72, 40], [255, 120]])),
        dict(image="2.png", instruction="Review this point", application="Settings"),
    ])
    result = run(Options(source, draft, device="cpu", ocr="off"))
    assert result["counts"]["train"] == 2 and result["counts"]["review"] == 1
    return draft, base, tmp_path / "desktop.json"


def test_mixed_desktop_import_keeps_review_out_of_preview_and_reuses_local_results(tmp_path):
    draft, base, manifest = _desktop_draft(tmp_path)
    imported = import_video(draft, base, manifest, "auto", "test-desktop", "single")
    assert imported == {"imported": 2}
    cfg = jobs.read(manifest)
    assert cfg["frozen"] == jobs.read(base)["frozen"]
    work, preview = tmp_path / "work", tmp_path / "preview"
    result = run_pipeline(manifest, work, preview)
    assert result["mixed"] == 2 and result["mode"] == "preview"
    original = {r["id"]: r for r in build.lines(draft / "train.jsonl")}
    assert all(e["status"] == "pending" for e in build.lines(work / "review.jsonl"))
    assert run_pipeline(manifest, work, tmp_path / "again")["resumed"] == 2
    for row in build.lines(preview / "train.jsonl"):
        before = original[row["source_id"]]
        assert row["target"]["action"] == before["target"]["action"]
        assert row["domain"] == before["domain"] and row["lang"] == before["lang"]
        assert row["meta"]["category"] == before["category"] and row["confidence"] is None
        assert row["meta"]["source_sha256"] == before["meta"]["source_sha256"]
    assert not (preview / "release.json").exists()
    # Pin local scheduling without requiring physical GPU hardware in CI.
    hybrid = tmp_path / "hybrid.json"
    import_video(draft, base, hybrid, "auto", "test-desktop", "single", ["local", "local_cuda"])
    summary = jobs.prepare(hybrid, tmp_path / "plan")
    assert summary["local"]["shards"] == summary["local_cuda"]["shards"] == 1
    with pytest.raises(ValueError, match="local pool"):
        import_video(draft, base, tmp_path / "remote.json", "auto", "test", "single", ["kaggle"])


def test_desktop_import_requires_independent_frozen_set_and_original_targets(tmp_path):
    draft, base, manifest = _desktop_draft(tmp_path)
    original = list(build.lines(draft / "train.jsonl"))
    cfg = jobs.read(base)
    missing = tmp_path / "empty.json"
    empty_json = tmp_path / "empty-array.json"
    jobs.save(empty_json, [])
    for frozen in ([], [entry(draft / "eval.jsonl")], [entry(empty_json)]):
        jobs.save(missing, dict(cfg, frozen=frozen))
        with pytest.raises(ValueError, match="evaluation"):
            import_video(draft, missing, manifest, "auto", "test", "single")
        assert not manifest.exists()
    a, b = original
    for invalid in (
        dict(b, formal_corpus=False), dict(b, split="eval"), dict(b, pending_review=True),
        dict(b, target=dict(b["target"], success=False)), dict(b, review=dict(is_positive=False)),
        dict(b, action_tokens=[]),
        dict(b, meta=dict(b["meta"], action_source="visual_proposal")),
        dict(b, meta=dict(b["meta"], media_kind="video", obs_timestamp_s=2, timestamp_s=1)),
        dict(b, image=next(build.lines(draft / "review.jsonl"))["image"]),
    ):
        build.write_rows(draft / "train.jsonl", [a, invalid])
        with pytest.raises(ValueError):
            import_video(draft, base, manifest, "auto", "test", "single")
        assert not manifest.exists()


@pytest.mark.parametrize("reason", ["original_id", "image", "base_task_id"])
def test_desktop_heldout_excludes_related_steps(tmp_path, reason):
    draft, base, manifest = _desktop_draft(tmp_path)
    a, b = list(build.lines(draft / "train.jsonl"))
    b["episode_id"] = a["episode_id"]
    build.write_rows(draft / "train.jsonl", [a, b])
    cfg = jobs.read(base)
    heldout = tmp_path / "reserved.jsonl"
    if reason == "image":
        reference = tmp_path / "reencoded.png"
        with Image.open(draft / b["image"]) as image:
            image.save(reference, compress_level=0)
        assert reference.read_bytes() != (draft / b["image"]).read_bytes()
        reserved = dict(id="external", task="unrelated instruction", image=str(reference))
    elif reason == "base_task_id":
        # Different task wording and a new desktop ID must not hide the original task.
        assert "sketch" not in str(b)
        reserved = dict(id="sketch-s3", task="different task", image=str(tmp_path / "0.png"))
    else:
        reserved = dict(id=b["task_id"], task="external", image=str(tmp_path / "0.png"))
    build.write_rows(heldout, [reserved])
    jobs.save(base, dict(cfg, frozen=[entry(heldout)]))
    import_video(draft, base, manifest, "auto", "test", "single")
    preview = tmp_path / "preview"
    result = run_pipeline(manifest, tmp_path / "work", preview)
    assert result["mixed"] == 0
    assert reason in jobs.read(preview / "intake.json")["excluded"][a["episode_id"]]


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs FFmpeg")
def test_time_aligned_video_and_causality(tmp_path):
    cfg = fixture(tmp_path)
    video = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=10:duration=2", "-c:v", "mpeg4", str(video)], check=True)
    log = tmp_path / "events.json"
    jobs.save(log, dict(events=[dict(t=0.6, action=dict(type="click", x=40, y=50))]))
    item = cfg["items"][0]
    item["files"] = {"video": entry(video), "events": entry(log)}
    spec = item["spec"]
    spec.pop("actions")
    spec.update(format="timeline", size=[320, 180], min_fps=10, offset_s=0.1,
                before_s=0.3, after_s=1.5)
    m, out = run(tmp_path, cfg)
    r = build.collect(m, out)[0][0]["result"]
    assert r["timing"]["frame_s"] == [0.3, 1.5] and r["changed_fraction"] > 0
    with pytest.raises(ValueError, match="ordering"):
        worker.process(dict(spec=dict(spec, before_s=0.9)), dict(video=video, events=log), "cpu")


def _ordered_draft(root, *, separate_last=True):
    pytest.importorskip("cv2")
    from training.video_pipeline.desktop import Options, run as draft

    config = fixture(root)
    base = root / "base.json"
    jobs.save(base, dict(config, items=[]))
    for i in (3, 4):
        image = Image.new("RGB", (1280, 720), "black")
        ImageDraw.Draw(image).ellipse((30, 40, 120 + 50 * i, 150), fill="white")
        image.save(root / f"{i}.png")
    labels, folder = root / "steps.jsonl", root / "steps"
    build.write_rows(labels, [
        dict(id=f"raw{i}", task_id="second" if separate_last and i == 4 else "first",
             image=f"{i}.png", instruction="Open a saved task", application="Firefox", step=i,
             target=dict(action=dict(type="click", x=i * 100, y=40)))
        for i in range(1, 5)
    ])
    assert draft(Options(labels, folder, device="cpu", ocr="off", label_space="pixel"))["counts"]["train"] == 4
    return folder, base, root / "auto.json"


def _ordered_plan(root):
    folder, base, manifest = _ordered_draft(root)
    stats = import_video(folder, base, manifest, "auto", "fixture_public_source", "auto")
    assert stats == dict(imported=2, triples=1, singles=1, actions=4)
    return jobs.read(manifest)


def test_speech_matches_only_surviving_desktop_responses(tmp_path):
    folder, base, manifest = _ordered_draft(tmp_path)
    from training.video_pipeline import descriptions, speech

    descriptions.describe(folder, "en", model=None, device="cpu", include_typed_text=False)
    import_video(folder, base, manifest, "auto", "fixture_public_source", "auto")
    preview = tmp_path / "preview"
    run_pipeline(manifest, tmp_path / "work", preview)
    group, single = sorted(build.lines(preview / "train.jsonl"), key=lambda x: x["target_kind"])
    assert group["target_kind"] == "chunk" and single["target_kind"] == "single"
    # A subset may be selected by the mixer. Never put excluded members back.
    build.write_rows(preview / "train.jsonl", [group])
    out = tmp_path / "speech"
    assert speech.export(folder, out, dataset=preview)["samples"] == 1
    row, = build.lines(out / "samples.jsonl")
    assert [s["id"] for s in row["steps"]] == group["meta"]["member_single_ids"]
    assert row["description"] == " ".join(s["description"] for s in row["steps"])
    assert row["target"] == group["target"] and row["pending_review"]
    assert list((out / "images").iterdir()) == [out / row["image"]]
    assert not (out / "chunk-evidence").exists()
    evidence = preview / intermediate_refs(group)[0]
    original = evidence.read_bytes()
    evidence.write_bytes(original[:-1])
    with pytest.raises(ValueError, match="intermediate evidence"):
        speech.export(folder, tmp_path / "stale", dataset=preview)
    evidence.write_bytes(original)
    group["meta"]["steps"][1] += 1
    build.write_rows(preview / "train.jsonl", [group])
    with pytest.raises(ValueError, match="sequence or timing"):
        speech.export(folder, tmp_path / "stale", dataset=preview)
    group["meta"]["steps"][1] -= 1
    group["meta"]["member_single_ids"].reverse()
    build.write_rows(preview / "train.jsonl", [group])
    with pytest.raises(ValueError, match="order"):
        speech.export(folder, tmp_path / "stale", dataset=preview)


@pytest.mark.parametrize("reason", ["image", "base_task_id"])
def test_only_middle_step_matches_frozen_set(tmp_path, reason):
    folder, base, manifest = _ordered_draft(tmp_path, separate_last=False)
    first, second, _, _ = build.lines(folder / "train.jsonl")
    held = tmp_path / "reserved.jsonl"
    if reason == "image":
        other = tmp_path / "other.png"
        with Image.open(folder / second["image"]) as im:
            im.save(other, compress_level=0)
        assert worker.digest(other) != worker.digest(folder / second["image"])
        reserved = dict(id="unrelated", task="other", image=str(other))
    else:
        reserved = dict(id="raw2", task="other", image=str(tmp_path / "0.png"))
    build.write_rows(held, [reserved])
    jobs.save(base, dict(jobs.read(base), frozen=[entry(held)]))
    assert import_video(folder, base, manifest, "auto", "test", "auto")["triples"] == 1
    dest = tmp_path / "preview"
    result = run_pipeline(manifest, tmp_path / "run", dest)
    assert result["mixed"] == 0
    assert reason in jobs.read(dest / "intake.json")["excluded"][first["episode_id"]]


def test_desktop_sequence_breaks_and_remainders(tmp_path):
    folder, _, _ = _ordered_draft(tmp_path, separate_last=False)
    rows = list(build.lines(folder / "train.jsonl"))
    assert [len(g) for g in sequences.groups(rows)] == [3, 1]
    a, b, c = rows[:3]
    for change in (
        dict(step=4), dict(episode_id="another"), dict(task_id="another"),
        dict(platform="Chrome"), dict(category="os"), dict(prev_image=None), dict(history=[]),
        dict(meta=dict(b["meta"], history_ids=[])), dict(image=a["image"]),
        dict(meta=dict(b["meta"], source_sha256="changed")),
        dict(target=dict(action=dict(type="done"))),
    ):
        assert [len(g) for g in sequences.groups([a, dict(b, **change), c])] == [1, 1, 1]


def test_direct_mixer_keeps_desktop_episodes_together_in_either_order(tmp_path):
    folder, _, _ = _ordered_draft(tmp_path)
    rows = list(build.lines(folder / "train.jsonl"))
    reserved = tmp_path / "reserved.jsonl"
    build.write_rows(reserved, [dict(id="held", task="different", image=str(folder / rows[2]["image"]))])
    for i, order in enumerate((rows, reversed(rows))):
        build.write_rows(folder / "train.jsonl", order)
        dest = tmp_path / f"mixed-{i}"
        options = build.mixer.MixOptions(out=dest, video_datasets=[str(folder)], frozen_evals=[reserved])
        code, report, isolation = build.mixer.build_mixture(options)
        assert code == 0 and isolation["ok"]
        assert [r["source_id"] for r in build.lines(dest / "train.jsonl")] == [rows[3]["id"]]
        assert report["eval_filter"]["by_dimension"]["image"] == 1
        assert report["eval_filter"]["by_dimension"]["related_episode"] == 2
        assert report["eval_filter"]["removed"] == 3


def test_remixing_a_triple_needs_both_original_intermediates(tmp_path):
    folder, base, manifest = _ordered_draft(tmp_path, separate_last=False)
    import_video(folder, base, manifest, "auto", "example", "auto")
    preview = tmp_path / "preview"
    assert run_pipeline(manifest, tmp_path / "jobs", preview)["mixed"] == 2
    rows = list(build.lines(preview / "train.jsonl"))
    chunk = next(r for r in rows if r["target_kind"] == "chunk")
    middle = preview / intermediate_refs(chunk)[0]
    overlap = tmp_path / "overlap.jsonl"
    build.write_rows(overlap, [dict(id="test", task="another", image=str(middle))])

    def remix(name, frozen):
        dest = tmp_path / name
        opts = build.mixer.MixOptions(out=dest, legacy_datasets=[str(preview / "train.jsonl")],
                                      frozen_evals=[frozen])
        code, report, isolation = build.mixer.build_mixture(opts)
        assert code == 0 and isolation["ok"]
        return list(build.lines(dest / "train.jsonl")), report

    clean, _ = remix("clean", tmp_path / "heldout.jsonl")
    assert len(clean) == 2 and any(len(r["meta"].get("obs_images", [])) == 3 for r in clean)
    filtered, report = remix("reserved", overlap)
    assert not filtered and report["eval_filter"]["by_dimension"]["related_episode"] == 1
    shutil.copyfile(tmp_path / "0.png", middle)
    invalid, report = remix("invalid", tmp_path / "heldout.jsonl")
    assert not invalid
    assert report["dropped"] == {"chunk_observation_hash_mismatch": 1, "incomplete_desktop_episode": 1}


def test_sequence_rechecks_pins_and_binds_review(tmp_path):
    cfg = _ordered_plan(tmp_path)
    m, work = run(tmp_path, cfg)
    first = cfg["items"][0]
    job = jobs.read(work / "plan.json")["jobs"][0]
    assert set(job["inputs"]) == {"image"} and "sequence" not in job
    with zipfile.ZipFile(work / "jobs/local" / (worker.sha(worker.packed(job)) + ".zip")) as z:
        assert set(z.namelist()) == {"job.json", "image"}
    review, rows = build.collect(m, work)
    assert review[0]["status"] == "pending"
    assert set(review[0]["observations"]) == {"image", "step_2", "step_3"}
    assert review[0]["binding"] != worker.sha(worker.packed(review[0]["result"]))
    assert rows[0]["target"]["actions"] == first["spec"]["actions"]
    assert rows[0]["history"] == [] and rows[0]["prev_image"] is None
    obs = first["sequence"]["observations"][0]
    shutil.copyfile(tmp_path / "4.png", obs["path"])
    with pytest.raises(ValueError, match="changed input"):
        run_pipeline(m, work, tmp_path / "preview")
    obs["sha256"] = worker.digest(tmp_path / "4.png")
    jobs.save(m, cfg)
    new = tmp_path / "new"
    jobs.prepare(m, new)
    jobs.local(new)
    updated, _ = build.collect(m, new)
    assert updated[0]["job"] == review[0]["job"]
    assert updated[0]["binding"] != review[0]["binding"]


def test_resumed_metrics_recheck_bytes_and_reported_pixels(tmp_path, monkeypatch):
    m, work = run(tmp_path, fixture(tmp_path))
    original = worker.metrics
    calls = []

    def measured(data, device):
        calls.append(worker.sha(data))
        return original(data, device)

    monkeypatch.setattr(worker, "metrics", measured)
    assert run_pipeline(m, work, tmp_path / "second")["resumed"] == 2
    assert len(calls) == 2
    cache = {}
    job = jobs.read(work / "plan.json")["jobs"][0]
    result, images = jobs.unpack(work, job, _metrics=cache)
    with pytest.raises(ValueError, match="media changed"):
        jobs.cpu_metrics(b"swapped", result["images"]["image"], cache)
    result["stats"]["image"]["rgb_sha256"] = "0" * 64
    with zipfile.ZipFile(work / "results" / (result["job"] + ".zip"), "w") as z:
        z.writestr("result.json", worker.packed(result))
        z.writestr("image", images["image"])
    with pytest.raises(ValueError, match="wrong observation"):
        jobs.unpack(work, job, _metrics=cache)


@pytest.mark.parametrize("desktop", [False, True])
def test_reviewed_build_and_gate(tmp_path, desktop):
    # Isolated test evidence only. Never write outside pytest's temporary directory.
    cfg = _ordered_plan(tmp_path) if desktop else fixture(tmp_path)
    m, out = run(tmp_path, cfg)
    review, _ = build.collect(m, out)
    for r in review:
        evidence = entry(tmp_path / "heldout.jsonl")
        jobs.save(tmp_path / (r["binding"] + ".json"), dict(
            reviewer="test", binding=r["binding"], steps_verified=True, outcome_verified=True,
            privacy_verified=True, training_rights_verified=True, license=evidence,
            private_use=evidence, outcome=evidence, confidence_evidence=evidence,
            label_source="human_verified", confidence=95))
    dest = tmp_path / "staging"
    assert build.build(m, out, dest, tmp_path)["mixed"] == 2
    mock = tmp_path / "fixture"
    spec = jobs.read(build.gate.build_mock_release_package(mock, mock=False))
    shutil.copytree(mock / "evidence", dest / "evidence")
    frozen = tmp_path / "heldout.jsonl"
    spec["frozen_evals"] = [dict(id="heldout", path=str(frozen), sha256=worker.digest(frozen), rows=1,
                                 image_roots=[str(tmp_path)])]
    reviews = dest / "evidence/reviewed_rows.jsonl"
    build.write_rows(reviews, [dict(r, decision="approved") for r in build.lines(dest / "review-template.jsonl")])
    spec["row_review"].update(manifest_sha256=worker.digest(reviews),
                              train_sha256=worker.digest(dest / "train.jsonl"))
    path = dest / "spec.json"
    jobs.save(path, spec)
    if desktop:
        blocked = build.gate.verify_release(path, package_dir=dest)
        assert "chunk_observation_outside_allowed_roots" in {b["code"] for b in blocked["blockers"]}
        spec["allowed_image_roots"].append("chunk-evidence")
        jobs.save(path, spec)
    try:
        assert build.release(dest, path)["verified"]
    except ValueError:
        if (dest / "verification.json").exists():
            print(jobs.read(dest / "verification.json")["blockers"][:6])
        raise
    assert build.gate.verify_release_manifest(dest / "release.json")["ok"]
    assert build.export(dest, tmp_path / "out.zip")["files"] == 4
    if desktop:
        rows = list(build.lines(dest / "train.jsonl"))
        chunk = next(r for r in rows if r["target_kind"] == "chunk")
        refs = intermediate_refs(chunk)
        assert len(refs) == 2 and "obs_images" not in chunk["meta"]
        assert {worker.digest(dest / ref) for ref in refs} == set(chunk["meta"]["intermediate_sha256"])
        with zipfile.ZipFile(tmp_path / "out.zip") as z:
            assert not any(f.startswith("chunk-evidence") for f in z.namelist())
            assert b"chunk-evidence" not in z.read("train.jsonl") + z.read("rlcd_pairs.jsonl")
            assert not set(chunk["meta"]["intermediate_sha256"]) & {worker.sha(z.read(f)) for f in z.namelist()}
        middle = dest / refs[0]
        audit = audit_isolation(rows, [dict(id="another", image=str(middle), task="other")],
                                resolve_images=lambda r: resolve_row_images(r, roots=[dest]))
        assert audit["overlap_counts"]["image"] == 1 and not audit["ok"]
        shutil.copyfile(tmp_path / "4.png", middle)
        report = build.gate.verify_release(path, package_dir=dest)
        assert "chunk_observation_hash_mismatch" in {b["code"] for b in report["blockers"]}
        assert not build.gate.verify_release_manifest(dest / "release.json")["ok"]
    (dest / "train.jsonl").write_bytes(b"")
    assert not build.gate.verify_release_manifest(dest / "release.json")["ok"]
    with pytest.raises(ValueError):
        build.export(dest, tmp_path / "swapped.zip")


def _batch_sample_review(path, **overrides):
    record = {
        "batch_id": "batch-1",
        "source_id": "fixture_public_source",
        "sample_size": 2,
        "passed_count": 2,
        "reviewer": "human reviewer",
        "reviewed_at": "2026-12-22",
        "decision": "approved",
        "method": "human_visual_review",
    }
    record.update(overrides)
    build.write_rows(path, [record])
    return path


def test_batch_sampled_staging_release_export_and_tamper(tmp_path):
    cfg = fixture(tmp_path)
    m, out = run(tmp_path, cfg)
    sample = _batch_sample_review(tmp_path / "sample_review.jsonl")
    dest = tmp_path / "batch_staging"
    result = build.build(
        m, out, dest, review_mode="batch_sampled", sample_review=sample
    )
    assert result["mixed"] == 2
    assert jobs.read(dest / "build.json")["review_mode"] == "batch_sampled_operator_review"
    intake = jobs.read(dest / "intake.json")
    assert intake["mode"] == "staging"
    assert intake["review_mode"] == "batch_sampled_operator_review"
    assert intake["batch_sample_review_summary"]["covered_sources"] == ["fixture_public_source"]
    assert (dest / "batch_sample_review.jsonl").is_file()
    assert (dest / "operator_audit.json").is_file()
    assert jobs.read(dest / "operator_audit.json")["confidence"]["missing"] == 2
    rows = list(build.lines(dest / "train.jsonl"))
    assert len(rows) == 2
    assert all(r["confidence"] is None for r in rows)
    assert all(r["target"]["confidence"] is None for r in rows)
    assert all(r["quality"] is None and r["reward"] is None and r["is_positive"] is None for r in rows)
    assert all(r["label_source"] == "operator_verified_source_log" for r in rows)

    mock = tmp_path / "fixture"
    spec = jobs.read(build.gate.build_mock_release_package(mock, mock=False))
    shutil.copytree(mock / "evidence", dest / "evidence")
    frozen = tmp_path / "heldout.jsonl"
    spec["frozen_evals"] = [
        dict(
            id="heldout",
            path=str(frozen),
            sha256=worker.digest(frozen),
            rows=1,
            image_roots=[str(tmp_path)],
        )
    ]
    reviews = dest / "evidence/reviewed_rows.jsonl"
    build.write_rows(
        reviews,
        [
            dict(r, decision="approved")
            for r in build.lines(dest / "review-template.jsonl")
        ],
    )
    spec["row_review"].update(
        {
            "method": "batch_sampled_operator_review",
            "manifest_sha256": worker.digest(reviews),
            "train_sha256": worker.digest(dest / "train.jsonl"),
            "operator_audit_file": "operator_audit.json",
            "operator_audit_sha256": worker.digest(dest / "operator_audit.json"),
            "sample_review_file": "batch_sample_review.jsonl",
            "sample_review_sha256": worker.digest(dest / "batch_sample_review.jsonl"),
            "sample_pass_rate_threshold": 0.95,
        }
    )
    spec["sources"][0]["private_training_use"]["scope"] = ["private_research_training"]
    spec["policy"] = {
        "min_confidence_coverage": 0.0,
        "allow_unlabeled_confidence_for_s2": True,
        "require_label_source": True,
        "require_rlcd": True,
        "min_rlcd_pairs": 1,
        "allowed_label_sources": [
            "human_verified",
            "operator_verified_source_log",
            "grounding_bbox_verified",
        ],
    }
    spec_path = dest / "spec.json"
    jobs.save(spec_path, spec)
    assert build.release(dest, spec_path)["verified"] is True
    assert build.gate.verify_release_manifest(dest / "release.json")["ok"] is True
    exported = build.export(dest, tmp_path / "batch-out.zip")
    assert exported["sha256"]

    sample2 = _batch_sample_review(tmp_path / "tamper_sample.jsonl")
    dest2 = tmp_path / "batch_tamper"
    build.build(m, out, dest2, review_mode="batch_sampled", sample_review=sample2)
    (dest2 / "batch_sample_review.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed batch_sample_review"):
        build.release(dest2, dest2 / "spec.json")


def test_batch_sampled_rejects_missing_source_signature_and_ocr_scores(tmp_path):
    cfg = fixture(tmp_path)
    m, out = run(tmp_path, cfg)
    with pytest.raises(ValueError, match="requires --sample-review"):
        build.build(m, out, tmp_path / "no_sample", review_mode="batch_sampled")

    bad_source = _batch_sample_review(tmp_path / "bad_source.jsonl", source_id="other_source")
    with pytest.raises(ValueError, match="sample_review_source_missing"):
        build.build(m, out, tmp_path / "bad_source_out", review_mode="batch_sampled",
                    sample_review=bad_source)

    low_rate = _batch_sample_review(tmp_path / "low_rate.jsonl", passed_count=1)
    with pytest.raises(ValueError, match="sample_review_pass_rate_below_threshold"):
        build.build(m, out, tmp_path / "low_rate_out", review_mode="batch_sampled",
                    sample_review=low_rate)

    no_reviewer = _batch_sample_review(tmp_path / "no_reviewer.jsonl")
    recs = list(build.lines(no_reviewer))
    recs[0].pop("reviewer")
    build.write_rows(no_reviewer, recs)
    with pytest.raises(ValueError, match="sample_review_reviewer_not_human"):
        build.build(m, out, tmp_path / "no_reviewer_out", review_mode="batch_sampled",
                    sample_review=no_reviewer)

    ocr_basis = _batch_sample_review(
        tmp_path / "ocr_basis.jsonl",
        outcome_source="ocr_score",
        ocr_score=0.99,
    )
    with pytest.raises(ValueError, match="sample_review_automated_metric_not_execution_success"):
        build.build(m, out, tmp_path / "ocr_out", review_mode="batch_sampled",
                    sample_review=ocr_basis)

    # CLI batch mode is wired through the same entry point arguments.
    good = _batch_sample_review(tmp_path / "good_cli.jsonl")
    cli_dest = tmp_path / "cli_batch"
    from training.dataflow import __main__ as cli

    monkey_argv = [
        "dataflow",
        "build",
        str(m),
        str(out),
        str(cli_dest),
        "--review-mode",
        "batch_sampled",
        "--sample-review",
        str(good),
    ]
    import sys

    old_argv = sys.argv
    try:
        sys.argv = monkey_argv
        cli.main()
    finally:
        sys.argv = old_argv
    assert jobs.read(cli_dest / "intake.json")["review_mode"] == "batch_sampled_operator_review"
