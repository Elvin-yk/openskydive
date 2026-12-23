from __future__ import annotations

import json
import hashlib
from pathlib import Path

from PIL import Image, ImageOps

from training import check_eval_isolation as isolation
from training import v2_data_mixer as mixer
from training.check_eval_isolation import (
    audit_isolation,
    base_task_id,
    load_dataset,
    main,
    normalize_task_text,
    resolve_image_path,
    resolve_row_images,
    row_image_refs,
)


def test_normalize_and_base_id():
    assert normalize_task_text("Open Settings\nPrevious actions: click (1,2)") == "Open Settings"
    assert normalize_task_text("  Open   Settings  ") == "Open Settings"
    assert base_task_id("videocua_7-ZIP_63824-s3") == "videocua_7-ZIP_63824"
    assert base_task_id("x-s1-chunk2") == "x"


def test_empty_eval_and_chunk_dependencies_are_blocking(tmp_path):
    frames = [tmp_path / f"{i}.png" for i in range(3)]
    for i, frame in enumerate(frames):
        frame.write_bytes(bytes([i]))
    train = [{"id": "new", "image": frames[0], "meta": {
        "obs_images": [frames[0], frames[1]], "member_single_ids": ["held-s0002"]
    }}]
    assert not audit_isolation(train, [])["ok"]
    held = [{"id": "other", "image": frames[1]}, {"id": "held-l0001", "image": frames[2]}]
    report = audit_isolation(train, held)
    assert not report["ok"]
    assert report["overlap_counts"]["image"] == report["overlap_counts"]["base_task_id"] == 1


def test_imported_pixels_are_isolated_across_formats_and_all_observations(tmp_path):
    original, imported, other = [tmp_path / name for name in ("held.jpg", "new.png", "other.png")]
    source = Image.new("RGB", (16, 8), "green")
    source.putpixel((0, 0), (255, 0, 0))
    exif = source.getexif()
    exif[274] = 6
    source.save(original, exif=exif)
    with Image.open(original) as image:
        observed = ImageOps.exif_transpose(image).convert("RGB")
    assert observed.size == (8, 16)
    observed.save(imported)
    observed.putpixel((0, 0), (255, 255, 255))
    observed.save(other)
    held = [{"id": "held", "image": str(original)}]
    index = mixer.build_eval_filter_index([
        mixer.EvalSet("held", "frozen_eval", held, [tmp_path], tmp_path / "eval.jsonl")
    ])
    inspector = mixer.ImageInspector()
    clean = {"id": "fresh", "image": str(other)}
    assert audit_isolation([clean], held)["ok"]
    assert not mixer.match_eval_filter(clean, index, inspector)
    for fields, reason in [
        ({"image": str(imported)}, "image"),
        ({"prev_image": str(imported)}, "prev_image"),
        ({"prev_image_path": str(imported)}, "prev_image"),
        ({"images": [{"path": str(imported)}]}, "image"),
        ({"meta": {"obs_images": [str(other), str(imported)]}}, "image"),
        ({"image": str(original), "meta": {"obs_images": [str(imported)]}}, "image"),
    ]:
        row = {**clean, **fields}
        assert mixer.match_eval_filter(row, index, inspector) == [reason]
        report = audit_isolation([row], held)
        assert not report["ok"]
        assert report["overlap_counts"] == dict(image=1, id=0, base_task_id=0, task_text=0)
        assert report["overlap_ids"]["image"] == ["fresh"]


def test_pixel_cache_preserves_shape_and_rechecks_bytes_across_eval_sets(tmp_path):
    train, held = tmp_path / "train.png", tmp_path / "held.png"
    Image.new("RGB", (3, 4), "orange").save(train)
    Image.new("RGB", (4, 3), "orange").save(held)
    cache = {}
    args = [{"image": train}], [{"image": held}]
    assert audit_isolation(*args, _pixel_cache=cache)["ok"]
    Image.new("RGB", (4, 3), "orange").save(train, compress_level=0)
    assert train.read_bytes() != held.read_bytes()
    assert not audit_isolation(*args, _pixel_cache=cache)["ok"]


def test_identity_reuse_across_stages_is_keyed_by_content(tmp_path, monkeypatch):
    first, copy = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (12, 8), "green").save(first)
    copy.write_bytes(first.read_bytes())
    calls = []
    original = isolation.pixel_identity

    def measured(path):
        calls.append(1)
        return original(path)

    monkeypatch.setattr(isolation, "pixel_identity", measured)
    cache = {}
    held = [{"id": "reserved", "image": str(first)}]
    index = mixer.build_eval_filter_index([
        mixer.EvalSet("held", "frozen_eval", held, [tmp_path], tmp_path / "eval.jsonl")
    ], _pixel_cache=cache)
    assert mixer.ImageInspector(pixel_cache=cache).pixels(copy) in index.pixels
    assert not audit_isolation([{"image": copy}], held, _pixel_cache=cache)["ok"]
    assert len(calls) == 1
    Image.new("RGB", (12, 8), "blue").save(copy)
    assert audit_isolation([{"image": copy}], held, _pixel_cache=cache)["ok"]
    assert len(calls) == 2


def test_intermediate_digests_require_the_right_file_at_each_position(tmp_path):
    folder = tmp_path / "chunk-evidence"
    folder.mkdir()
    keys = [hashlib.sha256(data).hexdigest() for data in (b"second", b"third")]
    for key, data in zip(keys, (b"second", b"third")):
        (folder / key).write_bytes(data)
    (tmp_path / "first").write_bytes(b"current")
    (tmp_path / "held").write_bytes(b"other")
    row = dict(id="triple", image="first", meta=dict(intermediate_sha256=keys))

    def check():
        return audit_isolation([row], [dict(id="other", image=tmp_path / "held")],
                               resolve_images=lambda r: resolve_row_images(r, roots=[tmp_path]))

    assert check()["ok"]
    (folder / keys[0]).write_bytes(b"third")
    (folder / keys[1]).write_bytes(b"second")
    assert not check()["ok"]
    row["meta"]["intermediate_sha256"] = ["../held", keys[0]]
    assert row_image_refs(row) == ["first"] and not check()["ok"]


def test_audit_isolation_detects_all_four_leak_dimensions(tmp_path: Path):
    (tmp_path / "a.png").write_bytes(b"same image bytes")
    (tmp_path / "b.png").write_bytes(b"different bytes")
    eval_rows = [{"id": "task_1", "task_id": "task_1", "image": "a.png", "task": "Click Save\nPrevious actions: x"}]
    train_rows = [
        {"id": "other", "image": "b.png", "task": "Clean task"},  # no overlap
    ]

    def resolve(row):
        return tmp_path / row["image"]

    report = audit_isolation(train_rows, eval_rows, resolve_image=resolve)
    assert report["ok"] is True
    assert report["overlap_counts"] == {"image": 0, "id": 0, "base_task_id": 0, "task_text": 0}

    leak = audit_isolation(
        [
            {"id": "task_1", "image": "b.png", "task": "Other"},
            {"id": "other2", "image": "a.png", "task": "Other"},
            {"id": "task_1-s2", "image": "b.png", "task": "Other"},
            {"id": "x", "image": "b.png", "task": "Click Save"},
        ],
        eval_rows,
        resolve_image=resolve,
    )
    assert not leak["ok"]
    assert all(v >= 1 for v in leak["overlap_counts"].values())
    assert "task_1" in leak["overlap_ids"]["id"]


def test_row_image_refs_and_variants(tmp_path: Path):
    (tmp_path / "shared.png").write_bytes(b"shared image bytes")
    (tmp_path / "other.png").write_bytes(b"other image bytes")
    (tmp_path / "third.png").write_bytes(b"third image bytes")
    eval_row = {
        "id": "eval-1",
        "task_id": "eval-1",
        "image": "shared.png",
        "task": "Eval task text",
    }

    def resolve(row):
        return resolve_row_images(row, roots=[tmp_path])

    variants = [
        {"image_path": "shared.png"},
        {"prev_image": "shared.png"},
        {"prev_image_path": "shared.png"},
        {"images": ["shared.png"]},
        {"images": [{"path": "shared.png"}]},
        {"images": [{"image": "shared.png"}]},
        {"images": [{"image_path": "shared.png"}]},
        {"images": [{"file": "shared.png"}]},
    ]
    for index, variant in enumerate(variants):
        train_row = {"id": f"train-{index}", "task": "Train task text", **variant}
        refs = row_image_refs(train_row)
        assert "shared.png" in refs
        report = audit_isolation([train_row], [eval_row], resolve_image=resolve)
        assert report["ok"] is False, variant
        assert report["overlap_counts"]["image"] == 1, variant
        assert report["overlap_counts"]["id"] == 0, variant
        assert report["overlap_counts"]["base_task_id"] == 0, variant
        assert report["overlap_counts"]["task_text"] == 0, variant
        assert f"train-{index}" in report["overlap_ids"]["image"]
        assert report["counts"]["train"]["images_hashed"] == 1, variant
        assert report["counts"]["eval"]["images_hashed"] == 1, variant
        assert report["train_missing_images"] == [], variant
        assert report["eval_missing_images"] == [], variant

    # Multi-frame row: every frame is hashed and checked, even nested dicts.
    multi_train = {
        "id": "train-multi",
        "images": ["other.png", {"image_path": "shared.png"}, {"file": "third.png"}],
        "task": "Train task text",
    }
    report = audit_isolation([multi_train], [eval_row], resolve_image=resolve)
    assert report["overlap_counts"]["image"] == 1
    assert report["counts"]["train"]["images_hashed"] == 3
    assert report["counts"]["train"]["image_references"] == 3


def test_missing_train_image_fails_closed(tmp_path: Path):
    (tmp_path / "eval.png").write_bytes(b"eval bytes")
    eval_row = {"id": "eval-1", "image": "eval.png", "task": "Eval task"}
    train_row = {"id": "train-1", "image": "missing_train.png", "task": "Train task"}

    def resolve(row):
        return resolve_row_images(row, roots=[tmp_path])

    report = audit_isolation([train_row], [eval_row], resolve_image=resolve)
    assert report["ok"] is False
    assert report["overlap_counts"] == {"image": 0, "id": 0, "base_task_id": 0, "task_text": 0}
    assert report["train_missing_image_count"] == 1
    assert any("missing_train.png" in item for item in report["train_missing_images"])
    assert str(tmp_path / "missing_train.png") in report["train_missing_images"]
    assert report["eval_missing_images"] == []


def test_missing_eval_image_fails_closed(tmp_path: Path):
    (tmp_path / "train.png").write_bytes(b"train bytes")
    eval_row = {"id": "eval-1", "image": "missing_eval.png", "task": "Eval task"}
    train_row = {"id": "train-1", "image": "train.png", "task": "Train task"}

    def resolve(row):
        return resolve_row_images(row, roots=[tmp_path])

    report = audit_isolation([train_row], [eval_row], resolve_image=resolve)
    assert report["ok"] is False
    assert report["overlap_counts"] == {"image": 0, "id": 0, "base_task_id": 0, "task_text": 0}
    assert report["train_missing_images"] == []
    assert report["eval_missing_image_count"] == 1
    assert any("missing_eval.png" in item for item in report["eval_missing_images"])
    assert str(tmp_path / "missing_eval.png") in report["eval_missing_images"]


def test_row_without_image_reference_fails_closed(tmp_path: Path):
    (tmp_path / "eval.png").write_bytes(b"eval bytes")
    eval_row = {"id": "eval-1", "image": "eval.png", "task": "Eval task"}
    train_row = {"id": "train-no-image", "task": "Train task"}

    def resolve(row):
        return resolve_row_images(row, roots=[tmp_path])

    report = audit_isolation([train_row], [eval_row], resolve_image=resolve)
    assert report["ok"] is False
    assert report["train_missing_image_count"] == 1
    assert "train-no-image" in report["train_missing_images"][0]


def test_relative_path_resolution_helper(tmp_path: Path, monkeypatch):
    # v6_real style: images relative to the source file directory.
    v6_dir = tmp_path / "data" / "v6_real"
    (v6_dir / "images").mkdir(parents=True)
    v6_image = v6_dir / "images" / "a.png"
    v6_image.write_bytes(b"a")
    v6_file = v6_dir / "train.jsonl"
    v6_file.write_text("", encoding="utf-8")
    assert resolve_image_path("images/a.png", source_file=v6_file) == v6_image

    # mopd_clean teacher style: ../../ path relative to teacher file directory.
    teacher_dir = tmp_path / "data" / "mopd_clean" / "teacher_grounding"
    teacher_dir.mkdir(parents=True)
    teacher_file = teacher_dir / "train.jsonl"
    teacher_file.write_text("", encoding="utf-8")
    gc_image = tmp_path / "data" / "groundcua_1080" / "images" / "b.png"
    gc_image.parent.mkdir(parents=True)
    gc_image.write_bytes(b"b")
    assert (
        resolve_image_path(
            "../../groundcua_1080/images/b.png", source_file=teacher_file
        )
        == gc_image
    )

    # mopd_clean eval style: path relative to an ancestor (TMP/data).
    eval_file = tmp_path / "data" / "mopd_clean" / "eval_grounding.jsonl"
    eval_file.write_text("", encoding="utf-8")
    assert (
        resolve_image_path("groundcua_1080/images/b.png", source_file=eval_file)
        == gc_image
    )

    # Explicit roots are searched before file-relative roots.
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_a.mkdir()
    root_b.mkdir()
    (root_a / "shared.png").write_bytes(b"a")
    (root_b / "shared.png").write_bytes(b"b")
    assert (
        resolve_image_path("shared.png", roots=[root_b, root_a])
        == root_b / "shared.png"
    )

    # Explicit root for OSWorld-G benchmark/images style.
    osw_root = tmp_path / "osworld_g" / "extracted" / "OSWorld-G-main" / "benchmark" / "images"
    osw_root.mkdir(parents=True)
    osw_image = osw_root / "shot.png"
    osw_image.write_bytes(b"shot")
    assert resolve_image_path("shot.png", roots=[osw_root]) == osw_image

    # cwd fallback.
    cwd_image = tmp_path / "cwd.png"
    cwd_image.write_bytes(b"cwd")
    monkeypatch.chdir(tmp_path)
    assert resolve_image_path("cwd.png") == tmp_path / "cwd.png"

    assert resolve_image_path("does_not_exist.png", roots=[root_a]) is None

    # Row-level helper also picks up the source file attached by CLI loading.
    row = {"image": "images/a.png", "_source_file": str(v6_file)}
    assert resolve_row_images(row) == [v6_image]


def test_multiframe_row_overlap_flagged_once_per_dimension(tmp_path: Path):
    for name in ("e1.png", "e2.png", "other.png"):
        (tmp_path / name).write_bytes(f"{name} bytes".encode())
    eval_rows = [
        {
            "id": "eval-1",
            "images": ["e1.png", {"image_path": "e2.png"}],
            "task": "Eval task",
        }
    ]
    train_rows = [
        {
            "id": "train-1",
            "image": "other.png",
            "prev_image_path": "e1.png",
            "images": ["e2.png"],
            "task": "Train task",
        }
    ]

    def resolve(row):
        return resolve_row_images(row, roots=[tmp_path])

    report = audit_isolation(train_rows, eval_rows, resolve_image=resolve)
    assert report["ok"] is False
    assert report["overlap_counts"]["image"] == 1
    assert report["overlap_ids"]["image"] == ["train-1"]
    assert report["counts"]["eval"]["images_hashed"] == 2
    assert report["counts"]["train"]["images_hashed"] == 3
    assert report["counts"]["train"]["image_references"] == 3


def test_task_text_overlap_strict_and_ignorable(tmp_path: Path):
    (tmp_path / "train.png").write_bytes(b"train bytes")
    (tmp_path / "eval.png").write_bytes(b"eval bytes")
    eval_row = {"id": "eval-1", "image": "eval.png", "task": "Click the button labeled \"OK\"."}
    train_row = {"id": "train-1", "image": "train.png", "task": "Click the button labeled \"OK\"."}

    def resolve(row):
        return resolve_row_images(row, roots=[tmp_path])

    strict = audit_isolation([train_row], [eval_row], resolve_image=resolve)
    assert strict["ok"] is False
    assert strict["overlap_counts"] == {
        "image": 0,
        "id": 0,
        "base_task_id": 0,
        "task_text": 1,
    }

    relaxed = audit_isolation(
        [train_row], [eval_row], resolve_image=resolve, ignore_task_text=True
    )
    assert relaxed["ok"] is True
    assert relaxed["ignore_task_text"] is True
    assert relaxed["overlap_counts"]["task_text"] == 1
    assert relaxed["overlap_ids"]["task_text"] == ["train-1"]


def test_load_dataset_json_array_and_jsonl(tmp_path: Path):
    train_json = tmp_path / "OSWorld-G.train.json"
    train_json.write_text(
        json.dumps(
            [
                {"id": "a", "image_path": "a.png", "instruction": "A"},
                {"id": "b", "image_path": "b.png", "instruction": "B"},
            ]
        ),
        encoding="utf-8",
    )
    rows = load_dataset(train_json)
    assert [row["id"] for row in rows] == ["a", "b"]
    assert rows[0]["image_path"] == "a.png"

    eval_jsonl = tmp_path / "dev100_source.jsonl"
    eval_jsonl.write_text(
        json.dumps({"id": "e", "image_path": "e.png", "instruction": "E"}) + "\n\n",
        encoding="utf-8",
    )
    eval_rows = load_dataset(eval_jsonl)
    assert eval_rows == [{"id": "e", "image_path": "e.png", "instruction": "E"}]


def test_cli_json_array_cli_root_and_exit_codes(tmp_path: Path, capsys):
    # JSON array train file and JSONL eval file, with images in an explicit root
    # matching the OSWorld-G clean layout.
    clean_dir = tmp_path / "osworld_g" / "clean"
    clean_dir.mkdir(parents=True)
    images_root = (
        tmp_path
        / "osworld_g"
        / "extracted"
        / "OSWorld-G-main"
        / "benchmark"
        / "images"
    )
    images_root.mkdir(parents=True)
    (images_root / "train.png").write_bytes(b"train bytes")
    (images_root / "eval.png").write_bytes(b"eval bytes")

    train_json = clean_dir / "OSWorld-G.train.json"
    train_json.write_text(
        json.dumps(
            [
                {
                    "id": "train-1",
                    "image_path": "train.png",
                    "instruction": "Train task",
                }
            ]
        ),
        encoding="utf-8",
    )
    eval_jsonl = clean_dir / "dev100_source.jsonl"
    eval_jsonl.write_text(
        json.dumps(
            {
                "id": "eval-1",
                "image_path": "eval.png",
                "instruction": "Eval task",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"
    code = main(
        [
            "--train",
            str(train_json),
            "--eval",
            str(eval_jsonl),
            "--root",
            str(images_root),
            "--report",
            str(report_path),
        ]
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "OK" in output
    assert "train_images_hashed=1" in output
    assert "eval_images_hashed=1" in output
    assert "train_missing=0" in output
    assert "eval_missing=0" in output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["ok"] is True
    file_report = report["files"][str(train_json)]
    assert file_report["counts"]["train"]["images_hashed"] == 1
    assert file_report["counts"]["eval"]["images_hashed"] == 1
    assert file_report["train_missing_images"] == []
    assert file_report["eval_missing_images"] == []

    # Overlap -> exit 1.
    leak_train = clean_dir / "leak.json"
    leak_train.write_text(
        json.dumps(
            [
                {
                    "id": "train-2",
                    "image_path": "eval.png",
                    "instruction": "Different task",
                }
            ]
        ),
        encoding="utf-8",
    )
    leak_code = main(
        [
            "--train",
            str(leak_train),
            "--eval",
            str(eval_jsonl),
            "--root",
            str(images_root),
        ]
    )
    leak_out = capsys.readouterr().out
    assert leak_code == 1
    assert "FAIL" in leak_out
    assert "'image': 1" in leak_out

    # Missing train image -> exit 1.
    missing_train = clean_dir / "missing.jsonl"
    missing_train.write_text(
        json.dumps(
            {
                "id": "train-3",
                "image_path": "absent.png",
                "instruction": "Different task",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    missing_code = main(
        [
            "--train",
            str(missing_train),
            "--eval",
            str(eval_jsonl),
            "--root",
            str(images_root),
        ]
    )
    assert missing_code == 1
    assert "FAIL" in capsys.readouterr().out

    # Task-text-only collision: strict fails, --ignore-task-text succeeds but
    # still reports the informational text overlap.
    same_task_train = clean_dir / "same_task.json"
    same_task_train.write_text(
        json.dumps(
            [
                {
                    "id": "train-4",
                    "image_path": "train.png",
                    "instruction": "Eval task",
                }
            ]
        ),
        encoding="utf-8",
    )
    strict_code = main(
        [
            "--train",
            str(same_task_train),
            "--eval",
            str(eval_jsonl),
            "--root",
            str(images_root),
        ]
    )
    assert strict_code == 1
    capsys.readouterr()
    relaxed_report = tmp_path / "relaxed.json"
    relaxed_code = main(
        [
            "--train",
            str(same_task_train),
            "--eval",
            str(eval_jsonl),
            "--root",
            str(images_root),
            "--ignore-task-text",
            "--report",
            str(relaxed_report),
        ]
    )
    assert relaxed_code == 0
    relaxed_data = json.loads(relaxed_report.read_text(encoding="utf-8"))
    assert relaxed_data["ok"] is True
    assert (
        relaxed_data["files"][str(same_task_train)]["overlap_counts"]["task_text"]
        == 1
    )
