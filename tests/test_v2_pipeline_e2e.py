"""CPU end-to-end test: v2 mixer -> tiny mock trainer (sft+mtp1-3) -> evaluator.

Runs entirely on CPU with the deterministic mock-tiny Qwen3.5-like model. It
builds a tiny video-pipeline-style drawing/annotation/game dataset, builds the
protocol-v2 training mixture (including generated 3-action chunks and RLCD
negatives), trains SFT then three staged MTP layers, and runs the evaluator
with calibration export.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from PIL import Image

from openskydive.action_codec_v2 import encode_chunk_v2
from openskydive.actions import Action
from openskydive.compact_v2 import encode_action_compact_v2
from openskydive.confidence import LengthCalibrator
from training import eval_omni_v2 as evaluator
from training import train_omni_v2 as trainer
from training import v2_data_mixer as mixer


def _image(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)
    return path


def _compact_line(action: dict, confidence: float | None = None) -> str:
    line = encode_action_compact_v2(action)
    if confidence is not None:
        line += f" conf={confidence:.1f}"
    return line


def _video_row(
    *,
    rid: str,
    task_id: str,
    step: int,
    image: str,
    task: str,
    action: dict,
    confidence: float,
    domain: str,
    ts: float,
    frame: int,
    history: list[str] | None = None,
) -> dict:
    compact = _compact_line(action, confidence)
    return {
        "id": rid,
        "task_id": task_id,
        "episode_id": task_id.split("-t")[0],
        "split": "train",
        "domain": domain,
        "category": domain,
        "platform": "Krita",
        "lang": "en",
        "modality": "text",
        "task": task,
        "instruction": task,
        "image": image,
        "audio": None,
        "history": list(history or []),
        "target_kind": "single",
        "coord_space": "norm1000",
        "target": {
            "thought": "",
            "message": "",
            "action": action,
            "compact": compact,
            "confidence": confidence,
            "coord_space": "norm1000",
        },
        "target_structured": {
            "instruction": task,
            "action": action,
            "compact": compact,
            "confidence": confidence,
            "thought": "",
        },
        "step": step,
        "screen_size": [64, 64],
        "prev_image": None,
        "meta": {
            "source_video": "e2e_pilot",
            "timestamp_s": ts,
            "obs_frame_index": frame,
            "frame_index": frame + 1,
            "confidence": confidence,
        },
    }


def _video_chunk_row(
    *,
    rid: str,
    task_id: str,
    image: str,
    task: str,
    actions: list[dict],
    confidence: float,
    domain: str,
) -> dict:
    lines = [encode_action_compact_v2(action) for action in actions]
    lines[-1] += f" conf={confidence:.1f}"
    compact = "\n".join(lines)
    return {
        "id": rid,
        "task_id": task_id,
        "episode_id": task_id.split("-t")[0],
        "split": "eval",
        "domain": domain,
        "category": domain,
        "platform": "Krita",
        "lang": "en",
        "modality": "text",
        "task": task,
        "instruction": task,
        "image": image,
        "audio": None,
        "history": [],
        "target_kind": "chunk",
        "chunk_len": len(actions),
        "chunk_kind": "next_actions" if len(actions) > 1 else "single",
        "coord_space": "norm1000",
        "target": {
            "thought": "",
            "message": "",
            "actions": actions,
            "compact": compact,
            "compact_lines": lines,
            "confidence": confidence,
            "coord_space": "norm1000",
        },
        "target_structured": {
            "instruction": task,
            "actions": actions,
            "compact": compact,
            "confidence": confidence,
            "thought": "",
        },
        "step": 1,
        "screen_size": [64, 64],
        "prev_image": None,
        "meta": {
            "source_video": "e2e_eval",
            "chunk_kind": "next_actions" if len(actions) > 1 else "single",
            "confidence": confidence,
        },
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _make_video_dataset(root: Path) -> Path:
    images = root / "images"
    train_rows: list[dict] = []

    ink_action = {
        "type": "ink",
        "tool": "pen",
        "points": [[100, 100], [220, 240], [340, 380]],
        "color": "#ff4d4d",
        "width": 4,
    }
    for step in range(1, 5):
        image = f"images/ink_{step}.png"
        _image(root / image, (30 + step * 20, 50, 80))
        train_rows.append(
            _video_row(
                rid=f"ink-t001-s{step}",
                task_id="ink-t001",
                step=step,
                image=image,
                task="Continue painting the red diagonal stroke in Krita.",
                action=ink_action,
                confidence=70.0 + step * 5.0,
                domain="drawing",
                # Contiguous video observations at 5 fps.
                ts=step / 5,
                frame=step,
                history=[],
            )
        )

    vector_actions = [
        {"type": "annotate", "shape": "line", "x": 80, "y": 120, "to_x": 700, "to_y": 120, "color": "#ffd633", "width": 3},
        {"type": "annotate", "shape": "rect", "x": 200, "y": 260, "to_x": 620, "to_y": 700, "color": "#4dd2ff", "width": 2},
    ]
    for step, action in enumerate(vector_actions, start=1):
        image = f"images/vec_{step}.png"
        _image(root / image, (80, 60 + step * 30, 120))
        train_rows.append(
            _video_row(
                rid=f"vec-t001-s{step}",
                task_id="vec-t001",
                step=step,
                image=image,
                task="Draw a yellow guide line and a blue rectangle.",
                action=action,
                confidence=84.0,
                domain="vector_annotation",
                ts=10.0 + step,
                frame=100 + step * 10,
                history=[],
            )
        )

    game_actions = [
        {"type": "click", "x": 200, "y": 300, "label": "tile 2"},
        {"type": "key", "keys": "left"},
    ]
    for step, action in enumerate(game_actions, start=1):
        image = f"images/game_{step}.png"
        _image(root / image, (40, 90, 40 + step * 20))
        train_rows.append(
            _video_row(
                rid=f"game-t001-s{step}",
                task_id="game-t001",
                step=step,
                image=image,
                task="Play the 2048 board by merging left.",
                action=action,
                confidence=78.0,
                domain="game",
                ts=20.0 + step,
                frame=200 + step * 10,
                history=[],
            )
        )
    _write_jsonl(root / "train.jsonl", train_rows)

    eval_rows: list[dict] = []
    click = {"type": "click", "x": 320, "y": 480, "label": "target"}
    line = {"type": "annotate", "shape": "line", "x": 100, "y": 100, "to_x": 500, "to_y": 100}
    circle = {"type": "annotate", "shape": "circle", "x": 500, "y": 500, "radius": 120}
    specs = [
        (1, [click], "eval-t001", "drawing"),
        (1, [click], "eval-t002", "vector_annotation"),
        (2, [click, line], "eval-t003", "vector_annotation"),
        (2, [click, circle], "eval-t004", "drawing"),
        (3, [click, line, circle], "eval-t005", "vector_annotation"),
        (3, [click, click, line], "eval-t006", "game"),
    ]
    for index, (chunk_len, actions, task_id, domain) in enumerate(specs, start=1):
        image = f"images/eval_{index}.png"
        _image(root / image, (100 + index * 10, 100, 200 - index * 5))
        if chunk_len == 1:
            eval_rows.append(
                _video_row(
                    rid=f"{task_id}-s1",
                    task_id=task_id,
                    step=1,
                    image=image,
                    task=f"Eval task {index}: click the target.",
                    action=actions[0],
                    confidence=70.0 + index,
                    domain=domain,
                    ts=float(index),
                    frame=index * 10,
                    history=[],
                ) | {"split": "eval"}
            )
        else:
            eval_rows.append(
                _video_chunk_row(
                    rid=f"{task_id}-c001",
                    task_id=task_id,
                    image=image,
                    task=f"Eval task {index}: perform the next {chunk_len} actions.",
                    actions=actions,
                    confidence=70.0 + index,
                    domain=domain,
                )
            )
    _write_jsonl(root / "eval.jsonl", eval_rows)
    return root


def _run_stage(args: list[str], capsys, label: str) -> None:
    code = trainer.main(args)
    captured = capsys.readouterr()
    assert code == 0, f"{label} failed:\nSTDOUT:\n{captured.out}\nSTDERR:\n{captured.err}"


def test_full_mixer_train_stages_eval_calibrator_e2e(tmp_path: Path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    video_dir = _make_video_dataset(tmp_path / "video")
    mix_dir = tmp_path / "mix"

    mix_code = mixer.main(
        [
            "--video-dataset",
            str(video_dir),
            "--out",
            str(mix_dir),
            "--mixture-size",
            "12",
            "--domain-targets",
            "grounding=0.2,multistep_gui=0.2,drawing_ink=0.3,vector_annotation=0.2,game_action=0.1",
            "--rlcd-negatives",
            "2",
            "--seed",
            "11",
        ]
    )
    assert mix_code == 0
    mix_report = json.loads((mix_dir / "mix_report.json").read_text(encoding="utf-8"))
    isolation = json.loads((mix_dir / "isolation_report.json").read_text(encoding="utf-8"))
    assert isolation["ok"] is True
    assert mix_report["mixture_size_actual"] == 12
    assert mix_report["valid_counts"]["train_after_mixture"] == 12
    assert mix_report["mtp_stats"]["generated_by_len"].get("3", 0) >= 1
    assert mix_report["rlcd_stats"]["total_negatives"] >= 12
    train_rows = [
        json.loads(line)
        for line in (mix_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(train_rows) == 12
    assert any(row["chunk_len"] == 3 for row in train_rows)
    assert any(row.get("rlcd_negatives") for row in train_rows)
    for row in train_rows:
        assert mixer.validate_roundtrips(row)
    eval_rows = [
        json.loads(line)
        for line in (mix_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(eval_rows) == 6
    assert {row["chunk_len"] for row in eval_rows} == {1, 2, 3}

    # -- Tiny mock VLM SFT -------------------------------------------------
    sft_dir = tmp_path / "ckpt" / "sft"
    _run_stage(
        [
            "--data",
            str(mix_dir),
            "--model",
            "mock-tiny",
            "--output",
            str(sft_dir),
            "--stage",
            "sft",
            "--output-format",
            "action_tokens",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--epochs",
            "1",
            "--max-steps",
            "2",
            "--rlcd-weight",
            "0.1",
            "--seed",
            "42",
        ],
        capsys,
        "sft",
    )
    meta = json.loads((sft_dir / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["vocab_size"] - meta["old_vocab_size"] == 2052
    assert (sft_dir / "confidence_head.pt").is_file()
    assert (sft_dir / "adapter").is_dir()
    step_lines = [
        json.loads(line)
        for line in (sft_dir / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    required = {
        "timestamp", "stage", "step", "epoch", "total_loss", "action_loss",
        "mtp_loss", "conf_loss", "rlcd_loss", "mtp_weight", "lr", "grad_norm",
        "tokens_per_sec", "peak_vram_gb",
    }
    assert len(step_lines) == 2
    for entry in step_lines:
        assert required <= set(entry)
        assert entry["stage"] == "sft"
        assert entry["rlcd_loss"] > 0.0
        assert entry["action_loss"] > 0.0
        assert entry["conf_loss"] >= 0.0

    # -- Staged MTP: mtp1 -> mtp2 -> mtp3 ---------------------------------
    stage_dirs = {"sft": sft_dir}
    previous = sft_dir
    for stage in ("mtp1", "mtp2", "mtp3"):
        out_dir = tmp_path / "ckpt" / stage
        _run_stage(
            [
                "--data",
                str(mix_dir),
                "--model",
                "mock-tiny",
                "--output",
                str(out_dir),
                "--stage",
                stage,
                "--init-from",
                str(previous),
                "--output-format",
                "action_tokens",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--epochs",
                "1",
                "--max-steps",
                "1",
                "--seed",
                "42",
            ],
            capsys,
            stage,
        )
        stage_dirs[stage] = out_dir
        previous = out_dir
        stack_meta = json.loads((out_dir / "model_meta.json").read_text(encoding="utf-8"))
        assert stack_meta["trained_layers"] == int(stage[-1])
        assert stack_meta["has_mtp_stack"] is True
    final_ckpt = stage_dirs["mtp3"]
    import torch  # local import: only available in the train venv

    saved_stack = torch.load(final_ckpt / "mtp_stack.pt", map_location="cpu", weights_only=False)
    assert saved_stack["num_layers"] == 3
    assert saved_stack["trained_layers"] == 3
    assert all(
        key.startswith(("mtp_layers.0.", "mtp_layers.1.", "mtp_layers.2."))
        for key in saved_stack["state_dict"]
    )

    # -- Evaluator on mixer eval rows + GUI fixture + calibration export ---
    # Tiny GUI benchmark manifest using a fixture image.
    gui_image = "images/eval_1.png"
    gc73 = tmp_path / "gc73.jsonl"
    _write_jsonl(
        gc73,
        [
            {
                "id": "gui-1",
                "image": gui_image,
                "prompt": "Click the target.",
                "task": "Click the target.",
                "screen_size": [64, 64],
                "bbox": [16, 16, 48, 48],
                "point": [32, 32],
                "target_label": "target",
                "platform": "fixture",
            }
        ],
    )
    # Explicit rollout labels guarantee calibration tables for all lengths.
    cal_jsonl = tmp_path / "calibration_rollouts.jsonl"
    cal_rows = []
    for n_actions in (1, 2, 3):
        for confidence, success in ((92.0, True), (40.0, False)):
            cal_rows.append(
                {
                    "raw_confidence": confidence,
                    "n_actions": n_actions,
                    "success": success,
                }
            )
    _write_jsonl(cal_jsonl, cal_rows)

    report_path = tmp_path / "eval_report.json"
    calibrator_path = tmp_path / "length_calibrator.json"
    code = evaluator.main(
        [
            "--model",
            "mock-tiny",
            "--checkpoint",
            str(final_ckpt),
            "--gc73",
            str(gc73),
            "--eval-domains",
            str(mix_dir),
            "--image-root",
            str(video_dir),
            "--calibration-jsonl",
            str(cal_jsonl),
            "--fit-calibrator",
            str(calibrator_path),
            "--output",
            str(report_path),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--max-new-tokens",
            "8",
        ]
    )
    assert code == 0
    capsys.readouterr()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["output_format"] == "action_tokens"
    assert report["overall_gui"]["n"] == 1
    assert "bbox_hit" in report["overall_gui"]
    assert report["v2"]["overall"]["n"] == 6
    assert {"1", "2", "3"} <= set(report["v2"]["by_chunk_len"])
    assert report["mtp"]["loaded"] is True
    assert report["mtp"]["measurement"] == "teacher_forced_token_accuracy"
    assert report["mtp"]["decoding_speedup_measured"] is False
    assert len(report["mtp"]["layers"]) == 3
    for layer in report["mtp"]["layers"]:
        assert layer["n_positions"] > 0
        assert 0.0 <= layer["top1"] <= 1.0
        assert 0.0 <= layer["top3"] <= 1.0
    assert calibrator_path.is_file()
    raw_cal = json.loads(calibrator_path.read_text(encoding="utf-8"))
    assert raw_cal["version"] == 2
    assert raw_cal["raw_semantics"] == "joint"
    calibrator = LengthCalibrator.load(calibrator_path)
    assert {1, 2, 3} <= set(calibrator.tables)
    calibration = report["calibration"]
    assert calibration["calibrator_saved"] is True
    assert calibration["fit_samples_count"] == len(cal_rows)
    assert calibration["samples_count"] == report["v2"]["overall"]["n"]
    for length in ("1", "2", "3"):
        entry = calibration["per_length"][length]
        assert entry["n"] >= 2
        assert {"mean_brier", "calibrated_brier", "ece", "raw_ece"} <= set(entry)
        assert length in calibration["thresholds_raw"]
        assert length in calibration["routing_simulation"]
        routes = calibration["routing_simulation"][length]
        assert routes["routed_l1"] + routes["routed_l2"] == entry["n"]
    assert len({round(v, 4) for v in calibration["thresholds_raw"].values()}) == 3
