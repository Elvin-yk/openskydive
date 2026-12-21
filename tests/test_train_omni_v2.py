"""CPU-only tests for the unified protocol-v2 omni VLA trainer."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from openskydive.action_codec_v2 import encode_chunk_v2, special_tokens_v2
from openskydive.actions import normalize_action
from openskydive.compact_v2 import parse_compact_plans_v2
from openskydive.protocol.client_v2 import build_profile, parse_response_v2
from training import train_omni_v2 as trainer

REPO_ROOT = Path(__file__).resolve().parent.parent
NUMERIC_STEP_FIELDS = {
    "total_loss",
    "action_loss",
    "mtp_loss",
    "conf_loss",
    "rlcd_loss",
    "mtp_weight",
    "lr",
    "grad_norm",
    "tokens_per_sec",
    "peak_vram_gb",
}


def _token_strings(actions):
    return encode_chunk_v2([normalize_action(a, 1001, 1001) for a in actions], 1001, 1001)


def _negative(action_dict, *, action_tokens="valid", compact="valid"):
    neg = {
        "neg_type": "wrong_coordinate",
        "neg_action": action_dict,
        "target": {"action": action_dict},
        "reward": 0.0,
        "is_positive": False,
        "action_tokens": _token_strings([action_dict]) if action_tokens == "valid" else action_tokens,
        "compact_v2": "click 100 100" if compact == "valid" else compact,
    }
    return neg


def _make_record(
    *,
    rid,
    task,
    image,
    actions,
    target_kind,
    confidence,
    reward,
    prev_image=None,
    history=None,
    compact_v2=None,
    action_tokens="explicit",
    target_success=None,
):
    target = {
        "thought": "",
        "message": "",
        ("action" if len(actions) == 1 else "actions"): actions[0] if len(actions) == 1 else actions,
        "compact": trainer.encode_plan_compact_v2({"actions": actions}),
        "confidence": confidence,
        "coord_space": "norm1000",
    }
    record = {
        "id": rid,
        "task_id": rid,
        "domain": "test",
        "source_dataset": "fixture",
        "task": task,
        "instruction": task,
        "image": image,
        "prev_image": prev_image,
        "history": list(history or []),
        "screen_size": [1280, 800],
        "coord_space": "norm1000",
        "target_kind": target_kind,
        "chunk_len": len(actions),
        "chunk_kind": "chunk" if len(actions) > 1 else "single",
        "target": target,
        "compact_v2": compact_v2,
        "action_tokens": _token_strings(actions) if action_tokens == "explicit" else None,
        "confidence": confidence,
        "reward": reward,
        "is_positive": True,
    }
    if target_success is not None:
        record["target_success"] = target_success
    click_cmds = [
        f"{a['type']} {a.get('x', 0)} {a.get('y', 0)}" if a["type"] == "click" else f"wait {a.get('duration_ms', 0)}"
        for a in actions
    ]
    record["rlcd_negatives"] = [
        _negative({"type": "click", "x": 100, "y": 100}),
        _negative(
            {"type": "click", "x": 55, "y": 66},
            action_tokens=None,
            compact="click 55 66",
        ),
    ]
    if compact_v2 is None:
        record["compact_v2"] = "\n".join(click_cmds)
    return record


@pytest.fixture
def fixture_data(tmp_path):
    from PIL import Image

    img1 = tmp_path / "screen1.png"
    img2 = tmp_path / "screen2.png"
    Image.new("RGB", (8, 8), "white").save(img1)
    Image.new("RGB", (8, 8), "black").save(img2)
    single = _make_record(
        rid="rec-single",
        task="Click the OK button",
        image=str(img1),
        actions=[{"type": "click", "x": 322, "y": 634}],
        target_kind="single",
        confidence=80.0,
        reward=1.0,
        compact_v2="click 322 634 conf=80",
    )
    chunk = _make_record(
        rid="rec-chunk",
        task="Click then wait then click",
        image=str(img1),
        prev_image=str(img2),
        history=["click 1 1", "wait 5"],
        actions=[
            {"type": "click", "x": 200, "y": 300},
            {"type": "wait", "duration_ms": 100},
            {"type": "click", "x": 800, "y": 600},
        ],
        target_kind="chunk",
        confidence=65.5,
        reward=0.8,
        compact_v2="click 200 300\nwait 100\nclick 800 600",
    )
    # Third record omits helper fields (compact_v2/action_tokens) to verify derivation.
    derived = _make_record(
        rid="rec-derived",
        task="Click derived",
        image=str(img1),
        actions=[{"type": "click", "x": 400, "y": 500}],
        target_kind="single",
        confidence=40.0,
        reward=0.5,
        compact_v2=None,
        action_tokens=None,
    )
    derived["compact_v2"] = None
    derived["target"]["compact"] = None
    rows = [single, chunk, derived]
    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return {"dir": tmp_path, "jsonl": jsonl, "rows": rows, "images": [str(img1), str(img2)]}


def _read_steps(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _check_step_rows(rows, expected_steps, stage):
    assert len(rows) == expected_steps
    for idx, row in enumerate(rows, 1):
        assert set(row.keys()) == set(trainer.REQUIRED_STEP_FIELDS)
        assert row["stage"] == stage
        assert row["step"] == idx
        assert row["epoch"] == 1
        assert isinstance(row["timestamp"], str) and row["timestamp"]
        for field in NUMERIC_STEP_FIELDS:
            value = row[field]
            assert isinstance(value, (int, float)), field
            assert math.isfinite(float(value)), (field, value)
        assert row["peak_vram_gb"] == 0.0


def _stdout_step_rows(capsys):
    rows = []
    for line in capsys.readouterr().out.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and set(obj.keys()) == set(trainer.REQUIRED_STEP_FIELDS):
            rows.append(obj)
    return rows


def _sft_args(fixture_data, out_dir, fmt="action_tokens", *extra):
    return [
        "--data",
        str(fixture_data["jsonl"]),
        "--model",
        "mock-tiny",
        "--output",
        str(out_dir),
        "--stage",
        "sft",
        "--output-format",
        fmt,
        "--epochs",
        "1",
        "--max-steps",
        "2",
        "--grad-accum",
        "1",
        "--lr",
        "1e-3",
        "--device",
        "cpu",
        "--dtype",
        "fp32",
        "--seed",
        "42",
        *extra,
    ]


# ---------------------------------------------------------------------------
# Unit-level helpers / public API


def test_confidence_head_shapes_roundtrip_and_label_priority(tmp_path):
    torch = pytest.importorskip("torch")
    head = trainer.ResponseConfidenceHead(32)
    assert head.intermediate_size == 8
    hidden = torch.randn(4, 32)
    scores = head(hidden)
    assert scores.shape == (4,)
    assert float(scores.min().detach()) >= 0.0 and float(scores.max().detach()) <= 100.0
    logits = head.forward_logits(hidden)
    assert logits.shape == (4,)
    assert torch.allclose(torch.sigmoid(logits) * 100.0, scores)
    assert torch.allclose(head.predict(hidden), scores)
    assert head(torch.randn(2, 5, 32)).shape == (2,)
    assert head(torch.randn(32)).shape == (1,)

    path = tmp_path / "confidence_head.pt"
    trainer.save_confidence_head(
        head,
        path,
        hidden_size=32,
        format="action_tokens",
        meta={"stage": "sft", "note": "test"},
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert set(payload.keys()) == {
        "version",
        "state_dict",
        "hidden_size",
        "intermediate_size",
        "format",
        "stage",
        "meta",
    }
    assert payload["version"] == 1
    assert payload["hidden_size"] == 32
    assert payload["intermediate_size"] == 8
    assert payload["format"] == "action_tokens"
    assert payload["stage"] == "sft"
    assert payload["meta"]["note"] == "test"
    loaded = trainer.load_confidence_head(tmp_path, 32, device="cpu")
    assert loaded is not None
    assert not loaded.training
    assert all(not p.requires_grad for p in loaded.parameters())
    with torch.no_grad():
        assert torch.allclose(loaded(hidden), scores)
    assert trainer.load_confidence_head(tmp_path / "missing.pt", 32) is None

    # Confidence label priority.
    assert trainer.confidence_target({"target_success": True, "confidence": 10}) == 1.0
    assert trainer.confidence_target(
        {"target_success": False, "rollout_success": True, "confidence": 90}
    ) == 0.0
    assert trainer.confidence_target({"rollout_success": True}) == 1.0
    assert trainer.confidence_target({"verifier_success": False}) == 0.0
    assert trainer.confidence_target({"success": True, "confidence": 20}) == 1.0
    assert trainer.confidence_target({"confidence": 80}) == pytest.approx(0.8)
    assert trainer.confidence_target({"confidence": 150}) == 1.0
    assert trainer.confidence_target({"quality": 0.25}) == pytest.approx(0.25)
    assert trainer.confidence_target({"reward": 2.0}) == 1.0
    assert trainer.confidence_target({"reward": -1.0}) == 0.0
    assert trainer.confidence_target({"is_positive": True}) == 1.0
    assert trainer.confidence_target({"is_positive": False}) == 0.0


def test_target_helpers_prompt_and_encode_roundtrip(fixture_data):
    torch = pytest.importorskip("torch")
    rows = fixture_data["rows"]
    single, chunk, derived = rows

    # Compact targets strip conf= by default and can include it on request.
    assert trainer.target_compact_text(single) == "click 322 634"
    assert "conf=80" in trainer.target_compact_text(single, include_confidence_text=True)
    assert trainer.target_compact_text(derived) == "click 400 500"

    # Action-token derivation from target actions uses the 1001-basis identity.
    derived_tokens = trainer.target_action_tokens(derived)
    assert derived_tokens == _token_strings([{"type": "click", "x": 400, "y": 500}])
    profile = build_profile(
        format="action_tokens",
        coord_space="norm1000",
        supported_action_types=list(trainer.CANONICAL_ACTION_TYPES),
        confidence=True,
        max_actions=3,
    )
    parsed = parse_response_v2(derived_tokens, profile)
    assert parsed.actions == [{"type": "click", "x": 400, "y": 500}]
    include_tokens = trainer.target_action_tokens(single, include_confidence_text=True)
    assert "<|conf|>" in include_tokens and include_tokens[-1] == "<|text_end|>"

    chunk_prompt = trainer.build_prompt_text(chunk, output_format="action_tokens")
    assert "Next 3 action(s)." in chunk_prompt
    assert "Screen size: 1280x800 pixels." in chunk_prompt
    assert "Task: Click then wait then click" in chunk_prompt
    assert "click 1 1" in chunk_prompt
    assert "<|chunk_bos|>" in chunk_prompt
    compact_prompt = trainer.build_prompt_text(single, output_format="compact")
    assert "compact command lines" in compact_prompt
    assert "Do not include conf=." in compact_prompt

    # Fresh action_tokens mock bundle: extension, prefix masking, target roundtrip.
    bundle = trainer.load_v2_bundle(
        "mock-tiny", output_format="action_tokens", device="cpu", dtype="fp32"
    )
    assert len(bundle.tokenizer) == 256 + 2052
    assert len(special_tokens_v2()) == 2052
    assert bundle.old_vocab_size == 256 and bundle.vocab_size == 2308
    assert bundle.special_tokens_added == 2052
    prompt_enc = bundle.encode_record(
        chunk, image_root=fixture_data["dir"], add_generation_prompt=True, include_target=False
    )
    full_enc = bundle.encode_record(
        chunk, image_root=fixture_data["dir"], add_generation_prompt=True, include_target=True
    )
    plen = int(prompt_enc["input_ids"].shape[1])
    assert torch.equal(full_enc["input_ids"][:, :plen], prompt_enc["input_ids"])
    assert torch.all(full_enc["labels"][:, :plen] == -100)
    assert int((full_enc["labels"][:, plen:] != -100).sum()) > 0
    supervised = full_enc["labels"][0][full_enc["labels"][0] != -100].tolist()
    token_strings = trainer.ids_to_action_tokens(supervised, bundle.tokenizer)
    assert token_strings == trainer.target_action_tokens(chunk)
    parsed_target = trainer.parse_generated_text(
        bundle.tokenizer.decode(supervised, skip_special_tokens=False),
        bundle.tokenizer,
        "action_tokens",
        token_strings=token_strings,
    )
    assert parsed_target["parse_ok"], parsed_target["parse_error"]
    assert [a["type"] for a in parsed_target["actions"]] == ["click", "wait", "click"]
    assert len(full_enc["pixel_values"]) == 2  # prev_image + image

    # Fresh compact mock bundle must not add special tokens.
    compact_bundle = trainer.load_v2_bundle(
        "mock-tiny", output_format="compact", device="cpu", dtype="fp32"
    )
    assert len(compact_bundle.tokenizer) == 256
    assert compact_bundle.vocab_size == 256 and compact_bundle.special_tokens_added == 0
    assert not compact_bundle.has_action_tokens
    compact_enc = compact_bundle.encode_record(
        single, image_root=fixture_data["dir"], add_generation_prompt=True, include_target=True
    )
    sup_compact = compact_enc["labels"][0][compact_enc["labels"][0] != -100].tolist()
    text = compact_bundle.tokenizer.decode(sup_compact, skip_special_tokens=True)
    assert text == "click 322 634"
    assert "conf=" not in text
    plans = parse_compact_plans_v2(text, 1001, 1001)
    assert plans[0].action.type == "click"
    compact_bundle.include_confidence_text = True
    include_enc = compact_bundle.encode_record(
        single, image_root=fixture_data["dir"], add_generation_prompt=True, include_target=True
    )
    include_ids = include_enc["labels"][0][include_enc["labels"][0] != -100].tolist()
    assert "conf=80" in compact_bundle.tokenizer.decode(include_ids, skip_special_tokens=True)


def test_rlcd_loss_is_differentiable_and_nonzero():
    torch = pytest.importorskip("torch")
    bundle = trainer.load_v2_bundle(
        "mock-tiny", output_format="action_tokens", device="cpu", dtype="fp32"
    )
    record = {
        "id": "rlcd-unit",
        "task": "Click",
        "screen_size": [1280, 800],
        "target_kind": "single",
        "chunk_len": 1,
        "target": {"action": {"type": "click", "x": 322, "y": 634}, "confidence": 80},
        "confidence": 80,
        "reward": 1.0,
        "is_positive": True,
        "rlcd_negatives": [
            {
                "action_tokens": _token_strings([{"type": "click", "x": 100, "y": 100}]),
                "compact_v2": "click 100 100",
                "reward": 0.0,
                "is_positive": False,
            },
            {"action_tokens": None, "compact_v2": "click 55 66"},
            {"action_tokens": ["<|not_valid|>"], "compact_v2": "click 1 1"},
        ],
    }
    enc = bundle.encode_record(record, add_generation_prompt=True, include_target=True)
    labels = enc.pop("labels")
    logits, _ = trainer._forward_with_hidden(
        bundle.model, bundle.base_model, enc, want_hidden=False
    )
    loss, neg_tokens = trainer._rlcd_loss_for_record(
        model=bundle.model,
        hook_base=bundle.base_model,
        enc=enc,
        labels=labels,
        positive_logits=logits,
        record=record,
        tokenizer=bundle.tokenizer,
        output_format="action_tokens",
        margin=0.5,
    )
    assert torch.isfinite(loss)
    assert float(loss.detach()) > 0.0
    assert loss.requires_grad
    assert neg_tokens > 0  # only the one valid negative was used
    loss.backward()
    embed = bundle.base_model.get_input_embeddings()
    assert embed.weight.grad is not None
    assert float(embed.weight.grad.norm()) > 0.0


# ---------------------------------------------------------------------------
# SFT CLI runs


def test_sft_action_tokens_mock_training_and_reload(fixture_data, tmp_path, capsys):
    torch = pytest.importorskip("torch")
    out = tmp_path / "sft-action"
    rc = trainer.main(
        _sft_args(fixture_data, out, "action_tokens", "--rlcd-weight", "0.5")
    )
    assert rc == 0
    stdout_step_rows = _stdout_step_rows(capsys)

    steps = _read_steps(out / "train_steps.jsonl")
    _check_step_rows(steps, 2, "sft")
    for row in steps:
        assert row["mtp_loss"] == 0.0 and row["mtp_weight"] == 0.0
        assert row["action_loss"] > 0.0
        assert row["conf_loss"] >= 0.0
        assert row["rlcd_loss"] > 0.0
        expected = (
            row["action_loss"]
            + 1.0 * row["conf_loss"]
            + 0.5 * row["rlcd_loss"]
        )
        assert row["total_loss"] == pytest.approx(expected, rel=1e-4, abs=1e-4)
    log_rows = _read_steps(out / "train.log")
    assert log_rows == steps

    assert len(stdout_step_rows) == 2
    for row, stdout_row in zip(steps, stdout_step_rows):
        assert set(stdout_row.keys()) == set(trainer.REQUIRED_STEP_FIELDS)
        assert stdout_row["step"] == row["step"]
        assert stdout_row["total_loss"] == row["total_loss"]

    assert (out / "adapter" / "adapter_config.json").is_file()
    assert (out / "confidence_head.pt").is_file()
    assert (out / "model_meta.json").is_file()
    assert (out / "train_report.json").is_file()
    assert (out / "new_token_rows.pt").is_file()

    meta = json.loads((out / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["stage"] == "sft"
    assert meta["output_format"] == "action_tokens"
    assert meta["mock"] is True
    assert meta["hidden_size"] == 32
    assert meta["old_vocab_size"] == 256
    assert meta["vocab_size"] == 2308
    assert meta["action_token_count"] == 2052
    assert meta["has_confidence_head"] is True
    assert meta["has_mtp_stack"] is False
    assert meta["trained_layers"] == 0
    assert meta["final_step"] == 2
    assert meta["trainable_params"] > 0
    assert meta["lora"]["target_modules"]
    assert meta["mock_config"]["seed"] == 42
    assert meta["mock_config"]["vocab_size"] == 2308
    assert meta["new_token_rows_grad_norm_max"] > 0.0

    head_payload = torch.load(
        out / "confidence_head.pt", map_location="cpu", weights_only=False
    )
    assert head_payload["version"] == 1
    assert head_payload["format"] == "action_tokens"
    assert head_payload["stage"] == "sft"
    assert head_payload["hidden_size"] == 32
    assert head_payload["intermediate_size"] == 8

    report = json.loads((out / "train_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok" and report["steps"] == 2
    assert report["new_token_rows_grad_norm_max"] > 0.0

    # New token rows were initialized deterministically and then trained.
    fresh = trainer.load_v2_bundle(
        "mock-tiny", output_format="action_tokens", device="cpu", dtype="fp32"
    )
    fresh_embed = fresh.base_model.get_input_embeddings().weight[256:].detach()
    saved_rows = torch.load(
        out / "new_token_rows.pt", map_location="cpu", weights_only=False
    )
    assert saved_rows["old_vocab_size"] == 256
    assert saved_rows["embed_new"].shape == fresh_embed.shape
    assert not torch.allclose(saved_rows["embed_new"], fresh_embed)
    assert torch.isfinite(saved_rows["embed_new"]).all()

    bundle = trainer.load_v2_bundle(
        "mock-tiny", adapter=out, output_format="action_tokens", device="cpu", dtype="fp32"
    )
    assert bundle.output_format == "action_tokens"
    assert bundle.confidence_head is not None
    assert bundle.mtp_stack is None
    assert bundle.vocab_size == 2308
    assert bundle.old_vocab_size == 256
    generated = bundle.generate(
        fixture_data["rows"][1], image_root=fixture_data["dir"], max_new_tokens=4
    )
    assert set(generated.keys()) == {
        "format",
        "text",
        "token_strings",
        "token_ids",
        "raw_confidence",
        "confidence",
        "parse_ok",
        "parse_error",
        "actions",
        "thought",
    }
    assert generated["format"] == "action_tokens"
    assert isinstance(generated["token_strings"], list)
    assert isinstance(generated["token_ids"], list)
    assert isinstance(generated["parse_ok"], bool)
    assert isinstance(generated["parse_error"], str)
    assert isinstance(generated["actions"], list)
    assert isinstance(generated["thought"], str)
    assert generated["confidence"] is not None
    assert generated["raw_confidence"] == generated["confidence"]
    assert 0.0 <= generated["confidence"] <= 100.0


def test_sft_compact_mock_rlcd_off_and_stdout_logging(fixture_data, tmp_path, capsys):
    torch = pytest.importorskip("torch")
    out = tmp_path / "sft-compact"
    rc = trainer.main(
        _sft_args(fixture_data, out, "compact", "--rlcd-weight", "0.3")
    )
    assert rc == 0
    stdout_rows = _stdout_step_rows(capsys)
    assert len(stdout_rows) == 2
    steps = _read_steps(out / "train_steps.jsonl")
    _check_step_rows(steps, 2, "sft")
    for row, stdout_row in zip(steps, stdout_rows):
        assert stdout_row["step"] == row["step"]
        assert stdout_row["total_loss"] == row["total_loss"]
        assert row["rlcd_loss"] > 0.0
        expected = row["action_loss"] + row["conf_loss"] + 0.3 * row["rlcd_loss"]
        assert row["total_loss"] == pytest.approx(expected, rel=1e-4, abs=1e-4)
    assert _read_steps(out / "train.log") == steps

    meta = json.loads((out / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["output_format"] == "compact"
    assert meta["old_vocab_size"] == 256
    assert meta["vocab_size"] == 256
    assert meta["special_tokens_added"] == 0
    assert meta["action_token_count"] == 2052
    assert meta["has_confidence_head"] is True

    bundle = trainer.load_v2_bundle(
        "mock-tiny", adapter=out, output_format="compact", device="cpu", dtype="fp32"
    )
    assert len(bundle.tokenizer) == 256
    assert bundle.special_tokens_added == 0
    enc = bundle.encode_record(
        fixture_data["rows"][0],
        image_root=fixture_data["dir"],
        add_generation_prompt=True,
        include_target=True,
    )
    sup = enc["labels"][0][enc["labels"][0] != -100].tolist()
    text = bundle.tokenizer.decode(sup, skip_special_tokens=True)
    assert text == "click 322 634"
    assert "conf=" not in text
    generated = bundle.generate(
        fixture_data["rows"][0], image_root=fixture_data["dir"], max_new_tokens=4
    )
    assert generated["format"] == "compact"
    assert generated["confidence"] is not None
    assert isinstance(generated["token_strings"], list)

    # RLCD disabled skips negatives entirely and logs zeros.
    off = tmp_path / "sft-rlcd-off"
    rc_off = trainer.main(
        [
            "--data",
            str(fixture_data["jsonl"]),
            "--model",
            "mock-tiny",
            "--output",
            str(off),
            "--stage",
            "sft",
            "--output-format",
            "action_tokens",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--grad-accum",
            "1",
            "--lr",
            "1e-3",
            "--rlcd-weight",
            "0",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--seed",
            "42",
        ]
    )
    assert rc_off == 0
    off_steps = _read_steps(off / "train_steps.jsonl")
    assert len(off_steps) == 1
    assert off_steps[0]["rlcd_loss"] == 0.0
    assert off_steps[0]["total_loss"] == pytest.approx(
        off_steps[0]["action_loss"] + off_steps[0]["conf_loss"], rel=1e-4, abs=1e-4
    )


# ---------------------------------------------------------------------------
# Staged MTP chain


def test_mtp_chain_mock_copies_freezes_and_loads(fixture_data, tmp_path, capsys):
    torch = pytest.importorskip("torch")
    sft_out = tmp_path / "sft"
    assert (
        trainer.main(
            _sft_args(fixture_data, sft_out, "action_tokens", "--lr", "1e-3")
        )
        == 0
    )
    capsys.readouterr()

    stage_dirs = {"sft": sft_out}
    prev = sft_out
    for stage_index, stage in enumerate(("mtp1", "mtp2", "mtp3"), 1):
        out = tmp_path / stage
        rc = trainer.main(
            [
                "--data",
                str(fixture_data["jsonl"]),
                "--model",
                "mock-tiny",
                "--output",
                str(out),
                "--stage",
                stage,
                "--init-from",
                str(prev),
                "--output-format",
                "action_tokens",
                "--epochs",
                "1",
                "--max-steps",
                "2",
                "--grad-accum",
                "1",
                "--lr",
                "0",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--seed",
                "42",
            ]
        )
        assert rc == 0, stage
        stage_dirs[stage] = out
        steps = _read_steps(out / "train_steps.jsonl")
        _check_step_rows(steps, 2, stage)
        for row in steps:
            assert row["action_loss"] == 0.0
            assert row["conf_loss"] == 0.0
            assert row["rlcd_loss"] == 0.0
            assert row["mtp_loss"] > 0.0
            assert row["mtp_weight"] in (0.3, 0.1)
            assert row["total_loss"] == pytest.approx(
                row["mtp_weight"] * row["mtp_loss"], rel=1e-5, abs=1e-5
            )
        assert max(row["grad_norm"] for row in steps) > 0.0
        assert _read_steps(out / "train.log") == steps

        meta = json.loads((out / "model_meta.json").read_text(encoding="utf-8"))
        assert meta["stage"] == stage
        assert meta["has_mtp_stack"] is True
        assert meta["trained_layers"] == stage_index
        assert meta["has_confidence_head"] is True
        assert meta["active_mtp_layer"] == stage_index - 1
        assert meta["mtp"]["trainable_layers"] == [stage_index - 1]
        assert meta["mtp"]["frozen_layers"] == list(range(stage_index - 1))
        assert meta["mtp"]["copy_check"]["stage"] == stage
        names = meta["mtp"]["trainable_parameter_names"]
        assert names and all(name.startswith(f"mtp_layers.{stage_index - 1}.") for name in names)
        assert meta["trainable_params"] == meta["mtp"]["trainable_params"] > 0
        if stage_index == 1:
            assert meta["mtp"]["copy_check"]["decoder_weights_equal"] is True
            assert meta["mtp"]["copy_check"]["norm_weights_equal"] is True
        else:
            assert meta["mtp"]["copy_check"]["weights_equal"] is True

        # Confidence head and adapter are copied verbatim into each stage output.
        assert (out / "confidence_head.pt").read_bytes() == (
            sft_out / "confidence_head.pt"
        ).read_bytes()
        assert (out / "new_token_rows.pt").read_bytes() == (
            sft_out / "new_token_rows.pt"
        ).read_bytes()
        assert (out / "adapter" / "adapter_config.json").is_file()
        assert (out / "adapter" / "adapter_model.safetensors").read_bytes() == (
            sft_out / "adapter" / "adapter_model.safetensors"
        ).read_bytes()

        payload = torch.load(out / "mtp_stack.pt", map_location="cpu", weights_only=False)
        assert payload["version"] == 1
        assert payload["stage"] == stage
        assert payload["num_layers"] == 3
        assert payload["trained_layers"] == stage_index
        assert payload["layer_index"] == stage_index
        assert payload["hidden_size"] == 32
        assert payload["base_decoder_layer_index"] == 0
        assert payload["base_decoder_layers_path"] == "thinker.model.layers[0]"
        assert set(payload["meta"].keys()) >= {
            "stage",
            "trained_layers",
            "active_layer",
            "copy_check",
        }
        layer_ids = {
            int(key.split(".")[1]) for key in payload["state_dict"]
        }
        assert layer_ids == set(range(stage_index))
        assert all(key.startswith("mtp_layers.") for key in payload["state_dict"])
        prev = out

    # Exact initial-copy assertions (lr=0 keeps initialized weights unchanged).
    from training.mtp_stages import find_final_norm, find_last_full_attention_layer

    sft_bundle = trainer.load_v2_bundle(
        "mock-tiny", adapter=sft_out, output_format="action_tokens", device="cpu", dtype="fp32"
    )
    unwrapped = sft_bundle.base_model
    source_layer = find_last_full_attention_layer(unwrapped)
    source_norm = find_final_norm(unwrapped)
    mtp1 = torch.load(
        stage_dirs["mtp1"] / "mtp_stack.pt", map_location="cpu", weights_only=False
    )
    for key, value in source_layer.state_dict().items():
        saved_key = f"mtp_layers.0.decoder.{key}"
        assert saved_key in mtp1["state_dict"], saved_key
        assert torch.equal(mtp1["state_dict"][saved_key], value.detach().cpu()), saved_key
    for key, value in source_norm.state_dict().items():
        saved_key = f"mtp_layers.0.norm.{key}"
        assert torch.equal(mtp1["state_dict"][saved_key], value.detach().cpu()), saved_key

    mtp2 = torch.load(
        stage_dirs["mtp2"] / "mtp_stack.pt", map_location="cpu", weights_only=False
    )
    mtp2_meta = json.loads(
        (stage_dirs["mtp2"] / "model_meta.json").read_text(encoding="utf-8")
    )
    assert mtp2_meta["mtp"]["copy_check"]["weights_equal"] is True
    for key, value in mtp1["state_dict"].items():
        assert key.startswith("mtp_layers.0.")
        cloned_key = "mtp_layers.1." + key[len("mtp_layers.0.") :]
        assert torch.equal(mtp2["state_dict"][cloned_key], value), cloned_key
    # Frozen MTP1 layer is unchanged by MTP2 training.
    for key, value in mtp1["state_dict"].items():
        assert torch.equal(mtp2["state_dict"][key], value), key

    mtp3 = torch.load(
        stage_dirs["mtp3"] / "mtp_stack.pt", map_location="cpu", weights_only=False
    )
    mtp3_meta = json.loads(
        (stage_dirs["mtp3"] / "model_meta.json").read_text(encoding="utf-8")
    )
    assert mtp3_meta["mtp"]["copy_check"]["weights_equal"] is True
    for key, value in mtp2["state_dict"].items():
        layer_id = key.split(".")[1]
        if layer_id == "1":
            cloned_key = "mtp_layers.2." + key[len("mtp_layers.1.") :]
            assert torch.equal(mtp3["state_dict"][cloned_key], value), cloned_key
        assert torch.equal(mtp3["state_dict"][key], value), key

    # Final checkpoint reloads adapter, new rows, confidence head and MTP stack.
    final = trainer.load_v2_bundle(
        "mock-tiny",
        adapter=stage_dirs["mtp3"],
        output_format="action_tokens",
        device="cpu",
        dtype="fp32",
    )
    assert final.confidence_head is not None
    assert final.mtp_stack is not None
    assert len(final.mtp_stack.mtp_layers) == 3
    assert not final.mtp_stack.training
    stack_state = final.mtp_stack.state_dict()
    for key, value in mtp3["state_dict"].items():
        assert key in stack_state, key
        assert torch.equal(stack_state[key].cpu(), value), key
    assert all(not p.requires_grad for p in final.mtp_stack.parameters())
    assert final.mtp_stack.base_decoder_layer_index == 0
    assert final.mtp_stack.base_decoder_layers_path == "thinker.model.layers[0]"

    # Standalone load_mtp_stack also loads trained layers and freezes the stack.
    standalone = trainer.load_mtp_stack(
        stage_dirs["mtp3"], final, num_layers=3, device="cpu"
    )
    assert standalone is not None
    assert len(standalone.mtp_layers) == 3
    assert all(not p.requires_grad for p in standalone.parameters())
    assert not standalone.training
    for key, value in mtp3["state_dict"].items():
        assert torch.equal(standalone.state_dict()[key].cpu(), value), key
    assert trainer.load_mtp_stack(stage_dirs["sft"], final) is None

    generated = final.generate(
        fixture_data["rows"][0], image_root=fixture_data["dir"], max_new_tokens=4
    )
    assert generated["format"] == "action_tokens"
    assert generated["confidence"] is not None


def test_missing_init_from_and_stage_errors(fixture_data, tmp_path, capsys):
    rc = trainer.main(
        [
            "--data",
            str(fixture_data["jsonl"]),
            "--model",
            "mock-tiny",
            "--output",
            str(tmp_path / "mtp-missing"),
            "--stage",
            "mtp1",
            "--output-format",
            "action_tokens",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
        ]
    )
    assert rc == 2
    assert "--init-from" in capsys.readouterr().err

    # A directory without model_meta.json is rejected for MTP stages.
    empty_init = tmp_path / "empty-init"
    empty_init.mkdir()
    rc = trainer.main(
        [
            "--data",
            str(fixture_data["jsonl"]),
            "--model",
            "mock-tiny",
            "--output",
            str(tmp_path / "mtp-bad-init"),
            "--stage",
            "mtp1",
            "--init-from",
            str(empty_init),
            "--output-format",
            "action_tokens",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
        ]
    )
    assert rc == 2


# ---------------------------------------------------------------------------
# Flags, detection and CLI help


def test_vision_lora_and_4bit_mock_accepted(fixture_data, tmp_path, capsys):
    out = tmp_path / "vision"
    rc = trainer.main(
        [
            "--data",
            str(fixture_data["jsonl"]),
            "--model",
            "mock-tiny",
            "--output",
            str(out),
            "--stage",
            "sft",
            "--output-format",
            "compact",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--lr",
            "1e-3",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--vision-lora",
            "--load-in-4bit",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    meta = json.loads((out / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["vision_lora"] is True
    assert meta["lora"]["vision_lora"] is True
    assert meta["trainable_by_branch"]["vision"] > 0
    assert meta["trainable_by_branch"]["audio"] == 0
    assert meta["load_in_4bit"] is False
    assert meta["load_in_4bit_requested"] is True
    adapter_cfg = json.loads(
        (out / "adapter" / "adapter_config.json").read_text(encoding="utf-8")
    )
    assert adapter_cfg["r"] == 16
    assert adapter_cfg["lora_alpha"] == 32
    target_modules = adapter_cfg.get("target_modules")
    assert target_modules  # list or regex string; mock visual projections matched
    branch = meta["trainable_by_branch"]
    assert branch["language"] > 0


def test_model_family_detection_and_cli_help(capsys):
    assert trainer.detect_model_family({"model_type": "qwen3_5"}) == "qwen3_5"
    assert (
        trainer.detect_model_family(
            {"architectures": ["Qwen3_5ForConditionalGeneration"]}
        )
        == "qwen3_5"
    )
    assert trainer.detect_model_family({"model_type": "tlive_omni"}) == "qwen3_5"
    assert trainer.detect_model_family({"model_type": "qwen2_5_omni"}) == "qwen2_5_omni"
    assert (
        trainer.detect_model_family({"architectures": ["Qwen2_5OmniThinkerForConditionalGeneration"]})
        == "qwen2_5_omni"
    )
    assert trainer.detect_model_family({"model_type": "qwen3_vl"}) == "qwen3_vl"
    assert (
        trainer.detect_model_family(
            SimpleNamespace(
                model_type="custom", architectures=[], thinker_config={"a": 1}, audio_config={"b": 2}
            )
        )
        == "qwen2_5_omni"
    )
    assert trainer.detect_model_family({"model_type": "llama"}) == "unknown"

    try:
        import transformers  # noqa: F401
    except Exception:
        transformers_available = False
    else:
        transformers_available = True
    if transformers_available:
        for family in ("qwen3_5", "qwen2_5_omni", "qwen3_vl"):
            cls, proc, name = trainer.resolve_model_classes(family)
            assert cls is not None
            assert proc is not None
            assert isinstance(name, str)

    torch = pytest.importorskip("torch")
    assert trainer.resolve_dtype("bf16", torch.device("cpu")) == torch.float32
    assert trainer.resolve_dtype_name("bf16", torch.device("cpu")) == "fp32"
    assert trainer.resolve_dtype("bf16", torch.device("cuda")) == torch.bfloat16
    assert trainer.resolve_dtype_name("fp16", torch.device("cuda")) == "fp16"

    with pytest.raises(SystemExit) as excinfo:
        trainer.main(["--help"])
    assert excinfo.value.code == 0

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "training" / "train_omni_v2.py"), "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "--output-format" in result.stdout
    assert "--init-from" in result.stdout
    assert "--mtp-early-weight" in result.stdout
