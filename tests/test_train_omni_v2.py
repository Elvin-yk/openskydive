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


def _make_general_qa_record(
    tmp_path,
    *,
    rid="replay-general-1",
    prompt="What is on the screen?",
    answer="A settings dialog.",
    color=(12, 34, 56),
    bucket="general_vqa_knowledge",
    license="Apache-2.0",
    attribution="Fixture replay attribution.",
):
    import hashlib

    from PIL import Image

    img = tmp_path / f"{rid}.png"
    Image.new("RGB", (8, 8), color).save(img)
    sha = hashlib.sha256(img.read_bytes()).hexdigest()
    return {
        "id": rid,
        "record_type": "general_qa",
        "schema_view": "openskydive.replay_qa.v1",
        "replay_bucket": bucket,
        "source_dataset": "fixture_replay",
        "license": license,
        "attribution": attribution,
        "prompt": prompt,
        "answer": answer,
        "task": prompt,
        "image": img.name,
        "image_sha256": sha,
        "screen_size": [8, 8],
        "target_kind": "general_qa",
        "confidence": None,
        "rlcd_negatives": [],
        "meta": {
            "schema_view": "openskydive.replay_qa.v1",
            "record_type": "general_qa",
            "replay_bucket": bucket,
            "license": license,
            "attribution": attribution,
            "source_dataset": "fixture_replay",
            "image_sha256": sha,
            "not_action_target": True,
            "is_replay": True,
            "answer_tokens_est": 5,
        },
    }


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
    assert trainer.confidence_target({}) is None
    assert trainer.confidence_target({"confidence": None, "quality": 1, "reward": 1}) is None
    assert trainer.confidence_target({"meta": {"source_type": "legacy"}, "reward": 1}) is None
    assert trainer.confidence_target({"meta": {"generated_chunk": True}, "confidence": 80}) is None
    assert trainer.confidence_target({"meta": {"rollout_success": False}, "confidence": 95}) == 0.0
    assert trainer.confidence_target({"target": {"verifier_success": True}}) == 1.0


def test_unlabeled_sft_masks_confidence_loss_and_gradients():
    torch = pytest.importorskip("torch")
    head = trainer.ResponseConfidenceHead(8)
    hidden = torch.arange(3 * 8, dtype=torch.float32).reshape(1, 3, 8)
    hidden.requires_grad_(True)
    labels = torch.tensor([[-100, 11, 0]])

    unlabeled = {
        "confidence": None,
        "quality": None,
        "reward": None,
        "is_positive": None,
        "target": {"confidence": None},
    }
    loss, labeled = trainer._confidence_loss_for_record(
        head, hidden, labels, unlabeled, eos_token_id=0
    )
    assert labeled is False
    assert float(loss.detach()) == 0.0
    assert not loss.requires_grad
    action_loss = hidden.sum() * 0.1
    (action_loss + loss).backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in head.parameters())

    head.zero_grad(set_to_none=True)
    labeled_loss, labeled_flag = trainer._confidence_loss_for_record(
        head, hidden, labels, {"target_success": True}, eos_token_id=0
    )
    assert labeled_flag is True
    assert labeled_loss.requires_grad
    assert float(labeled_loss.detach()) > 0.0
    labeled_loss.backward()
    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for p in head.parameters()
    )




def test_confidence_loss_excludes_trailing_eos_from_hidden_point():
    torch = pytest.importorskip("torch")
    captured: dict = {}

    class RecordingHead(trainer.ResponseConfidenceHead):
        def forward_logits(self, hidden):
            captured["hidden"] = hidden.detach().clone()
            return super().forward_logits(hidden)

    head = RecordingHead(8)
    hidden = torch.arange(3 * 8, dtype=torch.float32).reshape(1, 3, 8)
    labels = torch.tensor([[-100, 11, 0]])  # prompt, response token, appended EOS
    assert trainer._confidence_loss(head, hidden, labels, None).item() == 0.0
    assert captured == {}
    loss = trainer._confidence_loss(
        head, hidden, labels, 1.0, eos_token_id=0
    )
    assert torch.isfinite(loss)
    # Confidence must be read from the response token, not the trailing EOS.
    assert torch.allclose(captured["hidden"][0], hidden[0, 1])
    # Without an EOS hint, compatibility behavior uses the last supervised token.
    captured.clear()
    trainer._confidence_loss(head, hidden, labels, 1.0)
    assert torch.allclose(captured["hidden"][0], hidden[0, 2])


def test_forward_with_hidden_rejects_model_that_drops_image_media():
    torch = pytest.importorskip("torch")

    class TextOnlyModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None):
            logits = torch.zeros(
                (1, int(input_ids.shape[1]), 4), dtype=torch.float32
            )
            return SimpleNamespace(logits=logits)

    model = TextOnlyModel()
    inputs = {
        "input_ids": torch.ones((1, 2), dtype=torch.long),
        "pixel_values": torch.ones((1, 3), dtype=torch.float32),
    }
    with pytest.raises(RuntimeError, match="image media"):
        trainer._forward_with_hidden(model, model, inputs, want_hidden=False)


def test_target_helpers_prompt_and_encode_roundtrip(fixture_data):
    torch = pytest.importorskip("torch")
    rows = fixture_data["rows"]
    single, chunk, derived = rows

    # Compact targets strip conf= by default and can include it on request.
    assert trainer.target_compact_text(single) == "click 322 634"
    assert "conf=80" in trainer.target_compact_text(single, include_confidence_text=True)
    assert trainer.target_compact_text(derived) == "click 400 500"
    extracted = dict(single, meta={"fit_score": 0.98})
    assert trainer.confidence_target(extracted) is None
    assert "conf=" not in trainer.target_compact_text(extracted, include_confidence_text=True)
    assert "<|conf|>" not in trainer.target_action_tokens(extracted, include_confidence_text=True)
    reviewed = dict(extracted, label_source="human_verified")
    assert trainer.confidence_target(reviewed) == pytest.approx(0.8)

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
    for fmt in ("compact", "action_tokens"):
        normal = trainer.build_prompt_text(dict(chunk, chunk_kind="next_actions"), output_format=fmt)
        ink = trainer.build_prompt_text(dict(chunk, chunk_kind="low_level_ink"), output_format=fmt)
        assert "Next 3 action(s)." in normal and "Next 3 action(s)." in ink
        assert "one pen stroke" not in normal
        assert "one pen stroke as ink_down, append, then ink_up" in ink
    compact_prompt = trainer.build_prompt_text(single, output_format="compact")
    assert "compact command lines" in compact_prompt
    assert "think:" in compact_prompt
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


def test_compact_thought_target_is_supervised_and_roundtrips(fixture_data):
    torch = pytest.importorskip("torch")
    single, _chunk, derived = fixture_data["rows"]
    thought = "State: ready. Feedback: none. Intent: click OK. Next: click 322 634."
    rec = dict(single)
    rec["compact_v2"] = f"think: {thought}\nclick 322 634 conf=80"
    rec["thought"] = thought
    rec["target"] = dict(single["target"])

    compact_text = trainer.target_compact_text(rec)
    assert compact_text == f"think: {thought}\nclick 322 634"
    assert trainer.target_compact_text(rec, include_thought_text=False) == "click 322 634"
    with_conf = trainer.target_compact_text(rec, include_confidence_text=True)
    assert with_conf == f"think: {thought}\nclick 322 634 conf=80"

    # Thought lines survive conf stripping, including literal conf= text.
    tricky = dict(single)
    tricky["compact_v2"] = "think: keep conf=80 in thought\nclick 322 634"
    assert trainer.target_compact_text(tricky) == "think: keep conf=80 in thought\nclick 322 634"

    # Explicit target-level thought is prepended when raw compact text has none.
    derived_thought = dict(derived)
    derived_thought["target"] = dict(
        derived["target"], thought="State: derived target thought."
    )
    assert (
        trainer.target_compact_text(derived_thought)
        == "think: State: derived target thought.\nclick 400 500"
    )

    # Compact mock bundle supervises the think tokens and roundtrips parser thought/actions.
    bundle = trainer.load_v2_bundle(
        "mock-tiny", output_format="compact", device="cpu", dtype="fp32"
    )
    enc = bundle.encode_record(
        rec,
        image_root=fixture_data["dir"],
        add_generation_prompt=True,
        include_target=True,
    )
    sup_ids = enc["labels"][0][enc["labels"][0] != -100].tolist()
    decoded = bundle.tokenizer.decode(sup_ids, skip_special_tokens=True)
    assert decoded == f"think: {thought}\nclick 322 634"
    parsed = trainer.parse_generated_text(decoded, bundle.tokenizer, "compact")
    assert parsed["parse_ok"], parsed["parse_error"]
    assert parsed["thought"] == thought
    assert [(a["type"], a["x"], a["y"]) for a in parsed["actions"]] == [("click", 322, 634)]
    plans = parse_compact_plans_v2(decoded, 1001, 1001)
    assert len(plans) == 1 and plans[0].action.type == "click"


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


def test_sft_mixed_labeled_and_unlabeled_confidence_stats(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    from PIL import Image

    img = tmp_path / "mixed.png"
    Image.new("RGB", (8, 8), "white").save(img)
    labeled = _make_record(
        rid="mixed-labeled",
        task="Click labeled",
        image=str(img),
        actions=[{"type": "click", "x": 322, "y": 634}],
        target_kind="single",
        confidence=80.0,
        reward=1.0,
        compact_v2="click 322 634",
    )
    unlabeled = _make_record(
        rid="mixed-unlabeled",
        task="Click unlabeled",
        image=str(img),
        actions=[{"type": "click", "x": 322, "y": 634}],
        target_kind="single",
        confidence=None,
        reward=None,
        compact_v2="click 322 634",
    )
    unlabeled["confidence"] = None
    unlabeled["target"]["confidence"] = None
    unlabeled["reward"] = None
    unlabeled["is_positive"] = None
    data = tmp_path / "mixed.jsonl"
    data.write_text(
        "\n".join(json.dumps(r) for r in (labeled, unlabeled)) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "sft-mixed-conf"
    rc = trainer.main(
        [
            "--data",
            str(data),
            "--model",
            "mock-tiny",
            "--output",
            str(out),
            "--stage",
            "sft",
            "--output-format",
            "action_tokens",
            "--epochs",
            "1",
            "--max-steps",
            "2",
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
    assert rc == 0
    capsys.readouterr()
    steps = _read_steps(out / "train_steps.jsonl")
    assert len(steps) == 2
    assert sum(1 for row in steps if row["conf_loss"] == 0.0) == 1
    assert sum(1 for row in steps if row["conf_loss"] > 0.0) == 1
    report = json.loads((out / "train_report.json").read_text(encoding="utf-8"))
    assert report["conf_labeled_steps"] == 1
    assert report["conf_masked_steps"] == 1
    meta = json.loads((out / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["conf_labeled_steps"] == 1
    assert meta["conf_masked_steps"] == 1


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
    for depth in (1, 2):
        partial = trainer.load_mtp_stack(stage_dirs[f"mtp{depth}"], final)
        assert len(partial.mtp_layers) == depth
    broken = dict(mtp3, state_dict=dict(mtp3["state_dict"]))
    broken["state_dict"].pop(next(iter(broken["state_dict"])))
    bad_file = stage_dirs["mtp3"] / "incomplete.pt"
    torch.save(broken, bad_file)
    with pytest.raises(ValueError, match="incompatible MTP layer weights"):
        trainer.load_mtp_stack(bad_file, final)

    generated = final.generate(
        fixture_data["rows"][0], image_root=fixture_data["dir"], max_new_tokens=4
    )
    assert generated["format"] == "action_tokens"
    assert generated["confidence"] is not None


def test_missing_init_from_and_stage_errors(fixture_data, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(trainer, "_TORCH_IMPORT_ERROR", "PyTorch unavailable")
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
    assert "model_meta.json" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Flags, detection and CLI help


def test_vision_lora_and_4bit_mock_accepted(fixture_data, tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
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
    assert trainer.detect_model_family({"model_type": "tlive_omni"}) == "tlive_omni"
    assert (
        trainer.detect_model_family(
            {"architectures": ["TLiveOmniForConditionalGeneration"]}
        )
        == "tlive_omni"
    )
    # TLive detection wins over a nested/declared qwen3_5 config or auto_map.
    assert (
        trainer.detect_model_family(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "auto_map": {
                    "AutoModelForCausalLM": "modeling_tlive_omni.TLiveOmniForConditionalGeneration"
                },
                "text_config": {"model_type": "qwen3_5"},
            }
        )
        == "tlive_omni"
    )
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
        import transformers as tf

        for family in ("qwen3_5", "qwen2_5_omni", "qwen3_vl", "tlive_omni"):
            cls, proc, name = trainer.resolve_model_classes(family)
            assert cls is not None
            assert proc is not None
            assert isinstance(name, str)
        tlive_cls, tlive_proc, tlive_name = trainer.resolve_model_classes("tlive_omni")
        assert tlive_cls is tf.AutoModelForCausalLM
        assert tlive_proc is tf.AutoProcessor
        assert tlive_name == "AutoProcessor"
        assert tlive_cls is not getattr(tf, "Qwen3_5ForConditionalGeneration", object)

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


# ---------------------------------------------------------------------------
# Offline TLive-Omni family routing / real-image encoding / generation / MTP


def _write_tlive_model_dir(root: Path) -> Path:
    model_dir = root / "tlive_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "tlive_omni",
        "architectures": ["TLiveOmniForConditionalGeneration"],
        "auto_map": {
            "AutoConfig": "configuration_tlive_omni.TLiveOmniConfig",
            "AutoModelForCausalLM": "modeling_tlive_omni.TLiveOmniForConditionalGeneration",
            "AutoProcessor": "processing_tlive_omni.TLiveOmniProcessor",
        },
        "hidden_size": 32,
        "vocab_size": 256,
        "text_config": {"model_type": "qwen3_5", "hidden_size": 32},
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return model_dir


def _install_fake_tlive_env(
    monkeypatch,
    *,
    wrong_model_class: bool = False,
    generate_error: str | None = None,
):
    """Install offline fake transformers AutoConfig/AutoProcessor/AutoModelForCausalLM."""
    torch = pytest.importorskip("torch")
    import transformers

    nn = torch.nn
    state = {
        "autoconfig_calls": [],
        "processor_calls": [],
        "model_calls": [],
        "qwen_calls": [],
    }

    class FakeTLiveModelBase(nn.Module):
        def __init__(self, vocab_size: int = 256, hidden_size: int = 32) -> None:
            super().__init__()
            torch.manual_seed(0)
            text_config = trainer.MockConfig(
                model_type="qwen3_5",
                hidden_size=hidden_size,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=hidden_size // 4,
                rms_norm_eps=1e-6,
                layer_types=["full_attention", "linear_attention"],
                num_hidden_layers=2,
                vocab_size=vocab_size,
                max_position_embeddings=4096,
                intermediate_size=hidden_size * 2,
                rope_theta=10000.0,
            )
            self.model = trainer.MockTextModel(
                vocab_size,
                hidden_size,
                ["full_attention", "linear_attention"],
            )
            self.model.config = text_config
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.visual = nn.Linear(3, hidden_size, bias=False)
            self.config = trainer.MockConfig(
                model_type="tlive_omni",
                architectures=["TLiveOmniForConditionalGeneration"],
                auto_map={
                    "AutoConfig": "configuration_tlive_omni.TLiveOmniConfig",
                    "AutoModelForCausalLM": (
                        "modeling_tlive_omni.TLiveOmniForConditionalGeneration"
                    ),
                    "AutoProcessor": "processing_tlive_omni.TLiveOmniProcessor",
                },
                text_config=text_config,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                num_hidden_layers=2,
                layer_types=["full_attention", "linear_attention"],
                rms_norm_eps=1e-6,
                tie_word_embeddings=False,
            )
            self.forward_calls: list[dict] = []
            self.generate_calls: list[dict] = []
            self.generate_target_ids: list[int] = []
            self.generate_error = generate_error

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def tie_weights(self):
            return None

        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids, **kwargs}

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            pixel_values=None,
            image_grid_thw=None,
            mm_token_type_ids=None,
            position_ids=None,
            labels=None,
            output_hidden_states=False,
            **kwargs,
        ):
            if input_ids is None:
                raise ValueError("input_ids required")
            if pixel_values is None or pixel_values.numel() == 0:
                raise ValueError("TLive fake model received no image pixel_values")
            if mm_token_type_ids is not None and tuple(mm_token_type_ids.shape) != tuple(input_ids.shape):
                raise ValueError(
                    f"mm_token_type_ids shape {tuple(mm_token_type_ids.shape)} "
                    f"!= input_ids shape {tuple(input_ids.shape)}"
                )
            if position_ids is not None and int(position_ids.shape[-1]) != int(input_ids.shape[1]):
                raise ValueError(
                    f"position_ids length {tuple(position_ids.shape)} "
                    f"!= input_ids length {tuple(input_ids.shape)}"
                )
            self.forward_calls.append(
                {
                    "input_shape": tuple(input_ids.shape),
                    "pixel_shape": tuple(pixel_values.shape),
                    "mm_shape": None if mm_token_type_ids is None else tuple(mm_token_type_ids.shape),
                    "pos_shape": None if position_ids is None else tuple(position_ids.shape),
                }
            )
            hidden = self.model.embed_tokens(input_ids)
            vis = self.visual(pixel_values.to(device=hidden.device, dtype=hidden.dtype)).mean(dim=0)
            hidden = hidden + vis.view(1, 1, -1)
            for layer in self.model.layers:
                hidden = layer(hidden, attention_mask=attention_mask)
            hidden = self.model.norm(hidden)
            logits = self.lm_head(hidden)
            return trainer.MockCausalLMOutput(
                logits=logits,
                hidden_states=(hidden,) if output_hidden_states else None,
            )

        def generate(self, input_ids=None, attention_mask=None, **kwargs):
            pixel_values = kwargs.get("pixel_values")
            if pixel_values is None or pixel_values.numel() == 0:
                raise ValueError("TLive fake generate received no image pixel_values")
            if self.generate_error:
                raise RuntimeError(self.generate_error)
            self.generate_calls.append(
                {
                    "input_shape": tuple(input_ids.shape),
                    "attention_shape": (
                        None if attention_mask is None else tuple(attention_mask.shape)
                    ),
                    "pixel_shape": tuple(pixel_values.shape),
                    "kwargs": sorted(kwargs.keys()),
                }
            )
            target = torch.tensor(
                [self.generate_target_ids], dtype=torch.long, device=input_ids.device
            )
            return torch.cat([input_ids, target], dim=1)

    FakeTLiveModel = type(
        "TLiveOmniForConditionalGeneration",
        (FakeTLiveModelBase,),
        {},
    )
    WrongModel = type(
        "Qwen3_5ForConditionalGeneration",
        (FakeTLiveModelBase,),
        {},
    )
    tokenizer = trainer.MockTokenizer(base_vocab_size=256)

    class FakeTLiveProcessor:
        def __init__(self) -> None:
            self.tokenizer = tokenizer
            self.calls: list[dict] = []
            self.mode = "encoded"
            self.include_sequence_ids = True

        def apply_chat_template(self, messages, **kwargs):
            self.calls.append({"messages": messages, "kwargs": dict(kwargs)})
            images: list[str] = []
            texts: list[str] = []
            for message in messages:
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, list):
                    continue
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "image":
                        if "path" not in item or "image" in item:
                            raise RuntimeError(
                                "TLive processor expects image content under 'path'"
                            )
                        path = Path(str(item["path"]))
                        if not path.is_file():
                            raise FileNotFoundError(str(path))
                        images.append(str(path))
                    elif item.get("type") == "text":
                        texts.append(str(item.get("text", "")))
            if not images:
                raise ValueError("fake TLive processor received no image content")
            if not texts:
                raise ValueError("fake TLive processor received no text content")
            text = "\n".join(texts)
            if kwargs.get("add_generation_prompt"):
                text += "\nAssistant:"
            ids = tokenizer.encode(text, add_special_tokens=False) or [1]
            input_ids = torch.tensor([ids], dtype=torch.long)
            out: dict = {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }
            if self.mode == "encoded":
                out["pixel_values"] = torch.full(
                    (len(images), 3), 0.25, dtype=torch.float32
                )
                out["image_grid_thw"] = torch.tensor(
                    [[1, 2, 2]] * len(images), dtype=torch.long
                )
                if self.include_sequence_ids:
                    mm = torch.zeros_like(input_ids)
                    mm[0, 0] = 1
                    out["mm_token_type_ids"] = mm
                    out["position_ids"] = torch.arange(
                        int(input_ids.shape[1]), dtype=torch.long
                    ).unsqueeze(0)
            elif self.mode == "empty":
                out["pixel_values"] = torch.empty((0, 3), dtype=torch.float32)
            elif self.mode == "only_grid":
                out["image_grid_thw"] = torch.tensor(
                    [[1, 2, 2]] * len(images), dtype=torch.long
                )
            # mode == "unencoded": return only input_ids/attention_mask
            return out

    processor = FakeTLiveProcessor()
    model = (WrongModel if wrong_model_class else FakeTLiveModel)()
    state["processor"] = processor
    state["model"] = model
    state["tokenizer"] = tokenizer

    class FakeAutoConfig:
        @classmethod
        def from_pretrained(cls, model_spec, **kwargs):
            state["autoconfig_calls"].append((str(model_spec), dict(kwargs)))
            return SimpleNamespace(
                model_type="tlive_omni",
                architectures=["TLiveOmniForConditionalGeneration"],
                auto_map={
                    "AutoModelForCausalLM": (
                        "modeling_tlive_omni.TLiveOmniForConditionalGeneration"
                    )
                },
                hidden_size=32,
                vocab_size=256,
                text_config=SimpleNamespace(model_type="qwen3_5", hidden_size=32),
            )

    class FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, model_spec, **kwargs):
            state["processor_calls"].append((str(model_spec), dict(kwargs)))
            return processor

    class FakeAutoModelForCausalLM:
        @classmethod
        def from_pretrained(cls, model_spec, **kwargs):
            state["model_calls"].append((str(model_spec), dict(kwargs)))
            return model

    class ForbiddenQwen3_5:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            state["qwen_calls"].append((args, kwargs))
            raise AssertionError("Qwen3_5ForConditionalGeneration must not load TLive")

    monkeypatch.setattr(transformers, "AutoConfig", FakeAutoConfig)
    monkeypatch.setattr(transformers, "AutoProcessor", FakeAutoProcessor)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", FakeAutoModelForCausalLM)
    if hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        monkeypatch.setattr(
            transformers, "Qwen3_5ForConditionalGeneration", ForbiddenQwen3_5
        )
    return state


def _tlive_canonical_record(image_path: Path) -> dict:
    return {
        "id": "tlive-rec",
        "task_id": "tlive-rec",
        "domain": "grounding",
        "source_dataset": "fixture",
        "task": "Click OK",
        "instruction": "Click OK",
        "image": str(image_path),
        "prev_image": None,
        "history": [],
        "screen_size": [64, 64],
        "coord_space": "norm1000",
        "target_kind": "single",
        "chunk_len": 1,
        "chunk_kind": "single",
        "target": {
            "thought": "",
            "message": "",
            "action": {"type": "click", "x": 100, "y": 200, "label": "OK"},
            "compact": "click 100 200 OK",
            "confidence": 80.0,
            "coord_space": "norm1000",
        },
        "compact_v2": "click 100 200 OK",
        "confidence": 80.0,
        "reward": 1.0,
        "is_positive": True,
    }


def test_tlive_loader_requires_trust_remote_code_and_rejects_wrong_class(tmp_path, monkeypatch):
    model_dir = _write_tlive_model_dir(tmp_path)
    state = _install_fake_tlive_env(monkeypatch)

    with pytest.raises(RuntimeError, match="trust_remote_code"):
        trainer._load_real_base_and_processor(
            str(model_dir),
            dtype_name="fp32",
            load_in_4bit=False,
            trust_remote_code=False,
        )
    # No custom-code path may run when trust_remote_code was not allowed.
    assert state["autoconfig_calls"] == []
    assert state["processor_calls"] == []
    assert state["model_calls"] == []

    wrong_state = _install_fake_tlive_env(monkeypatch, wrong_model_class=True)
    with pytest.raises(RuntimeError, match="unexpected model class"):
        trainer._load_real_base_and_processor(
            str(model_dir),
            dtype_name="fp32",
            load_in_4bit=False,
            trust_remote_code=True,
        )
    assert wrong_state["qwen_calls"] == []
    assert wrong_state["model_calls"]
    assert wrong_state["model_calls"][0][1].get("trust_remote_code") is True
    assert wrong_state["processor_calls"]
    assert wrong_state["processor_calls"][0][1].get("trust_remote_code") is True


def test_tlive_offline_route_multimodal_labels_generate_and_mtp(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from PIL import Image

    model_dir = _write_tlive_model_dir(tmp_path)
    image_path = tmp_path / "screen.png"
    Image.new("RGB", (8, 8), "white").save(image_path)
    record = _tlive_canonical_record(image_path)
    state = _install_fake_tlive_env(monkeypatch)

    bundle = trainer.load_v2_bundle(
        str(model_dir),
        output_format="compact",
        dtype="fp32",
        device="cpu",
        trust_remote_code=True,
    )
    assert bundle.model_family == "tlive_omni"
    assert isinstance(bundle.model, torch.nn.Module)
    assert state["qwen_calls"] == []
    # TLive routes directly through its own AutoProcessor + AutoModelForCausalLM
    # (following the reference successful inference path).
    assert state["processor_calls"]
    assert state["processor_calls"][0][1].get("trust_remote_code") is True
    assert state["model_calls"]
    model_call_kwargs = state["model_calls"][0][1]
    assert model_call_kwargs.get("trust_remote_code") is True
    assert model_call_kwargs.get("local_files_only") is True
    assert isinstance(model_call_kwargs.get("dtype"), torch.dtype)

    encoder = bundle.encode_record(
        record,
        add_generation_prompt=True,
        include_target=False,
    )
    assert encoder["pixel_values"].shape[0] == 1
    assert encoder["image_grid_thw"].shape == (1, 3)
    processor_call = state["processor"].calls[-1]
    assert processor_call["kwargs"].get("tokenize") is True
    assert processor_call["kwargs"].get("enable_thinking") is False
    assert processor_call["kwargs"].get("use_audio_in_video") is False
    assert processor_call["kwargs"].get("videos_kwargs") == {}
    content = processor_call["messages"][0]["content"]
    image_items = [item for item in content if item.get("type") == "image"]
    assert len(image_items) == 1
    assert "path" in image_items[0] and "image" not in image_items[0]
    assert Path(image_items[0]["path"]).resolve() == image_path.resolve()

    full_enc = bundle.encode_record(
        record,
        add_generation_prompt=True,
        include_target=True,
    )
    prompt_len = int(encoder["input_ids"].shape[1])
    assert int(full_enc["input_ids"].shape[1]) > prompt_len
    labels = full_enc["labels"]
    assert torch.all(labels[:, :prompt_len] == -100)
    assert bool((labels[:, prompt_len:] != -100).all())
    target_len = int(full_enc["input_ids"].shape[1]) - prompt_len
    assert int(full_enc["mm_token_type_ids"].shape[1]) == prompt_len + target_len
    assert int(full_enc["position_ids"].shape[1]) == prompt_len + target_len
    assert int(full_enc["position_ids"][0, prompt_len]) == int(
        full_enc["position_ids"][0, prompt_len - 1]
    ) + 1
    supervised_ids = labels[0][labels[0] != -100].tolist()
    assert bundle.tokenizer.decode(supervised_ids, skip_special_tokens=True) == "click 100 200 OK"

    # Greedy generate: media is passed to generate, confidence comes from the
    # final generated-token hidden state (post lm_head pre-hook), not token 0.
    target_ids = bundle.tokenizer.encode("click 100 200 OK", add_special_tokens=False)
    state["model"].generate_target_ids = list(target_ids) + [
        int(bundle.tokenizer.eos_token_id)
    ]
    bundle.confidence_head = trainer.ResponseConfidenceHead(32)
    bundle.model.eval()
    generated = bundle.generate(record, max_new_tokens=32)
    assert generated["parse_ok"], generated["parse_error"]
    assert generated["actions"] == [
        {"type": "click", "x": 100, "y": 200, "label": "OK"}
    ]
    assert generated["confidence"] is not None
    assert 0.0 <= float(generated["confidence"]) <= 100.0
    assert generated["raw_confidence"] == generated["confidence"]
    generate_call = state["model"].generate_calls[-1]
    assert generate_call["pixel_shape"][0] >= 1
    assert generate_call["attention_shape"] == generate_call["input_shape"]
    assert {"pixel_values", "image_grid_thw", "mm_token_type_ids", "position_ids"} <= set(
        generate_call["kwargs"]
    )
    assert {"max_new_tokens", "do_sample", "use_cache"} <= set(
        generate_call["kwargs"]
    )
    forward_call = state["model"].forward_calls[-1]
    expected_full_len = prompt_len + len(target_ids)
    assert forward_call["input_shape"][1] == expected_full_len
    assert forward_call["mm_shape"][1] == expected_full_len
    assert forward_call["pos_shape"][1] == expected_full_len

    # MTP chain: decoder discovery, stage-1 freeze/copy, base hidden extraction
    # with multimodal tensors, and chunked MTP loss all run on the TLive model.
    from training.mtp_stages import (
        MTPStack,
        run_mtp_stage,
        staged_mtp_schedule,
    )

    stack = MTPStack.from_base(bundle.base_model, num_layers=1)
    stage_record = run_mtp_stage(stack, staged_mtp_schedule(3)[0])
    assert stage_record["trainable_params"] > 0
    mtp_enc = bundle.encode_record(
        record,
        add_generation_prompt=True,
        include_target=True,
    )
    mtp_labels = mtp_enc.pop("labels")
    mtp_ids = mtp_enc.pop("input_ids")
    mtp_extra = {
        key: value
        for key, value in mtp_enc.items()
        if key not in {"attention_mask", "labels", "input_ids"}
    }
    context = trainer.extract_base_mtp_context(
        bundle.base_model,
        input_ids=mtp_ids,
        attention_mask=mtp_enc.get("attention_mask"),
        detach=True,
        **mtp_extra,
    )
    result = trainer.mtp_chunk_loss(
        stack,
        context.hidden_states,
        mtp_ids,
        labels=mtp_labels,
        embed_tokens=context.embed_tokens or stack.embed_tokens,
        lm_head=context.lm_head or stack.lm_head,
        position_ids=context.position_ids,
        attention_mask=context.attention_mask,
        position_embeddings=context.position_embeddings,
        rotary_emb=context.rotary_emb,
        rope_position_ids=context.rope_position_ids,
    )
    assert torch.isfinite(result.loss)
    assert result.valid_counts[0] > 0


def test_tlive_real_encode_fails_closed_on_missing_or_unencoded_image(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from PIL import Image

    model_dir = _write_tlive_model_dir(tmp_path)
    image_path = tmp_path / "screen.png"
    Image.new("RGB", (8, 8), "white").save(image_path)
    record = _tlive_canonical_record(image_path)
    state = _install_fake_tlive_env(monkeypatch)
    bundle = trainer.load_v2_bundle(
        str(model_dir),
        output_format="compact",
        dtype="fp32",
        device="cpu",
        trust_remote_code=True,
    )

    missing_file_record = dict(record)
    missing_file_record["image"] = str(tmp_path / "does_not_exist.png")
    calls_before = len(state["processor"].calls)
    with pytest.raises(FileNotFoundError, match="image"):
        bundle.encode_record(missing_file_record, add_generation_prompt=True)
    assert len(state["processor"].calls) == calls_before

    missing_field_record = dict(record)
    missing_field_record.pop("image")
    with pytest.raises(ValueError, match="image"):
        bundle.encode_record(missing_field_record, add_generation_prompt=True)

    for mode in ("unencoded", "empty", "only_grid"):
        state["processor"].mode = mode
        with pytest.raises(RuntimeError, match="image"):
            bundle.encode_record(record, add_generation_prompt=True)
    assert len(state["processor"].calls) == 3


def test_tlive_generate_captures_confidence_hidden_without_second_forward(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from PIL import Image

    model_dir = _write_tlive_model_dir(tmp_path)
    image_path = tmp_path / "screen.png"
    Image.new("RGB", (8, 8), "white").save(image_path)
    record = _tlive_canonical_record(image_path)
    state = _install_fake_tlive_env(monkeypatch)
    bundle = trainer.load_v2_bundle(
        str(model_dir),
        output_format="compact",
        dtype="fp32",
        device="cpu",
        trust_remote_code=True,
    )
    bundle.confidence_head = trainer.ResponseConfidenceHead(32)
    bundle.model.eval()
    model = state["model"]

    target_ids = bundle.tokenizer.encode("click 100 200 OK", add_special_tokens=False)
    eos = int(bundle.tokenizer.eos_token_id)
    enc = bundle.encode_record(record, add_generation_prompt=True, include_target=False)
    prompt_len = int(enc["input_ids"].shape[1])
    media = {
        k: v for k, v in enc.items() if k not in {"input_ids", "attention_mask", "labels"}
    }
    full_ids = torch.cat(
        [enc["input_ids"], torch.tensor([target_ids], dtype=torch.long)], dim=1
    )
    media_full = trainer._extend_sequence_aligned_media(
        media, prompt_len, len(target_ids)
    )
    with torch.no_grad():
        _, ref_hidden = trainer._forward_with_hidden(
            bundle.model,
            bundle.base_model,
            {
                "input_ids": full_ids,
                "attention_mask": torch.ones_like(full_ids),
                **media_full,
            },
            want_hidden=True,
        )
    expected_conf = bundle.confidence_from_hidden(ref_hidden[0, -1, :])

    sampled = list(target_ids) + [eos]

    def fake_cached_generate(input_ids=None, attention_mask=None, **kwargs):
        seq = input_ids
        media_keys = {
            "pixel_values": kwargs.get("pixel_values"),
            "image_grid_thw": kwargs.get("image_grid_thw"),
        }
        model.generate_calls.append(
            {
                "input_shape": tuple(seq.shape),
                "pixel_shape": tuple(media_keys["pixel_values"].shape),
                "attention_shape": tuple(attention_mask.shape),
                "kwargs": sorted(kwargs.keys()),
            }
        )
        # Mimic one forward per sampled token: forward(prefix) predicts the next
        # token, then the sampled token is appended (EOS included, as in HF).
        for tid in sampled:
            with torch.no_grad():
                model.forward(
                    seq,
                    attention_mask=torch.ones_like(seq),
                    **media_keys,
                )
            nxt = torch.tensor([[int(tid)]], dtype=seq.dtype, device=seq.device)
            seq = torch.cat([seq, nxt], dim=1)
        return seq

    monkeypatch.setattr(model, "generate", fake_cached_generate)
    model.forward_calls.clear()
    model.generate_calls.clear()
    generated = bundle.generate(record, max_new_tokens=32)
    assert generated["parse_ok"], generated["parse_error"]
    assert generated["raw_confidence"] == pytest.approx(expected_conf, abs=1e-6)
    # Generated k clean tokens + EOS require k+1 forwards (prefill + decode).
    # No extra full multimodal forward is issued after generate().
    assert len(model.generate_calls) == 1
    assert len(model.forward_calls) == len(sampled)

    # max_new_tokens truncation: the final sampled token was not consumed by a
    # forward, so the fallback single full forward must run once.
    truncated = [target_ids[0]]

    def fake_truncated_generate(input_ids=None, attention_mask=None, **kwargs):
        seq = input_ids
        media_keys = {
            "pixel_values": kwargs.get("pixel_values"),
            "image_grid_thw": kwargs.get("image_grid_thw"),
        }
        for tid in truncated:
            with torch.no_grad():
                model.forward(seq, attention_mask=torch.ones_like(seq), **media_keys)
            nxt = torch.tensor([[int(tid)]], dtype=seq.dtype, device=seq.device)
            seq = torch.cat([seq, nxt], dim=1)
        return seq

    trunc_ids = torch.cat(
        [enc["input_ids"], torch.tensor([truncated], dtype=torch.long)], dim=1
    )
    trunc_media = trainer._extend_sequence_aligned_media(media, prompt_len, len(truncated))
    with torch.no_grad():
        _, trunc_hidden = trainer._forward_with_hidden(
            bundle.model,
            bundle.base_model,
            {
                "input_ids": trunc_ids,
                "attention_mask": torch.ones_like(trunc_ids),
                **trunc_media,
            },
            want_hidden=True,
        )
    trunc_expected = bundle.confidence_from_hidden(trunc_hidden[0, -1, :])
    monkeypatch.setattr(model, "generate", fake_truncated_generate)
    model.forward_calls.clear()
    trunc_out = bundle.generate(record, max_new_tokens=1)
    assert trunc_out["raw_confidence"] == pytest.approx(trunc_expected, abs=1e-6)
    # one prefill forward during fake generate + one fallback full forward
    assert len(model.forward_calls) == len(truncated) + 1


def test_tlive_generate_failure_does_not_fall_back_to_text(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from PIL import Image

    model_dir = _write_tlive_model_dir(tmp_path)
    image_path = tmp_path / "screen.png"
    Image.new("RGB", (8, 8), "white").save(image_path)
    record = _tlive_canonical_record(image_path)
    state = _install_fake_tlive_env(monkeypatch, generate_error="boom")
    bundle = trainer.load_v2_bundle(
        str(model_dir),
        output_format="compact",
        dtype="fp32",
        device="cpu",
        trust_remote_code=True,
    )
    with pytest.raises(RuntimeError, match="model.generate failed"):
        bundle.generate(record, max_new_tokens=4)
    assert state["model"].generate_calls == []

    # A real model without generate() must fail explicitly as well.
    bundle.model.generate = None
    with pytest.raises(RuntimeError, match="no generate"):
        bundle.generate(record, max_new_tokens=4)


def test_gradient_checkpointing_flag_disables_cache_and_records_memory_options(
    fixture_data, tmp_path, capsys
):
    pytest.importorskip("torch")
    out = tmp_path / "sft-grad-ckpt"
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
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--gradient-checkpointing",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    meta = json.loads((out / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["gradient_checkpointing_requested"] is True
    assert meta["gradient_checkpointing_enabled"] is True
    assert meta["gradient_checkpointing"]["use_cache_false"] is True
    assert meta["gradient_checkpointing"]["input_require_grads_enabled"] is True
    assert meta["use_cache_during_training"] is False
    report = json.loads((out / "train_report.json").read_text(encoding="utf-8"))
    assert report["gradient_checkpointing"]["gradient_checkpointing_enabled"] is True


def test_checkpoint_head_and_mtp_loading_fails_closed_on_missing_or_corrupt(
    fixture_data, tmp_path, capsys
):
    torch = pytest.importorskip("torch")
    import shutil

    sft_dir = tmp_path / "sft"
    rc = trainer.main(
        [
            "--data",
            str(fixture_data["jsonl"]),
            "--model",
            "mock-tiny",
            "--output",
            str(sft_dir),
            "--stage",
            "sft",
            "--output-format",
            "compact",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    mtp1_dir = tmp_path / "mtp1"
    rc = trainer.main(
        [
            "--data",
            str(fixture_data["jsonl"]),
            "--model",
            "mock-tiny",
            "--output",
            str(mtp1_dir),
            "--stage",
            "mtp1",
            "--init-from",
            str(sft_dir),
            "--output-format",
            "compact",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    loaded = trainer.load_v2_bundle(
        "mock-tiny", adapter=mtp1_dir, output_format="compact", device="cpu", dtype="fp32"
    )
    assert loaded.confidence_head is not None
    assert loaded.mtp_stack is not None
    assert len(loaded.mtp_stack.mtp_layers) == 1

    # Confidence head declared but missing must fail closed.
    sft_missing = tmp_path / "sft_missing_head"
    shutil.copytree(sft_dir, sft_missing)
    (sft_missing / "confidence_head.pt").unlink()
    with pytest.raises(FileNotFoundError, match="confidence"):
        trainer.load_v2_bundle(
            "mock-tiny", adapter=sft_missing, output_format="compact", device="cpu", dtype="fp32"
        )

    # Hidden-size mismatch on the confidence head must fail clearly.
    with pytest.raises(ValueError, match="hidden_size mismatch"):
        trainer.load_confidence_head(sft_dir / "confidence_head.pt", 64, device="cpu")

    # MTP stack declared but missing must fail closed.
    mtp_missing = tmp_path / "mtp1_missing_stack"
    shutil.copytree(mtp1_dir, mtp_missing)
    (mtp_missing / "mtp_stack.pt").unlink()
    with pytest.raises(FileNotFoundError, match="mtp_stack"):
        trainer.load_v2_bundle(
            "mock-tiny", adapter=mtp_missing, output_format="compact", device="cpu", dtype="fp32"
        )

    # Partial/corrupt MTP state must not be loaded silently.
    payload = torch.load(mtp1_dir / "mtp_stack.pt", map_location="cpu", weights_only=False)
    corrupt_payload = dict(payload)
    corrupt_state = dict(payload["state_dict"])
    removed_key = next(iter(corrupt_state))
    corrupt_state.pop(removed_key)
    corrupt_payload["state_dict"] = corrupt_state
    corrupt_dir = tmp_path / "mtp1_corrupt"
    shutil.copytree(mtp1_dir, corrupt_dir)
    torch.save(corrupt_payload, str(corrupt_dir / "mtp_stack.pt"))
    with pytest.raises(ValueError, match="do not match model"):
        trainer.load_v2_bundle(
            "mock-tiny", adapter=corrupt_dir, output_format="compact", device="cpu", dtype="fp32"
        )

    # Unknown/mismatched base layer metadata is rejected as well.
    bad_index_payload = dict(payload)
    bad_index_payload["base_decoder_layer_index"] = 99
    bad_index_dir = tmp_path / "mtp1_bad_index"
    shutil.copytree(mtp1_dir, bad_index_dir)
    torch.save(bad_index_payload, str(bad_index_dir / "mtp_stack.pt"))
    with pytest.raises(ValueError, match="base_decoder_layer_index mismatch"):
        trainer.load_v2_bundle(
            "mock-tiny", adapter=bad_index_dir, output_format="compact", device="cpu", dtype="fp32"
        )


def test_mtp_stage_inherits_sft_include_confidence_text(fixture_data, tmp_path, capsys):
    pytest.importorskip("torch")
    sft_dir = tmp_path / "sft-conftext"
    rc = trainer.main(
        [
            "--data",
            str(fixture_data["jsonl"]),
            "--model",
            "mock-tiny",
            "--output",
            str(sft_dir),
            "--stage",
            "sft",
            "--output-format",
            "compact",
            "--include-confidence-text",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    mtp_dir = tmp_path / "mtp1-conftext"
    rc = trainer.main(
        [
            "--data",
            str(fixture_data["jsonl"]),
            "--model",
            "mock-tiny",
            "--output",
            str(mtp_dir),
            "--stage",
            "mtp1",
            "--init-from",
            str(sft_dir),
            "--output-format",
            "compact",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "include_confidence_text=True" in captured.out
    meta = json.loads((mtp_dir / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["include_confidence_text"] is True



def test_parse_generated_text_canonicalizes_key_aliases_and_accepts_drawing_actions():
    parsed = trainer.parse_generated_text("key win+r conf=50", None, "compact")
    assert parsed["parse_ok"], parsed["parse_error"]
    assert parsed["actions"] == [{"type": "key", "keys": "meta+r"}]

    parsed = trainer.parse_generated_text("key Ctrl + Shift + S", None, "compact")
    assert parsed["parse_ok"], parsed["parse_error"]
    assert parsed["actions"] == [{"type": "key", "keys": "ctrl+shift+s"}]

    circle = trainer.parse_generated_text("circle 500 500 100 conf=50", None, "compact")
    assert circle["parse_ok"], circle["parse_error"]
    assert circle["actions"] == [
        {"type": "annotate", "shape": "circle", "x": 500, "y": 500, "radius": 100},
    ]
    ink = trainer.parse_generated_text("pen 100 200 120 220", None, "compact")
    assert ink["parse_ok"], ink["parse_error"]
    assert ink["actions"] == [
        {"type": "ink", "tool": "pen", "points": [[100, 200], [120, 220]]},
    ]


# ---------------------------------------------------------------------------
# General-QA replay rows (openskydive.replay_qa.v1)


def test_general_qa_replay_prompt_target_and_losses(tmp_path):
    torch = pytest.importorskip("torch")
    rec = _make_general_qa_record(tmp_path)
    assert trainer.is_general_qa(rec)
    assert not trainer.is_general_qa(
        {"record_type": "action", "schema_view": "openskydive.replay_qa.v1"}
    )

    prompt = rec["prompt"]
    for fmt in ("action_tokens", "compact"):
        text = trainer.build_prompt_text(
            rec, output_format=fmt, include_confidence_text=True
        )
        assert text == prompt
        assert "Next action" not in text
        assert "action tokens" not in text
        assert "compact command lines" not in text
        assert "Do not include conf=" not in text
        assert "<|chunk_bos|>" not in text
    messages = trainer.build_prompt_messages(
        rec, tmp_path, output_format="compact", image_field="image"
    )
    content = messages[0]["content"]
    assert content[0]["type"] == "image"
    assert Path(content[0]["image"]).resolve() == (tmp_path / rec["image"]).resolve()
    assert content[1] == {"type": "text", "text": prompt}
    messages_path = trainer.build_prompt_messages(rec, tmp_path, image_field="path")
    assert "path" in messages_path[0]["content"][0]
    assert "image" not in messages_path[0]["content"][0]

    action_bundle = trainer.load_v2_bundle(
        "mock-tiny", output_format="action_tokens", device="cpu", dtype="fp32"
    )
    compact_bundle = trainer.load_v2_bundle(
        "mock-tiny", output_format="compact", device="cpu", dtype="fp32"
    )
    answer_ids = action_bundle.tokenizer.encode(
        rec["answer"], add_special_tokens=False
    )
    expected_ids = answer_ids + [action_bundle.tokenizer.eos_token_id]
    for bundle in (action_bundle, compact_bundle):
        for fmt in ("action_tokens", "compact"):
            ids = trainer._target_ids_for_record(
                rec,
                bundle.tokenizer,
                fmt,
                has_action_tokens=bundle.has_action_tokens,
            )
            assert ids == expected_ids
            assert bundle.tokenizer.decode(ids[:-1], skip_special_tokens=True) == rec[
                "answer"
            ]
    args = SimpleNamespace(output_format="compact", include_confidence_text=False)
    est = trainer._estimate_record_tokens(rec, compact_bundle.tokenizer, args)
    prompt_ids = compact_bundle.tokenizer.encode(prompt, add_special_tokens=False)
    assert est == len(prompt_ids) + len(answer_ids) + 1
    assert est > len(answer_ids) + 1

    # Confidence and RLCD are masked for replay even if stray labels/negatives exist.
    labeled = dict(rec, confidence=99.0, target_success=True)
    labeled["meta"] = dict(rec["meta"], rollout_success=True)
    assert trainer.confidence_target(labeled) is None
    assert trainer.confidence_target(rec) is None

    enc = action_bundle.encode_record(
        rec, image_root=tmp_path, add_generation_prompt=True, include_target=True
    )
    labels = enc.pop("labels")
    logits, _ = trainer._forward_with_hidden(
        action_bundle.model, action_bundle.base_model, enc, want_hidden=False
    )
    head = trainer.ResponseConfidenceHead(8)
    hidden = torch.zeros(1, 4, 8)
    conf_loss, labeled_flag = trainer._confidence_loss_for_record(
        head, hidden, labels, labeled, eos_token_id=0
    )
    assert labeled_flag is False
    assert float(conf_loss.detach()) == 0.0
    neg_rec = dict(
        rec,
        rlcd_negatives=[
            {
                "compact_v2": "click 1 2",
                "action_tokens": _token_strings(
                    [{"type": "click", "x": 1, "y": 2}]
                ),
            }
        ],
    )
    rlcd_loss, neg_tokens = trainer._rlcd_loss_for_record(
        model=action_bundle.model,
        hook_base=action_bundle.base_model,
        enc=enc,
        labels=labels,
        positive_logits=logits,
        record=neg_rec,
        tokenizer=action_bundle.tokenizer,
        output_format="action_tokens",
        margin=0.5,
    )
    assert float(rlcd_loss.detach()) == 0.0
    assert neg_tokens == 0

    # Replay token weights are uniform even when coord_weight > 1.
    token_weights = trainer._TokenWeights(compact_bundle.tokenizer, "compact", 2.0)
    shift_labels = torch.tensor([[-100, ord("5"), ord("0"), 0]])
    default_weights = token_weights.weights_for_labels(shift_labels)
    plain_weights = token_weights.weights_for_labels(shift_labels, plain=True)
    assert float(default_weights[0, 2]) == pytest.approx(2.0)
    assert torch.all(plain_weights[0, 1:] == 1.0)
    assert float(plain_weights[0, 0]) == 0.0

    # Action-format keys on a replay row fail closed.
    polluted = dict(rec, target={"action": {"type": "click", "x": 1, "y": 2}})
    with pytest.raises(ValueError, match="action-format"):
        trainer.build_prompt_text(polluted)
    with pytest.raises(ValueError, match="empty answer"):
        trainer._target_ids_for_record(
            dict(rec, answer="   "),
            compact_bundle.tokenizer,
            "action_tokens",
            has_action_tokens=compact_bundle.has_action_tokens,
        )


def test_general_qa_replay_mock_bundle_encode_generate_and_eval_normalization(tmp_path):
    torch = pytest.importorskip("torch")
    from training.eval_omni_v2 import normalize_generate_result

    rec = _make_general_qa_record(
        tmp_path,
        rid="replay-gen-1",
        prompt="Describe the screenshot.",
        answer="A dark login screen.",
    )
    expected_keys = {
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
    for fmt in ("action_tokens", "compact"):
        bundle = trainer.load_v2_bundle(
            "mock-tiny", output_format=fmt, device="cpu", dtype="fp32"
        )
        prompt_enc = bundle.encode_record(
            rec,
            image_root=tmp_path,
            add_generation_prompt=True,
            include_target=False,
        )
        full_enc = bundle.encode_record(
            rec,
            image_root=tmp_path,
            add_generation_prompt=True,
            include_target=True,
        )
        plen = int(prompt_enc["input_ids"].shape[1])
        assert torch.equal(full_enc["input_ids"][:, :plen], prompt_enc["input_ids"])
        labels = full_enc["labels"]
        assert torch.all(labels[:, :plen] == -100)
        supervised_ids = labels[0][labels[0] != -100].tolist()
        assert (
            bundle.tokenizer.decode(supervised_ids, skip_special_tokens=True)
            == rec["answer"]
        )
        assert int(full_enc["pixel_values"].shape[0]) == 1
        decoded_prompt = bundle.tokenizer.decode(
            prompt_enc["input_ids"][0].tolist(), skip_special_tokens=True
        )
        assert rec["prompt"] in decoded_prompt
        assert "Next action" not in decoded_prompt

        generated = bundle.generate(rec, image_root=tmp_path, max_new_tokens=4)
        assert set(generated.keys()) == expected_keys
        assert generated["format"] == fmt
        assert generated["actions"] == []
        assert generated["parse_ok"] is False
        assert isinstance(generated["text"], str)
        assert "general_qa" in generated["parse_error"]
        normalized = normalize_generate_result(generated, output_format=fmt)
        assert normalized["parse_ok"] is False
        assert normalized["actions"] == []
        assert normalized["text"] == generated["text"]


def test_sft_mixed_general_qa_replay_and_action_mock(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    from PIL import Image

    img_action = tmp_path / "action.png"
    Image.new("RGB", (8, 8), "white").save(img_action)
    action = _make_record(
        rid="mixed-action",
        task="Click OK",
        image=str(img_action),
        actions=[{"type": "click", "x": 322, "y": 634}],
        target_kind="single",
        confidence=80.0,
        reward=1.0,
        compact_v2="click 322 634",
    )
    replay = _make_general_qa_record(
        tmp_path,
        rid="mixed-replay",
        prompt="What does the button say?",
        answer="OK",
        color=(9, 9, 9),
    )
    jsonl = tmp_path / "mixed_train.jsonl"
    jsonl.write_text(
        "\n".join(json.dumps(r) for r in (action, replay)) + "\n", encoding="utf-8"
    )
    out = tmp_path / "sft-mixed-replay"
    rc = trainer.main(
        [
            "--data",
            str(jsonl),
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
            "2",
            "--grad-accum",
            "1",
            "--lr",
            "1e-3",
            "--rlcd-weight",
            "0.5",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    steps = _read_steps(out / "train_steps.jsonl")
    assert len(steps) == 2
    mixed_fields = {
        "general_qa_rows",
        "general_qa_tokens",
        "general_qa_loss",
    }
    for row in steps:
        assert set(row.keys()) == set(trainer.REQUIRED_STEP_FIELDS) | mixed_fields
        assert math.isfinite(row["general_qa_loss"])
    replay_steps = [row for row in steps if row["general_qa_rows"] == 1]
    action_steps = [row for row in steps if row["general_qa_rows"] == 0]
    assert len(replay_steps) == 1 and len(action_steps) == 1
    replay_step = replay_steps[0]
    assert replay_step["general_qa_tokens"] > 0
    assert replay_step["general_qa_loss"] > 0.0
    assert replay_step["action_loss"] == 0.0
    assert replay_step["conf_loss"] == 0.0
    assert replay_step["rlcd_loss"] == 0.0
    assert replay_step["total_loss"] == pytest.approx(
        replay_step["general_qa_loss"], rel=1e-4, abs=1e-4
    )
    action_step = action_steps[0]
    assert action_step["general_qa_tokens"] == 0
    assert action_step["general_qa_loss"] == 0.0
    assert action_step["action_loss"] > 0.0
    assert action_step["conf_loss"] > 0.0
    assert action_step["rlcd_loss"] > 0.0
    assert action_step["total_loss"] == pytest.approx(
        action_step["action_loss"]
        + action_step["conf_loss"]
        + 0.5 * action_step["rlcd_loss"],
        rel=1e-4,
        abs=1e-4,
    )
    assert _read_steps(out / "train.log") == steps

    meta = json.loads((out / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["general_qa_rows_in_data"] == 1
    assert meta["action_rows_in_data"] == 1
    assert meta["general_qa_rows_processed"] == 1
    assert meta["general_qa_tokens_processed"] == replay_step["general_qa_tokens"]
    assert meta["general_qa_steps"] == 1
    report = json.loads((out / "train_report.json").read_text(encoding="utf-8"))
    assert report["general_qa_rows_in_data"] == 1
    assert report["general_qa_rows_processed"] == 1
    assert report["general_qa_steps"] == 1
    assert any("general_qa_loss" in item for item in report["losses"])

    bundle = trainer.load_v2_bundle(
        "mock-tiny", adapter=out, output_format="compact", device="cpu", dtype="fp32"
    )
    enc = bundle.encode_record(
        replay, image_root=tmp_path, add_generation_prompt=True, include_target=True
    )
    supervised = enc["labels"][0][enc["labels"][0] != -100].tolist()
    assert bundle.tokenizer.decode(supervised, skip_special_tokens=True) == "OK"
    generated = bundle.generate(replay, image_root=tmp_path, max_new_tokens=4)
    assert generated["actions"] == []
    assert generated["parse_ok"] is False
