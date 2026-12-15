"""Exercise the LoRA training loop without downloading a checkpoint."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest


def test_short_lora_runs_encode_on_demand_and_flush_each_epoch(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("LoRA trainer requires CUDA")
    from training import train_lora as trainer

    targets = []

    class Processor:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            if not add_generation_prompt:
                targets.append(messages[-1]["content"][0]["text"])
            return {"input_ids": torch.tensor([[1, 2]] if add_generation_prompt else [[1, 2, 3]])}

        def save_pretrained(self, path):
            pass

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            self.config = SimpleNamespace()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def get_base_model(self):
            return self

        def gradient_checkpointing_enable(self, **kwargs):
            pass

        def enable_input_require_grads(self):
            pass

        def forward(self, input_ids, labels):
            assert labels.tolist() == [[-100, -100, 3]]
            return SimpleNamespace(loss=(self.weight - 0.25).square())

        def save_pretrained(self, path):
            assert self.weight.item() > 0

    monkeypatch.setattr(trainer, "_IMPORT_ERROR", None)
    monkeypatch.setattr(trainer, "torch", torch)
    monkeypatch.setattr(trainer, "Qwen2_5OmniProcessor", Processor, raising=False)
    monkeypatch.setattr(trainer, "Qwen2_5OmniThinkerForConditionalGeneration", Model, raising=False)
    monkeypatch.setattr(trainer, "LoraConfig", SimpleNamespace, raising=False)
    monkeypatch.setattr(trainer, "get_peft_model", lambda model, cfg: model, raising=False)
    monkeypatch.setattr(trainer, "get_cosine_schedule_with_warmup",
                        lambda opt, **kwargs: torch.optim.lr_scheduler.StepLR(opt, step_size=10), raising=False)
    row = dict(task="Save", image="frame.jpg", bbox=[20, 30, 40, 50],
               target={"action": dict(type="click", x=30, y=40, label="Save")})
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(dict(row, id=i)) for i in range(5)), encoding="utf-8")
    results = tmp_path / "results.json"

    def run(label_mode, *extra):
        targets.clear()
        monkeypatch.setattr(sys, "argv", [
            "train_lora", "--data", str(tmp_path), "--output", str(tmp_path), "--results", str(results),
            "--compact", label_mode, "--grad-accum", "4", "--epochs", "2", *extra,
        ])
        assert trainer.main() == 0
        return json.loads(results.read_text(encoding="utf-8"))

    short = run("--drop-grounding-labels", "--max-steps", "1")
    assert short["optimizer_steps"] == 1 and short["samples_encoded"] == 4
    assert short["drop_grounding_labels"] and not short["drop_click_labels"]
    assert targets == ["click 30 40"] * 4
    full = run("--drop-click-labels", "--dtype", "fp16")
    assert full["drop_click_labels"] and not full["drop_grounding_labels"]
    assert targets == ["click 30 40"] * 5
    assert full["samples_encoded"] == full["encoding_cache_hits"] == 5
    assert full["optimizer_steps"] == 4 and full["skipped_updates"] == 0
    log = (tmp_path / "train_log.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["records"] for line in log.splitlines()] == [4, 1, 4, 1]
