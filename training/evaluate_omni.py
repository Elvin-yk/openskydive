"""Evaluate a Qwen2.5-Omni thinker (base or LoRA adapter) on the virtual desktop.

Two metrics:
1. next-action exact match on held-out eval trajectory records (teacher-forced
   context, greedy generation, normalized action equality);
2. closed-loop task success on held-out eval tasks executed on a fresh virtual
   desktop for up to --max-steps steps.

Example:
    python training/evaluate_omni.py --tag base
    python training/evaluate_omni.py --adapter training/outputs/qwen25-omni-3b-lora --tag lora
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omni_common import build_messages, load_jsonl  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Heavy dependencies are optional at import time so `--help` works in a base install.
_IMPORT_ERROR: Exception | None = None
try:
    import torch  # noqa: E402
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration  # noqa: E402
except Exception as _exc:  # noqa: BLE001
    torch = None  # type: ignore[assignment]
    _IMPORT_ERROR = _exc

from openskydive.actions import Action, ActionError, _extract_json_object, parse_plan  # noqa: E402
from openskydive.backends.virtual import VirtualDesktop  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def move_batch(batch: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    moved = {}
    for k, v in batch.items():
        if not torch.is_tensor(v):
            continue
        moved[k] = v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device)
    return moved


def normalize_action(action: dict[str, Any]) -> dict[str, Any]:
    """Fields that define action semantics, for exact-match comparison."""
    t = action.get("type")
    keys = {
        "click": ("type", "x", "y", "label"),
        "double_click": ("type", "x", "y", "label"),
        "right_click": ("type", "x", "y", "label"),
        "type": ("type", "text"),
        "key": ("type", "keys"),
        "annotate": ("type", "shape", "x", "y", "to_x", "to_y", "text"),
        "done": ("type", "text"),
        "ask": ("type", "text"),
        "move": ("type", "x", "y"),
        "scroll": ("type", "x", "y", "amount"),
        "wait": ("type", "duration_ms"),
    }.get(t, ("type",))
    out = {k: action.get(k) for k in keys}
    if t in {"click", "double_click", "right_click"}:
        if isinstance(out.get("x"), (int, float)):
            out["x"] = int(round(out["x"]))
        if isinstance(out.get("y"), (int, float)):
            out["y"] = int(round(out["y"]))
        # Label wording varies; coordinates are the functional part.
        out.pop("label", None)
    if t == "annotate":
        out.pop("to_x", None)
        out.pop("to_y", None)
    return out


class OmniActor:
    def __init__(
        self,
        model_id: str,
        adapter: str | None,
        device: str = "cuda",
        max_new_tokens: int = 128,
        image_max_pixels: int = 0,
        dtype_name: str = "bf16",
        load_in_4bit: bool = False,
    ) -> None:
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        if image_max_pixels and hasattr(self.processor, "image_processor"):
            try:
                self.processor.image_processor.max_pixels = image_max_pixels
            except Exception:  # noqa: BLE001
                pass
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
            )
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                model_id,
                quantization_config=quant_config,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
        else:
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
            )
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            log(f"loaded LoRA adapter from {adapter}")
        if load_in_4bit:
            self.device = next(model.parameters()).device
        else:
            self.device = torch.device(device)
            model.to(self.device)
        model.eval()
        self.model = model
        self.max_new_tokens = max_new_tokens

    def _encode(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        enc = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return {k: v for k, v in enc.items() if torch.is_tensor(v)}

    def generate(self, messages: list[dict[str, Any]]) -> tuple[str, float]:
        with torch.no_grad():
            inputs = move_batch(self._encode(messages), self.device, self.dtype)
            plen = int(inputs["input_ids"].shape[1])
            t0 = time.perf_counter()
            gen = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            latency = (time.perf_counter() - t0) * 1000.0
        tokens = gen[:, plen:]
        text = self.processor.batch_decode(tokens, skip_special_tokens=True)[0]
        return text.strip(), latency

    def predict(self, record: dict[str, Any], data_dir: Path, *, task: str | None = None, history: list[str] | None = None) -> tuple[str, float, dict[str, Any] | None, str]:
        msgs = build_messages(record, data_dir, include_target=False, task=task, history=history)
        raw, latency = self.generate(msgs)
        try:
            plan = parse_plan(raw)
            return raw, latency, plan.to_dict(), ""
        except (ActionError, Exception) as exc:  # noqa: BLE001
            # Batched action-chunk output: {"thought": ..., "actions": [{...}, {...}]}
            try:
                data = _extract_json_object(raw)
                acts = data.get("actions")
                if isinstance(acts, list) and all(isinstance(a, dict) for a in acts):
                    return raw, latency, {"thought": str(data.get("thought") or ""), "message": str(data.get("message") or ""), "actions": acts}, ""
            except Exception:  # noqa: BLE001
                pass
            return raw, latency, None, str(exc)


def run_desktop_action(desktop: VirtualDesktop, action: Action) -> str:
    t = action.type
    if t in {"click", "double_click"}:
        return desktop.click(int(action.x or 0), int(action.y or 0)).detail
    if t == "type":
        return desktop.type_text(action.text or "").detail
    if t == "key":
        return desktop.press_key(action.keys or "").detail
    if t == "annotate":
        return desktop.add_annotation(action, 6000, 6000).detail
    if t in {"move", "scroll", "wait", "right_click"}:
        return "ok"
    return f"unsupported {t}"


def expected_for_task(task_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    recs = [r for r in records if r["task_id"] == task_id]
    cat = recs[0]["category"]
    task = recs[0]["task"]
    out: dict[str, Any] = {"category": cat, "task": task, "modality": recs[0].get("modality"), "lang": recs[0].get("lang")}
    if cat in {"notes", "message"}:
        texts = []
        for r in recs:
            a = (r.get("target") or {}).get("action") or {}
            if a.get("type") == "type":
                texts.append(a.get("text"))
        out["text"] = texts[0] if texts else None
    if cat == "delete":
        m = re.search(r"[\w\-.]+\.(?:md|csv|png|txt)", task)
        out["file"] = m.group(0) if m else None
    return out


def task_success(desktop: VirtualDesktop, exp: dict[str, Any]) -> bool:
    cat = exp["category"]
    if cat == "notes":
        return desk_notes(desktop) == exp.get("text")
    if cat == "message":
        return bool(desktop.messages) and desktop.messages[-1] == exp.get("text")
    if cat == "delete":
        return exp.get("file") not in desktop.files if exp.get("file") else False
    if cat == "annotate":
        return len(desktop.annotations) >= 1
    return False


def desk_notes(desktop: VirtualDesktop) -> str:
    return desktop.notes_text


async def evaluate(args: argparse.Namespace) -> int:
    data_dir = Path(args.data)
    all_eval = load_jsonl(data_dir / "eval.jsonl")
    records = [r for r in all_eval if r.get("target_kind", "single") == "single" and (r.get("target") or {}).get("action")]
    if args.max_records:
        records = records[: args.max_records]
    actor = OmniActor(
        args.model,
        args.adapter,
        max_new_tokens=args.max_new_tokens,
        image_max_pixels=args.image_max_pixels,
        dtype_name=args.dtype,
        load_in_4bit=args.load_in_4bit,
    )
    log(f"model={args.model} adapter={args.adapter or 'none'} eval_records={len(records)}")

    # 1) Next-action accuracy on eval records.
    exact = 0
    parsed_ok = 0
    latencies: list[float] = []
    samples: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        raw, lat, pred, err = actor.predict(rec, data_dir)
        latencies.append(lat)
        if pred is None:
            ok = False
        else:
            parsed_ok += 1
            ok = normalize_action(pred.get("action", {})) == normalize_action(rec["target"].get("action", {}))
        exact += int(ok)
        if len(samples) < 12:
            samples.append(
                {
                    "id": rec["id"],
                    "category": rec["category"],
                    "modality": rec["modality"],
                    "target_action": rec["target"].get("action"),
                    "pred_action": (pred or {}).get("action") if pred else None,
                    "raw": raw[:400],
                    "exact": ok,
                    "error": err[:160] if err else "",
                    "latency_ms": round(lat, 1),
                }
            )
        if (i + 1) % 5 == 0 or i + 1 == len(records):
            log(f"  record {i + 1}/{len(records)} exact={exact} parsed={parsed_ok} avg_lat={sum(latencies)/len(latencies):.0f}ms")
    next_action = {
        "records": len(records),
        "exact": exact,
        "exact_rate": round(exact / len(records), 4) if records else 0.0,
        "parsed_rate": round(parsed_ok / len(records), 4) if records else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "samples": samples,
    }

    # 2) Closed-loop rollout on held-out eval tasks.
    task_ids = []
    seen = set()
    for rec in all_eval:
        if rec.get("modality") == "audio" and args.text_only_rollout:
            pass
        if rec["task_id"] not in seen:
            seen.add(rec["task_id"])
            task_ids.append(rec["task_id"])
    if args.max_tasks:
        task_ids = task_ids[: args.max_tasks]
    if args.no_rollout:
        task_ids = []
    per_task = []
    succeeded = 0
    log(f"closed-loop eval on {len(task_ids)} held-out tasks (max_steps={args.rollout_steps})")
    for tid in task_ids:
        recs = [r for r in all_eval if r["task_id"] == tid]
        exp = expected_for_task(tid, all_eval)
        use_audio = args.audio_rollout and any(r.get("audio") for r in recs)
        base_rec = next((r for r in recs if bool(r.get("audio")) == use_audio), recs[0])
        desktop = VirtualDesktop()
        history: list[str] = []
        actions_trace: list[dict[str, Any]] = []
        model_calls = 0
        t0 = time.perf_counter()
        task_ok = False
        status = "max_steps"
        # Rollout frames are scratch files: keep them out of the dataset directory.
        with tempfile.TemporaryDirectory(prefix="openskydive-rollout-") as tmp_dir:
            frame_dir = Path(tmp_dir)
            frame_paths: list[Path] = []
            for step in range(args.rollout_steps):
                frame = desktop.render()
                frame_rel = f"__rollout_{tid}_{step}.jpg"
                frame_path = frame_dir / frame_rel
                frame.convert("RGB").save(frame_path, format="JPEG", quality=88)
                frame_paths.append(frame_path)
                probe = {
                    "task": base_rec["task"],
                    "image": frame_rel,
                    "audio": base_rec.get("audio") if use_audio else None,
                    "history": history,
                }
                if args.prev_frame and len(frame_paths) >= 2:
                    probe["prev_image"] = frame_paths[-2].name
                raw, lat, pred, err = actor.predict(probe, frame_dir)
                model_calls += 1
                if pred is None:
                    actions_trace.append({"step": step + 1, "raw": raw[:300], "error": err[:200], "latency_ms": round(lat, 1)})
                    status = "parse_error"
                    break
                if isinstance(pred.get("actions"), list):
                    pred_actions = pred["actions"]
                else:
                    pred_actions = [pred.get("action") or {}]
                broke = False
                for act_dict in pred_actions:
                    actions_trace.append({"step": len(actions_trace) + 1, "action": act_dict, "latency_ms": round(lat, 1)})
                    try:
                        allowed = {k: v for k, v in act_dict.items() if k in Action.__dataclass_fields__}
                        action = Action(**allowed)
                    except Exception as exc:  # noqa: BLE001
                        status = f"bad_action: {exc}"
                        broke = True
                        break
                    if action.type == "done":
                        status = "done"
                        broke = True
                        break
                    detail = run_desktop_action(desktop, action)
                    history.append(f"{action.describe()} -> {detail}")
                if broke:
                    break
        task_ok = task_success(desktop, exp)
        elapsed = (time.perf_counter() - t0) * 1000.0
        succeeded += int(task_ok)
        per_task.append(
            {
                "task_id": tid,
                "task": exp["task"],
                "category": exp["category"],
                "modality": "audio" if use_audio else "text",
                "success": task_ok,
                "status": status,
                "steps": len(actions_trace),
                "model_calls": model_calls,
                "elapsed_ms": round(elapsed, 1),
                "trace": actions_trace,
            }
        )
        log(f"  {tid} {exp['category']:<8} {'AUDIO' if use_audio else 'text ':<5} success={task_ok} status={status} actions={len(actions_trace)} calls={model_calls} {elapsed/1000:.1f}s")

    result = {
        "model": args.model,
        "adapter": args.adapter,
        "data": str(data_dir),
        "next_action": next_action,
        "rollout": {
            "tasks": len(per_task),
            "successes": succeeded,
            "task_success_rate": round(succeeded / len(per_task), 4) if per_task else 0.0,
            "per_task": per_task,
        },
        "timestamp": time.time(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"written {out}")
    log(f"SUMMARY next_action exact {next_action['exact']}/{next_action['records']} ({next_action['exact_rate']*100:.1f}%) · rollout {succeeded}/{len(per_task)} ({result['rollout']['task_success_rate']*100:.1f}%)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "data" / "virtual"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "eval.json"))
    parser.add_argument("--tag", default=None)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--image-max-pixels", type=int, default=0, help="Cap image pixels to match training (e.g. 262144)")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Model/compute dtype (use fp16 on T4)")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base weights in 4-bit NF4 (QLoRA evaluation on 16 GB GPUs)")
    parser.add_argument("--no-rollout", action="store_true", help="Only run next-action exact match (skip VirtualDesktop closed-loop rollout)")
    parser.add_argument("--audio-rollout", action="store_true", help="Use audio instructions for tasks that have audio")
    parser.add_argument("--prev-frame", action="store_true", help="Include the previous observation in rollout prompts (for temporal models)")
    parser.add_argument("--text-only-rollout", action="store_true")
    args = parser.parse_args()
    if _IMPORT_ERROR is not None:
        print(
            "error: training dependencies are missing (torch/transformers). "
            "Install them first, e.g. `pip install torch transformers peft accelerate qwen-omni-utils soundfile`. "
            f"Details: {_IMPORT_ERROR}",
            file=sys.stderr,
        )
        return 2
    if args.tag and args.out.endswith("eval.json"):
        args.out = str(Path(args.out).with_name(f"eval_{args.tag}.json"))
    return asyncio.run(evaluate(args))


if __name__ == "__main__":
    raise SystemExit(main())
