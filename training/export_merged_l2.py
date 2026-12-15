"""Merge an OpenSkydive L2 LoRA adapter into a thinker-only fp16 model for fast serving.

The trainer saves PEFT adapters on top of Qwen2.5-Omni. For low-latency serving
(vLLM / FastAPI) we merge the adapter into base weights once, cast to fp16 and
save a thinker-only checkpoint (architecture ``Qwen2_5OmniThinkerForConditionalGeneration``)
plus processor/tokenizer files. The result loads directly with vLLM
(``vllm serve <out> --served-model-name local-omni ...``) and removes PEFT's
per-token Python overhead (~2x decode speedup in our measurements).

    python training/export_merged_l2.py \
        --model training/cache/Qwen2.5-Omni-3B \
        --adapter training/outputs/qwen25-omni-3b-compact \
        --output training/outputs/qwen25-omni-3b-compact-thinker-fp16 \
        --dtype fp16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_metadata import export_pixels  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="training/cache/Qwen2.5-Omni-3B")
    parser.add_argument("--adapter", required=True)
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--init-adapter", help="Merge the same SFT adapter used to initialize GRPO first")
    init.add_argument("--model-includes-init-adapter", action="store_true", help="The base already includes SFT")
    parser.add_argument("--image-max-pixels", type=int, help="Override the local adapter's image budget (0 = base default)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    args = parser.parse_args(argv)
    try:
        pixels = export_pixels(
            args.adapter, args.image_max_pixels, has_init_adapter=bool(args.init_adapter),
            model_includes_init_adapter=args.model_includes_init_adapter,
        )
    except ValueError as exc:
        parser.error(str(exc))

    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from openskydive.omni_images import configure_image_pixels
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    load_peft_adapter = None
    try:
        from openskydive.gateway.local_omni import _load_peft_adapter as load_peft_adapter
    except Exception:  # noqa: BLE001 - gateway extras (aiohttp) may be absent in training venv
        load_peft_adapter = None

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = Qwen2_5OmniProcessor.from_pretrained(args.model)
    configure_image_pixels(proc, pixels)
    base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    if load_peft_adapter is None:
        from peft import PeftModel

        load_peft_adapter = PeftModel.from_pretrained
    if args.init_adapter:
        base = load_peft_adapter(base, args.init_adapter).merge_and_unload()
    model = load_peft_adapter(base, args.adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    proc.save_pretrained(out)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    meta = {
        "base_model": args.model,
        "adapter": args.adapter,
        "init_adapter": args.init_adapter,
        "model_includes_init_adapter": args.model_includes_init_adapter,
        "image_max_pixels": pixels,
        "dtype": args.dtype,
        "architectures": cfg.get("architectures"),
        "files": sorted(p.name for p in out.iterdir()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
