#!/usr/bin/env bash
# Serve a merged OpenSkydive Qwen2.5-Omni Thinker model with SGLang (RadixAttention).
#
# Prerequisites (WSL2 / Linux with CUDA):
#   pip install "sglang[all]"
#   # 1. Export merged fp16/bf16 thinker weights (lossless LoRA merge):
#   python training/export_merged_l2.py \
#       --model training/cache/Qwen2.5-Omni-3B \
#       --adapter training/cache/openskydive-omni-3b-compact-lora \
#       --output training/outputs/qwen25-omni-3b-compact-thinker-fp16 \
#       --dtype fp16
#   # 2. Convert Qwen2.5-Omni Thinker -> native SGLang Qwen2.5-VL checkpoint (~7.5 GB, drops audio_tower):
#   python training/convert_omni_to_sglang_vl.py \
#       --src training/outputs/qwen25-omni-3b-compact-thinker-fp16 \
#       --dst training/outputs/qwen25-omni-3b-compact-sglang-vl-fp16
#
# Usage:
#   bash training/serve_l2_sglang.sh training/outputs/qwen25-omni-3b-compact-sglang-vl-fp16
#   # Optional AWQ/FP8 quantization:
#   bash training/serve_l2_sglang.sh /path/to/model --quantization fp8
#
# Then start OpenSkydive Gateway (Windows or Linux):
#   python -m openskydive gateway --provider sglang --base-url http://127.0.0.1:30000/v1 --port 8780 --token dev-token
set -euo pipefail

MODEL_DIR="${1:?usage: serve_l2_sglang.sh <merged-thinker-model-dir> [extra sglang args...]}"
shift || true

# Resolve relative paths and support Windows paths when invoked from WSL2.
if command -v wslpath >/dev/null 2>&1 && [[ "$MODEL_DIR" =~ ^[A-Za-z]:\\ ]]; then
  MODEL_DIR="$(wslpath -u "$MODEL_DIR")"
fi
if [ -d "$MODEL_DIR" ]; then
  MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
fi

HOST="${SGLANG_HOST:-0.0.0.0}"
PORT="${SGLANG_PORT:-30000}"
MEM_FRAC="${SGLANG_MEM_FRACTION:-0.88}"
CTX_LEN="${SGLANG_CONTEXT_LEN:-4096}"
DTYPE="${SGLANG_DTYPE:-float16}"
PYTHON_BIN="${SGLANG_PYTHON:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$HOME/.venv-sglang/bin/python" ]; then
    PYTHON_BIN="$HOME/.venv-sglang/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

# Ensure venv tools (e.g. ninja for SGLang JIT kernels) are on PATH even when
# invoked without activating the virtualenv first.
if [ -x "$PYTHON_BIN" ]; then
  export PATH="$(dirname "$PYTHON_BIN"):$PATH"
fi

EXTRA_ATTN=()
if [ ! -x /usr/local/cuda/bin/nvcc ]; then
  # Without a full system CUDA toolkit, use Triton attention + PyTorch sampling
  # (avoids flashinfer cu13/cccl JIT mismatch) while keeping pip nvcc for small SGLang JIT ops.
  EXTRA_ATTN=(--attention-backend triton --sampling-backend pytorch)
  NV_CU_DIR="$("$PYTHON_BIN" -c 'import glob, sysconfig; p=glob.glob(sysconfig.get_paths()["purelib"]+"/nvidia/cu*/bin/nvcc"); print(p[0].rsplit("/bin/nvcc",1)[0] if p else "")' 2>/dev/null || true)"
  if [ -n "$NV_CU_DIR" ] && [ -x "$NV_CU_DIR/bin/nvcc" ]; then
    export CUDA_HOME="$NV_CU_DIR"
    export PATH="$NV_CU_DIR/bin:$PATH"
  fi
fi

exec "$PYTHON_BIN" -m sglang.launch_server \
  --model-path "$MODEL_DIR" \
  --served-model-name local-omni \
  --host "$HOST" \
  --port "$PORT" \
  --dtype "$DTYPE" \
  --context-length "$CTX_LEN" \
  --mem-fraction-static "$MEM_FRAC" \
  --schedule-conservativeness 0.3 \
  --grammar-backend xgrammar \
  --trust-remote-code \
  "${EXTRA_ATTN[@]}" \
  "$@"
