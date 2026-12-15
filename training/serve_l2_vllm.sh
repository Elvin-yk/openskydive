#!/usr/bin/env bash
# Serve a merged OpenSkydive L2 thinker model with vLLM (OpenAI-compatible).
# Requires: uv pip install 'vllm[audio]' (PCM16/WAV audio -> Qwen2.5-Omni input_audio).
# Run inside WSL2/Linux where vLLM+CUDA are installed:
#   training/serve_l2_vllm.sh /path/to/qwen25-omni-3b-compact-thinker-fp16
# Then configure OpenSkydive: tier_mode=auto, l2_base_url=http://127.0.0.1:8000/v1,
# l2_model=local-omni, tier_latency_budget_ms=500.
set -euo pipefail
MODEL_DIR="${1:?usage: serve_l2_vllm.sh <merged-thinker-model-dir> [extra vllm serve args...]}"
shift || true
MODEL_DIR="$(cd "$(dirname "$MODEL_DIR")" && pwd)/$(basename "$MODEL_DIR")"
# If running from WSL against a Windows path, convert via wslpath.
if command -v wslpath >/dev/null 2>&1; then
  MODEL_DIR="$(wslpath -a "$MODEL_DIR")"
fi
exec vllm serve "$MODEL_DIR" \
  --served-model-name local-omni \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.82 \
  --max-num-seqs 2 \
  --port 8000 --host 0.0.0.0 \
  --disable-log-requests \
  --mm-processor-kwargs '{"max_pixels": 65536, "min_pixels": 4096}' \
  --limit-mm-per-prompt '{"image": 2, "audio": 1}' \
  "$@"
