#!/usr/bin/env bash
# Serve a merged OpenSkydive L2 thinker model with vLLM (OpenAI-compatible),
# then warm up the vision + audio encoders so the first real request is fast.
# Requires: uv pip install 'vllm[audio]' (PCM16/WAV audio -> Qwen2.5-Omni input_audio).
# Run inside WSL2/Linux where vLLM+CUDA are installed:
#   training/serve_l2_vllm.sh /path/to/qwen25-omni-3b-compact-thinker-fp16
# Then configure OpenSkydive: tier_mode=auto, l2_base_url=http://127.0.0.1:8000/v1,
# l2_model=local-omni, tier_latency_budget_ms=500.
set -euo pipefail
MODEL_DIR="${1:?usage: serve_l2_vllm.sh <merged-thinker-model-dir> [extra vllm serve args...]}"
shift || true
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# If invoked from WSL with a Windows drive path, convert via wslpath.
case "$MODEL_DIR" in
  [A-Za-z]:*)
    if command -v wslpath >/dev/null 2>&1; then
      MODEL_DIR="$(wslpath -a "$MODEL_DIR")"
    fi
    ;;
esac
MODEL_DIR="$(cd "$(dirname "$MODEL_DIR")" && pwd)/$(basename "$MODEL_DIR")"
if [ -z "${VLLM_BIN:-}" ]; then
  if command -v vllm >/dev/null 2>&1; then
    VLLM_BIN="$(command -v vllm)"
  elif [ -x /root/vllm-env/bin/vllm ]; then
    VLLM_BIN=/root/vllm-env/bin/vllm
  else
    echo "vllm not found (activate its venv or set VLLM_BIN)" >&2
    exit 127
  fi
fi
PY_BIN="${PY_BIN:-$(dirname "$VLLM_BIN")/python}"
PORT="${PORT:-8000}"
# An explicit IMAGE_MAX_PIXELS wins over the exported adapter budget. Legacy
# exports without a budget retain the original low-latency setting.
MM_KWARGS="$("$PY_BIN" - "$MODEL_DIR" "${IMAGE_MAX_PIXELS:-}" <<'PY'
import json
import sys
from pathlib import Path

meta_path = Path(sys.argv[1]) / "export_meta.json"
meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
pixels = int(sys.argv[2]) if sys.argv[2] else (meta.get("image_max_pixels") or 65536)
if type(pixels) is not int or pixels <= 0:
    raise SystemExit("IMAGE_MAX_PIXELS must be a positive integer")
print(json.dumps({"max_pixels": pixels, "min_pixels": min(4096, pixels)}))
PY
)"

cleanup() {
  if [ -n "${VPID:-}" ] && kill -0 "$VPID" 2>/dev/null; then
    kill "$VPID" 2>/dev/null || true
    wait "$VPID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$VLLM_BIN" serve "$MODEL_DIR" \
  --served-model-name local-omni \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.82 \
  --max-num-seqs 2 \
  --port "$PORT" --host 0.0.0.0 \
  --disable-log-requests \
  --mm-processor-kwargs "$MM_KWARGS" \
  --limit-mm-per-prompt '{"image": 2, "audio": 1}' \
  "$@" &
VPID=$!

READY=0
for _ in $(seq 1 240); do
  if curl -sS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "local-omni"; then
    READY=1
    break
  fi
  if ! kill -0 "$VPID" 2>/dev/null; then
    echo "vLLM exited before becoming ready" >&2
    wait "$VPID" 2>/dev/null || true
    exit 1
  fi
  sleep 1
done
if [ "$READY" = "1" ]; then
  echo "vLLM ready on :${PORT}; warming vision + audio encoders ..."
  "$PY_BIN" "$SCRIPT_DIR/warmup_l2.py" --base-url "http://127.0.0.1:${PORT}/v1" --model local-omni || \
    echo "warning: L2 warmup failed (server still running)" >&2
else
  echo "warning: timed out waiting for vLLM readiness; continuing" >&2
fi
wait "$VPID"
