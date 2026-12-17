#!/usr/bin/env bash
# Run inside Ubuntu / WSL2. Keep the engine local and the policy gateway separate.
set -euo pipefail
umask 077
state="$HOME/.cache/openskydive/holo-vllm.pid"
bin=${VLLM_BIN:-"$HOME/.venv-vllm/bin/vllm"}
running() {
  [[ -f "$state" ]] && read -r pid started <"$state" &&
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/stat" ]] &&
    [[ "$(awk '{print $22}' "/proc/$pid/stat")" == "$started" ]] &&
    grep -Fzxq -- "$bin" "/proc/$pid/cmdline" &&
    grep -Fzxq 'holo-3.1-4b' "/proc/$pid/cmdline"
}
case "${1:-}" in
  --status)
    if running; then echo "Holo vLLM running (PID $pid)"; else echo "Holo vLLM not managed here"; fi
    exit 0 ;;
  --stop)
    if running; then
      kill -TERM "$pid"
      for i in {1..90}; do
        if ! running; then echo "Holo vLLM stopped"; exit 0; fi
        sleep 1
      done
      echo "Timed out waiting for Holo vLLM" >&2
      exit 1
    fi
    echo "Holo vLLM not managed here"
    exit 0 ;;
esac
model=${1:-"$HOME/models/Holo-3.1-4B-openskydive-1080"}
[[ -x "$bin" ]] || { echo "Set VLLM_BIN to the path to vllm" >&2; exit 1; }
[[ -f "$model/config.json" && -f "$model/chat_template.jinja" ]] || {
  echo "Expected a local merged Holo checkpoint with its tokenizer and chat template" >&2
  exit 1
}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$(dirname "$state")"
exec 9>"$state.lock"
flock -n 9 || { echo "A Holo server is already starting or running" >&2; exit 1; }
if running; then echo "Holo vLLM is already running" >&2; exit 1; fi
echo "$$ $(awk '{print $22}' "/proc/$$/stat")" >"$state"
exec "$bin" serve "$model" \
  --served-model-name holo-3.1-4b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --quantization fp8_per_channel --load-format safetensors \
  --gpu-memory-utilization 0.67 --max-model-len 4096 --max-num-seqs 1 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}' \
  --enable-prefix-caching --enable-chunked-prefill \
  --enable-prompt-tokens-details --max-num-batched-tokens 3072 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --mm-processor-kwargs '{"size":{"longest_edge":2097152,"shortest_edge":4096}}' \
  --mm-processor-cache-gb 0.25 --default-chat-template-kwargs '{"enable_thinking":false}' \
  --disable-log-requests --disable-uvicorn-access-log
