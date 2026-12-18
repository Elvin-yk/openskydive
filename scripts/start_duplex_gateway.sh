#!/usr/bin/env bash
# Launch OpenSkydive gateway with full-duplex Omni (Mode A single / Mode B dual)
# or roll back to classic DeepSeek, preserving Qwen3-ASR + DPDFNet4 denoising.
#
# Usage:
#   ./scripts/start_duplex_gateway.sh single-minicpm   # Mode A: MiniCPM-o 4.5 (:8810)
#   ./scripts/start_duplex_gateway.sh single-aura      # Mode A: AURA_2 (:8820)
#   ./scripts/start_duplex_gateway.sh dual-minicpm     # Mode B: MiniCPM-o 4.5 + precision executor
#   ./scripts/start_duplex_gateway.sh dual-aura        # Mode B: AURA_2 + precision executor
#   ./scripts/start_duplex_gateway.sh deepseek         # Rollback: DeepSeek-V4.1-Flash only

set -euo pipefail

PRESET="${1:-single-minicpm}"
HOST="${OPENSKYDIVE_GATEWAY_HOST:-127.0.0.1}"
PORT="${OPENSKYDIVE_GATEWAY_PORT:-8780}"
MINICPM_URL="${OPENSKYDIVE_MINICPM_BASE_URL:-http://127.0.0.1:8810/v1}"
AURA_URL="${OPENSKYDIVE_AURA_BASE_URL:-http://127.0.0.1:8820/v1}"
EXECUTOR_URL="${OPENSKYDIVE_DUPLEX_EXECUTOR_BASE_URL:-http://127.0.0.1:18000/v1}"
EXECUTOR_MODEL="${OPENSKYDIVE_DUPLEX_EXECUTOR_MODEL:-DeepSeek-V4.1-Flash-1214}"
STT_BACKEND="${OPENSKYDIVE_STT_BACKEND:-qwen3-asr}"
STT_MODEL="${OPENSKYDIVE_STT_MODEL:-/data/models/Qwen3-ASR-1.7B-hf}"
STT_DEVICE="${OPENSKYDIVE_STT_DEVICE:-cuda:0}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export OPENSKYDIVE_DEEPSEEK_THINKING="${OPENSKYDIVE_DEEPSEEK_THINKING:-off}"
export OPENSKYDIVE_STT_LANGUAGE="${OPENSKYDIVE_STT_LANGUAGE:-auto}"
export OPENSKYDIVE_STT_IDLE_SILENCE_MS="${OPENSKYDIVE_STT_IDLE_SILENCE_MS:-480}"
export OPENSKYDIVE_STT_ACTIVE_SILENCE_MS="${OPENSKYDIVE_STT_ACTIVE_SILENCE_MS:-380}"
export OPENSKYDIVE_STT_PARTIAL_INTERVAL_MS="${OPENSKYDIVE_STT_PARTIAL_INTERVAL_MS:-240}"
export OPENSKYDIVE_STT_DENOISE="${OPENSKYDIVE_STT_DENOISE:-dpdfnet4}"
export OPENSKYDIVE_STT_DENOISE_ATTENUATION_DB="${OPENSKYDIVE_STT_DENOISE_ATTENUATION_DB:-28}"
export OPENSKYDIVE_STT_VAD_THRESHOLD="${OPENSKYDIVE_STT_VAD_THRESHOLD:-0.58}"
export OPENSKYDIVE_STT_MIN_SPEECH_RMS="${OPENSKYDIVE_STT_MIN_SPEECH_RMS:-0.022}"
export OPENSKYDIVE_STT_MIN_SNR_RATIO="${OPENSKYDIVE_STT_MIN_SNR_RATIO:-2.6}"
export OPENSKYDIVE_STT_ONSET_FRAMES="${OPENSKYDIVE_STT_ONSET_FRAMES:-3}"
export OPENSKYDIVE_STT_ACTIVE_RMS_MULT="${OPENSKYDIVE_STT_ACTIVE_RMS_MULT:-1.65}"

COMMON_STT_ARGS=(
  --host "$HOST"
  --port "$PORT"
  --stt-backend "$STT_BACKEND"
  --stt-model "$STT_MODEL"
  --stt-device "$STT_DEVICE"
  --preload
)
DUPLEX_EXTRA_ARGS=()
case "${OPENSKYDIVE_DUPLEX_MUTE_MESSAGES:-0}" in
  1|true|TRUE|yes|YES|on|ON)
    DUPLEX_EXTRA_ARGS+=(--duplex-mute-messages)
    ;;
esac

case "$PRESET" in
  single-minicpm)
    exec python -m openskydive gateway \
      --provider duplex-omni \
      --duplex-mode single \
      --duplex-backend minicpm \
      --model MiniCPM-o-4_5 \
      --base-url "$MINICPM_URL" \
      "${DUPLEX_EXTRA_ARGS[@]}" \
      "${COMMON_STT_ARGS[@]}"
    ;;
  single-aura)
    exec python -m openskydive gateway \
      --provider duplex-omni \
      --duplex-mode single \
      --duplex-backend aura \
      --model AURA_2 \
      --base-url "$AURA_URL" \
      "${DUPLEX_EXTRA_ARGS[@]}" \
      "${COMMON_STT_ARGS[@]}"
    ;;
  dual-minicpm)
    exec python -m openskydive gateway \
      --provider duplex-omni \
      --duplex-mode dual \
      --duplex-backend minicpm \
      --model MiniCPM-o-4_5 \
      --base-url "$MINICPM_URL" \
      --executor-base-url "$EXECUTOR_URL" \
      --executor-model "$EXECUTOR_MODEL" \
      "${DUPLEX_EXTRA_ARGS[@]}" \
      "${COMMON_STT_ARGS[@]}"
    ;;
  dual-aura)
    exec python -m openskydive gateway \
      --provider duplex-omni \
      --duplex-mode dual \
      --duplex-backend aura \
      --model AURA_2 \
      --base-url "$AURA_URL" \
      --executor-base-url "$EXECUTOR_URL" \
      --executor-model "$EXECUTOR_MODEL" \
      "${DUPLEX_EXTRA_ARGS[@]}" \
      "${COMMON_STT_ARGS[@]}"
    ;;
  deepseek)
    exec python -m openskydive gateway \
      --provider deepseek \
      --model "$EXECUTOR_MODEL" \
      --base-url "$EXECUTOR_URL" \
      --api-key local \
      "${COMMON_STT_ARGS[@]}"
    ;;
  *)
    echo "Unknown preset: $PRESET (expected single-minicpm | single-aura | dual-minicpm | dual-aura | deepseek)" >&2
    exit 2
    ;;
esac
