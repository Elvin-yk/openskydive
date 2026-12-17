#!/usr/bin/env bash
# Launch boden-4090-single Linux Browser CUA stack wired to remote node-02 white-box gateway.
# Ports (strictly isolated from port 8765):
#   127.0.0.1:8781  -> Optional HTTP + WS peer bridge (only when OPENSKYDIVE_GATEWAY_URL is unset)
#   127.0.0.1:8788  -> Local zero-oracle 5-task CUA arena (optional default start URL)
#   0.0.0.0:8790    -> OpenSkydive Linux Browser CUA web console + live Chrome runtime
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${REPO_DIR}/.venv/bin/python"
START_URL="${1:-http://127.0.0.1:8788/}"
DIRECT_GATEWAY_URL="${OPENSKYDIVE_GATEWAY_URL:-}"
UPSTREAM="${OPENSKYDIVE_REMOTE_UPSTREAM:-${STILLFAIL_PEER_HTTP:-http://127.0.0.1:46113/peer}/boden-beijing-A100-8-node-02/8780}"
BRIDGE_PORT="${BRIDGE_PORT:-8781}"
ARENA_PORT="${ARENA_PORT:-8788}"
UI_PORT="${UI_PORT:-8790}"

cd "${REPO_DIR}"
mkdir -p logs

cleanup() {
  for pid in "${PID_UI:-}" "${PID_ARENA:-}" "${PID_BRIDGE:-}"; do
    [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

if [ -n "${DIRECT_GATEWAY_URL}" ]; then
  EFFECTIVE_GW_URL="${DIRECT_GATEWAY_URL}"
  HEALTH_URL="${EFFECTIVE_GW_URL/wss:\/\//https://}"
  HEALTH_URL="${HEALTH_URL/ws:\/\//http://}"
  HEALTH_URL="${HEALTH_URL%/ws}/health"
  echo "[b4090-cua] Using direct low-latency gateway URL (no peer bridge): ${EFFECTIVE_GW_URL}"
else
  EFFECTIVE_GW_URL="http://127.0.0.1:${BRIDGE_PORT}"
  HEALTH_URL="${EFFECTIVE_GW_URL}/gateway/v1/health"
  echo "[b4090-cua] Starting peer WS bridge 127.0.0.1:${BRIDGE_PORT} -> ${UPSTREAM}"
  PYTHONPATH=. "${PY}" scripts/peer_ws_bridge.py \
    --listen-host 127.0.0.1 --listen-port "${BRIDGE_PORT}" \
    --upstream "${UPSTREAM}" > logs/bridge_8781.log 2>&1 &
  PID_BRIDGE=$!
fi

echo "[b4090-cua] Starting local CUA arena on 127.0.0.1:${ARENA_PORT}"
PYTHONPATH=. "${PY}" scripts/cua_demo_arena.py \
  --host 127.0.0.1 --port "${ARENA_PORT}" > logs/arena_8788.log 2>&1 &
PID_ARENA=$!

# Wait until gateway health is reachable
for i in $(seq 1 20); do
  if curl -sf --max-time 5 "${HEALTH_URL}" >/dev/null 2>&1; then
    echo "[b4090-cua] Gateway health OK: $(curl -sS --max-time 5 "${HEALTH_URL}")"
    break
  fi
  sleep 0.5
done

echo "[b4090-cua] Starting OpenSkydive Unified Voice+Pixel Linux Browser CUA console on 0.0.0.0:${UI_PORT} (browser=${START_URL})"
OPENSKYDIVE_NO_BROWSER=1 OPENSKYDIVE_BROWSER_OPEN_NAV=1 PYTHONPATH=. "${PY}" -m openskydive serve \
  --browser "${START_URL}" \
  --viewport 1280x800 \
  --realtime \
  --gateway-url "${EFFECTIVE_GW_URL}" \
  --host 0.0.0.0 \
  --port "${UI_PORT}" \
  --no-open &
PID_UI=$!

wait "${PID_UI}"
