#!/usr/bin/env bash
# Unified macOS launcher for OpenSkydive (Elvin-yk/openskydive @ feat/whitebox-hybrid-kv).
# Usage:
#   OPENSKYDIVE_GATEWAY_URL=http://127.0.0.1:8780 ./scripts/start_macos_client.sh browser [start_url]
#   OPENSKYDIVE_GATEWAY_URL=http://127.0.0.1:8780 ./scripts/start_macos_client.sh desktop
#   ./scripts/start_macos_client.sh codex [start_url]
#   ./scripts/start_macos_client.sh demo
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${OPENSKYDIVE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
MODE="${1:-browser}"
START_URL="${2:-https://www.bilibili.com}"
PORT="${OPENSKYDIVE_PORT:-9998}"
GATEWAY_URL="${OPENSKYDIVE_GATEWAY_URL:-http://127.0.0.1:8780}"

if [ ! -x "${PY}" ]; then
  echo "[macos-client] Python venv not found at ${PY}. Run installation steps in docs/MACOS_DEPLOYMENT_MANUAL.md first." >&2
  exit 1
fi

cd "${REPO_DIR}"

check_gateway() {
  local base="${GATEWAY_URL%/}"
  base="${base/ws:\/\//http:\/\/}"
  base="${base/wss:\/\//https:\/\/}"
  base="${base%/gateway/v1/ws}"
  echo "[macos-client] Probing gateway health: ${base}/gateway/v1/health"
  if curl -sf --max-time 6 "${base}/gateway/v1/health"; then
    echo ""
  else
    echo "[macos-client] WARNING: gateway ${base}/gateway/v1/health is not reachable yet." >&2
    echo "[macos-client] Make sure your SSH tunnel or peer_ws_bridge is running, or set OPENSKYDIVE_GATEWAY_URL." >&2
  fi
}

case "${MODE}" in
  browser)
    check_gateway
    echo "[macos-client] Starting Browser Mode (open navigation + realtime voice/pixel) on http://127.0.0.1:${PORT}"
    exec env OPENSKYDIVE_BROWSER_OPEN_NAV=1 "${PY}" -m openskydive serve \
      --browser "${START_URL}" \
      --viewport 1280x800 \
      --realtime \
      --gateway-url "${GATEWAY_URL}" \
      --host 127.0.0.1 \
      --port "${PORT}"
    ;;

  desktop)
    check_gateway
    if ! command -v cliclick >/dev/null 2>&1; then
      echo "[macos-client] ERROR: 'cliclick' not found. Install it first: brew install cliclick" >&2
      exit 1
    fi
    if [ ! -d "${REPO_DIR}/desktop/node_modules" ]; then
      echo "[macos-client] Installing Electron HUD dependencies..."
      npm --prefix "${REPO_DIR}/desktop" ci
    fi
    echo "[macos-client] Building Electron HUD web assets & launching macOS floating orb (gateway=${GATEWAY_URL})"
    npm --prefix "${REPO_DIR}/desktop" run build:web
    exec env \
      OPENSKYDIVE_PYTHON="${PY}" \
      OPENSKYDIVE_MODE=real \
      OPENSKYDIVE_REALTIME=1 \
      OPENSKYDIVE_GATEWAY_URL="${GATEWAY_URL}" \
      npm --prefix "${REPO_DIR}/desktop" exec -- electron .
    ;;

  codex)
    echo "[macos-client] Verifying Codex CLI login..."
    codex login status
    echo "[macos-client] Starting Browser Mode backed by direct Codex CLI on http://127.0.0.1:${PORT}"
    exec env OPENSKYDIVE_BROWSER_OPEN_NAV=1 "${PY}" -m openskydive serve \
      --browser "${START_URL}" \
      --viewport 1280x800 \
      --provider codex \
      --host 127.0.0.1 \
      --port "${PORT}"
    ;;

  demo)
    echo "[macos-client] Starting zero-permission virtual demo desktop on http://127.0.0.1:${PORT}"
    exec "${PY}" -m openskydive demo --host 127.0.0.1 --port "${PORT}"
    ;;

  *)
    echo "Usage: $0 {browser [url]|desktop|codex [url]|demo}" >&2
    exit 2
    ;;
esac
