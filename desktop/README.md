# OpenSkydive Desktop Client (Electron + Vite)

Decoupled desktop shell (HUD capsule + click-through full-screen Overlay + WebAudio AEC3 mic pipeline) talking to the local OpenSkydive Client Daemon, which in turn connects exclusively over `openskydive.gateway.v1` (`/gateway/v1/ws`).

## Quick Start (One-Command Virtual Demo)

```bash
cd desktop
npm install
npm run start:demo
```

This builds the Vite UI, auto-spawns `openskydive daemon --demo --embedded-gateway`, and opens:
- **Floating HUD Capsule** (`Ctrl/Cmd+Shift+Space` to toggle, `Ctrl/Cmd+Shift+X` or double `Esc` to emergency stop)
- **Click-Through Full-Screen Overlay** (auto-derived click ripples, drag paths, scroll indicators, and edge aura — excluded from capture frames via `setContentProtection(true)`)

## Real Desktop + Standalone Inference Gateway

Terminal 1 — Inference Gateway (holds model provider credentials / adapters):
```bash
openskydive gateway --port 8780 --token my-secret --provider openai --model gpt-4.1
```

Terminal 2 — Desktop Shell (zero provider keys on client):
```bash
cd desktop
OPENSKYDIVE_MODE=real \
OPENSKYDIVE_GATEWAY_URL=ws://127.0.0.1:8780/gateway/v1/ws \
OPENSKYDIVE_GATEWAY_TOKEN=my-secret \
npm start
```
