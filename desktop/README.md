# Desktop HUD and local service

The [quickstart](../QUICKSTART.md) covers the reference deployment. This page lists the desktop launch modes and how to check an existing setup. Run commands from the repository root. Electron connects to a local Python daemon, which can call a compatible service directly or use an OpenSkydive gateway.

```bash
npm --prefix desktop ci
npm --prefix desktop run start:virtual
```

Use a Python environment with OpenSkydive installed. Activate that environment, use the repository's `.venv`, or set `OPENSKYDIVE_PYTHON`. Check `OPENSKYDIVE_GATEWAY_URL`, `OPENSKYDIVE_GATEWAY_TOKEN`, and saved settings before launch. The HUD can reuse a compatible running daemon. Environment variables only reach a newly started process. Fully quit the application from the tray before switching desktop targets.

| npm script | Desktop and intended use |
| --- | --- |
| `start:virtual` | Virtual desktop with vision-only input and the selected model or gateway. Start here for model tests. |
| `start:demo` | Virtual desktop with a built-in script. Checks the UI and action pipeline only. |
| `start:vision` | Real screen with vision-only input. Choose Guide or Strict before starting a task. |
| `start` | Real screen with saved settings and shortcut preferences. |
| `start:remote`, `start:remote:vision` | Real screen with the HUD visible to capture. The latter enables vision-only input. **Screen sharing and model screenshots may expose task text and confirmation prompts.** |

## Configure the connection in one place

1. At the top of Settings, choose **A. Turn-based inference** or **B. Continuous sessions**. A offers Direct API and Step gateway. B offers Continuous stream and Realtime compatibility. In Continuous stream choose keyboard, native audio, streaming ASR at the gateway, or a separate streaming recognizer. Follow the [local setup](../QUICKSTART.md#b-local-audiovisual-streaming-on-one-gpu) for loopback addresses and the virtual test.
2. Use the [configuration matrix](../docs/ROUTES.md) to select the service and input. Start with keyboard-only input to check the vision path. Configure speech, narration, observation, and execution on the same page. Connection tests run on demand.
3. Review data destinations and choose the execution policy. Stop any active task before saving connection changes. Save and reopen the microphone after changing presets. If another client changed the settings, reopen the window and review the current configuration.

In Continuous stream, enabling the microphone also authorizes screen updates between tasks. Stop the microphone to close the session. Independent ASR receives audio only. Its final text and the screen stream go to the policy gateway. A partial transcript can trigger a stop. It cannot authorize another action. Native speech bypasses transcription and requires confirmation for every real input.

The remote npm scripts share the HUD only. The [Holo launcher’s remote mode](../docs/VLLM.md#remote-desktop-visibility) also shares Electron annotations so Guide markers can appear on the remote screen. Settings keep their OS capture protection unless you add `-ShareSettings` to `-Remote`. This exposes visible configuration fields for the current launch.

| Shortcut | Action |
| --- | --- |
| `Ctrl/Cmd + Shift + Space` | Focus text input |
| `Ctrl/Cmd + Shift + V` | Toggle speech input |
| `Ctrl/Cmd + Shift + X` | Stop and discard pending speech |

## Development

Run `npm --prefix desktop run typecheck` and `npm --prefix desktop run build:web` after UI changes. For connection or audio routing changes, also run `node --experimental-strip-types desktop/tests/voice-input.test.mjs`.

Check launch arguments in the [main process](electron/main.cjs) and input and status handling in the [HUD](src/hud/HudApp.tsx). Keep provider inference and permission decisions in their respective Python modules.
