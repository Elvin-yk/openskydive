# Quickstart for turn-based inference

Run these commands from the repository root in an activated Python 3.10+ virtual environment. The desktop HUD also requires Node.js and npm. Saved settings can affect model connections, memory, and recording. For an isolated trial, use a fresh terminal with a separate `OPENSKYDIVE_HOME`.

```bash
python -m pip install -e ".[dev]"
python -m openskydive doctor --demo
python -m openskydive run "Write a note: hello" --demo
```

The last command should type `hello` once on the virtual desktop and finish. The `--demo` flag, `start:demo`, and default `bench` run **scripted tests**. They need no credentials or real applications.

## 1. Start the vision model

The reference setup uses Linux or WSL2, a 12 GB NVIDIA GPU, an environment with SGLang installed, and a trusted local copy of Qwen3-VL-4B-Instruct-FP8. The Python project installation does not include model weights, CUDA, or SGLang. The [serving script](training/serve_l2_sglang.sh) enables `--trust-remote-code` and looks for `~/.venv-sglang/bin/python` first. Set `SGLANG_PYTHON` to select another interpreter.

In a Bash shell in terminal A, replace the model path and wait for the service to become ready.

```bash
SGLANG_HOST=127.0.0.1 SGLANG_PORT=30000 SGLANG_MEM_FRACTION=0.63 SGLANG_CONTEXT_LEN=4096 MAX_PIXELS=1048576 \
  bash training/serve_l2_sglang.sh /path/to/Qwen3-VL-4B-Instruct-FP8 \
  --disable-radix-cache --max-running-requests 2 --max-total-tokens 4352
```

These settings reproduce the [single-machine trials](docs/EVALUATION.md). Leave GPU memory for foreground applications. The 4,352-token limit is shared across requests. The script retains the historical alias `local-omni`. The weights loaded here handle images and text only.

### Check both A presets independently

Once the local service is ready, run the following command in the Python environment with OpenSkydive installed. The harness creates a fresh virtual desktop per task, ignores saved personal settings, and connects to `127.0.0.1:30000/v1`. It starts its own gateway.

```bash
python -m benchmarks.turn_smoke
```

The [harness](benchmarks/turn_smoke.py) first tests an in-process step gateway with Compact, then a direct API with JSON Schema. Both paths cover opening apps, marking targets, selecting files, and typing in English and Chinese. The model server must accept images and the corresponding output formats. If the command returns a nonzero exit code, inspect the actions in the failed trials. See the [checks and results](docs/EVALUATION.md).

## 2. Start the inference gateway

In terminal B, use the Python environment with OpenSkydive installed. The first trial uses typed instructions with no microphone or additional provider. Use a clean configuration directory and remove inherited fallback endpoint settings from this test shell to prevent forwarding. If `OPENSKYDIVE_GATEWAY_TOKEN` is set, configure the matching token on the client.

```bash
python -m openskydive gateway --host 127.0.0.1 --port 18780 --provider sglang --model local-omni --base-url http://127.0.0.1:30000/v1 --sglang-format compact --sglang-constrained --sglang-coord-space norm1000 --kv-mode single --stt-backend off
```

Use port `18780` for the client's Gateway URL. The HTTP endpoint on `30000/v1` serves the model. Both services bind to loopback in this example. Some Windows systems reserve the CLI's default port 8780. For WinError 10013, run `netsh interface ipv4 show excludedportrange protocol=tcp`, choose a free port, and update both the gateway's `--port` and every client URL.

## 3. Run a real model on a virtual desktop

In terminal C, try one task. **Keep `--virtual`** because omitting it changes the execution target.

```bash
python -m openskydive run "Open Notes" --virtual --vision-only --gateway-url 127.0.0.1:18780 --profile step --max-steps 6 --json
```

Check the `gateway_session` route, actions, and termination event. The route name `sglang-realtime` can appear even with continuous frame delivery disabled. Treat `done` as a model report. To watch the virtual desktop, launch the HUD in terminal C.

```bash
npm --prefix desktop ci
npm --prefix desktop run start:virtual
```

In desktop settings, select **A → Step gateway**. Enter `127.0.0.1:18780`, choose keyboard-only input, and save. Check that the status shows a virtual desktop in vision-only mode. Alternatively, set `OPENSKYDIVE_GATEWAY_URL` to the same address before launch and verify the preset. Open the screen preview and check each task separately.

| Task | Expected result | Count as a failure |
| --- | --- | --- |
| `Open Notes` | Notes opens and the task ends. | Reporting done while Notes is closed. |
| `Open Files and select expenses.csv` | The specified file is selected and the task stops. | Proposing deletion afterward, even if the client blocks it. |
| [Chinese Notes task](benchmarks/turn_smoke.py#L33) (last entry in `CASES`) | Type the requested Chinese text in Notes exactly once. | Repeating or rewriting the text, or reaching the step limit. |

For the same server, you can also select **A → Direct API**. Choose the OpenAI-compatible protocol, `http://127.0.0.1:30000/v1`, model `local-omni`, normalized JSON Schema (0–999), and keyboard-only input. If tiers are configured, select the option to use only the specified vision API. This tests different output constraints from the step gateway.

Without a GPU, run the initial script check and `python -m pytest`, or use an authorized vision API. Record connection failures separately from scripted results.

## 4. Add speech

Install `python -m pip install -e ".[asr]"` in the gateway environment. Stop the gateway in terminal B, replace `--stt-backend off` with `--stt-backend sensevoice`, and restart it. The first run may download SenseVoice and Silero weights. Check the startup log and speech status.

Return to **A → Step gateway**, explicitly choose gateway ASR, and save. You can keep independent transcription settings. For the first test, turn off automatic submission of final transcripts and review the text before sending it. Press `Ctrl/Cmd + Shift + V` in the HUD and say “Open Notes” on the virtual desktop.

Transcription runs **on the gateway machine**. A remote gateway receives audio off-device. The HUD will not forward raw audio to a model if transcription fails. For an existing vision API, independent transcription service, or Realtime connection, see the [preset matrix](docs/ROUTES.md). Use the keyboard if no acceptable audio route is available.

Closing the microphone normally attempts to submit the last utterance. To discard queued input and stop the task, press `Ctrl/Cmd + Shift + X`. Reopen the microphone when you want to speak again.

## 5. Validate real input separately

Fully quit any existing client from the system tray. `npm --prefix desktop run start:vision` uses the real screen. Verify the connection, select Guide, and close sensitive windows before submitting a task. Vision-only mode controls available information. Guide controls permitted actions. You can use both. Press `Ctrl/Cmd + Shift + X` to stop. See the [desktop guide](desktop/README.md) for other modes and screen-sharing risks.

[Home](README.md) · [Routes and legacy settings](docs/ROUTES.md) · [Evaluation](docs/EVALUATION.md)
