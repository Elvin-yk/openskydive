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
| `start:remote`, `start:remote:vision` | Real desktop. With the bundled Windows daemon, remote viewers can see the orb, annotations and Settings. Other configurations share the orb by default and may include it in model screenshots. The second script enables vision-only input. **Viewers may see task text, approval prompts and visible configuration fields.** |

## First launch

A new profile opens a short guide in the ordinary desktop mode. On macOS it shows the state of Screen Recording, Accessibility and Microphone, and opens a system prompt only after you click. It then edits the same connection fields as Settings, shows where data goes, and saves when you continue. The last step selects Guide, Strict or Balanced. The current policy stays selected until you change it. An existing `config.json`, a named launch mode or a preset gateway skips the guide. Reopen it from the tray menu under **Setup guide**.

**Watch a demo** restarts the client with `--demo`, which selects the scripted virtual desktop. Choose **Leave the demo and use the real desktop** in the tray menu to return.

While a task runs with the HUD collapsed, a strip next to the orb shows the step and a Stop button. The view inside the orb moves only while the app listens, transcribes or runs a task.

## Connect an API

The setup guide and **Settings → A → Direct API** use the same form.

| Service | Key | Suggested model |
| --- | --- | --- |
| OpenAI | [Create a key](https://platform.openai.com/api-keys) | `gpt-6-luna` |
| Claude | [Create a key](https://platform.claude.com/keys/api-keys) | `claude-sonnet-5-6` |
| Gemini | [Create a key](https://aistudio.google.com/api-keys) | `gemini-3.8-flash` |
| OpenRouter | [Create a key](https://openrouter.ai/settings/keys) | `anthropic/claude-sonnet-5.6` |
| DeepSeek | [Create a key](https://platform.deepseek.com/api_keys) | `deepseek-flash` |
| Qwen · Alibaba Cloud | [Mainland China](https://bailian.console.aliyun.com/cn-beijing/model/settings/api-key) or [international](https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/api-key). A key works only in its own region. | `qwen3.7-plus` |
| Ollama | None. [Install it](https://ollama.com/download) and run `ollama pull qwen3-vl:8b`. | `qwen3-vl:8b` |
| Other | Enter the protocol, address and model yourself. | None |

Suggestions are starting points, not measured recommendations. Pasting a key whose prefix belongs to one service selects that service. Editing the form sends nothing.

**Connect and continue** in the guide, and **Check connection** or **Check and save** in Settings, read the service's model list, then send one built-in picture to the selected model through the adapter that tasks use. Nothing is clicked and your screen is not captured. The provider may charge for this request. The check stops before sending the picture if the key is rejected, the address is unreachable or the list says the model takes no images. If the account lacks the suggested model, the check uses the next suggestion the account has. A pass shows that the key, credit, model and answer format work together. It does not measure how well the model handles real applications.

Settings shows **Check and save** only after you change the service, address, key, model or action output. Nothing is saved if the check fails, unless you choose **Save without checking**. Other changes save without contacting the service. Closing Settings with unsaved changes asks whether to keep them.

| Message | What to do |
| --- | --- |
| The service rejected the key | Copy the whole key again. For Qwen, check the account region. |
| The account has no credit left | Add API credit with the provider. A chat subscription usually doesn't include it. |
| This account can't use the model | Choose another model from the list. |
| The model didn't click the right button | Choose a stronger vision model. |
| Couldn't reach the address | Check the address, network and proxy. For Ollama, open the app first. |
| Couldn't verify the certificate | Nothing was sent. A proxy or security app may be replacing certificates. If your organization has its own root certificate, set `SSL_CERT_FILE` to a file that contains it before launch. |

**Open the log** in the tray menu, or next to a failed check, shows what the service answered. The log is `logs/openskydive.log` under `OPENSKYDIVE_HOME`, stays on this computer and never grows past three 1 MB files. It records the service host, the model, the HTTP status, the start of the service's error text and the model's reply to the built-in picture. Anything that looks like a key is masked. Screenshots and model replies during tasks are not written, but an error text can repeat part of a request, so read the log before you share it.

The key is stored unencrypted in `config.json` under `OPENSKYDIVE_HOME`, which is `~/.openskydive` by default. On macOS and Linux only your account can read the file. To avoid saving a key, launch the client from a terminal where `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or `DEEPSEEK_API_KEY` is set and leave the field blank. The client never displays a saved key again. Changing the service or address drops the saved key, so it cannot reach another service.

## Interface language

The client uses the first system language that has a translation, and English otherwise. The **Interface language** menu in Settings, the Welcome guide, and the system tray overrides this choice live by reloading open idle windows without restarting the local daemon or ASR service (deferring reload only while a task is running or Settings has unsaved edits). The choice is stored in the Electron profile, separate from the connection settings. When **Settings → Voice → Spoken language** is left on its default, speech recognition follows the resolved interface language (Chinese or English) rather than risking misdetection, and users can explicitly choose **Detect automatically** or a specific spoken language.

English text in the code is the message key. To add a language, copy [zh-CN.json](locales/zh-CN.json), translate its values, and register the file in [i18n.ts](src/shared/i18n.ts). [The catalog test](tests/i18n.test.mjs) reports missing, unused or mismatched messages.

L0 shortcuts, spoken stop words and risky-label checks recognize English and Chinese only. Other languages go to the model, so use **Ask every step** or **Just show me** when the applications on screen use one.

## Ordinary desktop startup

Run `npm start` from the repository root or the `desktop` directory. This opens the real desktop with your saved settings. The model gateway runs separately. Under **Advanced settings**, turn off Vision only to configure control assistance and L0 shortcuts independently. Continuous sessions can use controls for verification. Native Windows clicks require turn-based inference and a policy that allows input.

A standalone launch such as “open the browser” can use L0 when enabled. A request to click a taskbar icon or open a browser and search goes to the model. The optional launch-and-type macro requires a recognized editor. With L0 off, the local command matcher skips initial tasks and corrections, including arrow guidance. The client continues to enforce read-only, target and input restrictions.

Open the HUD history to check the selected planner and its first proposed action for each task or correction. A local shortcut shows L0. The next entries identify a rejected target, a request for approval or an attempted action. A proposal alone cannot establish that an application received input.

On a real Windows desktop, click **Allow** or **Deny** without leaving the current application. When the buttons show shortcuts, press **Ctrl+Shift+Y** to allow or **Ctrl+Shift+N** to deny, then release the keys. The shortcuts apply only to that prompt. If another app has reserved either shortcut, use the buttons or press **Ctrl+Shift+Space** to focus a decision button before pressing **Y** or **N**. Dictation review and replacing all text still require separate confirmation.

Ask for a picture, such as “draw a sun”, to sketch on the screen. When the task finishes, drag a stroke to move the whole drawing. Hover over a stroke and click **×** in the upper right to remove just that drawing. Say or type “undo” within a minute to reverse the move or removal. To clear all drawings, say or type “clear”, or choose **Clear drawings from the screen** in the tray or orb menu. Marks that point at controls still disappear after a few seconds.

Ask for a translation, summary or explanation to display the answer as plain text on a transparent background. You can combine this with a desktop action, for example “Open the document and summarize it.” Routine tasks such as opening an app, clicking or pressing a key leave their completion messages in the orb's history.

Drag the text to move it, scroll to read a long answer, or hover and click **×**. Say or type “close the answer” to dismiss the newest one or “dismiss all answers” to clear them. These commands also work in Chinese. The orb keeps the reply and its verification status in history.

Replies move and close independently of drawings. Within a drawing, each standalone text mark also moves separately. Captions attached to a shape follow that shape. Empty space lets clicks through. During tasks, drawings ignore clicks and replies hide until the desktop returns to idle. Quitting removes both. Replies follow the same remote visibility setting as drawings.

You can change a finished drawing with short requests, by voice or in the input box:

| Say | Result |
| --- | --- |
| “bigger”, “a bit smaller”, “twice as big” | Resizes the drawing |
| “move it right”, “higher”, “move it to the top left” | Moves it |
| “undo”, “redo”, “undo the last stroke” | Takes back or repeats a change |
| “erase the mouth”, “make it red”, “add a hat” | The model changes only that part |
| “remove the sun”, “clear” | Removes one drawing or all of them |

The same requests work in Chinese. They refer to the last drawing for one minute after each change. After that, name the drawing, as in “make the sun bigger”, because “undo” then means the application again. The model changes parts of a drawing only on a direct connection with tool calling. New DeepSeek connections start in Compact. To edit individual marks with Flash, choose **Prefer tool calls** or **Split tools (Flash)** under **Action output** and save. The other changes need no model.

You can keep talking while a drawing is made. The app notes what you say and does it when the drawing is finished. Say “stop” to cancel the drawing. Moving the mouse does not interrupt it.

Control hints on Windows and macOS have a separate switch. Save the action connection first and check Data destinations before enabling sharing. Up to 48 filtered foreground names, roles and centers can accompany an action request. Changing the recipient or enabling Vision only clears consent. See the [Windows trial and recovery options](../QUICKSTART.md#windows-control-assistance).

With a Windows real desktop and a daemon started by this shell, **remote viewers and recordings can see the orb, task text, approvals, annotations and visible Settings fields by default**. Right-click the tray icon and uncheck **Show the orb, annotations and Settings on remote desktop** to enable window-wide capture protection. The switch updates open windows and Settings opened later. The setup guide stays protected unless you also check **Also show the setup guide**. Restarting restores startup preferences. Protection depends on the capture tool.

On macOS these windows are protected by default. Click the menu bar icon to find the same switch. The app remembers your choice after a restart, except for the setup guide. It stays protected at startup when you set a launch flag below or connect to a daemon that this shell did not start. Recent macOS versions can show them to screen sharing even while they are protected. The local daemon leaves the client's windows out of the model's screenshots there.

The local Windows daemon [excludes its own windows](../docs/decisions/2026-12-28-exclude-windows-from-desktop-capture.md) when preparing images for both model drivers, local previews and recordings. **The model can see the desktop behind the orb and Settings.** Keep sensitive content off screen. On build 26100 and later the daemon checks for native Windows Graphics Capture exclusion. Older systems and systems without the interface use Magnification. If the daemon cannot verify an image, it withholds that frame. Unlock the desktop and try again. Keep physical targets clear of the orb and dialogs. A separately started service has no shell identity and retains private startup defaults. Explicitly sharing with such a service may expose client controls to the model.

For local development, plain `npm start` can read an untracked `desktop/.env.local`. Use these entries for private startup.

```dotenv
OPENSKYDIVE_HUD_ALLOW_CAPTURE=0
OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE=0
OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE=0
```

Any explicit capture flag selects individual windows for sharing. Use `1` to share a window. Sharing Settings also requires sharing the HUD. Remove all three entries to restore the platform default. The file also accepts `OPENSKYDIVE_HOME` and `OPENSKYDIVE_PYTHON` (paths relative to `desktop` or absolute), and `OPENSKYDIVE_DAEMON_PORT`. Environment variables take precedence. An explicit `OPENSKYDIVE_HOME` or a named launch script skips these local preferences entirely.

The ordinary `npm start` launches the Python daemon. To use local refinement, enable **Holo** in Settings, enter a local checkpoint directory and select precision and loading mode. Follow the [dual NF4 setup](../docs/V4_LOCAL.md#optional-dual-nf4-experiment) for merged 4-bit weights. The **Auto** precision option reads `OPENSKYDIVE_HOLO_4BIT=1` from the startup environment or the same preferences file. The daemon starts a separate local process in its Python environment. The HUD opens independently. The settings panel shows loading stages, memory use, last query time and controls to load, restart or release the model. Unloading suspends automatic loading for this run.

The expanded HUD shows Holo's current state and lookup count. Open the badge for Settings. After an unexpected process exit, automatic operation permits one fresh load. The failed request is discarded. Check the reported stage and numeric error codes if loading fails again. Manual mode leaves restart decisions to the user.

For an import failure, check the Python version and package shown in Settings against the interpreter on the terminal's `starting local daemon` line. The worker uses that same interpreter. A different shell's `python` or `pip` may use another environment. Select an existing GPU environment with `OPENSKYDIVE_PYTHON` in `desktop/.env.local` and fully exit the tray app before restarting. The [optional Omni dependencies](../pyproject.toml) include the required PyTorch and Transformers packages. The Qwen stage requires `Qwen3_5ForConditionalGeneration`. Windows error 1455 indicates a system commit limit. Free system memory before retrying. Reloading from Settings uses the current interpreter.

For the optional [DeepSeek Flash desktop route](../QUICKSTART.md#test-deepseek-flash-with-the-direct-api), select A Direct and the official DeepSeek endpoint. Choose the experimental Flash output, save, and reopen the diagnostics after a task. It shows timing and evidence for the last eight turns. A model list probe cannot verify localization quality.

## Configure the connection in one place

1. At the top of Settings, choose **A. Turn-based inference** or **B. Continuous sessions**. A offers Direct API, Step gateway, Qwen4 gateway and the legacy Holo4 gateway. B offers Continuous stream and Realtime compatibility. In Continuous stream choose keyboard, native audio, streaming ASR at the gateway, or a separate streaming recognizer. Follow the [local setup](../QUICKSTART.md#b-local-audiovisual-streaming-on-one-gpu) for loopback addresses and the virtual test.
2. Use the [configuration matrix](../docs/ROUTES.md) to select the service and input. Start with keyboard-only input to check the vision path. Configure speech, narration, observation, and execution on the same page. Connection tests run on demand.
3. Review data destinations and choose the execution policy. Stop any active task before saving connection changes. Save and reopen the microphone after changing presets. If another client changed the settings, reopen the window and review the current configuration.

**Qwen4 gateway preset.** Select **A → Qwen4 gateway** for the first-class Qwen4-35B-A3B adapter (`Qwen/Qwen4-35B-A3B` / `Qwen/Qwen4-35B-A3B-FP8`, ~60.2 GB FP8, SGLang 1.0.1 verified with `--trust-remote-code --reasoning-parser qwen4`; vLLM 0.35.0 native Qwen4 is not usable). Requests disable Qwen4 thinking by default (`enable_thinking=false`, `reasoning_effort=off`). Choose automatic, 720p or 1080p frame input and run **Test Qwen4 gateway**; the probe opens an empty session without sending a screen, task or audio and shows the negotiated actions, action chunk limit, response confidence metadata, frame width, model readiness, architecture facts and CrossLink audio capability. Capabilities the gateway does not declare stay disabled and audio falls back to external STT. See the [Qwen4 client notes](../docs/QWEN4_CLIENT.md).

**Holo4 gateway preset (legacy).** The previous **A → Holo4 gateway** preset and provider remain available as experimental compatibility paths after the Qwen4 base switch. It works the same way with **Test Holo4 gateway**. See the [Holo4 client notes](../docs/HOLO4_CLIENT.md).

For CPU speech recognition under A Direct, A Step or B Continuous, turn on **Voice** in Settings and save, or choose **This computer (offline)** under **Advanced settings → Voice input**. The daemon starts SenseVoice and Silero VAD with the client or reuses an existing streaming recognizer on port 17881. For a separate streaming service, **Test voice** opens a session without microphone data. See [local ASR setup](../QUICKSTART.md#independent-streaming-asr-for-either-a-preset) for the model download and standalone operation.

In Continuous stream, enabling the microphone also authorizes screen updates between tasks. Stop the microphone to close the session. Independent ASR receives audio only. Its final text and the screen stream go to the policy gateway. A partial transcript can trigger a stop. It cannot authorize another action. Native speech bypasses transcription and requires confirmation for every real input.

The remote npm scripts share the HUD only. The [Holo launcher’s remote mode](../docs/VLLM.md#remote-desktop-visibility) also shares Electron annotations so Guide markers can appear on the remote screen. Settings keep their OS capture protection unless you add `-ShareSettings` to `-Remote`. This exposes visible configuration fields for the current launch.

| Shortcut | Action |
| --- | --- |
| `Ctrl/Cmd + Shift + Space` | Focus text input |
| `Ctrl/Cmd + 1`, `2` or `3` | In the open input box, choose **Just show me**, **Ask every step** or **Go ahead**. Unavailable while a task runs |
| `Ctrl/Cmd + Shift + V` | Toggle speech input |
| `Ctrl/Cmd + Shift + X` | Stop and discard pending speech |

## Development

Run `npm --prefix desktop run typecheck` and `npm --prefix desktop run build:web` after UI changes. For connection or audio routing changes, also run `node --experimental-strip-types desktop/tests/voice-input.test.mjs`.

Check launch arguments in the [main process](electron/main.cjs) and input and status handling in the [HUD](src/hud/HudApp.tsx). Keep provider inference and permission decisions in their respective Python modules.
