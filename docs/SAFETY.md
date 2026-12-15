# OpenSkydive safety model

OpenSkydive runs a synchronous, two-tier safety layer in front of every action.
The design is inspired by the two-tier probe → reasoning-monitor stack described
in the public GPT‑6.1 Terra system card appendix for Skydive, adapted to be
local, inspectable and open source.

## Guarantees and non-guarantees

**What is enforced in code**

1. Every non-trivial action passes `SafetyPolicy.assess()` **before** it reaches
   the input backend. There is no bypass path in the runtime.
2. Catastrophic shell/disk commands are **blocked unconditionally** regardless
   of policy preset.
3. `confirm` verdicts pause the agent until a human approves or denies in the
   console; denial is fed back to the model as an observation.
4. If the tier-2 reasoning monitor fails or times out, the engine falls back to
   the tier-1 verdict (fail-safe), never to "allow".
5. A user can always stop a session (Stop button, `Esc` twice, API); stopping
   cancels in-flight model streams and resolves pending confirmations as denied.
6. Screen frames and microphone audio are never persisted to disk by the server;
   the SQLite audit log contains structured events only.

**What is not guaranteed**

- The tier-1 classifier is heuristic (regex + cursor-target context). It can
  miss novel risky actions or over-confirm benign ones; tier 2 is optional and
  model-dependent.
- On the real desktop, "what is under the cursor" is only known from the
  planner's own `label` and the active window title; there is no accessibility
  tree or OCR ground truth yet.
- Approval is a web-modal click — there is no biometric gate (Skydive uses
  macOS `LAContext`/Touch ID) and no OS-level sandbox.
- Only the catastrophic block list is absolute; everything else is policy- and
  model-dependent. Run with `strict` policy or `openskydive demo` when trying
  untrusted models.

## Tier 1 — deterministic classifier (`openskydive/safety.py`)

Category patterns (English + Chinese):

| Category | Examples | Balanced | Strict | Permissive |
| --- | --- | --- | --- | --- |
| catastrophic | `rm -rf /`, `mkfs`, `diskpart`, `format C:`, fork bomb, `shutdown /s`, `DROP TABLE` | **block** | **block** | **block** |
| destructive | delete/remove/erase/wipe/format/overwrite/uninstall/reset; 删除/清空/格式化 | confirm | confirm | confirm |
| external | send/submit/post/publish/email/share/reply/comment/invite; "send a message"; 发送/提交/发布/回复/分享 | confirm | confirm | allow |
| financial | pay/payment/purchase/buy/checkout/order/transfer/subscribe; 支付/购买/下单/转账 | confirm | confirm | confirm |
| system | shutdown/restart/reboot/install/grant access/kill process; 关机/重启/安装/授权 | confirm | confirm | allow |
| sensitive_app | active window matches password managers, terminals, system settings, registry, credential manager, keychain, `cmd.exe`/PowerShell/Windows Terminal | confirm | confirm | allow |
| typed risky command | typing commands like `rm -rf`, `del /f`, `shutdown`, `git push --force`, `git reset --hard`, `chmod 777`, `curl | sh` | confirm | confirm | confirm |
| strict mutating | any click/drag/type/key in strict mode | — | confirm | — |

How the classifier sees context:

- **Pointer actions** (`click`, `double_click`, `right_click`, `drag`): haystack
  = planner-declared `label` + backend `describe_point(x, y)`. On the virtual
  desktop `describe_point` knows the exact UI region: e.g. the Messages Send
  button reports `"Messages: Send button (sends a message to Skydive Team)"`,
  the Files Delete button reports `"Files: Delete button for roadmap.md
  (permanently deletes the file)"`, the Photos Share button reports sharing.
- **`type`**: only scanned for catastrophic/risky commands — ordinary text such
  as "please send the report" is not treated as a send action.
- **`key`**: system-level chords such as `alt+f4`, `ctrl+alt+delete`, `win+l`
  need confirmation in balanced/strict.
- **Never-ask actions**: `move`, `scroll`, `wait`, `annotate`, `done`, `ask`,
  `noop`.

Note: reading is allowed; only *sending*, *deleting*, *paying*, *system-changing*
and *risky typed commands* are gated.

## Tier 2 — reasoning monitor (`openskydive/monitor.py`)

- Enabled with `settings.monitor == "auto"` (default) when the provider is not
  the scripted demo planner.
- Called **only** when tier 1 returns `confirm` or `block` — benign actions take
  the fast path without a second model call.
- Receives the user's task, the proposed action JSON, the UI element under the
  cursor, the active window, and the last few steps, and must answer
  `{"decision":"allow|confirm|block","category":"...","reason":"..."}`.
- Decision combining: `block > confirm > allow`. Tier 2 can escalate but never
  relax tier 1. Errors/timeouts (8 s default) keep the tier-1 verdict and are
  recorded in the event trace.
- Every safety event includes per-tier decision/category/reason/latency in the
  session audit trail and in the console approval modal.

## Human approval flow

```
engine action → tier1 allow ──────────────────────────────► execute
              → tier1 block ──────────────────────────────► skipped (observation)
              → tier1 confirm → [tier2 review] → confirm
                    → confirm_request event + approval modal
                    → approve: execute (confirm_result approved=true)
                    → deny / Stop / Esc×2: skipped, fed back to model
```

Denied/blocked actions are appended to session history as `kind: "denied"` so
the next model turn sees the refusal and must adapt (the demo planner explicitly
stops instead of retrying).

## Interruption and takeover controls

| Mechanism | Scope | Behaviour |
| --- | --- | --- |
| Stop button / `POST /api/session/stop` | console | cancels stream, resolves confirmations, emits `stopped` |
| `Esc` twice within 1 s | browser | triggers stop (`reason: esc_twice`) |
| Global `Esc` ×2 watcher | Windows real desktop | background thread polls `GetAsyncKeyState(VK_ESCAPE)`; same stop |
| Mouse takeover | real desktop, while waiting for model tokens | >16 px cursor movement → `paused`; resumes after cursor idle ~0.7 s |
| Mid-task guidance | console input / voice | injected as highest-priority user instruction on the next turn |
| `ask` action | engine | waits for reply; Stop cancels |
| Local token budget | engine | stops with `stop_reason: budget` and `usage_limit` event |

## Privacy and retention

- The server keeps in memory only the latest JPEG frame for the live stream; it
  is not written to disk.
- Microphone PCM is forwarded to the realtime hook (when present) and otherwise
  discarded; the browser SpeechRecognition transcript is used only as command
  text.
- Persisted locally in `~/.openskydive/openskydive.db`: session metadata,
  structured events (thoughts, action JSON, results, safety traces, user text),
  memories, token counts. `~/.openskydive/config.json` stores settings and
  optionally an API key (chmod 600, masked in API responses).
- Nothing is sent anywhere except the model provider you configure. The virtual
  demo planner sends nothing over the network.

## Sensitive-data handling checklist for operators

- Prefer environment variables over storing API keys in `config.json`.
- Use `policy: strict` for high-risk desktops or untrusted models.
- Keep the console bound to `127.0.0.1` (default); if exposing it, put an
  authenticating reverse proxy in front — there is no built-in auth.
- Review `~/.openskydive/openskydive.db` retention; delete it to erase local
  audit history.
- The standalone `openskydive run` CLI auto-approves only with `--yes`; without
  it, confirmations require a TTY prompt and otherwise are denied.
