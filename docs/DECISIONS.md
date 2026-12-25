# Architecture decision log (archived at D181)

> **Archived:** This single-file sequential log is frozen at `D181` to eliminate merge conflicts and preserve existing anchors. Record new major architectural decisions as individual files under [`docs/decisions/`](decisions/README.md) (`YYYY-MM-DD-<slug>.md`).

The initial design used revision `b19c86d` as its reference. Consult the [route inventory](ROUTES.md) and tests for implemented capabilities.

## D001 — 2026-12-16 — Establish a visual execution baseline

**Accepted.** Target a single user on a 12 GB GPU and small teams sharing a service. The reference path is client → gateway → SGLang with Qwen3-VL-4B-Instruct-FP8, constrained Compact output, normalized model coordinates, and `kv_mode=single`. Start with text and make local SenseVoice optional. Personal and team deployments share the task contract. This baseline defines a regression target without changing defaults in existing settings.

- **Evidence.** The [4070 results](../training/results/sglang_qwen3vl_benchmark_summary.json) can be replayed. Lower resolution hurt accuracy. The 4B model's single-step latency makes it a useful starting point. Older 3B training runs do not establish performance in real software.
- **Trade-offs.** The first reproducible setup requires NVIDIA hardware and Linux or WSL2. Evaluate vLLM, qwen-stream, Omni, and llama.cpp with the same model or an explicit control. macOS, Linux, and Windows clients can share a remote service.
- **Migration and rollback.** Pin the [launch commands](../QUICKSTART.md) and preserve saved configurations. If a new preset misses acceptance criteria, restore the last validated parameters and adapter without changing the action protocol.

## D002 — 2026-12-16 — One executor and two independently testable model roles

**Design accepted, implementation pending.** The fast model proposes a step or requests handoff. An optional slower planner proposes subgoals under constraints. The planner can be disabled entirely. Return control to the user when permission, connectivity, or a timely response is unavailable. A language model can process authorized text summaries but cannot locate targets without evidence. Neither model controls the desktop directly.

- **Evidence.** Observed failures include poor localization, incorrect action intent, repeated input, and actions beyond a completed goal. Replacing a model or adding retries alone cannot address all four.
- **Trade-offs.** Handoff adds delay and data exposure. Start with local pauses and user clarification, then add asynchronous planning on demand. Defer concurrent model control and continuous video uploads.
- **Migration and rollback.** Keep a single client dispatch path. Disabling planning cancels pending plans while retaining authorized local steps, manual takeover, and all input checks.

## D003 — 2026-12-16 — Separate media, model, and action protocols

**Accepted for incremental migration.** Retain WebSocket gateway.v1, vision.v1, and actions.v2. Keep Compact, JSON, and UI-TARS in adapters. Represent voice provenance separately from native audio requirements. Maintain a vision-only control group. Native controls require explicit permission.

- **Evidence.** Transport, confirmation, and action conversion are already testable. Current costs include endpoint waits, incorrect actions, repeated vision computation, and tail latency. The evidence does not justify replacing the transport first.
- **Trade-offs.** JPEG can strain remote bandwidth. Measure bandwidth, packet loss, frame age, and P95 before starting WebRTC work. Each engine determines its own sliding-window, visual pre-encoding, and prefix caching capabilities.
- **Migration and rollback.** Introduce versioned task and handoff state internally first. Negotiate new wire fields. Pause if an older client cannot enforce safety semantics and retain a compatible rollback build.

## D004 — 2026-12-16 — Review changes and distinguish evidence

**Accepted for evidence reporting.** Label scripted tests, model runs on virtual desktops, real application trials, and performance estimates separately. Remove older demonstrations from product guides when they lack verifiable model traces. Preserve historical material and copyright information.

**Historical context.** Early development isolated experimental changes and reviewed fixes individually to avoid coupling UI, engine, and product decisions. This required manual review. That initial workflow does not prescribe how contributors organize repositories, review pull requests, or publish changes.

## D005 — 2026-12-16 — Investigate native audio streaming early

**Experiment pending validation.** D006 supersedes the original requirement to deliver native streaming first for every fast model. This experiment extends D001 and D003 and retains the 4B baseline and D002's single executor. Start an audiovisual session when the user enables and authorizes input. Test whether the fast model can consume audio and frames incrementally and propose or withdraw candidates before speech ends. The client separately controls dispatch. Validate models and sample formats before scaling fine-tuning.

- **Evidence.** The [public description of Skydive](https://openai.com/zh-Hans-CN/index/meet-skydive/) describes audio tokens entering the model directly and frames arriving during actions. Ordinary [HUD](../desktop/src/hud/HudApp.tsx) commands wait for final text. Local vLLM (`openskydive/gateway/local_realtime.py`, retired) takes a WAV snapshot when a request starts. [Training samples](../training/omni_common.py) provide one complete target output. None demonstrates decisions during speech.
- **Trade-offs.** Continuous encoding consumes memory and compute. Interruptions, corrections, and old responses can race. Compare full transcription, incremental ASR precomputation, and native incremental audio prefill on one GPU. Transcription can improve short commands without proving direct audio consumption. Omni weights, shorter silence thresholds, or streamed output alone cannot establish that capability.
- **Migration and privacy.** Start with authorized playback at existing adapter boundaries. Keep the experiment off by default. Obtain separate permission for capture, transmission to a specified service, recording, and training. Negotiate new semantics. Legacy `audio` indicates only that audio is accepted. Preserve defaults, the training base, and `actions.v2`.
- **Acceptance and rollback.** Follow the [evaluation protocol](EVALUATION.md) to demonstrate multiple model updates, correct proposals, and corrections before the utterance ends. Measure mistakes, memory, and latency. Retain experimental status while any item is unverified. On shutdown, invalidate proposals and clear session caches. Let users explicitly choose text or authorized transcription without redirecting audio.

## D006 — 2026-12-16 — Deliver existing APIs and validate native streaming independently

**Design accepted for phased implementation.** This supersedes D005's requirement for native incremental audio prefill before the first release. The client owns the session. Turn requests and persistent subscriptions share input revisions, candidates, cancellation, goals, actions, and verification. Keep D001's local vision baseline. Support existing APIs without changing the default provider or requiring training or a paid service.

- **Evidence.** [OpenSky](https://github.com/saadkamal/opensky/blob/dd3f6e28a15141ea49fd544255ef09bbaa83e0ed/app/speech.js#L108-L126) can transcribe during pauses. [Freefall](https://github.com/walidboulanouar/freefall/blob/e369e3ecf6733df6e6de389d2050f487c8f361cf/README.md#live-mode-preview) describes continuous audiovisual input as a preview. OpenSkydive already supports file transcription, streaming recognition, vision HTTP, and realtime connections. Treating `source=voice` as a raw audio requirement previously blocked transcripts from using standard vision APIs.
- **Trade-offs.** Start with final transcripts and on-demand screenshots. Next validate incremental transcript previews, direct Realtime proposals, and on-demand grounding. If the service hides internal progress, mark it unknown and measure observable outputs. Apply D005 to self-hosted streaming. Share one task loop without forcing persistent connections to return full text first.
- **Migration and privacy.** Choose one recipient per utterance. During transcription the HUD must not also send PCM to a model. Legacy realtime settings enable native audio only when the gateway explicitly reports that transcription is off. D007 adds a separate native preset. Prompt for an explicit choice when automatic routing is ambiguous. Preserve the destination on failure, legacy turn messages, and `actions.v2`.
- **Acceptance and rollback.** Cover recording → transcript → vision request, transcript → image-and-text realtime session, raw audio, and rejection. Switching backends must never duplicate an action. With realtime disabled, retain explicit text or authorized transcription, local stop, and upload restrictions.

## D007 — 2026-12-16 — Compose presets from existing modules

**Accepted.** Offer Direct API, Step gateway, and Realtime presets. Keep other combinations in advanced settings. Expand a preset into connection fields and recognize it on load from the effective values. Avoid a second, conflicting preset name. Keep keyboard input available. D006's baseline and experiments remain independent.

- **Evidence and trade-offs.** Existing routes include `step` and `native-realtime`. The latter selects services that support the requested profile. Ordinary `realtime` can still select a turn-based model. Presets for every combination of model, format, and cache would duplicate configuration and tests.
- **Migration and privacy.** Display the first recipient and media types before saving. Realtime sends microphone input only through the selected gateway's native channel and bypasses stored transcription services. The operator discloses downstream providers. Preserve safety, automatic approval, recording, and independent STT preferences. Never carry a key to a changed address. Keep the saved profile unless `--profile` is explicit.
- **Acceptance and rollback.** Test switching, saving and reloading, single-recipient audio, missing capabilities, and legacy settings. Restore and save the previous configuration to roll back. Re-enter credentials when endpoints change. Assess initial native buffering and real-service support separately.

## D008 — 2026-12-16 — Deliver A first and validate B separately

**Accepted.** Refine D006 and D007 around a shared desktop controller. Both A paths share observations, budgets, corrections, L0, action review, and feedback. B selects the native realtime gateway. The compatibility implementation still starts per task. Test per-turn audio and incremental understanding independently. Retain D001's vision baseline.

- **Evidence and trade-offs.** Separate loops for direct and gateway requests applied corrections and takeover in different orders. Replace them with one scheduler and two transport adapters. Retain streaming output and legacy interfaces. Continuous sessions require independent input and event lifecycles. Earlier packet delivery alone is insufficient.
- **Configuration and privacy.** Choose A or B first. Configure the preset and available modules on one page. Derive architecture, preset, and effective audio path from active fields. A transcription URL alone cannot express disabled input, retained independent credentials while using gateway ASR, or whole-clip input. Add `voice_input` for A with `auto` for older settings. B shows that A's transcription path is bypassed. Switching drafts does not capture, test, or save. Isolate credentials by address. Stop on transcription or native audio rejection.
- **Actions and evidence.** Require fresh observations in vision-only mode. Bind each turn proposal to the instruction revision and observation number. Stop, correction, and takeover invalidate proposals. Guide allows only an annotation for pointer movement. Record termination and verified success separately. Retain gateway.v1, vision.v1, and actions.v2.
- **Migration and rollback.** Label legacy gateway profiles, preserve keyboard input, and check the first recipient and errors after reloading. Before downgrading, disable the microphone, restore compatible transcription settings, remove unused independent addresses and keys, and back up the local configuration privately. The step gateway supports a keyboard-only, vision-only Guide configuration.

## D009 — 2026-12-16 — Route console and desktop audio consistently

**Accepted.** Extends D008. The former console could start browser speech recognition and PCM uploads simultaneously. Saving the form could also reset native mode to auto. Both behaviors could change the approved destination.

- Read the active driver and recipient from the daemon. A calls the shared transcription or clip endpoint only when the user submits a recording. Discard input on cancellation, disconnect, or a configuration change. B retains configuration and keyboard control in the console. Test native speech in the desktop HUD. Remove browser-vendor recognition and its interim captions.
- Preserve legacy profiles. Choose the recipient explicitly for new settings, retain saved keys with their endpoints, and omit inactive fields. Test legacy reload, incorrect destinations, and mid-recording changes. If an endpoint is incompatible, close the microphone and type instead of redirecting the recording.

## D010 — 2026-12-16 — Protect targets and takeover during turns

**Accepted.** A compound local command may complete its first step before failing. Sending the complete command to a model could repeat the input. A button can also change within the same window while the user considers a confirmation.

- A failed initial L0 application lookup can use the selected vision path. Stop after a write or uncertain effect. Observe again after an explicit correction. A correction sent before takeover cannot restore control.
- Check instruction revision, screen size, available foreground window identity, and takeover state before dispatch. For pointer actions on a real desktop, recheck the target region locally after human approval. Discard the observation on material change. Keep this additional capture off the network and disk. Dynamic controls may cause false rejections. Return to read-only guidance on failure.
- Use connection revisions to reject stale forms and unfinished transcriptions. Block session-level permission and inference changes during tasks. Keep emergency stop available. Test on virtual desktops with delayed responses, window changes, and corrections. Stop the task and restore Guide before rollback.

## D011 — 2026-12-16 — Set read-only scope and model destinations before inference

**Accepted.** A request to point out a location could still cause a click under Balanced. Legacy automatic L2 routing could retry a self-hosted request on another model. Disabling control assistance could leave labels attached to observations.

- Restrict explicit requests for annotations, locations, or no action to read-only behavior. Corrections may tighten the active task. Inform the model before inference and downgrade unauthorized input to annotation at dispatch. Recognition covers explicit wording and may miss languages, paraphrases, or untranscribed speech. Choose Guide when read-only behavior is required. Withhold control lists when assistance is off. Vision-only mode restricts additional fields.
- Pin the first compatible service for standard step requests. Keep explicitly selected legacy routing with visible trade-offs. Show existing L2, grounding, and review services for direct connections. Allow the specified primary vision API to run alone. Keep B independent.
- Test read-only behavior, narrower corrections, disabled assistance, gateway rejection, and reload. End and restate a misclassified task. Restore legacy tiers explicitly through compatibility settings.

## D012 — 2026-12-16 — Define coordinates and structured output for direct vision APIs

[D074](#d074--2026-12-21--fix-model-output-and-client-compatibility-action-protocols) supersedes the coordinate range and projection rules.

**Accepted.** On a 1280×800 virtual desktop, Qwen3-VL-4B returned a point outside the Files icon in plain JSON. The next response failed to parse. The tool path could also scale already converted 4K coordinates a second time. One failure cannot identify a model's coordinate system.

- Preserve existing tools and pixel JSON. Offer an explicit single-action JSON Schema with integer coordinates 0–999 on supported endpoints. Do not infer support from model or service names. Older configurations retain pixel JSON. Stop on rejected or invalid structured output without guessing another unit. Map normalized results to the parser's expected dimensions first.
- Tool coordinates 0–1000 belong at the provider boundary. The gateway still accepts only 0–999 in actions.v2. Cover resized 4K images, bounds, invalid input and JSON, rejection, and real-model trials on a virtual desktop. Roll back to plain output or the step gateway.

## D013 — 2026-12-16 — End after delivering one requested annotation

**Accepted.** The local 4B model repeatedly drew the same marker until the virtual task exhausted its budget. For an explicit single-target request, end after displaying the first candidate and report that it was shown. Verify location independently. Preserve existing behavior for multiple targets, subsequent steps, and general Guide use. Users can repeat a missed location request. Keep read-only safeguards during rollback. Test marker counts, corrections, absence of input, and independent location checks.

## D014 — 2026-12-16 — Require a marker for an explicit single-target annotation

**Accepted.** Extends D013. The offline direct 4B model returned `done` without drawing the requested marker. Independent verification failed. Require one annotation or a question. If a compatible endpoint still reports empty completion, report the missing marker and stop. Narrow decoder choices on supporting endpoints. Exclude general location questions, multiple targets, and follow-up steps from the single-marker rule.

- **Trade-offs and rollback.** Natural-language detection can miss or misclassify requests. Keep Guide and local read-only protection. Retry with an explicit question if necessary. Retain the missing-marker check even if model-side constraints are removed. Test empty completion, ordinary questions, one marker, multiple targets, and corrections on both A paths.

## D015 — 2026-12-16 — Restrict one-time typing and selection-only requests

**Accepted.** With the same six-step budget, both routes typed a Chinese phrase five times. The gateway model also proposed two high-risk clicks after selecting the requested file. The test harness rejected both. An image change alone cannot justify another write.

- **Scope.** Extract termination conditions only from explicit single-entry commands. After dispatching matching text, permit only observation, termination, or clarification. Missing UI feedback does not authorize a repeat. Block recognized deletion, external sending, and other out-of-scope operations on selection-only tasks. Never request confirmation to expand that task. Coordinates, labels, and control information cannot independently establish success.
- **Trade-offs and rollback.** Exclude multi-target, batch, and follow-up instructions from single-entry recognition. Language coverage is incomplete. Stop and start a separate task on misclassification. Reuse existing protocol metadata. Model-side constraints can be removed independently of client safeguards. Verify actual completion separately. Retain tests for multi-step failures, rejection, corrections, empty completion, and rollback.

## D016 — 2026-12-16 — Cancel pending speech on stop

**Accepted.** A second utterance can queue while the first is being transcribed. Ignoring the first result alone could allow the queued command to execute after an emergency stop. A separate clip upload could also finish after a stop.

- **Scope.** Close capture on stop and discard queued recordings, unbound PCM, and late transcripts even without an active task. Notify all interfaces through voice state independently of settings revisions. Require explicit microphone reactivation. Normal microphone closure can still submit the last utterance. Independent Whisper uses its own credentials. Explicit sharing reuses the vision key. Preserve legacy same-address compatibility.
- **Trade-offs and rollback.** Reopening the microphone adds a manual step. Uploaded bytes and dispatched inputs cannot be recalled. Older clients cannot guarantee that local queues are cleared. Disable speech and use keyboard input before downgrading. Test delayed transcripts, interrupted uploads, stopping from another interface, microphone reopening, and independent credentials.

## D017 — 2026-12-16 — Make the coordinate contract explicit on every direct turn

Extended by [D063](#d063--2026-12-17--add-an-opt-in-flash-desktop-turn). [D074](#d074--2026-12-21--fix-model-output-and-client-compatibility-action-protocols) replaces the 0–999 coordinate range.

**Accepted.** A 4K desktop can produce a resized JPEG. A normalized tool response was rounded through the smaller image. JSON returned as tool message content could instead be interpreted as pixels. Those mistakes have different magnitudes. An action receipt alone cannot identify what the model meant.

- Keep pixel JSON, tools, and the existing 0–999 JSON Schema option. Add an explicit JSON object option for endpoints supporting [JSON output](https://api-docs.deepseek.com/guides/json_mode/) without JSON Schema. This option and tool calls use inclusive 0–1000 model coordinates. Convert them directly to the consumer's pixel frame. Never guess units from magnitudes. Reject malformed normalized positions. Keep actions.v2 unchanged.
- Disable thinking for tools and normalized JSON objects on the official DeepSeek Flash endpoint. This avoids storing or reconstructing private reasoning to satisfy its [tool history contract](https://api-docs.deepseek.com/guides/thinking_mode/). Other providers retain their request settings. Check raw JSON, tool arguments, retries, exact edges, and non-square frames. Existing configuration remains readable. Select pixel JSON before reverting to older clients.

## D018 — 2026-12-16 — Bind Windows control assistance to one foreground observation

Extended by [D060](#d060--2026-12-17--share-bounded-foreground-control-hints-by-consent) and [D061](#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch).

**Accepted.** The optional Windows reader was missing in the tested environment. It cached results by time across foreground changes, could walk the desktop root, and could not verify a target before dispatch. A title alone cannot distinguish two windows with identical text.

- Use Windows UI Automation through a Windows-only dependency. Limit reads to the observed foreground window in assisted mode. Keep the tree, runtime IDs and pattern handles local. Use visible, enabled controls with an unambiguous label, verify identity and bounds again before acting, and stop on conflicting evidence. A partial or unavailable tree cannot authorize native operations. Keep the existing safety review, confirmation, cancellation, and takeover guards.
- Control-assisted pointing and native activation have different effects. Existing assisted configurations keep pointer dispatch. A separate, default-off option allows a verified single left click to use a matching Invoke, Toggle, or SelectionItem pattern. Never repeat an uncertain native call with a mouse click. Read back supported state and report uncertainty separately from task completion. Guide, read-only requests and vision-only mode cannot use native activation.
- The Windows capture and execution target remains the physical primary monitor. Never treat a secondary display as the primary. Refresh dimensions after display changes. Test DPI, duplicate labels, changed targets, missing providers, and cancellation. For rollback disable native activation first, then switch off control assistance. Existing clients can continue to use the same action protocol.

## D019 — 2026-12-16 — Resolve Windows taskbar targets independently of the foreground

See [D067](#d067--2026-12-17--keep-the-requested-surface-and-action) for localized names and single-click scope.

See [D060](#d060--2026-12-17--share-bounded-foreground-control-hints-by-consent) for the separate foreground option. Taskbar lookup remains local.

**Accepted.** This extends D018's foreground-only limit. In a real Guide trial a single request to mark a location produced twelve different circles. With assistance enabled, the foreground exposed dozens of controls but no taskbar match. The primary Windows taskbar has its own window. Treat explicit single-marker wording as read-only and finish after the first delivered marker.

- On A, a named point proposal may use a targeted read of the visible primary shell taskbar when control assistance is enabled. Require the shell process, the same foreground, a unique matching application button and a fresh hit test. Never enumerate the desktop root. Keep names, window handles and control IDs local. Restrict taskbar correction to a point annotation or a nearby click. Taskbar controls never use native activation.
- This adds a bounded local lookup. Blindly snapping to the nearest icon can select another application. Keep duplicate, obscured and stale matches from dispatching. Vision-only mode and disabling control assistance disable the extra read. Preserve explicit multi-target requests and the existing action protocol.

## D020 — 2026-12-16 — Avoid duplicate unauthenticated model requests in auto mode

**Accepted.** Direct trials had an L2 URL and model identical to the selected authenticated API. The uncredentialed duplicate timed out or returned HTTP 401 before the same frame was sent again. Auto mode skips this duplicate and reports the reason. Never copy a credential between tiers. Keep explicit tier choices and independent endpoints intact. Set an independent L2 credential, change the L2 endpoint, or select a tier explicitly to override this behavior. Test conflicting and distinct configurations without network access.

## D021 — 2026-12-16 — Test higher resolution for a single requested marker

**Experimental, off by default.** A 48-pixel icon on a 3840-wide display spans just 16 pixels in a 1280-wide JPEG. Test whether retaining 24 pixels improves first-marker accuracy. For an explicit single-location request on a real desktop, an opt-in direct OpenAI-compatible client can send a current frame up to 1920 pixels wide with normalized coordinates. Keep the original frame for pixel JSON, ordinary operations, and virtual trials. No additional API call or endpoint is needed. The larger image can expose more detail and increase input cost and latency.

Compare first-marker hits, image bytes and time to first marker with the option off and on, using the same model, scale and task set in vision-only mode. Keep control-assisted results separate. Disable the option to roll back. Retire it if matched trials show no improvement, or if gains fail to justify the latency and cost. A larger image alone is no evidence of a more accurate model.

## D022 — 2026-12-16 — Wait for an explicitly named editor before writing

**Accepted.** A Windows launch trial reported stable pixels 120 ms after selecting a search result. A temporary foreground window then changed while the next proposal was being generated. The existing guard correctly rejected that proposal. Pixel stability alone does not establish the input destination.

- For unambiguous single-entry requests naming a supported editor, wait for the expected foreground process and a stable window identity after a launch proposal. Bound the wait, invalidate stale frames and take a fresh observation. Never repeat the launch, reuse an old approval, or send the requested literal to a search box. Only a matching application name can be used for Windows search. A timeout or uncertain write stops the task.
- Use the [Windows process image query](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-queryfullprocessimagenamew) for local safety checks. Keep executable paths, window handles and process IDs out of the planner and event log. An executable match cannot verify which document or field has focus. Keep review, takeover and confirmation checks. Do not claim verified text entry from a dispatch receipt.
- This adds a bounded wait for cold launches and can reject inaccessible processes. Test delayed transitions, misleading titles, wrong destinations, interrupted typing and duplicate proposals. If the destination is inaccessible, open and focus the editor manually and review a fresh request. Roll back by reverting this guard together with its parsing changes.

## D023 — 2026-12-16 — Distinguish a reply from a new mouse takeover

**Accepted.** Two Guide replies immediately entered a user-owned pause because pointer movement during a question was compared with the earlier screenshot. Treat an explicit reply to a pending question as a new observation boundary. Sample pointer state at submission, discard the previous turn and retain the read-only scope. New movement, held buttons, pending approvals and already paused sessions retain their guards. A single location reply requests exactly one marker. Test both A transports and preserve multiple-target guidance. Revert the reply handling if a later physical input can be ignored.

## D024 — 2026-12-16 — Recover from a rejected Windows Search proposal once

**Accepted.** Two Windows Search turns stopped on repeated application names. Another used a localized label for the taskbar search button and one proposed a document shortcut while search still owned focus.

- Normalize English and Chinese Start and Search labels only on the shell taskbar. Retain the owner, distance, display and hit tests. Do not choose the nearest of several controls or disable the ambiguity check.
- For a named, single-entry task in Windows Search, discard an ambiguous launch proposal or a premature document shortcut before dispatch. Give A one fresh turn to propose the application name in the visible search box or ask for help. Never synthesize a click or a key, replay a query or change providers. Stop if the retry is unsafe. This can cost one more request.
- Test both A transports, repeated rejection, handoff and stale proposals. Revert the bounded recovery and taskbar aliases to restore immediate conflict failure.

## D025 — 2026-12-16 — Verify a single editor insertion locally

**Accepted.** A small edit changed local pixels without changing the coarse frame flag. Neither pixel counts nor a model response can establish that the requested text reached the intended field.

- Pin the Windows keyboard focus for named single-entry requests. With control assistance, reject contradictory focus evidence and compare the focused control before and after confirmation. A custom editor may expose only a native focus handle. Keep its text outcome unknown.
- With control assistance, use the [focused element](https://learn.microsoft.com/en-us/windows/win32/api/uiautomationclient/nf-uiautomationclient-iuiautomation-getfocusedelement) and a single [insertion point](https://learn.microsoft.com/en-us/windows/win32/api/uiautomationclient/nf-uiautomationclient-iuiautomationtextpattern-getselection) in the requested editor. Compare bounded character counts on both sides. After dispatch read at most the expected inserted span with a [bounded range query](https://learn.microsoft.com/en-us/windows/win32/api/uiautomationclient/nf-uiautomationclient-iuiautomationtextrange-gettext). Never read a password, full document value or clipboard. Keep range text, focus IDs and positions inside the client. Vision-only mode skips UI Automation.
- Report the insertion separately from overall goal verification. Stop on a conflicting result. Missing evidence leaves review available without another write. Verification adds local work and some providers cannot supply reliable ranges. Disable control assistance to skip UI Automation, or revert the focus and readback changes together. Test timeouts, focus replacement, existing text, mismatched writes and data isolation.

## D026 — 2026-12-16 — Delay a sparse Windows Search observation within a fixed budget

**Accepted.** A recorded Start search still had a single control after the first settle. A model round proposing a wait took about four seconds including the wait itself. A later observation had 37 controls. This is evidence of delayed results in one run, not an expected speedup.

Give assisted A up to 500 ms from a successful search query, including the existing settling period, to observe a change from a one-control search surface. Only repeat local observations during that interval. Stop polling on a revision, takeover, timeout or changed surface. Deliver the latest observation normally when the budget expires. Do not infer that a larger tree proves a correct result. Compare time to the next proposal and model wait count on matched runs. Revert the delay if extra local captures outweigh the benefit.

## D027 — 2026-12-16 — Bind explicit taskbar editor requests to a named shell button

See [D061](#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch) for ordinary foreground hits. The named shell and editor checks still apply.

**Accepted.** Two single-entry commands explicitly named the editor on the taskbar. The parser lost the editor in both. One 4K proposal missed a previously observed center by about 435 pixels, beyond the 384-pixel horizontal correction limit.

- For an assisted A click, use a semantic taskbar target only when the user explicitly requested that editor on the taskbar, the model proposes the same editor there, and the primary shell exposes exactly one complete, enabled match. Use its physical center even for a distant point on that taskbar. Retain normal distance limits otherwise. No fuzzy matching or blind pixel fallback on this path.
- Use the existing per-turn metadata to request a click or question before activation and a literal or question for an eligible untitled document. Refresh the tool prompt when the stage changes. No control names or document contents are added to this field. Retain the existing coordinate conversions and protocol version.
- Keep the pointer path, control and owner rechecks, permission, cancellation and post-activation checks. A missing or ambiguous target fails closed. Test localized wording, application aliases, unrelated proposals and disabled assistance. Revert this exception independently of other taskbar behavior. This narrows the distance rule in D019.

## D028 — 2026-12-16 — Withhold visible client settings in A

**Accepted.** A recorded run switched to an editor showing the client configuration. The former title guard blocked a new-document shortcut only after a frame was already used for inference. The model tried another menu route. A filename cannot establish which settings were visible.

- Withhold recognized client configuration windows from A inference, trajectory capture and web preview. Discard pending and cached frames and omit sensitive titles from metadata and receipts. This is a foreground-title check. It cannot detect every editor layout, embedded view or background window.
- For a single entry after a verified activation of Sublime Text or VS Code, offer one explicit confirmation to request a new untitled document. Never send a replacement action automatically. The local proposal goes through normal dispatch and risk checks. Reject it in Guide, vision-only mode, without assistance, on an extra protected title, on denial or on target change. CLI automatic approval cannot grant it.
- Recheck the pinned window and require a stable untitled caption before fresh observation. Limit subsequent input to the requested literal in that destination. Custom [Sublime Text bindings](https://forum.sublimetext.com/t/default-language-for-new-blank-documents/51731) and [VS Code bindings](https://code.visualstudio.com/docs/reference/default-keybindings) can remap shortcuts. If evidence is missing, stop. Do not infer document contents from the caption.
- No persisted options change. Decline the prompt to stop. Test no model or recording exposure on protected turns, takeover, rejection and stale focus. Roll back the optional new-document proposal separately while retaining the privacy stop.

## D029 — 2026-12-17 — Recover one malformed normalized response in A

**Accepted.** Two long Direct runs stopped on a malformed single-action envelope after 12 and 23 proposals. The log did not contain the raw response. Never choose the first action from a batch or guess a missing field. Reject duplicate fields as well.

- Before any action from that observation, allow one fresh observation per task for an invalid normalized object. Charge the failed response to the reported usage and step budget. Repeat the single-object instruction without copying model output. Direct and Step use existing error and metadata contracts. Keep other provider errors, invalid coordinates, policy failures and a second malformed response terminal.
- This may cost one extra inference. Check interruption, budget, transport parity and no dispatch of malformed content. Remove the retry to restore immediate failure. No settings migration.

## D030 — 2026-12-17 — Track explicit direction keys in the client

**Accepted.** A model declared a six-key request complete after five successful keys in the wrong order. Never use model commentary or a screen-difference threshold as a counter for literal commands.

- For a bounded explicit list of arrow keys, count successful dispatches only. Keep any requested setup on the normal planning path. Once the sequence starts, allow only the next matching key or clarification. Permit intentional repetitions at their requested positions. Reject premature completion and stop on uncertain dispatch. Preserve a fresh observation per model input and normal policy checks. Do not infer a score, a successful restart or an in-app effect.
- In open-ended work, one run delivered ten arrow keys without a detected screen change. After three such inputs, advise the planner to check focus and ask if uncertain. After five, require clarification before more input. A request to continue does not authorize a labeled reset. The screen detector can miss small effects, so this guard is separate from literal key counts.
- The additional checks can stop ambiguous requests. Exercise duplicates, wrong order, prompt restrictions, target changes and cancellation. Removing the tracker restores planner-only progress. No new action or persisted option.

## D031 — 2026-12-17 — Recognize the approval gesture and explicit editor intent

**Accepted.** Three HUD approvals immediately paused for mouse takeover. Two explicit new-document commands stopped before a proposal. An activation-only task clicked the requested editor and then tried to observe its protected file.

- For an approved request with a matching ID, distinguish one trusted pointer click in the launching Electron shell from other mouse activity. Require a native physical event, no other button or wheel event during confirmation, no later movement and a released mouse. Preserve all foreground, control, approval and pixel checks. Fall back to the existing takeover behavior without evidence. Keyboard approval remains available.
- End a verified taskbar-only editor activation without reading its document. Extend D028 only for explicit new-document requests naming the foreground editor. Keep the document withheld, require separate approval and wait for a stable untitled tab. Never authorize text from a caption.
- Exercise spoofed or late approvals, unexpected input, custom protection, wrong app and denied or interrupted creation. Remove each exception independently to return to a conservative stop. No new user settings.

## D032 — 2026-12-17 — Separate streaming recognition from the policy endpoint

**Accepted.** A local replay of a single Mandarin command produced multiple Paraformer finals. SenseVoice relied on wall time, so queued audio could have different boundaries from live audio. The HUD could only open a streaming recognizer on the policy gateway.

- Measure speech boundaries in samples. Let Silero and trailing silence govern finalization while the recognizer supplies partial text. Reject truncation and malformed PCM. A partial result can update a caption or stop a task. It cannot authorize ordinary input.
- Add explicit independent OpenSkydive streaming recognition using the existing transcription URL and its own key. Support an ASR-only gateway without a planner. During recognition only the chosen ASR service receives PCM. The planner receives the final instruction. Keep file transcription and existing gateway settings available. Do not retry a failed stream against a different recipient.
- Running a separate service costs CPU and another connection. Check split packets, pauses, failure, reset, cancellation and credential isolation. Restore the previous voice selection and stop the local service to roll back. Existing defaults stay unchanged.
- [D064](#d064--2026-12-17--start-the-local-streaming-recognizer-with-the-client) adds lifecycle management at the desktop's keyless loopback address.

## D033 — 2026-12-17 — Negotiate continuous perception separately from execution

**Opt-in experiment under D005 and D006.** A stock task-bound gateway requires a goal at session creation. The local Omni adapter previously retained only six seconds of PCM and first processed it at a turn request. A whole-clip replay proved that the local v2 policy can read speech, without establishing its ability to use prefixes.

- Add an explicit continuous profile with a negotiated gateway.v1 extension. Leave legacy task-bound Realtime and Step contracts intact. Start media only after user activation and successful negotiation. Keep a single authenticated client session across speech and goal changes. Never resume this media after disconnection. Accept asynchronous progress without granting execution rights.
- Keep the video lane active for keyboard, native audio or selected streaming ASR. Require advertised visual processing and, for native audio, incremental audio processing. Sample indices, frame sequences and client capture time bind input. Cancel and invalidate on speech onset, gaps, takeover, stop and corrections. Use a complete goal, the shared observation checks and one client executor for actions. Retain only bounded session-local media and discard provisional state on changes.
- Without a transcript the client cannot independently classify a spoken goal as read-only. Require human confirmation for every real input proposed for native speech. Keep Guide and denials binding. Choosing streaming recognition restores text-based scope checks.
- Test whether encoding frames during speech and refreshing the multimodal prefix before the endpoint reduces post-utterance work compared with a whole-clip turn. Recomputing a growing noncausal prefix costs more GPU time than a single final pass. Measure model consumption, cache reuse, and latency separately. Require zero pre-goal or stale actions. Withhold native capability on unsupported engines. Disable the experiment by choosing Step. Existing settings require no migration.

## D034 — 2026-12-17 — Optional wide local decoder for a single GPU

**Experimental, off by default.** On a 12 GiB RTX 4070, the per-token overhead of 4-bit language projections dominated one local JSON decode. With the same wide language weights and a pinned audio and image prefix, an initial 33-token decode took 2.24 s in eager mode and 0.65 s with a captured CUDA graph. This measures decoder work on one synthetic case only.

- Test whether a BF16 language stack with merged language LoRA and 4-bit encoders reduces end-to-proposal latency at acceptable peak memory. Keep the fully quantized eager baseline for smaller GPUs. Requantizing the merged language weights would also change the policy.
- Set `OPENSKYDIVE_OMNI_WIDE_DECODER=1` before starting the local Omni gateway to opt in. On compatible full-attention CUDA models, check greedy token parity on the system prefix before enabling fixed-size scratch KV for continuous decode. Keep session and multimodal prefill caches separate. Clear scratch after each use. Longer sequences and unsupported graph layouts use the same weights with eager decoding.
- Compare both modes on the same virtual scenes. Disable by unsetting the variable and restarting. Do not enable by default without repeatable latency gains, acceptable peak memory and equivalent task quality across target GPUs. No migration or model download is required.

## D035 — 2026-12-17 — Reuse only verified audio windows in continuous prefix mode

**Limited to the opt-in continuous driver.** In the first single-GPU replay, a static frame reused visual KV, but all six growing speech prefixes required a new audio forward. The local Qwen2.5-Omni audio encoder attends within 200-frame windows. Appending speech can change earlier log-mel values, including an entire window when a later sound changes the normalization floor. PCM offsets alone cannot prove that embeddings remain valid.

- In prefix mode with the supported audio layout, compare complete windows of the processed features. Reuse a contiguous, equal prefix of audio tower output. Only reuse language KV when both ordered images also match. Remove the prior provisional tail and audio end marker before extending the sequence. Retain a single revision, with no cross-goal or cross-client reuse.
- Keep the full speech calculation on changed prefixes, unknown layouts or other KV modes. Replaying the remaining, noncausal window still costs compute. Reusing it by sample count could leave the final instruction conditioned on obsolete speech.
- Measure reused encoder and decoder token counts separately, compare proposals to full recomputation and exercise changes in loudness, frame and goal. Revert the optimization on a semantic regression. Select stateful KV for the whole-prefix continuous baseline or Step to disable continuous input. No settings migration or new data destination.

## D036 — 2026-12-17 — Honor a read-only correction within one instruction

**Client safety fix.** A synthetic instruction first requested a click and then explicitly changed to marking a different button. The speech service transcribed both clauses correctly. The old scope matcher only recognized the annotation at the start of the task. The local model still proposed a click on the first target. Waiting for a new transcript or relying on the model to infer the user's correction leaves this case unprotected.

- Recognize explicit English and Chinese corrections that end in a read-only request. Narrow the scope before any command can run. Retain the complete task for display and checks, and present a clear replacement location request to the planner without the withdrawn action. Do not elevate a prior read-only scope. Handle quoted text conservatively.
- This may withhold input on ambiguous phrasing. Keep Guide and the user's approval boundary. Without an independent transcript, continue requiring confirmation for real native speech actions. Test both A routes and the continuous driver with a model that keeps proposing the withdrawn click.
- No protocol, credential or configuration changes. If the correction parser needs to be disabled, keep affected requests read-only and ask for a standalone instruction. Do not restore the unsafe permission grant.

## D037 — 2026-12-17 — Make audio calculation boundaries independent of scheduling

**Refines D035.** On the RTX 4070 the mixed NF4 and BF16 model proposed different points for the same final moving frame and utterance when a speculative speech window was reused. A single full audio batch and a separate window calculation used different tensor sizes, with measurable rounding differences even for identical log-mel features. The resulting extra target hits cannot establish a quality improvement.

- On the verified window path, use a consistent sequence of audio tower and language prefill calls, whether previous work is available or a request starts from scratch. Process each complete window separately and keep the end marker in the provisional tail. Require matching endpoint inputs to produce the same result regardless of the speculative schedule.
- The cold path may take more time for long instructions. Check the real model with static and changing pixels and compare embeddings, KV and actions after skipping or retaining earlier work. Stateful mode remains the single-batch control. No user setting or wire change is required.

## D038 — 2026-12-17 — Respect the checkpoint lineage and opt-in image budget

Extended by [D057](#d057--2026-12-17--keep-detail-in-local-step-requests-and-bound-keyboard-play) for explicit loopback Step connections.

**Local continuous evaluation only.** The new Omni v4 adapter targets a Thinker with Compact v2 already merged, uses Compact output and was trained at a 1080p-class pixel budget. The Holo 4B update targets a different visual model. A 1280-pixel transport cap lost detail regardless of the selected processor budget. The existing visual worker also ignored an explicitly supplied adapter.

- Preserve existing defaults. For a local continuous session allow a maximum width of 1920 when the gateway operator selects at least 1920 × 1080 pixels. Keep the ordinary 1280 cap on remote connections and on the normal desktop Step path. Never enlarge the input. Respect any lower client or adapter cap. Continue to encode proposals in actions.v2 coordinates.
- Export the intermediate Compact v2 Thinker once and select the Omni v4 adapter and Compact output explicitly. Use the existing adapter option on the visual worker for a local safetensors LoRA. Validate the complete weight set before applying it. Holo supplies localization and still requires a separate instruction source. No automatic provider selection or audio migration.
- Higher resolutions cost memory, transfer time and decoder work. Compare real input dimensions, latency and verified hits. On memory pressure reduce the pixel budget and restart. To revert choose the original matching base, adapter and codec, or remove the visual adapter. Never substitute a different model on load failure.

## D039 — 2026-12-17 — Separate continuous video from previous-frame context

**New continuous connections only.** In a synthetic 1920 × 1080 relocation test, the v4 policy pointed at the earlier location when given both observations. On ten virtual tasks the same model completed six with history and seven with just the current image. This small comparison motivates a conservative starting point, without establishing a general accuracy advantage.

- Always keep the independent frame pump for B continuous sessions. Start new connections with one current observation per proposal. Allow users to include the preceding accepted frame if the negotiated policy supports two. The model may then track change at the cost of extra latency, memory and ambiguity about the current target.
- Reuse the saved temporal context field. Preserve existing continuous preferences on reload, keep the A and Realtime compatibility presets unchanged and never change voice routing or authorization. Re-enable the option to restore two-frame prompts. Check settings round trips, live frame delivery with history disabled, and shifted-target behavior with both settings.

## D040 — 2026-12-17 — Preserve Compact rectangle annotations

**Adapter correction.** A local v4 replay emitted `annotate rectangle` with opposite corners. The parser passed an unrecognized shape into the generic fallback. Both clients subsequently drew a circle centered at the first corner with a radius equal to the diagonal. This could highlight neighboring controls and distort marker scoring.

- Map the full word `rectangle` to the existing `rect` shape at the Compact boundary. Preserve both corners, label and read-only status. Continue validating the same canonical shapes on the wire. Do not reinterpret explicit circles, move annotations to expected answers or change the target criteria.
- Test a two-corner marker and round trip its canonical form. Compare the same correction with and without transcript scoping. If the adapter needs to be rolled back, reject the unsupported spelling before rendering rather than guessing at a geometry. No migration or protocol change.

## D041 — 2026-12-17 — Batch independent Omni vision windows on the local GPU

**Opt-in wide CUDA path only.** A 1080p Qwen2.5-Omni image produced 180 local attention windows on the test card. The installed SDPA implementation issued a separate attention call for each window in each local layer. Grouping equal lengths cut one measured visual preparation from 846 ms to about 650 ms. Image embeddings and all language KV tensors matched on single images and image pairs, including a pair with different sizes.

- Under the existing wide decoder opt-in with prefix KV, group windows of equal length into separate batch entries. Keep original rotary positions, projections and output ordering. Never mix attention across windows. Do not touch global attention layers or patch a process-wide class. Compare against the installed layer on each new layout. Disable the optimization if the check fails. Keep unknown layouts on their existing implementation.
- Index buffers increase transient memory and the first image incurs a comparison. Evaluate moving and static requests at both resolutions with the same model, pixels and speech. Reject drift in the pinned result. Disable the wide path and restart to roll back. There is no setting migration or change to the transmitted image or action semantics.

## D042 — 2026-12-17 — Schedule lower-resolution speculative updates during rapid changes

**Local wide prefix experiment.** With a 1080p input changing four times per second, a full image and speech prefill can be obsolete by the time it finishes. The first 3.53-second native replay with this budget completed only one speech prefix before the endpoint. Reducing the entire image budget would lose detail when deciding where to point.

- Keep the first frame, stable images and every observation bound to an action at the configured resolution. When consecutive changes are less than 700 ms apart, allow the wide prefix worker at a 1080p budget to prepare small copies for background inference. Limit those copies to a 640-pixel long edge. Apply the same rule to an optional reference frame. Tag reduced work in progress events. The transport, original ring and pinned observation stay intact.
- Use the digest of the actual processed bytes. Never reuse a thumbnail's visual or language prefix as a different full image. Audio features remain independently reusable. This trades extra encoding work and occasional cold prefill after motion stops for more frequent speech processing. Compare static and moving replays with the same final pixels and require identical pinned outputs. Disable the wide path or lower the gateway budget to opt out. Do not deploy a result that compromises target checks.

## D043 — 2026-12-17 — Reject digitally silent spoken goals

**Accepted for continuous native input.** A direct replay bypassed the HUD speech detector and declared 54,800 zero-valued samples to be an utterance. With no task text, the v4 policy proposed a click on both color layouts. The test had no actuator. A valid sample count alone does not prove that speech exists.

- Check for at least one nonzero PCM byte across the entire utterance before the client commits it. Check the assembled buffer again at the policy gateway for other clients. Allow silence before, during and after speech. Reject a zero-only endpoint, retire the media session and require fresh microphone activation. Do not retry as text or switch providers.
- Keep the existing error and acknowledgement paths. No settings migration, wire fields, new device access or model thresholds are needed. This narrow input check does not classify noise or prove intent. A second VAD would add latency and could reject quiet speakers. Keep the HUD detector and require confirmation for every real input from raw speech.
- Verify a silent utterance after valid speech and one with padding around a signal. Exercise the gateway directly and through the client. Switch to keyboard or separate ASR to disable native input.

## D044 — 2026-12-17 — Remove worked desktop answers from policy prompts

**Accepted.** The inherited Compact prompt contained a concrete click at the virtual Notes icon. On a blank two-button scene the policy repeated the exact coordinates and label for a spoken request to locate the right button. A fresh connection and a second turn both reproduced the error. The normalized JSON prompt also showed an app-specific click and typing sequence.

- Use the existing command grammar and describe the label requirement without an app, answer, literal target coordinates or typed payload. Apply the same rule to the shared Compact prompt, its normalized form and the gateway's DeepSeek response instructions. Preserve the action schema, model-specific coordinate conventions, client-side checks and execution policy.
- The Compact prompt is also used to build future training records. Existing checkpoints and recorded results stay unchanged. Report prior trials separately, including the risk that the worked example helped familiar tasks. A prompt change can affect outputs and requires new prefix KV. Restart affected policy workers. No saved settings change.
- Compare matched speech, image and keyboard tasks without giving a verifier to the model. Check A on SGLang and B on local Omni. Test the JSON contract without a paid provider. If prompting regresses, use an earlier pinned build for diagnosis and compare a neutral grammar. Keep test answers out of the product.

## D045 — 2026-12-17 — Narrow text dispatch after speech recognition

See [D073](#d073--2026-12-17--preserve-spoken-tasks-and-literal-payloads) for transcript handling.

**Accepted.** In a virtual A run with independent ASR, the recognizer omitted the separator after a Mandarin dictation verb and added a full stop. The first insertion left out that punctuation. The client then accepted four more writes. In another trial a truncated spoken launch request was followed by a proposal to type an unrelated filename.

- Recognize a single Mandarin entry after a direct verb or a named destination even without a colon. Keep explicit sequences outside this restriction. After dispatch, an entry matching apart from sentence punctuation or case can also lock further input. This comparison can only narrow the task. Never rewrite a transcript, infer missing words, authorize a mismatched editor destination, change a proposed text or claim verification from the comparison.
- For a simple transcribed open or launch request, block a proposed text entry unrelated to the requested name. Leave free-form and multi-step instructions to the existing checks. An alias can require a clearer request. A raw speech goal has no transcript and retains per-input confirmation.
- Apply both checks at the shared client boundary. No adapter or settings migration is needed. Test through both transports and replay the failed audio on a fresh virtual desktop. Review transcripts manually or return to Guide if recognition is uncertain.

## D046 — 2026-12-17 — Reject incomplete local Omni commands

**Accepted.** Two v4 virtual replays produced comma-separated click coordinates. The Compact grammar rejected them but the local adapter reported an unavailable model. One proposal also contradicted a pointing request. Separately, the shared decoder flushed its last line even when generation stopped in the middle of a command at the token limit. A partial number or entry can still parse.

- End a Compact line at a newline or a real model stop. At the budget boundary check the already computed next token for an end marker. Discard an unterminated tail and roll back a stateful generation. Preserve previously emitted complete lines. An earlier receipt still needs inspection before retrying.
- Report invalid and truncated proposals through the existing non-retryable `invalid_action` error without quoting model output. Keep service failures distinct. Do not guess coordinates, silently repair text or replay a turn. No settings, protocol or model migration is needed. The cost is that some long commands require a shorter request.
- Test early termination, exact-limit replies, multiline commands and malformed actions offline. Check the real worker with the failed replays. Switch to the Step gateway or Guide when reviewing a regression. Do not re-enable truncated writes.

## D047 — 2026-12-17 — Serve the Holo visual policy through local vLLM

See [D072](#d072--2026-12-17--make-command-routing-observable) for the scope of the named launch comparison.

**Opt-in experiment.** The existing vLLM L2 client sends prompts per turn and can attach audio. The Holo 3.1 4B grounding adapter expects an image and a target label. It has no audio encoder. The existing local visual worker and the same ten virtual tasks provide a baseline. Test whether preparing the image on vLLM before the ASR final reduces time to a correct marker at 1080p.

- Keep the current Step and Continuous client contracts. Run one explicitly selected visual gateway against a loopback vLLM service. Keep the separate recognizer as the only microphone destination. Reject native speech, unavailable models and incompatible settings. Do not forward saved provider credentials or select an alternative model on failure.
- Share the visual session, observation checks and client controls. Warm only image-dependent prompt prefixes with bounded requests. Ignore speculative output. A decision uses a fresh pinned image and the final instruction. Report observed cache use separately from completed requests. Holo localization supplies coordinates only. It cannot authorize a click or certify task completion.
- In the first speech replay a truncated launch name produced a click on an unrelated application. For a simple named launch, the Holo worker asks for clarification on a conflicting label before requesting a point. This can reject translated labels. Do not expand a fragment to the closest matching name. Keep other workers unchanged.
- Merge the checked visual LoRA offline before serving to avoid dependence on dynamic adapter coverage for hybrid attention. Account for disk space, quantization error and extra compute from unused frames. Compare cold and warm requests and test cancellation, changed targets and loss of the engine. Keep this opt-in until it improves representative tasks with no stale dispatches. To roll back, stop this service and restore the previous gateway and its compatible input. No saved settings or protocol migration.

## D048 — 2026-12-17 — Integrate the upstream desktop changes through the shared controller

**Accepted with changes.** The [upstream update](https://github.com/wr-web/openskydive/compare/b19c86d...8d673ee) adds direct Codex, streamed tool steps, policy updates, visual fixes, training tools and new model exports. The previous local revision is `e806fd8`. Its controller already reobserves after input and binds each proposal to a task revision. A streamed prefix can be followed by a malformed or conflicting suffix.

- Keep D007, D010–D012, D018, D030–D031 and D046. Validate one complete proposal before input. Reject conflicting, partial or duplicate envelopes. Continue to lock active permissions and destinations. Retain the narrowly verified HUD approval gesture. Report blocked input explicitly. This costs some latency compared with dispatching a streamed prefix.
- Route an explicit HTTP(S) target or a recognizable domain through the existing L0 launcher with the usual policy and focus checks. Do not infer a third-party website from a number or the title of an upstream demonstration. Unmatched or multi-part commands stay on the configured planning path.
- Apply the realtime duplicate-frame fix only to a matching successful push. Keep continuous media negotiation, cancellation and task identity independent. Preserve the 1280 default transport cap and D038's explicit local high-resolution path. Check 4K downscaling, stale focus, corrections and interrupted output with deterministic fixtures.
- Preserve the English product guides and scope external demos and training data as upstream evidence under D004. Record the reviewed changes and tests in the merge. No saved settings migration is required. Roll back the integration by reverting the merge against its first parent.

## D049 — 2026-12-17 — Add Codex as an opt-in A direct planner

**Experimental.** A user with an existing Codex login can choose that connection instead of configuring an HTTP provider. Use the standard direct controller and the current action contract. Keep Fast off by default because it requests priority service and can change usage. Never assume the selected account supports a model or service tier.

- Give the user a visible destination before connecting. No HTTP credentials, automatic L2, external grounder, monitor, embedded gateway or model discovery through Codex. Only independent ASR can supply speech. Reject native audio and incompatible settings. Do not contact a service while editing a draft.
- Use private stdio, an ephemeral thread per task and a restricted read-only environment. Deny tool and approval requests. Require a successful final response and validate normalized coordinates. Interrupt and release the old turn on correction, stop and transport failure. Avoid replay or alternative routes. Reusing a process can save startup cost but makes cleanup and thread isolation essential.
- Compare the route with existing direct adapters using simulated exchanges. Keep it opt-in until account compatibility and real desktop safety are verified with permission. Revert by selecting another provider and re-entering its credentials before switching to an older client.

## D050 — 2026-12-17 — Recognize merged v4 exports without changing existing model defaults

**Experimental.** Upstream exports the public supervised Compact v2 and v4 adapters in sequence. Loading the default JSON adapter on that export changes both the weights and expected output. Keep the existing D038 two-stage deployment and D047 visual service available.

- Recognize an explicitly selected v4 export, use its Compact decoder and bind only the current frame. Validate the adapter lineage before loading. Apply the larger image and KV budgets to that model family only, respecting explicit limits. A changed export can require more memory. Restore the earlier model, adapter and budgets to roll back.
- Offer optional local Holo 4B refinement through the existing observation module. Validate the local LoRA before CPU merge. This is independent of vLLM and does not grant execution permission. Check malformed weights, disabled modules, local-only loading and target names. Keep all training dependencies optional. No new training base or hosted default is selected.

## D051 — 2026-12-17 — Run the Holo visual policy on local SGLang

**Experimental.** The existing SGLang Compact, JSON and UI-TARS adapters lack the live image path required by B. The merged Holo 3.1 4B checkpoint uses a separate point prompt. The local SGLang API accepts a top-level regex for constrained selection, while vLLM takes structured outputs.

- Select Holo explicitly on the existing SGLang gateway. Reuse D047's visual session, action limits and controller. Preserve the existing engine defaults and ordinary SGLang formats. Do not advertise native audio or fall back to a different engine.
- Use a local merged checkpoint on loopback and send speech only to an independently selected recognizer. Test early visual processing, binding, interruption and shutdown with synthetic inputs. Prefix reuse and performance depend on the server. Compare with D047 before recommending a default change.
- Keep a separate desktop configuration for the trial. Stop the experimental gateway and engine before restarting the previous one. No saved configurations need migration.

## D052 — 2026-12-17 — Opt in to remote visibility for the Holo client

Partially superseded by D053 for explicitly shared settings and [D056](#d056--2026-12-17--remember-window-visibility-for-local-desktop-development) for ordinary desktop startup.

**Accepted.** The real Holo launcher used the capture-protected HUD even on remote desktops. A remote tester may see neither the input nor the result of a Guide request. Resetting the orb position cannot override window capture protection.

- For a real desktop only, allow an explicit `-Remote` launch to select the existing remote vision HUD and share Electron annotations. Keep settings protection, application permissions and model routes unchanged. Show a warning because capture can include tasks, transcripts and approval prompts.
- Check that the real, remote and virtual launch paths stay separate. Verify the Windows capture flags and service configuration without taking a screenshot. Receiver-side visibility depends on the remote desktop software.
- No setting is persisted. Quit the client and relaunch without `-Remote` to restore normal capture protection.

## D053 — 2026-12-17 — Allow remote settings adjustments for one launch

Extended by [D056](#d056--2026-12-17--remember-window-visibility-for-local-desktop-development) for local development.

**Accepted.** A tester using UU Remote can see the shared orb but cannot edit a capture-protected settings window. Sharing all windows by default would expose configuration details to other remote viewers.

- Require both `-Remote` and `-ShareSettings` on the real Holo launcher. Open settings with a visible sharing notice. Recording software, remote viewers and screen captures can see any visible fields. Keep credential masking and foreground safeguards. Hide settings before the HUD hands focus back to the desktop without saving edits.
- Keep inference routes, microphone activation and execution permissions unchanged. Verify protected and shared launches, blocked input and annotation lifetime. No migration is needed. Omit `-ShareSettings` on the next launch to restore settings protection, or omit both switches for protected local use.

## D054 — 2026-12-17 — Disambiguate foreground windows and location questions

Extended by [D068](#d068--2026-12-17--exclude-the-visible-desktop-controller-from-observations) for the input focus guard.

Partially superseded by D055 for local read-only tasks.

**Accepted.** Three typed Guide requests stopped before observation. The continuous capture guard treated any title containing the project name as settings. Ordinary Explorer and browser windows matched. A second issue appeared when replaying the task text. Holo only attempted grounding for explicit marker commands and could ask for clarification on a single location question.

- Use the launching Electron process identity on Windows and recognize the client UI, web console, configuration documents and user-protected titles locally. Keep the conservative name check when process identity is unavailable. Preserve input guards. Report the category of a block without recording the title. Disabling capture protection for Guide would expose sensitive frames.
- Classify short Chinese location questions as read-only. Let Holo answer a single location question with one proposed marker. Other adapters can still answer verbally. Never convert a question into a click. Withheld or multiple markers remain excluded from this shortcut.
- Test the real-mode guard on memory frames, including changes of foreground, and check both Holo engines. No settings or wire changes are required. To roll back, restore the conservative title match and require explicit marker commands for Holo.

## D055 — 2026-12-17 — Separate local observation from input focus

**Accepted.** The same typed location question stopped twice in Guide and once in Balanced. A client foreground check rejected all three before observation. Upstream `8d673ee` guards real input and uses OS window capture protection. This branch added the continuous preflight in `b130584`. A delay cannot establish whether input is needed.

- Let an active read-only keyboard task observe through the configured loopback gateway when the orb or a project window has focus. Use the controller's task scope. Keep the same input checks for all actions. Preserve pause, visible configuration and settings, inspector and custom window restrictions. Retain stricter checks while listening, recording, serving previews or using an external gateway.
- A loopback address identifies the first recipient only. Check the configured inference service before sharing private screens. Exercise both policies, genuine input tasks, configuration windows, remote destinations and a foreground change during capture. No new setting or protocol change is required. Restore D054's foreground check to roll back.

## D056 — 2026-12-17 — Remember window visibility for local desktop development

See [D068](#d068--2026-12-17--exclude-the-visible-desktop-controller-from-observations) for visible Windows HUD isolation.

Extended by [D059](#d059--2026-12-17--allow-two-resident-nf4-models-on-one-gpu) for explicit local Holo loading preferences.

**Accepted.** A remote tester could first see neither the orb nor annotations and then could see the orb but not Settings. Repeating a special launcher also forced vision-only mode again after every restart, disabling control assistance and keyboard shortcuts.

- Allow ordinary `npm start` to read the existing window capture switches and local Python, configuration directory and daemon port from an ignored checkout-local file. Use the same windows on the monitor and over remote desktop. Respect explicit environment choices. Keep demo, virtual and named launchers independent. An installation without an opt-in retains OS capture protection.
- Require HUD and Settings consent together for Settings visibility. The overlay switch covers both Electron and Windows native annotations. Capture can include task text, approvals, annotations and visible settings. Retain credential masking, foreground guards, input checks and the emergency stop. Reading the launch file cannot select a model or grant input permissions.
- Persisting these choices avoids a different launch command per desktop. Unconditional sharing would expose other users' windows. Keep inference and observation preferences in the existing settings file. No schema migration is needed.
- Test normal, explicit, protected and isolated launches, and save and reload the observation controls. To roll back, remove the local visibility entries and restart. Removing the entire file restores the previous Python and configuration lookup as well.

## D057 — 2026-12-17 — Keep detail in local Step requests and bound keyboard play

**Accepted.** Four actions during one open-ended keyboard game had generic click labels. A separate visual grounder needs a named target. A replay on a synthetic tile grid produced an unlabeled click at both 1280 and 1920 pixels. Explicitly requesting the arrow-key command format changed the proposal to a key. This measures the action type only.

- For explicit desktop Step connections to a loopback gateway, offer the same 1920-pixel width ceiling as local continuous sessions. Require the gateway to advertise the larger width. Retain lower limits, remote and compatibility defaults, native display coordinates and one observation per proposal. Extra pixels increase inference time and GPU memory use. Keep the v4 single-frame limit from D050 given the stale-target evidence in D039.
- Limit a plain request to play an already open 2048 board, or an explicit arrow-only instruction, to unmodified arrow keys. Ask the model to choose the next key from the current image. Reuse the client direction conflict check, the per-input safety checks and window binding. Never synthesize moves, treat dispatch as game progress or authorize a reset. A missing board or unusable proposal can leave the task incomplete. Other games, text entry and setup requests remain on their existing paths.
- The optional local Omni launch can use the existing explicit SenseVoice backend. Keep the normal separate ASR deployment unchanged. When the client selects gateway transcription, only the speech endpoint receives audio. No microphone is opened by startup and no native audio capability is requested for a transcript.
- Test high and low budgets, remote isolation, invalid actions, corrections, focus changes and final transcripts. Roll back by restoring D038's Step ceiling, removing the extra task restriction and restarting the service with transcription off. Existing settings and the wire protocol remain compatible.

## D058 — 2026-12-17 — Bind a single named click to the user's target

[D071](#d071--2026-12-17--separate-click-location-from-control-names) distinguishes a literal name from a visual description.

Extended by [D067](#d067--2026-12-17--keep-the-requested-surface-and-action) for explicit taskbar clicks.

Extended by [D060](#d060--2026-12-17--share-bounded-foreground-control-hints-by-consent) and [D061](#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch).

**Accepted.** A Compact policy often supplies only coordinates and a generic label. Windows control lookup previously matched the generated label, even when the user explicitly named one button. Pixel changes alone cannot prove that a click reached the requested control.

- Reuse the existing conservative single-click parser. On an assisted Windows observation prefer that explicit name for a first single click. Apply the existing exact match, ambiguity, distance, enabled state and pre-dispatch identity checks. Do not promote a user label into verification when the snapshot does not match. Ask for confirmation for an otherwise allowed real click with an unresolved explicit target and no independently matched control. Preserve stricter decisions.
- On assisted Windows observations, one named single-click instruction allows one dispatch. In two static form trials the policy proposed the same click again after a successful receipt. End that request at the first receipt, report the effect as unverified and stop on uncertainty. A model claiming completion before any click is insufficient. Preserve read-only requests, multi-step commands, corrections, editor workflows and ordinary visual follow-up outside this path. Keep control data local and disabled in pure vision.
- Test wrong, generic, absent, distant, duplicated and changing targets in memory. Verification can require an extra confirmation on custom-drawn controls. Restore the prior label source and retry policy to roll back. No protocol change.

## D059 — 2026-12-17 — Allow two resident NF4 models on one GPU

[D062](#d062--2026-12-17--isolate-local-holo-in-the-desktop-daemon) supersedes the blocking desktop startup rule.

**Local opt-in experiment.** A 12 GiB Windows GPU could hold the v4 Full Clean adapter and a merged Holo 4B locator in separate processes when both used NF4 for eligible linear layers. A short run on three synthetic 1080p forms left as little as 829 MiB free. This establishes feasibility for that workload only. The default wide Omni decoder and an unquantized Holo model exceed the same budget.

- Respect an explicit wide decoder override in the Windows gateway launcher. Enable NF4 Holo only for an explicitly configured local locator. Load the exported checkpoint directly with bitsandbytes and eager generation. Reject a second adapter and incompatible graph options. Keep the ordinary BF16 loader and the existing controller, capture rules, task scope and permissions.
- Preload the selected NF4 locator before the real client reports readiness. Do not open a microphone, capture a frame or connect to a new endpoint during model loading. Prefer existing verified Windows matches and L0. Only send a labeled visual query to the local locator when the normal refinement path needs it.
- Check fresh startup, synthetic imagery, low memory and failure behavior. A shared GPU can slow down both models. Clear the grounder URL and NF4 preference together, quit the client and restore the wide Omni setting before restarting the original service to roll back.

## D060 — 2026-12-17 — Share bounded foreground control hints by consent

Extended by [D063](#d063--2026-12-17--add-an-opt-in-flash-desktop-turn). [D074](#d074--2026-12-21--fix-model-output-and-client-compatibility-action-protocols) supersedes the control hint grid.

**Opt-in experiment.** The foreground reader supplied local checks after inference. A screenshot-only policy could propose the wrong button, and separate adapters interpreted legacy element metadata differently. Compare identical tasks with and without hints, measuring wrong targets, missing hints, token cost and latency. Disable sharing if privacy checks fail or the added cost provides no useful improvement.

- Keep local matching, native activation and sharing independent. Require explicit consent for the current action model connection. Existing configurations default to off. Reset on a changed action destination or pure vision. Show the destination and the possibility of sensitive text before saving. A new destination requires fresh consent.
- Only the pinned foreground observation may contribute hints. Use up to 48 enabled, hit-tested controls from a complete snapshot. Limit roles, filter sensitive names and bound the text size. Omit editor contents, values, paths, taskbar lookups, native identifiers, the tree and pattern state. Treat all labels as untrusted data. Filtering cannot guarantee that ordinary names are free of private information.
- Use optional per-turn metadata with role, name and center in the existing 0–999 grid. Direct, Step and Continuous render it in the current user observation. Exclude background frames, goal setup, independent transcription, secondary review and recordings of metadata. Older gateways can ignore the hints. Preserve the existing action schema. Element commands would require negotiation, fresh table identities and migration of older clients.
- Test route changes, save/reload, stale and partial snapshots, redaction, prompt isolation and vision-only bypass. Disable sharing to stop sending hints. Removing the new preference restores prior settings compatibility.

## D061 — 2026-12-17 — Bind unique hits and recover before dispatch

Updated by [D071](#d071--2026-12-17--separate-click-location-from-control-names) for coordinate proposals with a model label.

See [D067](#d067--2026-12-17--keep-the-requested-surface-and-action) for recovery after a user revision.

See [D070](#d070--2026-12-17--recognize-display-formatting-at-a-unique-hit) for presentation differences at a unique foreground hit.

**Accepted.** Coordinate-only proposals and generic labels could miss control identity checks. A transient ambiguity or a changed control could end the session before the model saw a fresh observation. Blindly retrying a dispatched input risks duplicate effects.

- For an ordinary click use one unambiguous enabled foreground hit on a complete snapshot when a useful model label is absent. Retain the explicit user name, taskbar, editor, distance, policy, takeover, confirmation and identity checks. Keep native activation opt-in and limited to eligible A clicks. No label, hint or hit authorizes input.
- Allow one automatic new proposal per task for a recoverable pre-dispatch conflict on the same foreground. Report a bounded reason, discard the old proposal, acquire a fresh observation, charge the normal budget and recheck every permission. No retry for user denial, a different destination, uncertain effects or a dispatched input. Preserve the independent, stricter editor and direction rules.
- For an unverified named click, let the user request a fresh look, a read-only marker or clarification instead of approving. Invalidate superseded approvals. Test Direct, Step and Continuous with fake controls, stale replies, ambiguity, cancellation and failed receipts. Disable local control assistance to roll back hit binding and control recovery. Disable sharing separately to withhold hints.

## D062 — 2026-12-17 — Isolate local Holo in the desktop daemon

**Accepted for the optional real desktop locator.** The NF4 preload in D059 delayed daemon health and HUD creation. A CUDA failure at startup could prevent use of unrelated models and local controls. Keep the selected checkpoint on this machine and use a child of the daemon. A separate HTTP server would add a listening socket and another credential and lifecycle to manage.

- Use private pipes and one bounded request for the current target and its image. The child can return a point or no result. It cannot capture, execute input, select a provider or bypass the controller. No GPU package is required by the daemon. Reap the child on shutdown or a change of model. End it on loss of the parent.
- Start the saved local NF4 configuration in the background. Retain on-demand loading for legacy full precision. While unavailable, keep the original proposal subject to all existing checks. Report load stage, capacity, allocator usage and failures without images, labels or secrets. Manual unload stays in effect until reload or restart. Optional idle eviction allows a later request to wake the worker. Loading never requires a real screen.
- Test crash, cancellation, stale settings, idle release and shutdown during loading. Measure the extra image copy and cold and warm behavior with synthetic inputs. Keep CLI and library compatibility. Unset the local grounder to disable it or revert the daemon and desktop together for the earlier lifecycle.
- [D066](#d066--2026-12-17--recover-one-lost-holo-process) refines recovery for unexpected child exit.

## D063 — 2026-12-17 — Add an opt-in Flash desktop turn

See [D069](#d069--2026-12-17--give-flash-bounded-action-feedback) for feedback and format recovery.

**Experiment on A Direct.** Encoding a synthetic 24-pixel target on a 3840×2160 desktop produced an 8-pixel target with the normalized JSON baseline and 9 pixels with tools. A native 1280×720 crop retained 24 pixels. These are image dimensions only. The [Flash release](https://api-docs.deepseek.com/updates/) reports task results on an offline subset. It does not establish real desktop accuracy here.

- Explicitly select the official Flash model and optimized JSON output. Keep other outputs and the gateway unchanged. Use one short action per observation. Use a fresh stateless request for optional low-effort thinking on difficult decisions. Keep tool history and private reasoning out of this route. No extra planning call, tool batch or new wire action.
- Use current window or local region images when justified, preserving full-screen context for uncertain areas. Clip and project the same observation's permitted hints with the image. Optional numbers refer only to that frame and require both sharing consent and local control checks. Resolve a number locally before policy and revalidate before dispatch. Keep native handles and the table out of history. Pure vision has no window, tree or control hints. Reject stale or invalid mappings.
- Retain local target binding. Reserve optional Holo work for uncertain visual points. Track target choice, pre-dispatch rejection, execution and post-action evidence separately. Pixel changes do not prove task completion. Never replay uncertain input. A decision to use stronger reasoning can cost latency and tokens. Cropping can hide context. Keep the full desktop and ordinary normalized JSON as the rollback.
- Compare normalized JSON, the official desktop client, optimized Flash and optimized Flash with Holo under the same conditions. Measure first correct effect and completion, p50/p95, timeouts and error classes. Require no loss of accuracy or safety and a 20% reduction in p95 versus the external client before considering promotion. Live paid tests, recordings and real input need separate authorization.

## D064 — 2026-12-17 — Start the local streaming recognizer with the client

**Accepted.** The local ASR shortcut filled in an address, but a clean start still required a second terminal. A separate client profile also hid already installed weights. Keep the independent streaming transport in D032. A dedicated CPU child isolates native failures and frees the model on exit at the cost of a process and a short cold start.

- Apply to an active independent stream at `http://127.0.0.1:17881` with no saved recognition key, including existing profiles. Reuse a compatible listener and leave it running. When the port is free, start a private SenseVoice and Silero speech-only child in the daemon's Python environment. A successful empty 16 kHz handshake establishes readiness. Never take over a conflicting port, follow redirects, start a microphone or retry on another service.
- Load in the background after save and on startup. Editing a draft has no effect. Explicit tests may temporarily start a recognizer. Prefer the configured model directory, then a complete user cache when a profile has its own home. Missing weights require a separate download action. Keep credentials out of the child and its ephemeral access key out of saved settings.
- Verify cold and concurrent startup, save and reload, cancellation, failure and recovery, release on route change and parent exit, and independent speech in A and B. Roll back by disabling speech, selecting another endpoint or starting a standalone recognizer before the client. No new persisted setting or wire action is required.

## D065 — 2026-12-17 — Isolate accompanying prose on Flash desktop tool calls

**Accepted for the official DeepSeek Flash tool route.** Three requests in one desktop trial ended at the mixed text and tool check. The previous adapter rejected the envelope before validating the tool. Switching all users to the experimental JSON route would change output and model context. Sending a second request for every preamble would add latency.

- Prompt for one tool call without narration. On a complete response explicitly finished as a tool call, accept only one fully validated desktop call. Discard short accompanying prose before it can reach the user, history or parser. Never treat it as a second action, success, permission or execution feedback. Keep refusals, truncated responses, batches, ambiguous IDs, out-of-range arguments and restricted actions blocked.
- For competing structured text or an ambiguous finish, discard the entire proposal. Reuse the bounded pre-dispatch format recovery with a fresh observation where permitted. Never replay a partial or dispatched action. Preserve the strict mixed-response rule elsewhere and retain the separate opt-in Flash JSON path from D063.
- Exercise streamed and buffered replies, cancellation, invalid calls, history, corrections and the single retry bound. No new setting, destination or protocol field is required. Revert the adapter exception to restore strict rejection.

## D066 — 2026-12-17 — Recover one lost Holo process

**Accepted for the optional desktop worker.** An unavailable locator exposed no failure stage after the child exited. The same local weights initialized both in isolation and alongside local ASR. An unconditional restart loop risks repeated GPU allocation and repeated inference on stale observations.

- Permit one delayed cold restart after an unexpected pipe loss or child exit in an automatically managed lifetime. Release the first process before starting the second. Resolve any outstanding request without a point. Never replay an image or user action. A second exit, explicit unload, manual loading, memory pressure, dependency problems, malformed replies and invalid model settings cannot trigger a restart.
- Expose coarse stages, process and OS result codes, current precision and completed localization counts to the local client. Keep all image data, labels, paths, credentials and tracebacks out of diagnostics. Distinguish a loaded model from an actual lookup. Local readiness does not prove correct action selection.
- Test cancellation, route changes, launch failures and recovery with synthetic observations. Use manual loading to disable recovery. No new protocol fields for policy inference, media destinations or saved settings.

## D067 — 2026-12-17 — Keep the requested surface and action

See [D072](#d072--2026-12-17--make-command-routing-observable) for the distinction between shortcuts and task restrictions.

**Accepted.** In a desktop speech trial, two requests to open a browser on the taskbar launched an application. A generic browser name failed to match a browser button, a correction inherited an exhausted retry, and a visual refinement moved a proposed taskbar click into the page. In a separate pure-vision turn, the model proposed a second click on the same taskbar button.

- Keep standalone launches and shortcuts. A specified desktop surface, an app switch, a question or a multi-step request needs the selected planner. The optional launch-and-type shortcut is limited to a recognized editor with a checked destination. Preserve explicit arrow guidance during a task. Other corrections belong to the current goal. Do not silently terminate it with an unrelated launch or chord.
- Treat a single explicit taskbar activation as one click. In assisted Windows mode require a fresh shell hit and unique enabled button. A generic browser request can resolve only to a unique recognized browser. Never guess among competing buttons or promote a model description to user authority. Keep the existing distance limit and editor exception. In pure vision use only the instruction and pixels, stop after the requested dispatch, and make no claim of activation.
- Preserve conflicting targets as a reason to stop. Allow a fresh pre-dispatch correction budget after the user revises the goal. Never retry a dispatched or uncertain input. Limit visual refinement of real desktop clicks to the proposed neighborhood. Discard shifts over 10% of the view on either axis and require review of the original click.
- Exercise typed and transcribed tasks, both A transports, duplicate targets, interrupted work, and visual isolation. Contextual commands can cost a model call. Disable L0 or the optional locator independently. Revert the routing and controller changes together to restore the prior behavior. No settings migration.

## D068 — 2026-12-17 — Exclude the visible desktop controller from observations

**Accepted for Windows.** A model treated the floating transcription as a completed search and targeted the microphone control. OS capture protection would also hide the controls from the person using a remote desktop.

- For an Electron-owned visible HUD shared with remote viewers, mask its physical bounds locally before using desktop frames. Keep the original dimensions and leave the user's display alone. Reject pointer input into the covered area, including after the window moves. Never make a visible controller click through to hidden content. Check the shell process identity so unrelated windows with similar titles are unaffected.
- The keyboard guard rejected three inputs in a browser showing this project's name. Reuse the local foreground owner and protected-caption checks from D054 for keyboard input. Keep the conservative fallback for unknown ownership and honor explicit user-protected keywords. A task mentioning a protected name cannot authorize input there.
- A masked region can hide an application target. Move the orb and observe again. Test motion, scaling, identity, changed observations, and activation with no real input. The existing capture switches can restore OS protection. No new endpoint, permission or saved preference.

## D069 — 2026-12-17 — Give Flash bounded action feedback

**Accepted on the experimental Direct route.** A browser search kept reopening the address bar after typing. The history showed only that a key had been sent. A tool response with extra fields and an incomplete or rejected generation each stopped a different task before input. The latter event did not distinguish truncation from refusal.

- Include a limited set of navigation chords in the existing recent action summary. Keep typed text, old coordinates, labels and element numbers out. Give the model the current instruction and require evidence from the application before completion. Reuse a single format retry for action-specific extra fields or an explicit Flash JSON generation limit. Only automatic mode drops reasoning after truncation. Keep the user's correction available without boosting every subsequent turn. Never dispatch partial JSON, accept batches or retry a refusal.
- Check model payloads, response validation, one retry, and cancellation without a paid call. A retry adds latency only on a rejected proposal. Revert the adapter changes or select the previous output mode. No new data recipient, action format or stored credential.
- On real vision-only Flash turns, pass the result of comparing two captured frames as changed or unchanged. Do not use private control state or backend receipts. A small focus or text change can be missed, so an unchanged frame after keyboard input alone does not enable reasoning. The next image remains necessary.

## D070 — 2026-12-17 — Recognize display formatting at a unique hit

Superseded for ordinary hits by [D071](#d071--2026-12-17--separate-click-location-from-control-names).

**Accepted for ordinary assisted clicks.** Several rejected proposals repeated the same visible link label with uneven spaces around a dash. The event log does not record the underlying control name, so the exact mismatch is unknown. Visible text can differ from an accessible name by separator spacing or a keyboard shortcut.

- Keep exact matching first. For an otherwise mismatched left click on one enabled foreground target, compare link or tab separator spacing and allow a trailing parenthesized keyboard shortcut on a button or menu item. Keep words, punctuation and substantive suffixes intact. Require a complete observation, one matching control, and no overlap at the original point or the center. These rules cannot select a neighboring control.
- Preserve strict user-named clicks, editors, taskbar binding, permission checks, target revalidation and pure vision. Do not send a control label to resolve a conflict. Test differences, duplicates, disabled controls and identity changes. Revert the local comparison to restore strict rejection. No migration.

## D071 — 2026-12-17 — Separate click location from control names

**Accepted.** Seven of twelve recent Flash tasks stopped on a label mismatch. The client had a complete foreground snapshot. The model received zero labels under the user's sharing preference. Requiring a generated visual description to equal an undisclosed accessible name made even a plus icon unreliable.

- For ordinary coordinate clicks, use a unique, enabled foreground hit. A model label may describe an icon, a website or a page title. Keep it for safety review. It may neither redirect the pointer to another control nor veto a hit just because the accessible name differs. A separately identified competing control, disabled target, unsafe overlap, partial evidence or identity change still requires rejection or a fresh check. An unbound visual point stays at its proposed coordinates. A pixel-only refresh cannot replace a previously bound control.
- Keep a single-click limit independent of label verification. Explicitly quoted, named, clarified or shell targets retain strict name checks. Plain descriptions such as a link's relative position do not claim an accessible name. Preserve exact local evidence for a real user-specified control. An unverified literal still requires review. Never use a missing label as permission. Contextual single clicks can take one visual action without a table match.
- Right and double clicks keep their proposed coordinates. A generated name cannot move either action onto a different control. Review the requested click description as well as the visual proposal and local target. Risky words such as Delete or Discard can still require confirmation on an unbound point with no generated label. Test the risk independently of the proposal label. Revert the risk vocabulary independently if it overmatches.
- Apply the same binding in both A transports and continuous sessions. Preserve permissions, native activation eligibility, read-only restrictions, risk checks, takeover and post-motion verification. Test visual symbols, translated and duplicate labels, competing and disabled targets, pixel-only points, user revisions and failure after dispatch. Disable control assistance or restore the previous binding and scope together. No new setting, data destination or wire format.

## D072 — 2026-12-17 — Make command routing observable

**Accepted.** All twelve sessions above reached Flash with L0 off. A separate phrase parser could nevertheless treat the whole object of a click as the exact control name, narrow the action list or inject that string into a locator. There was no clear distinction between sending a request and blocking a returned action.

- Preserve the user goal and corrections on active model paths. Limit literal constraints to clear requests. Keep the existing withdrawn-input, read-only, explicit direction, editor, confirmation and protected-screen boundaries. Do not use loose launch text as an exact comparison for a descriptive location or multi-step task.
- Show the selected action path, the point at which a proposal arrives, and a specific local failure when blocked. Never count opening a connection as successful inference or report dispatch as completion. Keep route diagnostics local and free of control names, credentials and screenshots. Check typed tasks, final transcripts, corrections and both gateway drivers. Revert the client and event display together. No protocol or configuration migration.

## D073 — 2026-12-17 — Preserve spoken tasks and literal payloads

**Accepted.** Stop detection treated a short instruction to click a Cancel or Pause button as a stop. Blanket phonetic replacements also changed app-like words inside dictation, searches and quoted text.

- Keep instant stop for direct stop phrases and urgent interjections. Distinguish explicit commands about a visible control from requests to stop the agent. Preserve a genuine withdrawal and the hardware and UI stop paths. Restrict recognition cleanup to its intended context. Do not rewrite ordinary requests or quoted payloads into a command. Validate partial and final transcripts without opening a microphone.
- An ambiguous utterance can still interrupt a task. Keep the stop path conservative and surface the reason locally. Test noise suppression, interruptions, punctuation and literal text. Roll back the transcript cleaner and desktop matcher independently. No changes to audio recipients or permissions.

## D074 — 2026-12-21 — Fix model-output and client-compatibility action protocols

**Accepted.** Dataset and model audits found mixed coordinate storage/output conventions (pixel, normalized 0..1, normalized 0..1000, mixed per-sample outputs such as Qwen3.8, and legacy compact pixel JSON) and action sets that did not map cleanly to the 0..999 wire contract. Silent coordinate conversion risks wrong clicks. Freeze two normative protocols under `docs/protocols/` with schemas: the model output protocol (`openskydive.model_output.v1`) and the client compatibility protocol (`openskydive.client_compat.v1`).

- Keep the 14 canonical action types (`open_app`, `click`, `double_click`, `right_click`, `move`, `drag`, `scroll`, `type`, `key`, `wait`, `annotate`, `ask`, `done`, `noop`). Canonical wire coordinates are `norm1000` integers `0..1000` inclusive (1001 bins per axis): pixel→norm `round(px * 1000 / (extent - 1))`; norm→pixel `round(n * (extent - 1) / 1000)`. There are 2,002 coordinate tokens (`<|x_000|>..<|x_1000|>`, y likewise), 14 action tokens, and 9 structural/placeholder tokens including `<|conf|>`: 2,025 special tokens.
- Model output supports either one `action` or an ordered `actions` MTP / M action P sequence (`1..max_actions`, protocol range 1..8, default **3**; **first-party OpenSkydive models MUST support MTP with a 3-action prediction window and declare `max_actions >= 3`**; `max_actions < 3` is third-party/legacy compatibility only) with optional confidence extension (a **single response-level `confidence` scalar** in 0..100 per inference, applying to the whole single-action or MTP sequence; no per-action array). JSON, compact, and action-token formats are fixed; token chunks use `<|chunk_bos|> <action> (<|act_sep|> <action>)* <|chunk_eos|>`. Models declare exactly one coordinate space (`norm1000`, `unit_float` 0..1, `pixel` relative to the model input frame, or opt-in `grid100`); mixed spaces are rejected.
- Client compatibility negotiates profile/format/coord_space/max_actions/confidence/re-observe policy, converts deterministically with strict out-of-range rejection (clamping only by explicit policy), validates every action before dispatch, re-observes between predicted actions by default (`closed_loop_reobserve`), and fails closed with structured errors. Safety remains client-owned after canonicalization; confidence is advisory.
- Contract/security impact: models never authorize input; older clients keep single-action behavior via `max_actions: 1`; legacy pixel JSON/compact are explicit pixel compatibility profiles. Migration: `actions_v2.py`, `action_codec.py`, compact parsing/encoding, gateway/provider prompts and schemas, control hints, and Holo point validation now use the canonical 0..1000 grid and MTP/confidence fields; dataset builders and stored legacy pixel targets still need regeneration/quarantine during the next data build (chunk rows map to `actions`; out-of-range/key-chord rows remain quarantined).
- Acceptance: protocol docs and JSON schemas pass schema validation; implementation migration adds roundtrip/range tests covering endpoints 0 and 1000, 0..1/0..1000 conversion, MTP/confidence validation, and mixed-coordinate rejection. Rollback: revert docs/schemas and migration changes together; legacy single-action profiles remain executable until migrations land.

## D075 — 2026-12-22 — Extend scroll action with axis and finger count

**Accepted.** The v2 scroll action only expressed a signed vertical amount; it could not
represent horizontal scrolling or the number of touch points in a touchpad/touch gesture,
and raw corpora such as VideoCUA already contain both `scrollX` and `scrollY`.

- Keep `amount` as signed integer scroll steps in `[-50, 50]` (non-zero) for backward
  compatibility. Add optional `axis: "vertical"|"horizontal"` (default `vertical`) and
  `fingers: 1..5` (default `2`). Vertical positive scrolls down/negative up; horizontal
  positive scrolls right/negative left. `fingers` expresses touch contact count: 1
  single-pointer, 2 standard two-finger scroll, 3–5 multi-finger gesture requiring
  client capability.
- Compact DSL accepts optional named `axis=` and `fingers=` tokens on the final scroll
  command; action-token scroll payload is fixed as `<amount> <axis> <fingers>`. Client
  compatibility validates fields and requires clients unable to realize a finger count to
  fail closed with `unsupported_action` instead of silently substituting another gesture.
- Providers/gateway prompts, validators, action codec, compact parser, Windows/browser
  horizontal scroll paths, and dataset conversion for VideoCUA `scrollX`/`scrollY`
  follow the extended schema. Existing vertical-only scrolls remain valid with defaults.
- Rollback: remove the optional fields from schema/validators/prompts and restore the
  single `amount` payload; existing vertical actions remain semantically unchanged.
  Acceptance: endpoint/roundtrip tests cover vertical/horizontal and fingers 1–5,
  compaction/token roundtrips, strict invalid-axis/fingers rejection, and fail-closed
  multi-finger execution.

## D076 — 2026-12-22 — Apply the inclusive grid to desktop action targets

**Accepted.** Implement the coordinate part of [D074](#d074--2026-12-21--fix-model-output-and-client-compatibility-action-protocols) in place across `actions.v2`, model adapters, hints and overlays. Use [individual desktop actions](ARCHITECTURE.md#desktop-action-targets) to build the three-action windows required for first-party models. Preserve the [D075](#d075--2026-12-22--extend-scroll-action-with-axis-and-finger-count) scroll fields. Keep all 14 protocol action types and the shared executor.

- **Evidence.** Eight existing input actions represent the families accounting for 95.57% of the Windows events in [OpenCUA Table 8](https://arxiv.org/html/2508.09123v1#A3.T8). Termination accounts for another 4.42%. These frequencies say nothing about task success. The [source comparison](DATASETS_AND_MODELS.md#desktop-action-evidence) also shows why each importer needs explicit units and a separate outcome label.
- **Coordinates.** Use inclusive integers 0–1000 for model labels and canonical actions, consistent with [Holo grounding](https://hub.hcompany.ai/models-api/element-localization) and [Qwen3-VL §3.2.4](https://arxiv.org/html/2511.21631v1). Rescaling a second time to 999 loses a distinct position. Under the new interpretation 999 is an interior point. No range detection, fallback or compatibility switch.
- **Scope.** Use public trajectories as data. Executing their Python or replaying action batches would bypass per-observation checks. Keep rare unsupported gestures separate until there is evidence for an extension, capability negotiation and a tested path for older clients.
- **Adoption and rollback.** Update clients and gateways together and restart active sessions. Keep old normalized recordings and token checkpoints separate. Rebuild targets from original pixels when available. Check 0, 999, 1000, rejection of 1001, resized frames and drag paths. Revert this integration to `a3a2e4d` to retain D074 and D075. A complete grid rollback requires matching pre-migration clients, gateways, prompts and artifacts from `a25d029`. No new recording, upload or training is required.

## D077 — 2026-12-22 — Add capability-complete action protocol v2

**Accepted.** The reverse-engineered Skydive command surface includes capabilities the
frozen 14-action v1 protocol cannot express: `click [button]`, `move X,Y [SPEED]` with
relative offsets, `scrollDY[,DX]` pixel scrolling, `release`, `key/hotkey` holds,
`sleep`/`wait TIMESTAMP`, `confirm`/`confirm.cancel`/`review`, `stop`/`hangup`/`inspect`/
`clear`, `canvas`/`canvas.list`, `task.activate|dismiss|finish`, the extended drawing DSL
(`box`, `line`, `arc`, `circle`, `polyline`, `label`, `platter`), and ink tools
(`pen*`, `eraser`, `selection`, `bg`, `text1`). Product direction requires our protocol
to include all of these rather than a subset.

- Freeze v1 (`model_output.v1` / `actions.v2` / `client_compat.v1`, 14 actions,
  2,025 tokens). Add **v2** as a strict superset: `openskydive.model_output.v2`,
  `openskydive.actions.v3`, `openskydive.client_compat.v2`, with 40 canonical action
  types (14 v1 types + 19 new + 7 low-level ink family) and extended optional fields on `click`, `move`,
  `drag`, `scroll`, `type`, `key`, `wait`, `annotate`.
  Keep norm1000 `0..1000`, the four coordinate spaces, 3-action MTP default/requirement,
  and the single 0..100 response confidence scalar unchanged.
- New actions: `middle_click`, `mouse_down`, `mouse_up`, `release`, `key_down`,
  `key_up`, `ink`, `canvas`, `canvas_list`, `clear`, `inspect`, `review`, `confirm`,
  `confirm_cancel`, `stop`, `hangup`, `task_activate`, `task_dismiss`, `task_finish`,
  plus the low-level stateful ink family `ink_move`, `ink_down`, `ink_up`, `stroke`,
  `hold`, `append`, `fill` (streamed ink move/down/up, style config, dwell, batched
  point append, selection/path fill) alongside atomic `ink`.
  Extended fields: `click.button`/`click_count`, `move` relative `dx`/`dy` + `speed`,
  `drag.button`/`speed`, pixel-mode `scroll.dx`/`dy` (logical screen pixels),
  `type.mode`/`interval_ms`, `key.hold_ms`, `wait.until_monotonic`, and annotate shapes
  `line`/`arc`/`polyline`/`label`/`platter` plus style fields. `box`→`rect`, `pen1`→`pen`,
  `text`→`type`, `press`/`hotkey`→`key` are explicit aliases.
- v2 action-token inventory: 2,002 coordinate tokens (unchanged) + 40 action tokens +
  10 structural tokens (v1's 9 plus `<|item_sep|>`) = **2,052 special tokens**.
  Reference modules: `openskydive/protocol/actions_v3.py`, `action_codec_v2.py`,
  `compact_v2.py`; shared `actions.py` Action model extended with all fields.
- Contract/security impact: model output remains untrusted and proposal-only.
  `confirm`/`confirm_cancel`/`review`/`inspect`/`stop`/`hangup`/`release`/`clear`/
  `canvas`/`canvas_list`/`task_*` are client-addressed requests, never authorization;
  `release` is always safe to accept; `clear` removes model-created overlays only.
  Clients must realize a declared action's canonical fields or fail closed with
  `unsupported_action` (no silent gesture/unit substitution). The running gateway
  remains on the v1 profile and advertises only action types its backends realize;
  migrating prompts/backends/UI to v2 actions is incremental and must not advertise
  unimplemented types.
- Migration: v1 documents/codecs/validators stay frozen; v2 docs and schemas are added
  under `docs/protocols/`; existing v1 models/clients continue to negotiate v1. Rollback:
  remove the v2 modules/docs/schemas and restore the README/AGENTS/ARCHITECTURE pointers
  to v1; v1 files were not modified semantically and remain executable.
- Acceptance: tests cover strict v3 validation for all 40 action types, norm1000/pixel
  conversion including relative deltas/points/radius, v2 compact round-trips, 2,052-token
  inventory uniqueness and token round-trips, rejection of mixed modes/unknown fields/
  bad ranges, and the full existing test suite.


## D078 — 2026-12-22 — Realize every v2 action in the client and calibrate confidence per output length

**Accepted.** The client runtime (`RealRuntime`, `VirtualRuntime`, and the
bounded `BrowserRuntime` subset) now executes every action type in
`openskydive.actions.v3`: pointer buttons/count, relative moves and speed,
drag paths/buttons, mouse/key holds and `release`, pixel and notch scroll with
axis/fingers, literal/keystroke typing, monotonic waits, all v2 annotate shapes
and styles, atomic and low-level stateful ink (`ink`, `ink_move`, `ink_down`,
`ink_up`, `stroke`, `hold`, `append`, `fill`), canvases, `clear`, control
handshakes (`inspect`, `review`, `confirm`, `confirm_cancel`, `stop`, `hangup`),
and task-queue operations. `OverlayEngine` owns the client overlay scene and
state machine; `ScreenOverlay` renders it; `VirtualDesktop` composites it.
Capabilities advertise only realizable action subsets and unsupported fields
fail closed with `unsupported_action`. `protocol/client_v2.py` implements
profile negotiation and strict JSON/compact/action-token parsing. Gateway
adapters emit `actions.v3` and accept a negotiated `model_output.v2` profile.

Confidence remains exactly one response-level scalar per inference. Calibration
and L1→L2 thresholds are independent per output length (`len(actions)`);
`openskydive/confidence.py` fits per-length isotonic tables and exposes
`decide_route`. A shared threshold is rejected because joint chunk success is
multiplicative (`0.95^3 = 0.857375`). Rollback: restore v1 action dispatch and
ignore per-length calibration tables; wire protocol stays v2.

## D079 — 2026-12-22 — Build TLive-Omni-9B MTP layers after post-training via freeze/copy/fine-tune

**Accepted.** The official TLive-Omni-9B config declares
`mtp_num_hidden_layers = 1`, but its 1,285 weight-index keys contain no
`mtp`/`nextn` parameters; no pretrained MTP layer is reusable. After base
post-training: freeze the base; initialize MTP1 from the post-trained final
decoder layer (plus MTP projection/norm/shared embedding & output head) and
fine-tune only MTP1; freeze it and clone MTP2, fine-tune only MTP2; repeat for
MTP3 (default 3-layer MiMo parity; stop after two if configured). MTP loss
weight 0.3 early → 0.1 late (MiMo 10.3T-token switch scaled to our budget).
Once built, MTP layers stay fixed through teacher/MOPD/RL phases. Schedule and
helpers: `training/mtp_stages.py`; full 300h plan:
[OMNI_V2_TRAINING_PLAN.md](OMNI_V2_TRAINING_PLAN.md).


## D080 — 2026-12-22 — Route confidence by equivalent per-step quality and wire calibration into the agent

**Accepted.** Protocol v2 confidence is one response-level joint success scalar
(`raw_semantics="joint"`, default); fallbacks no longer raise `raw/100` to `n`
again. L1→L2 routing compares `calibrated_per_step(raw, n) = calibrated_joint(raw,
n) ** (1/n)` against `target_per_step` (default 0.90), equivalent to comparing
joint success against `target_joint(n) = target_per_step ** n`, with optional
explicit `target_by_length` joint targets. Raw thresholds at target 0.90 are
90/81/72.9 for n=1/2/3 under joint semantics (or 90/90/90 under explicit
per-step semantics); the old 90/94.87/96.55 conversion is obsolete. 95% per-step
success routes identically (L1) for 1-action (0.95 joint) and 3-action (0.857375
joint) responses. `AgentEngine` can load a JSON `LengthCalibrator` table via
`confidence_calibration_path` / `OPENSKYDIVE_CONFIDENCE_CALIBRATION_PATH`,
computes the decision per response using `ParsedPlan.response_action_count`, and
emits `confidence_decision` events (raw/joint/per-step/targets/threshold/route).


## D081 — 2026-12-22 — Render v2 overlay scenes in Electron from snapshot events and avoid duplicate Tk windows

**Accepted.** `Runtime.overlay_snapshot()` exports the active overlay scene with
wall-clock epoch expiries; `AgentEngine` emits `overlay_snapshot` events after
each successful v2 overlay/ink/canvas action and marks mirrored legacy
`annotation` events `snapshot_managed`. The Electron client forwards
`overlay_snapshot`/`overlay_action`, skips snapshot-managed legacy annotations,
and renders all 10 annotate shapes, ink/fill/selection/text/bg items with
expiry lifecycle in `desktop/src/shared/overlayScene.ts`. When launched by the
Electron shell (`OPENSKYDIVE_SHELL_PID`), `ScreenOverlay` suppresses its Tk
window (or with `OPENSKYDIVE_TK_OVERLAY=0`) while retaining the stateful Python
engine; standalone/Tk runs keep the Tk window. `benchmarks/v2_client_demo.py`
covers overlay drawing and paint-app line/circle/bucket-fill pixel checks, with
Tk/PrintWindow fallbacks for sandboxed sessions without OS screen capture/input.
Rollback: ignore `overlay_snapshot`/`overlay_action` in Electron and restore
legacy annotation rendering; remove `display_suppressed` in `ScreenOverlay`.

## D082 — 2026-12-22 — Default overlay material is frosted-glass rough brush, with on-screen pointer trails

**Accepted.** The default client overlay style is `glass_brush` (frosted-glass texture
with slightly rough brush strokes): every core stroke/outline/shape keeps its exact semantic geometry,
color and width, and is decorated underneath/around with a deterministic seeded
frost diffusion halo, translucent glass body, dry-brush bristle streaks, a pale
specular filament and grain speckles; filled panels/pills get a translucent top
sheen, inner rim and grain. Randomness is seeded from the item identity, so
repeated frames are byte-identical (no flicker). Implemented in the Python
`OverlayEngine.render_pil` renderer, the Tk `ScreenOverlay` layered fallback
(pre-blended pale/body/core/dash lines), and the Electron Canvas 2D renderer
(`desktop/src/shared/overlayScene.ts`). Pointer actions are visualized in the
Electron overlay: `AgentEngine._emit_auto_overlay` now also emits `move` (from
the pre-dispatch cursor position; relative moves resolve `from_*`/target) and
`middle_click` with `screen`, `from_x/from_y`, `button`, `click_count` and
`path`; `move` visuals animate a frosted-glass cursor along a fading rough-brush
trail, and click/drag/scroll visuals use the same material while keeping their
legacy semantic core strokes. Rollback/disable: set `OPENSKYDIVE_OVERLAY_STYLE=classic`
for the Python/Tk renderer or pass `style: "classic"` to `renderSnapshot` for
Electron; `move`/`middle_click` auto-overlay events can be dropped by ignoring
`action_type` in the client without affecting execution. Acceptance:
Python + desktop overlay tests cover deterministic multi-layer glass rendering,
core-pixel preservation, Tk layered drawing, `move` trail conversion/animation
and the virtual/Tk demo pixel checks.

## D083 — 2026-12-22 — Gate GitHub Releases on tested Python and Windows packages

**Accepted.** M8 needs a way to test the files a user downloads. The existing
[CI run](https://github.com/wr-web/openskydive/actions/runs/50954131259)
failed during test collection on all three platforms because the video tests
import OpenCV without a declared test dependency. CI also omitted the desktop
build and never installed an archive outside the checkout.

Keep OpenCV in the development extra. Reuse the full CI matrix for releases,
check the source and desktop versions against the tag, and smoke-test the
wheel, source distribution and portable Windows x64 app before publication.
Windows is the first desktop target. Separate macOS and Linux bundles need
their own installation and permissions checks. A portable preview avoids an
installer and system-wide changes, at the cost of shipping two runtimes.

Use the same locked Electron 45 runtime for source development and the
portable client. [Electron 35 reached end of support](https://releases.electronjs.org/schedule)
in September 2025. Distributing that binary would freeze an unsupported
browser engine into each download. Source developers need Node.js 22.12+
and a fresh desktop dependency install. The portable client needs neither
Node.js nor Python on PATH. It serves the built UI locally and ignores the
Vite development URL.

Manual runs produce test artifacts only. Only the final job for a matching
version tag may write repository contents. It publishes the verified files
and checksums to GitHub Releases. No registry credentials, training data,
model weights, recordings or real desktop input are required. Existing source
launches, settings and permissions remain unchanged.

Adopt this for new tags. Verify installation and virtual operation from clean
directories and reject missing, mismatched or corrupted files. Real desktop
coverage remains a separate M8 requirement. To stop publication, disable the
release workflow. Withdraw a faulty release, retain the previous build and
issue a corrected version under a fresh tag.

## D084 — 2026-12-22 — Verify disposable application trials outside the controller

**Accepted for benchmarks only.** The [virtual tasks](../benchmarks/turn_smoke.py)
can assert simulator state. The Win32 control check uses a synthetic caret.
Neither establishes that an action changed the intended application. A dispatch
receipt and a model's completion claim cannot supply that evidence either.

Run A on fresh Notepad documents, Explorer directories and an isolated local
browser form. Compare independently observed initial and final state. Count
failed setup, timeouts, handoffs and unverified results. Report the browser
separately because it uses the browser runtime and no Windows input. Replaying
a recording through independent ASR measures a different path from typing.
Keep the reference out of that path. See the [evaluation protocol](EVALUATION.md).

Prefer small, fixed tasks to arbitrary commands on a personal desktop. This
limits coverage but permits exact checks and a narrow input boundary. Require
an explicit live run and local services. Never approve a confirmation. Keep
reports free of frames, paths, transcripts and generated content. No saved
settings, product permissions or runtime success semantics change. Existing
scores remain separate. Omit the opt-in suite to return to offline checks.

## D085 — 2026-12-22 — Verify Explorer property cells against the original row

**Accepted.** In the first Windows application run all six Explorer attempts
ended before dispatch. On the same Windows 11 layout, UI Automation returned
an Edit for every row center. Each DirectUI property was a direct child of
the exact ListItem. A separate frozen-frame probe hit all three requested
rows. That probe cannot establish a real click or explain every denial.

Allow a narrow hit-test exception for the display cells of a selectable
DirectUI file row. Check the process, property, focus, supported patterns
and exact parent identity and state. Reject active edits and unrelated
children. Do not click a guessed center, bypass an unavailable check or
alter the model's point. This can still reject unfamiliar shell layouts.
Keep the original caller permissions, single-click budget and independent
selection check. No configuration changes. Revert the property exception to
return to rejecting all Edit descendants.

## D086 — 2026-12-22 — Bind explicit current-document edits to Notepad

**Accepted for A on Windows.** Holo's two visual proposals for input could
neither move to the end nor select a document before a literal write. The
first application run also recorded a receipt followed by a false English
completion. A caller asking to type in the current document needs a pinned
destination even when the editor was never launched by the controller.

For a single explicit current Notepad edit, constrain a Step proposal to
the requested operation. Appending can request Ctrl+End. Replacing the
whole document can request Ctrl+A. Require a fresh observation before a
separate literal proposal. Check the same foreground editor, focus and
bounded native selection before writing. A correction invalidates the edit.
Do not translate a generic edit request, a screen label or arbitrary model
text into a write. No automatic retries, implicit submit, new wire action
or approval exemption. The existing user policy applies at every step.

Keep vision-only model input isolated. Native offsets can veto an unsafe
edit but cannot supply text, certify content or direct a proposal. Retain
the independent application verifier, including exact punctuation. The
cost is a small supported grammar and an extra turn for multi-step edits.
Unsupported layouts or missing evidence should stop. No saved data needs
migration. Revert the current-document grammar and adapter choices together
to restore clarification for unsupported commands.

## D087 — 2026-12-22 — Separate speech formatting from segmentation in local trials

**Opt-in experiment.** At the usual 450 ms idle threshold, three synthetic
two-sentence commands produced two finals each. A 1,000 ms idle threshold
produced one per clip. With that threshold, eight of ten public instructions
matched after case and punctuation folding with SenseVoice inverse text
normalization off, compared with three with it on. This diagnostic does not
establish semantic equivalence or real speech accuracy. Literal comparisons
still require exact text.

Allow the local SenseVoice operator to disable inverse text normalization
before loading the recognizer. Use the existing idle threshold override for
multi-clause replay. Keep one nonempty final per recording. Never join split
commands, reconstruct spelling, restore capitalization from the reference
or change the active interruption threshold. Normalization off can lose
punctuation and case. Waiting longer can add live speech latency. Keep both
production defaults. Unset the overrides and restart the ASR process to
roll back. Compare the same audio on held-out speakers before considering
any change of default.

## D088 — 2026-12-22 — Read a visible result before proposing completion

**Accepted for local Holo Step.** On the first follow-up, three verified
edits or form changes ended in clarification. A separate fixed-frame probe
accepted a near miss when the desired field value was present in the
question. Asking for the visible value alone distinguished the correct,
one-character-short and empty states in that probe. These are diagnostics
on one layout, not an accuracy guarantee.

After an acknowledged action on a single named checkbox, ask for the
current state without suggesting the requested state. For a short, explicit
literal in a named field or Notepad, request only the corresponding visible
text. Omit task text, action payloads and preference text from these
questions. Compare locally and exactly. Never turn the answer into input or
return it in an event. An uncertain result requires clarification. Keep
the separate application verifier and strict reference unchanged.

Limit this to uncorrected, single-purpose Step requests. Other tasks keep
the general policy. This can increase handoffs on small or occluded text.
No permission or data destination changes. Remove the specialized review
to return to the previous visual completion prompt.

## D089 — 2026-12-22 — Measure local Windows controls as a separate arm

**Opt-in evaluation.** In one paired run the application verifier found
the exact Chinese text in all four Notepad trials, yet the visual review
asked for help in all four. Blind OCR on a separate append command also
missed characters on both scaled and native-resolution crops. A fuzzy text
comparison would hide real errors.

Allow an explicit native-only comparison using the existing assisted A
controller and its bounded insertion check. Leave screen-only planning as
the suite default. Keep UIA action dispatch, control sharing, shortcuts,
automatic approval, recording and memory off in both arms. The local check
may reject a target or verify an insertion. The fixture independently
re-reads the entire disposable document or selected set, including fields
that must be unchanged. Never pass its results to the controller.

Tag reports separately. Both checks may depend on the same operating
system provider, so agreement cannot exclude a provider bug. Do not pool
success rates or infer microphone performance. This changes neither product
defaults nor scoring. Omit the comparison flag to return to the baseline.

## D090 — 2026-12-22 — Bind spoken document replacement to explicit approval

**Accepted.** In both visual and locally assisted trials, a final English
transcript lowercased the first character of a replacement. The controller
correctly wrote the transcript and still failed the user's original goal.
Two other installed recognizers also lost case. Guessing capitalization or
consulting the reference would change the user's words.

For a transcribed whole-document replacement on Windows, require an
explicit decision on the proposed text before selecting the document.
Keep the existing block rules, separate write proposal and checks for the
same document, revision and range. Invalidate the preparation on takeover
or correction. Never approve this operation from a generic reply or the
CLI's automatic confirmation switch. Other typed edits retain their policy.

[D166](#d166--2026-12-23--require-a-distinct-gesture-for-spoken-replacement-in-the-hud)
adds gesture separation in the HUD.

[D145](#d145--2026-12-23--bind-positive-confirmation-to-a-visible-live-request) extends the ID rule below to all live prompts.
For sensitive real desktop confirmations, including destructive, external,
financial and system actions, require the current request ID for approval.
The HUD and web client already send it. Capture the current ID before any
asynchronous reply handling to avoid resolving a later request. Rejection
and stop remain available. A client without IDs must use the current
confirmation UI. Unattended trials count confirmation as a handoff. This
reduces hands-free coverage. Test stale replies, cancellation and changed
targets. To roll back the added prompt safely, disable spoken replacement
and retain request-bound approvals.

## D091 — 2026-12-22 — Wait for progress between Notepad characters

**Accepted for explicit Windows document edits.** A 1 ms Unicode packet
delay lost or changed text on the test host. A 16 ms delay improved two
individual retries but a later trial still ended one or more characters
short. A separate 59-character diagnostic with range sampling succeeded.
Neither elapsed time nor a successful SendInput call establishes a write.

Use a 16 ms default in Notepad. Keep explicit intervals and the default
for other applications. When the controller pins a document range, check
the expected UTF-16 length and caret before sending a subsequent character.
Allow bounded observation of a pending update. Never repeat a packet or
continue after a conflicting range, lost destination or cancellation.
Count a surrogate pair as one character for dispatch and two native units.
Keep the final range and optional insertion checks. Extra local reads cost
time and can stop a slow editor. No document text, clipboard, persisted
offsets or new action field is required. Disable the explicit edit path
if the host cannot supply reliable ranges.

## D092 — 2026-12-22 — Separate ink targets and held-out confidence calibration

**Accepted.** Translating a stroke and its growth cue together could reverse
the label. A single frame could also produce identical three-action prompts
for three successive actions and for the phases of one pen stroke. In a
one-action evaluation, a correct first action followed by two extra actions
could count as a successful three-action response.

Compare endpoints and cues in the same coordinate system. Request single-stroke
decomposition explicitly and include the previous image in input identity.
Keep partial matches for diagnostics. Only complete matches count towards
the offline joint score. Fit routing tables on separate, explicitly labeled
calibration records and measure them on evaluation rows. This costs a separate
holdout but prevents fitting a table to its own evaluation examples.

An extraction score, default sample weight or minimum of individual scores
does not establish joint success. Retain these as diagnostics and skip
confidence supervision when the outcome is unknown. Generated multi-action
windows need their own review. Report only trained MTP layers. Local Omni
buffers negotiated responses to verify the full sequence and attach its
scalar to the first action, at the cost of waiting for the last line.

Use the detected canvas as a half-open pixel rectangle, matching image
slices. Keep the centroid filter and expose outlying path points for review.
An estimated rectangle can miss real paint near the edge, so an outlying
point alone does not justify discarding the entire stroke.

Rebuild affected labels and refit tables before promoting new checkpoints.
Existing artifacts stay unchanged. Omit the fitting flag for evaluation alone.
Keep earlier data, prompt and model versions together for rollback. The
wire protocol, permission checks and default route are unchanged.

## D093 — 2026-12-22 — Carry video review and isolation checks through V2 training

Replaying the Krita review set showed that a moving document border could
pass the component-centroid filter. Check paths against the unpadded
observation and adjacent frames during quality review. Quarantine paths
confidently outside the document and changes tracking a moving border.
Keep ambiguous edge points visible for review as in D092. Do not infer
approval or change pen direction from these checks.

Mixing could lose a pending verdict, rebuild a sequence across a cut and
miss held-out intermediate frames. An empty evaluation file also counted
as isolation evidence. Carry source identities through review, respect
upstream sequence boundaries, and require populated frozen evaluation
data. Bind real training to the verified release and its actual files.
Relying only on a separate preflight leaves room to train a different file.
Rechecking costs startup time and older datasets may need rebuilding.

Regenerate affected videos and mixtures, review them and issue fresh
manifests. Keep mock-tiny available for local smoke tests. For rollback,
restore the previous code and matching data together. No change to the
action protocol or runtime routes.

## D094 — 2026-12-22 — Review uncertain dictation before A planning

**Accepted.** Replaying the ten D087 clips produced two English input
requests with missing separators and three lowercase payloads. Normalization
also joined words at an instruction boundary and introduced spelling errors.
A case-insensitive pass, automatic title casing or text recovered from the
screen would conceal real mistakes.

For a final A transcript, recognize a single English insertion into the
current Notepad document or a named field, and explicit whole-document
replacement. Keep the original transcript. Display uncertain spelling,
punctuation and case for local editing before requesting any proposal.
Only a user can change the draft. A narrowly delimited spoken case
instruction formats plain words in that draft. A second synthetic speaker
produced "yellow bud" for "yellow bird" despite correctly recognizing
the case instruction. Keep the review even with a known style. Quoted
values stay literal. Request no new permission for a target, second action
or submission. Preserve the form constraint and require the existing D090
confirmation before selecting all. Verification still compares exact text.

In the same replay, normalized Chinese insert and append instructions
gained a final full stop and a spoken numeral became a digit. For an
existing single Chinese Notepad operation, review unquoted text with
sentence-ending punctuation, digits or Latin letters. Keep plain Chinese
text and explicit quotes on their original path. Never infer whether
punctuation or a digit was intended. Appending still requires a verified
Ctrl+End followed by a new observation before typing.

For real Windows fields, a model can identify the requested label and
still propose a point on another control. Reject conflicting local hits.
Pin a verified edit control to its focused identity. When evidence consists
only of pixels, require a request-bound check of the click and a separate
check of the focused field before typing. Never enable UI Automation to
avoid a confirmation. Lack of a stable keyboard target stops the write.
This reduces hands-free coverage on real desktops. It does not authorize
external submission or change isolated browser scoring.

Use a distinct request ID on the existing confirmation channel. Review
authorizes planning only. Require an explicit response for this request,
reject stale replies and stop on a changed destination. A client without
review support can reject the request and fall back to keyboard input by
user choice. Count unattended review as a handoff. This costs an additional
interaction on ambiguous transcripts. No change to audio recipients,
recognizer defaults, saved settings, model action schemas or continuous
sessions. Test both A transports, interruption, edited text, input limits,
and unchanged keyboard tasks. Revert the review and its client handlers
together to roll back. Keep D090 and the original exact verifier.

## D095 — 2026-12-22 — Hold a possible form constraint before an idle endpoint

**Accepted for SenseVoice with semantic endpoints.** On the same seven
English prompts with Zira and Hazel, both speakers split all three
two-clause form requests at 450 ms. The same happened on three additional
form prompts per speaker. The first clause sometimes requested an edit and
sometimes forbade submission. A partial can suggest waiting but cannot
authorize a command.

Keep the normal 450 ms idle threshold and 330 ms active threshold. For a
short form checkbox request or a leading no-submit clause at the default
idle boundary, wait up to 1,000 ms of silence. Preserve a single waveform
and one final decode. Only accept a resumed clause if the complete request
preserves the restriction and one operation. Fail closed on unrelated
continuations. Never concatenate issued finals. Keep stop detection,
explicit flush, active input and the utterance limit independent. Disable
the hold with the existing semantic endpoint switch or a different idle
threshold. No change to the text normalization default, recipients,
action protocol or model.

This refines D087's timing for a narrow class of inputs. A standalone form
command can incur up to 550 ms of additional endpoint waiting. Extending all
commands would also delay unrelated requests. Test both speakers, active
stops, packet boundaries, resets and mismatched continuations before relying
on this behavior. Revert the hold to recover the fixed idle policy.

## D096 — 2026-12-22 — Invalidate A work on a new speech onset

**Accepted for A transcription in the desktop HUD.** The HUD already
detects speech locally while streaming, but only B used that signal to
interrupt work. An in-flight A proposal or pending approval could run
before a final correction arrived. A final could also reach a different
task from the one that was active when the user started speaking.

On a detected interruption, send the current session ID and connection
revision over the existing control channel. For the same listening client
and an active A task, use the existing cancellation path immediately.
Retire pending approvals and outstanding proposals. Keep the recognizer
available. Never resume the previous task based on a partial, a failure,
silence or a later response. Present an interrupted request as editable
text for explicit resubmission. Three synthetic two-clause interruptions
each produced a second task when the first final returned after cancellation.
Keep the interrupted session in review through split finals and delayed
recordings. Preserve a pending draft until the user clears or submits it.
Do not join fragments or overwrite an edit. A clarification requested by
the agent can still receive a reply in the original waiting session. Discard
stale finals. Keep ordinary idle auto-send, B ownership, selected audio
destinations and whole-clip input unchanged.

This costs an extra interaction after an interruption and noise can stop
a task. Pausing and resuming a stale plan or automatically executing a
sentence fragment would be less predictable. Cancellation cannot undo
an OS event already in flight. Older clients retain final-only handling.
Test wrong sessions, changed connections, delayed proposals, approvals,
recognition failures and both A transports. To roll back, disable voice
while operating the desktop or revert both ends of this extension.

## D097 — 2026-12-22 — Separate an incomplete instruction from a clarification

**Accepted for A.** In a local Windows trial a spoken destination did not
match the active editor, an ambiguous trailing mark reached the document,
and an incomplete Mandarin insertion became a waiting task. Six replies
stayed in that task, including a separate key request. Speech replies were
recorded as keyboard input. The Step adapter's stock abstention asked the
same question without identifying any missing information.

Recognize a single colloquial Notepad entry with or without a leading
preposition. Apply D094 to its unquoted value. Do not infer a destination
from a homophone or guess whether punctuation belongs to the value. Stop
on a missing value, a compound edit, or a conflicting destination while
dictating to the active Notepad window. At the D095 idle boundary, an
incomplete Notepad prefix can keep one waveform open for the same bounded
pause. Never concatenate finals. Explicit stops still take precedence.

End a Step turn on the stock Holo abstention and report an unverified
handoff. Keep genuine questions answerable. Preserve the origin of a
transcribed reply and reject a stale question. Never reinterpret a reply
to an old task as authority for a new write. A fresh idle instruction gets
its own scope. Accept additional explicit Mandarin Enter key spellings
through the existing L0 path. On real Windows require a bound confirmation
for a spoken Enter outside a verified Notepad caret.

This trades some hands-free coverage for fewer unintended writes and a
clear return to idle. No settings migration, new endpoint or model action.
Test both A transports, exact spelling, pause boundaries, changed focus,
stale replies, isolated observation and opt-out. Revert the phrase,
endpoint and handoff changes together to recover D094–D096 behavior.
For separate finals after a longer pause see [D099](#d099--2026-12-22--review-speech-after-an-incomplete-notepad-command).

## D098 — 2026-12-22 — Verify short edits in the current Notepad document

**Accepted for assisted Windows A.** The trial included a named removal
and a request to duplicate a phrase. Holo Step can click or type but has
no safe way to identify and select an arbitrary substring. An untitled
Notepad tab can also acquire a dirty caption derived from its first line.
Pinning the old caption throughout insertion can interrupt a correct write.

For an initially empty untitled Notepad document, admit a dirty caption
only when it is a prefix of the input already dispatched with the same
Notepad suffix. Keep native process, window, editing handle, length and
caret checks. A title can never establish a successful insertion.
For a confirmed duplication, track an evolving dirty caption only when
the complete initial caption matches the approved single-line readback.
Require the unchanged surrounding text, suffix and a prefix of the
dispatch so far. Verify the full document independently after the edit.

With existing local commands, compound macros and control assistance
enabled, offer a narrow local edit for a single, explicit Notepad phrase.
Ask for request-bound approval before looking at the short document or
moving the caret. Read up to 512 UTF-16 units locally for this operation
only. Require a unique, case-sensitive match, exact native selection,
and an unchanged foreground. Move with ordinary checked keyboard actions
within the remaining step budget. Delete just the selected phrase or
type the user's exact phrase again immediately after its only occurrence.
Never use the clipboard, save, rewrite the document or infer a substitute
from speech or screen contents. Stop on partial progress, cancellation,
ambiguous text, a different tab or an unverifiable result. Compare the
exact final change locally. Do not publish the document, range or a digest
in events, prompts or recordings.

This costs one approval and excludes long or unsupported documents. It
avoids unverified shortcuts and broadened selection permissions. Keep
normal defaults, model protocols, safety policies, B and visual isolation
unchanged. Opt out by disabling local macros or control assistance. Older
builds ignore the new phrases. Revert the guards and local edit path
together to roll back. Test interruptions between each action, mismatched
readback, disabled permissions and a disposable Windows control fixture.

## D099 — 2026-12-22 — Review speech after an incomplete Notepad command

**Accepted for A.** An offline Mandarin replay with a 1,250 ms gap
produced two finals. The recognizer changed the initial filler in the
first one and delivered the value as a standalone phrase. In the same
fixture, gaps of 650 and 850 ms yielded one complete command. Waiting
longer for every utterance would add latency and would still permit splits.

Extend D097 to detect a missing Notepad value even if a short preamble
is unrecognized. An embedded command can cause a handoff, never permission
to type. Keep the complete-command parser anchored. Never strip unknown
words to construct a task. In the HUD, while listening, keep subsequent
speech in the same idle session for review after a missing-value handoff.
Do not concatenate finals, overwrite an existing draft, or auto-submit a
possible fragment. Stop still takes precedence. Explicit submission,
clearing the draft, a new task or restarting capture allows fresh input.

This may require one extra interaction even for a complete repeated
instruction. No model, endpoint, permission or persisted state changes.
Test split utterances, changed sessions, manual release and cancellation.
Revert the missing-value guard and review hold together to return to D097.

## D100 — 2026-12-22 — Stop on missing intent and verify the destination of bare dictation

**Accepted for A.** A local follow-up contained incomplete voice commands,
a first-step completion without any effect, and an unqualified number
entry with an unintended-looking terminal mark. A model cannot establish
success from an initial screenshot. Holo Step must abstain on a generic
Done without an acknowledged input, even if an earlier attempt failed.
A user who only needs information can still request a marker or use a
provider that answers questions.

In Windows assisted mode, review a bare dictated entry at the active
Notepad caret through the same fixed-target path as a named entry. Never
guess an application name or delete punctuation based on a transcript.
Return short incomplete commands and unspecific copy-and-paste requests
to the user before observation. Do not let a reference to unspecified
text authorize a click or clipboard access. Preserve explicit shortcuts
and complete commands. Do not reinterpret speech as a new written command
during an older question.

This can require more reviews and cannot prove speech accuracy. No
protocol, destination, default module or stored preference changes.
Test Direct, Step, stale questions, both Holo adapters and no-effect
responses. Revert these guards together to restore D097–D099 behavior.

## D101 — 2026-12-22 — Bind Windows text review to the active application

**Accepted.** A local transcript review completed, but the foreground
check failed before the first action. The old shell retained a handle from
the keyboard shortcut, restored it even for hands-free commands, ignored
the restore result and could show a hidden or minimized window.

Capture the actual external foreground window and process at task handoff.
Use that pair only for the corresponding text review. A keyboard shortcut
can use the window it left to open the HUD. A different foreground app,
a recycled window handle, a hidden or minimized target, or an unavailable
helper prevents restoration. Only the HUD may yield to a pinned target.
Never choose another app from the Z order to satisfy a review. Clear old
references on a fresh task. Keep the daemon's document, selection, stop,
takeover and dispatch checks independent. A transient missing foreground
can be observed again briefly. Positive disagreements stop immediately.

Failing closed can require the user to return to a window manually. This
is preferable to retrying input or forcing activation. Window titles
stay out of the helper result. No persistent settings, protocol or data
destination changes. Cover shell IPC and Win32 calls with isolated tests.
Rollback by disabling targeted restoration and requiring manual focus
with the daemon checks intact.

## D102 — 2026-12-22 — Keep the ten Windows tasks fixed and add an opt-in fifty-task suite

**Accepted for evaluation.** Ten tasks with one set of filenames and one
form layout cannot distinguish generalization from memorized positions.
Add forty disjoint instructions with mixed case, punctuation, numerals,
two languages, similar file stems and reordered forms with a second field.
Select fifty only with an explicit extended run or name individual cases.
Keep the original ten cases, hashes, default listing and scope of live
`--all` unchanged. Include layout and file inventory in extended case hashes.

Use the existing input budgets, complete initial and terminal readbacks,
paired keyboard and ASR ordering, and refusal to retry uncertain input.
Changing any other field, submitting a form, or altering an Explorer
fixture fails verification. Keep setup and independent state out of
inference. Scripted tests demonstrate coverage and verifier behavior only.
This adds fixture costs and exposes more ambiguous speech without changing
product defaults, permissions, protocols, or acceptance thresholds.
Rollback by selecting the ten-case suite. Do not pool runs from different
task sets or report unrun trials as model successes.

## D103 — 2026-12-22 — Review spoken append values and reject unclear edit destinations

**Accepted for A final transcripts.** A local synthetic replay of the
extended Windows tasks lost a colon in a time and changed word case in
English append instructions. A misspelled app and a merged verb also
escaped the existing document grammar. The user cannot correct an edit
that bypasses value review.

Apply the same fixed target, value review and range preparation to
unquoted English append as to insertion. Preserve explicit quotes and
retain exact case and punctuation. A reply cannot change append into
selection, replacement or another target. Reject unclear verbs and
near-miss document destinations instead of fuzzy matching them to an
application. Preserve complete typed commands and plain shortcuts.

Extra reviews count against autonomous completion. Test cancellation,
target drift, literal preservation, preparation and both transports.
There is no new setting, endpoint or protocol. Reverting the expanded
grammar restores D100, with keyboard input available throughout.

## D104 — 2026-12-22 — Preserve an unfinished form command across a second pause

**Accepted for the existing idle SenseVoice hold.** In the paired browser
run at `591c243`, one multiword field split into two finals. Two checkbox
commands lost the imperative and two more produced a repeated word ending
after a long internal silence. Automatically removing duplicates or turning
a description into an instruction could select a different target.

Keep a no-submit field prefix ending at the input verb inside the existing
one-second hold. Bind the final field label and require value review. A
passive checked-state prefix is not an imperative and cannot authorize
a click. Never join transcripts. For a disagreement confined to one
duplicated suffix of a held checkbox label, one additional local decode
may shorten a long run of digital zeros inside the waveform. A field
continuation uses this treatment on the first decode. Preserve every
nonzero sample. Only a complete new decode with the exact held
imperative, target and no-submit clause can be accepted. Otherwise
report an ambiguity. Never retry an input, change a dictated value
or decode an unrelated correction this way.

This adds bounded CPU work for a narrow rejection class and cannot fix
noisy microphone audio. The active-agent interruption path, other
recognizers, manual endpoints and non-default silence settings stay
unchanged. Verify on synthetic PCM and an independently read form.
Disable the semantic endpoint option for rollback, or revert the hold
extension. No extra network recipient or stored audio.

## D105 — 2026-12-22 — Retire every proposal after an input on one observation

**Accepted.** A compatibility Realtime response could click, type and claim completion on the image taken before the click. The other routes also allowed a trailing `done` to end the task without an updated image. An input attempt now retires the remaining plans for that observation on all transports, including completion and marker proposals. A subsequent proposal requires a fresh observation. The controller can still finish on independent local evidence.

- Preserve the wire protocols, compatibility profiles, permitted non-input plans before the attempt and Guide previews. Do not reject a valid first action solely because additional actions follow it. Dropping the tail may cost an extra inference or require a new prompt on older servers. Previously dispatched inputs must never be replayed to recover that tail.
- No stored configuration migration. Update legacy providers and fixtures to advance on fresh observations. Roll back to Guide or a one-action Step provider if a legacy service cannot resume. Keep the same target, revocation, duplicate and budget checks.

## D106 — 2026-12-22 — Recover clipped canvas edges and separate review counts

Under D093 the document detector could stop at a dark tree inside the
painting. The original Krita frames showed continuous artwork beyond the
estimated edge and a plain gutter at the true boundary. Lowering the
global color threshold also merged tool panels into the document.

Keep the original component as the anchor. Extend an edge only across
continuous, sufficiently detailed artwork ending at plain UI, with
corroboration from the perpendicular edges. Reuse this geometry in
extraction and audit, comparing pixels at the exported observation size.
An adjacent panel with the same extent can still fool this heuristic.
Preserve manual decisions, quality thresholds and pen direction.

Report exclusions of individual actions separately from their dependent
rows and sequences. Surface competing changes in a sampled interval for
inspection without inferring additional actions. Re-extract and review
affected clips before any promotion. To roll back, use the D093 detector
and the matching dataset together.

## D107 — 2026-12-22 — Recheck pointer targets before ordinary input

**Accepted.** An unattended Direct or Step click could cross a same-window repaint between observation and input. Previously only approved actions, Flash and live sessions compared pixels. Reuse the local target comparison for ordinary pointer actions on real desktops and isolated browser pages. The browser must obtain an observation newer than its current screencast cache. Include the destination of a drag. Keep screen protection, permission and foreground checks in force.

- Do not send or record the extra frame. A missing or conflicting observation retires the proposal. Reusing the old frame or treating user approval as a guarantee of identity would leave the race open. This adds capture latency and may reject animated targets. A matching patch does not prove a task succeeded.
- No protocol, permission or preference migration. Guide remains the fallback for unstable targets. Keep local target checks when switching providers.

## D108 — 2026-12-22 — Stop on uncertain input and stalled pointer progress

**Accepted.** The generic path could ask for another proposal after an executor exception, while single-entry review, local edits and Flash already stopped on uncertainty. A receipt may be lost after a key, paste, send, delete or pointer event took effect. Stop the task after any failed model input attempt. Keep pre-dispatch rejection distinct from a failed attempt, and preserve takeover and explicit stop handling.

- With local loop detection enabled, retire an unchanged repeated click and hand off after two consecutive settled pointer attempts without evidence of change. Compare the target patch as well as the full screen. A verified control transition counts as progress. One failed write is already sufficient to stop. No tap, write or key is dispatched to reach the threshold.
- A repaint can be unrelated and a tiny valid edit may be invisible. A visual change does not establish task completion. Keep explicit key sequences, review and local editing independent. Reset the observation count on correction. Keep the existing UI settle and loop guard switches. Receipt safety remains active even with both switches off. Roll back to Guide while investigating an uncertain effect and check the application before a new task.

## D109 — 2026-12-22 — Bind single selection and checkbox requests to the intended state

Extended by [D146](#d146--2026-12-23--separate-unverified-desktop-control-claims-from-completion) for unverified desktop results after input.

**Accepted.** In the 50-instruction preflight, most file commands changed beyond formatting. A successful click says nothing about which file became selected. Repeating a checkbox click may undo a correct result. Restrict recognized single-state requests to one proposed click. Reject an early completion without evidence, disallow double activation, typing and submission, and retire a request after one attempt. Never repair a filename from the benchmark, process metadata or a nearby label.

- On assisted Windows observations, require a unique enabled control of the right pattern and exact name. Verify its window and identity, skip a redundant click when the requested state is already present, then read the same control after a permitted operation. Hand off on mismatch or uncertainty. The current observation, proposed point, existing safety policy and input permissions still apply. A control check cannot prove that the rest of the document or application is correct.
- Keep the state check local and separate from overall task verification. With control assistance off, retain visual review, one-attempt limits and the existing observation permissions. Do not infer state from a screenshot change. Broad requests, multi-step tasks and generic navigation stay on their existing path. No protocol or settings migration. Use Guide or a new explicit task to recover from a mistaken restriction.

## D110 — 2026-12-22 — Scope SGLang capability detection to active sessions

**Accepted.** A sequential loopback reproduction exposed the same URL first as a vision-only normalized-coordinate model and then as a pixel-coordinate audio model. The process-wide URL cache made one probe. The second adapter incorrectly inherited both the first model's coordinates and its audio rejection. This can also affect tests when a port is reused.

- Share a successful, bounded profile only among overlapping non-clip sessions on the same configured adapter. Probe every required clip independently once per goal. Keep explicit coordinate overrides, the existing probe deadline, and the prohibition on text fallback. Failed probes leave no negative cache entry. Never retain audio, responses or prompts in a capability record.
- A new independent task can cost one extra local HTTP probe. A per-process expiry alone would still permit immediate endpoint reuse. No setting or wire migration. Pin coordinates when a model cannot advertise them. Close existing sessions after an endpoint change. Roll back to one fresh gateway process per deployment if needed.

## D111 — 2026-12-22 — Enforce single clicks by button and count

**Accepted.** A Direct and Step reproduction of “Select Copy 02.md without opening it” reached both the pointer and opt-in native executors with a `click` carrying `click_count=2`. Dispatching it could open the file. Silently substituting an accessibility action would disguise the conflicting proposal. This closes a gap in D071 and D109.

- A single click means the left button exactly once, including when both optional fields are omitted. Reject conflicting counts or buttons for a single click, a state request, a reviewed field or a named taskbar activation before confirmation. Ordinary secondary or repeated clicks keep their coordinates and cannot become a native action. Show the button and count in action descriptions. The virtual desktop must not turn a secondary click into a left click.
- No wire, permission, logging or settings change. Multi-click and context-menu commands remain representable for other tasks. These checks can reject an otherwise useful proposal. Test equivalent encodings on both A transports, with and without accessibility. To roll back, keep single-click tasks in Guide mode and disable native activation on the previous client.

## D112 — 2026-12-22 — Keep macOS checks available during Arm64 capacity limits

**Accepted.** Several independent CI runs completed Linux and Windows but lost macOS jobs before a runner was assigned. [One affected run](https://github.com/wr-web/openskydive/actions/runs/51082708126) lost four jobs. GitHub's check annotations identify hosted Arm64 capacity, not test execution. Retrying an unchanged five-job matrix has not resolved this.

- Use GitHub's [standard macOS 26 Intel runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) for ordinary branch and pull-request checks. Keep all five Python versions, the same suite, required status, read-only permissions and failure behavior. Keep the existing macOS Arm64 matrix for the reusable release check, including a manual rehearsal. No additional trigger or publishing permission.
- Intel tests cannot establish Apple Silicon behavior. Keep the architecture visible in job names and reports. Dropping jobs or treating cancellations as success would hide missing coverage. Revert the runner selection once Arm64 capacity stabilizes or the Intel image is retired. No user configuration changes.

## D113 — 2026-12-22 — Check non-Windows input permissions independently of capture

**Accepted.** Linux diagnostics reported real control with a screenshot binary and xdotool even in a Wayland session. macOS reported availability without checking screen or Accessibility grants. The macOS executor also repeated the tool's double-click command twice. Shell failures could include raw command arguments in model feedback.

- Use passive, per-use macOS screen, AX trust and event preflights. Never prompt for permission from a probe or infer a grant from tool presence. Allow only read-only observations if input is denied. Keep Wayland capture separate from X11 input. Refuse injection when the session is Wayland, mixed, absent or changes during dispatch. A future portal session needs its own explicit grant, sender and revocation tests. No fallback to XWayland. AT-SPI availability does not authorize input or control sharing.
- Map each left click count to a single [documented cliclick command](https://github.com/BlueM/cliclick/blob/master/README.md), reject unsupported middle clicks without movement and omit command strings from error details. No change to the protocol. See [Apple AX trust](https://developer.apple.com/documentation/applicationservices/1459186-axisprocesstrustedwithoptions) and [portal device selection](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.RemoteDesktop.html).
- This conservative policy may block a previously working helper in a mixed session or when a permission cannot be inspected. Validate revoked permission and empty, mixed and X11 session states with isolated tests. No credentials or permission decisions are saved. Use the virtual desktop or switch to a verified X11 session for rollback. Do not bypass an OS permission check.

## D114 — 2026-12-22 — Review a connection before importing old settings

**Accepted.** Existing saves may contain provider keys, hidden fallback endpoints, actions, control sharing consent and recorder preferences. Copying an entire file through the renderer or replaying it as a settings patch could redirect audio, grant input or expose credentials. Requiring a manual edit of the live file bypasses route validation and makes rollback harder.

- Allow a local persistent daemon to preview one active direct or gateway connection. The desktop reads the selected JSON locally and sends only the active service fields. Validate again in the daemon. Do not import secrets, environment variable names, paths, fallback models, instructions or permissions. Use keyboard input for the imported connection. Reject voice-only profiles and unsupported routes without substituting another model. Normal startup and ordinary saves retain their current behavior.
- Show both resolved destinations and any credential removal or control sharing change. Only explicit approval of that short-lived preview can replace the local configuration. Reject stale previews, concurrent changes and active tasks or voice sessions. Retain the ordinary credential binding and permission checks. No credential from one address can move to another.
- Keep the previous on-disk settings in a private sibling file, `config.before-import.json`. It can contain local secrets. Explain that another approved import replaces that backup. With no previous file, back up an empty object for the defaults. Stop the daemon and restore this file as `config.json` to roll back. Keep both out of source control. Do not upload either file. No schema migration or automatic import on upgrade.

## D115 — 2026-12-22 — Require a successful response before accepting model or speech content

**Accepted.** Disabling HTTP redirect following did not prevent the original 3xx body from entering the generation and transcription parsers. The gateway transcription proxy also relayed top-level success claims on failed responses. A speech result can start a desktop task. An error page or an intermediate redirect cannot supply it.

- Require 2xx transport success before parsing direct proposals or transcripts. Keep the existing bounded capability negotiation for rejected optional request fields. Reject malformed speech payloads and negative application acknowledgements. Never follow a redirect, resubmit audio or accept a different route to recover. Return an empty transcript with a failure status and a local explanation. Keep explicit service-unavailable signaling distinct.
- Bind Gemini inference and catalog credentials to the same [API key header](https://ai.google.dev/gemini-api/docs/api-key). Avoid recording keys in request URLs. Retain the selected provider, endpoint and model. Suppress untrusted HTTP error bodies that can echo keys, utterances or image contents.
- No new client setting, media destination or protocol version. URL-only proxies must support header authentication. Roll back to the last known compatible server or use keyboard input while correcting the endpoint. Keep existing profiles, refuse invalid acknowledgements and test with synthetic loopback responses.

## D116 — 2026-12-22 — Stop local trajectory collection when consent is withdrawn

**Accepted.** The controller used to create a recorder only at task start. Toggling recording off changed the displayed preference while the active recorder could keep saving observations and actions. The HUD could also acknowledge a toggle before a disconnected daemon received it.

- Keep local trajectory recording off by default. An explicit boolean opt-in applies from the next task boundary. Do not attach a recorder to earlier task content. Revoking through settings, HTTP or the control socket detaches the writer immediately. Complete any write already in progress, then finalize the partial record as revoked before acknowledging the change. Never reopen that task's writer. A disk error must remain visible and must not re-enable collection.
- Existing records remain local and are not deleted on revocation. Keep the existing recording destination and action schema. Reject ambiguous values on permission-bearing requests. Report the saved preference and active recording separately. A toggle cannot grant microphone access, change the model, upload examples or authorize training.
- No configuration migration. An older client can still send explicit booleans. Stop recording, finish or stop the task and verify the saved preference before switching back to a client without mid-task revocation.

## D117 — 2026-12-23 — Link redacted action evidence without changing the model contract

**Accepted.** A recorded `result.ok` can describe a dispatched click, a non-input action or a completion claim. The existing row can also describe an adjusted target without the earlier proposal. Treating it as an outcome would train on unresolved or incorrect examples. Extra captures after a stop could expose another application.

- Within an already-authorized local recording, derive a separate evidence index from the controller's existing proposals, actions, receipts, revisions and readbacks. Preserve the canonical trajectory for older readers. Keep normalized action kinds and bounded geometry, reference the corresponding local frame numbers and omit raw text, keystrokes, labels, filenames, screenshots, audio, model reasoning, identifiers and free-form errors from the index. Do not record new media. Missing or superseded observations stay unpaired.
- Distinguish dispatch attempts, acknowledgements, visual change, checked effects, model completion and the independent terminal verdict. Record corrections as revision links or edited/declined review markers. A local task ends with unknown overall verification unless a separate evaluator measures the final state. Keep that evaluator outside the decision path. A revoked trace cannot be used as a complete example. Recording consent alone grants no training or sharing rights.
- This is derived data in the same private recording directory. No gateway, actions, dataset, upload, retention or route change. Older clients can ignore the index. Disable recording or omit the derived index on rollback. Retain unresolved failures as diagnostics instead of labeling them as successes.

## D118 — 2026-12-23 — Expire incomplete gateway replays and detached media

**Accepted.** A disconnected Step session could retain its frames and adapter until another connection arrived. Late output extended retention, and the client tracked the latest event received by its background reader even when the task had not consumed it. A bounded replay ring can lose the beginning of a sequence. Replaying the suffix alone can miss a stop or an action.

- Start the existing resume window on disconnect. Release a detached session without waiting for another request. Close Continuous sessions and interrupted audio streams immediately. Keep the existing wire version and default window. While connected, reject reattachment of an unfinished audio stream.
- Resume only under the same principal and with a contiguous event history after the client's consumed cursor. Use the existing `session.expired` response for an unavailable prefix or a cursor beyond the latest event. Detach prior socket queues before replay and discard session state on a fresh connection. Never automatically restart an action or send a second request to recover an uncertain outcome.
- No settings or stored session migration. Clients that cannot handle expiration can close the connection and request a new task. On rollback, drain existing sessions first. Reconnect explicitly and check the desktop before resubmitting.

## D119 — 2026-12-23 — Withdraw gateway proposals on lost delivery

**Accepted.** The controller can wait indefinitely at a confirmation after the gateway disconnects. An overflowing queue previously evicted an arbitrary earlier event. A later action or completion could then be processed without an earlier cancellation or error.

- Retire active proposals synchronously on local detection of a lost transport, session invalidation or an overflowing event queue. Withdraw the associated question or approval, inhibit new input and request inspection of any partial outcome. Preserve an earlier stop or correction. Do not infer rollback of input already delivered to the OS.
- Keep [D118](#d118--2026-12-23--expire-incomplete-gateway-replays-and-detached-media) for an ordinary disconnect while awaiting a proposal. With no proposal under review and an intact event stream, the existing bounded reconnection may request a contiguous suffix. A failed queue has no safe cursor. Use existing gateway error codes and require a new task after checking the target. Keep Continuous non-resumable. Never send the task to an alternate model as recovery.
- No configuration migration, new wire format or permission. Prefer pausing to relying on the last buffered action. Close existing tasks before switching clients. Older deployments should keep uncertain operations under manual supervision.

## D120 — 2026-12-23 — Bound standalone gateway admission by resource

**Accepted for opt-in use.** Event backpressure and GPU sequence scheduling cannot bound the number of resident sessions. Two simultaneous adapter opens can each see a free slot. Speech recognition on the same gateway can have a different worker and memory budget.

- Allow the standalone gateway operator to set positive integer limits separately for model sessions and active speech requests. Leave both unset by default. Use the existing health counters. Reserve before awaiting an adapter or consuming speech data, including startup in the count. A disconnected but resumable session holds its place until closure or expiry. Reconnection does not take a second place. Reject new work immediately, without queuing user content or evicting a running task.
- Authenticate before capacity checks. Keep Step, task-bound Realtime and Continuous in the same model pool. Streaming recognition and file transcription share the speech pool. Return existing `rate_limited` or HTTP 429 responses before inference. No automatic provider switch or replay of rejected speech. These controls bound admission in one process. Per-user fairness, token quotas and cross-host scheduling require separate validation.
- No desktop settings or wire version change. Configure limits only after measuring the deployment. Omit the two server flags to roll back. Use the prior invocation when downgrading.

## D121 — 2026-12-23 — Stop a hung CI test after dumping its stack

**Accepted for CI.** A macOS 3.14 test job ran to its 35-minute job deadline. Later runs of the same matrix passed that cell. The existing 90-second pytest fault handler could print a stack without ending the stalled process. The original job did not yield a usable trace.

- Retain the diagnostic interval and use pytest's exit-on-timeout option in CI. Print case names as they start and include the slowest completed cases. Install a suitable pytest only in CI. Fail the affected job, preserving the remaining matrix jobs and the original failure. Avoid a blind retry or a larger job budget.
- This is a test harness watchdog. It sets no desktop performance target and does not apply to sustained inference trials or change local pytest defaults. Remove the extra pytest options and CI minimum to restore diagnostic-only behavior.

## D122 — 2026-12-23 — Verify package replacement using revisions at the same version

**Accepted for distribution tests.** Development continues at the existing package version. A version printout cannot tell whether an in-place installation loaded the new code, retained a newer module on rollback or imported from the checkout.

- Compare the committed Python sources with the pinned v0.1.0 source revision in a disposable environment. Build local wheels, install the baseline, replace it, restore the baseline and uninstall. Check installed payload bytes, CLI, public settings, protected defaults and the original synthetic user profile after each transition. Run the same sequence on Windows, Linux and macOS. Never use a personal profile, grant OS permissions or launch a real desktop.
- This tests same-version replacement and removal. It does not validate a later version's database migrations, code signing or OS permission prompts. Continue checking the Windows portable client separately. No user package, tag, default, deployment or publishing permission changes.
- If the reference must change, pin a reviewed commit and document the new comparison. To roll back the test, remove its CI steps without changing the package or publishing jobs.

## D123 — 2026-12-23 — Stop repeated read-only markers and check virtual icon requests

**Accepted.** A same-version installation check with Guide saved in the profile received forty identical circles for a write request. Each intended click became a marker. No application state changed, so the scripted planner repeated its click. A separate request for a Notes icon also selected Photos because the scripted provider treated all annotations as the photo exercise.

- With the loop guard enabled, remember successful read-only markers locally for the current revision. After grounding, withhold a repeated shape and position on the same surface, including small coordinate jitter. Compare the literal for text markers. Hand the request back without another drawing or a model completion claim. Preserve distinct targets, user corrections and the existing single-marker completion behavior. Do not grant input permission or turn an app request into a successful edit.
- The demo may resolve an explicit app icon from the available virtual layout and displayed titles. Do not guess an unknown icon or substitute the photo exercise. Keep this rule inside the mock provider. Evaluate the delivered position against independent virtual hit testing. This gives E0 evidence only.
- No action wire format, deployment, version or setting change. Roll back the repeat check independently of the mock resolver. Prefer a single explicit location query if assistance is uncertain.

## D124 — 2026-12-23 — Check Windows portable rollback with the shipped baseline

**Accepted.** [D122](#d122--2026-12-23--verify-package-replacement-using-revisions-at-the-same-version) verifies a wheel. The normal ZIP smoke test checks a fresh extraction. Neither starts the old and current bundled Python against the same saved permissions after moving between two application folders.

- In the Windows job, use the public [v0.1.0](https://github.com/wr-web/openskydive/releases/tag/v0.1.0) ZIP after checking the fixed digest from its asset record and manifest. Download only if a verified local fixture is absent. Reject a corrupt local copy. Use the new build from the same job. A second extraction of just that build would miss compatibility with the shipped interpreter, dependencies and profile reader.
- Extract to separate temporary directories. Verify installed code, permissions and retained data with a shared synthetic profile. Exercise each virtual CLI and daemon. Remove the candidate, restart the original, then remove it too. Never use a personal profile, a live desktop or an installed system Python for the probes. The additional download and startup cost is limited to the Windows job.
- This adds a CI check only. Keep versioning and publication independent, with no new release or permission. Remove the additional step to roll back. Report UI prompts, signing and shell behavior separately.

## D125 — 2026-12-23 — Keep cancellation distinct from a tier timeout

**Accepted.** A loopback substitute for the local Direct model returned empty output or raised a transport error while handling cancellation. Both cases started the next provider after the caller had cancelled. A late local response could also win the first-token timeout. All twelve cancellation and deadline cases failed on Python 3.12 before the fix.

- Keep the routing choices and configured first-content deadline. Wait on a separate read. A cancelled caller owns the decision even when the read converts cancellation into ordinary data. Drain the read and close the previous response before a new request. Never forward cancelled work. A true local timeout can still use the configured fallback in Auto or L2 before any output. L1 must stop. Restore the original coordinate metadata before switching providers.
- Continuing the local response or racing both providers would create ambiguity about the active frame, budget and data recipient. Waiting for cleanup can extend handoff latency. No new destinations or wire fields. To bypass tier fallback use one selected endpoint. Revert the scheduling change only with equivalent cancellation checks.

## D126 — 2026-12-23 — Turn compact escalation into a bounded handoff in A

**Accepted.** The compact adapter treated a local model's `<ESCALATE>` line as a parse failure. That can launch another action provider on the same image. The Step adapter already has a non-executable abstention. An unqualified question can leave the client waiting under the old task when the user wants to start over.

- Treat a leading standalone compact escalation command as the existing generic `ask` and end that response. Preserve literal mentions in labels and typed text. A Direct and A Step hand the task back for this generic abstention. Keep ordinary questions interactive. Never add the training label to a published action schema. B stays independent. This extends [D100](#d100--2026-12-22--stop-on-missing-intent-and-verify-the-destination-of-bare-dictation) to Direct.
- A caller may explicitly supply an in-process clarification planner for a single pre-input handoff. It can select a local question from fixed choices. It receives an opaque request reference, task category, step budget and observation indices. It has no text, image, audio, controls, execution channel or configuration. Validate the reply against the current session, observation, scope, permissions, interruption and deadline. Reject stale or malformed suggestions. Never use a reply to authorize an input, mark success or restart the task. No authorization is inferred from an L2, L3 or monitor configuration.
- The experiment tests whether constrained guidance improves the next independent request compared with generic handoff. Keep it unconfigured in the product until a paired evaluation demonstrates a benefit without extra input or missed stops. Disable by omitting the planner. Roll back the compact mapping only with an equivalent stop on explicit escalation. No provider, settings migration or wire version change.

## D127 — 2026-12-23 — Exercise Windows tasks on isolated native controls

**Accepted for evaluation.** The live application suite requires an authorized foreground session, and the safety tests on a private desktop cover only individual patterns. Requiring a fresh manual trial for every change leaves the intervening edits and selections unchecked. A scripted state model alone cannot reproduce RichEdit offsets or UI Automation selection lag.

- Reuse the private Win32 desktop and the public editor and file-selection tasks. Render only fixture-owned controls into memory and address their handles directly. No desktop switching, screen sampling, hooks, shell applications, clipboard, global keys or mouse injection. Abort if isolation or identity checks fail. Separate the verifier from the action path and compare stable native state with the full expected outcome. Tests must also detect wrong or repeated effects, stale targets and missing evidence.
- Use E0 for scripted checks. A model using these rendered controls is a controlled E2 experiment. The fixture is neither stock Notepad nor Explorer. Never combine it with the authorized live application denominator. Keep interventions and host audio measurement separate. A local service is optional and must be chosen explicitly. Use the same input and action checks for both visual and assisted comparisons.
- No change to user-facing routes, permissions, telemetry or acceptance thresholds. Keep the live suite available separately. Remove the fixture check to revert.

## D128 — 2026-12-23 — Verify RichEdit selections in native character positions

**Accepted for RICHEDIT50W.** In the D127 private fixture a five-unit document selected with `EM_SETSEL(0, -1)` returned an end offset of six. A three-line document returned seven units via `WM_GETTEXTLENGTH`, five at the end caret and six on full selection. Both observation arms rejected a legitimate replacement. Comparing only the serialized length also risks accepting an incomplete selection on other layouts.

- Derive the native end from the final [line index](https://learn.microsoft.com/en-us/windows/win32/controls/em-lineindex) plus its [length](https://learn.microsoft.com/en-us/windows/win32/controls/em-linelength). Check the serialized length and line count for consistency. Accept one extra terminal position only for a nonempty, complete selection from zero. Recheck adjusted samples under the same deadline. Never round an arbitrary overrun or read text to obtain a length.
- Keep the prior limits, unsupported-field rejection and exact matching for `RichEditD2DPT`, whose terminal behavior was not reproduced by this fixture. Check blank and partial ranges, selections crossing line breaks, soft wrapping, supplementary Unicode, stale observations and failed reads. Compare final text through the separate fixture reader.
- No action, data destination or permission changes. Revert to stopping on a mismatch if the control cannot corroborate its positions. Do not retry the write.

## D129 — 2026-12-23 — End execution after rejection or a safety block

**Accepted.** L0 translated a denial into a completion. Both A transports could request another proposal after the same denial, including an unrelated action. A blocked request could also lead to another model turn. This violates the M3 rejection boundary. An unchanged desktop can never prove that a refused task succeeded.

- A user rejection or hard policy block ends this task as stopped. Keep the negative action receipt and gateway feedback, release queued work and never synthesize a completion. Report the reason separately. Any preceding input still needs independent verification. Retain urgency of stop, takeover and corrections while the answer is pending.
- A deliberate request to reobserve, point, clarify or replace an instruction is distinct from a plain rejection. Keep the bounded review paths and the need for fresh evidence. Discard a question that became stale while publishing the waiting state.
- Applies to local shortcuts, Direct, Step and Continuous. The action schema and permissions are unchanged. Consumers counting completed tasks must exclude rejected tasks. Roll back the status presentation independently if needed. Do not resume an old proposal without a fresh user instruction.

## D130 — 2026-12-23 — Keep streaming connections on the selected endpoint

**Accepted.** [D115](#d115--2026-12-22--require-a-successful-response-before-accepting-model-or-speech-content) covers direct HTTP responses. The desktop's keyless local speech probe also rejects redirects. The other WebSocket clients, including probes and synthetic speech replays, could negotiate with a different endpoint. A successful response there says nothing about the configured route. The SGLang adapter also needs the same HTTP success boundary as Direct.

- Reject redirects during all outbound media and control handshakes, even within one origin. Apply this check to replays before sending synthetic data. Close transient connections on cancellation. Keep the same gateway subprotocol and the same explicit credentials. Avoid including URLs, keys or response bodies in connection failures.
- Disable HTTP redirect following for gateway health checks, SGLang generation, readiness and warmup. Require successful status before consuming results. Retain only the existing capability retries on specific 400 or 422 responses. No automatic rerouting or resubmission to an alternate host.
- Existing reverse proxies must expose the final URL directly. Update saved endpoint settings explicitly if necessary. Roll back a failing proxy configuration or use keyboard-only local operation. Do not remove consent checks or change where data is sent.

## D131 — 2026-12-23 — Require vision on the legacy DeepSeek desktop adapter

**Accepted for the existing gateway adapter.** Its cached 400 fallback could submit a desktop instruction without either image on a legacy session. It also advertised audio after counting bytes and computing RMS. The policy received no speech content. Neither condition can establish the requested desktop capability.

- Keep the adapter, profile names, frame pump, corrections and trailing usage. Negotiate optional response options on the same vision endpoint. Every attempt includes the current image. If both shapes fail, return an error. Do not cache a text-only mode. Apply [D130](#d130--2026-12-23--keep-streaming-connections-on-the-selected-endpoint) to this HTTP transport and the optional remote grounder. Neither a redirected nor an unsuccessful response may provide a proposal or point.
- Advertise no audio for this adapter and reject sessions that require audio. Remove the microphone counters from its prompts. Legacy clients may still negotiate a keyboard task without optional audio. Preserve the existing independent transcription and keyboard paths. Keep Direct Flash and continuous audiovisual sessions separate.
- Existing configurations stay readable. Configure a vision-capable endpoint and use text or explicitly selected ASR. Older clients requiring raw PCM must choose an audio-capable adapter. Revert to another explicitly selected vision route if this deployment cannot accept images. Do not recover by stripping a required input.

## D132 — 2026-12-23 — Preserve explicit control constraints in final transcripts

**Accepted.** The 50-case built HUD replay produced comma and semicolon boundaries before a no-submit clause. D109 only recognized a space or period. Recognition also joined a selection verb to the target or damaged the word preceding a Mandarin selection. These lost the control restriction before planning.

- Extend [D109](#d109--2026-12-22--bind-single-selection-and-checkbox-requests-to-the-intended-state) to single punctuation boundaries before explicit no-submit or no-open clauses. Preserve label spelling and the same one-click and readback checks. This can restrict an existing keyboard request as well. Do not normalize names, fuzzy-match filenames, or treat a passive checkbox description as a command.
- If a final transcript for A still has a constrained selection or checkbox shape but no single safe binding, stop before a model request and let the user edit the transcript. Retire ambiguous replies. Require a fresh request for compound instructions. An extra handoff is preferable to silently dropping the last clause.
- No setting, destination, permission or protocol changes. Verify negative cases on Direct and Step and the existing local and visual-only paths. To roll back the grammar extension, keep ambiguous forms on manual handoff or use explicit keyboard instructions.

## D133 — 2026-12-23 — Stop on an unbound spoken document edit

**Accepted.** In the paired [HUD preflight](EVALUATION.md#fifty-instruction-speech-preflight) the recognizer changed the editor name in a Mandarin whole-document replacement. D094 checked for a conflicting foreground Notepad but could still send the command to an unrestricted planner without that foreground evidence. An interrupted or malformed append also fell outside the literal grammar.

- A final transcript resembling an append to the current document or replacement of its entire contents must bind to the existing grammar for a single document operation. Stop before observation when the editor name, literal or command boundary is lost. Keep the original destination mismatch diagnostic when it is available. Do not infer the editor from focus or repair application names by similarity.
- Preserve ordinary requests such as finding a phrase, replacing a selection or discussing a document. Keep exact keyboard instructions, explicit quotation and existing approval checks. This intentionally sends unsupported editors to manual correction. There is no data, configuration or protocol migration.
- Exercise Direct and Step with unavailable, matching and conflicting foregrounds, unsafe continuations and explicit literals. Revert the new recognition patterns independently while keeping voice auto-submit off if coverage regresses.

## D134 — 2026-12-23 — Bind a spoken file selection to a verified point or an explicit review

See [D146](#d146--2026-12-23--separate-unverified-desktop-control-claims-from-completion) for the separate result check after approval.

**Accepted.** Replaying the synthetic 50-case HUD audio through the local decoder left 12 instructions with a single recognized selection. Only one of those names matched the reference after case folding. D109 verifies a unique target with local control evidence. A visual-only single click can still select the wrong row if the model guesses which file was intended.

- For a spoken single-item selection on a real desktop, use existing local verification when it is enabled. Deny missing, conflicting or stale controls as before. If there is no inventory, require explicit review of the transcript's name and the actual click point. A model label, a generic spoken reply, a CLI auto-approval or a stale ID cannot substitute. Keep all blocks, focus checks and pixel revalidation. A dispatch is not a verified outcome.
- Keep keyboard input, unrelated form operations and virtual test policy unchanged. The cost is an additional review for visual-only spoken selections. Do not silently enable accessibility access, normalize extensions or pick a nearby item. Use explicit text input to avoid speech ambiguity.
- Test both A routes with a misleading label, allowed and denied reviews, a changed image, takeover and an exact local match. No new setting or destination. Roll back the review UI only together with its route guard and keep uncertain selection on manual handoff.

## D135 — 2026-12-23 — Interrupt Windows actions between input events

**Accepted.** The controller invalidates stale proposals on stop and correction. After the Windows worker starts, a single proposal can still generate many events. In particular a hold slept for its full duration, scroll loops continued sending notches, and pointer interpolation could outlive a revision. Approval of the initial proposal does not authorize new events after interruption.

- Pass the active task and observation lifetime to the Windows worker. Check it before movement, clicks, wheel ticks, key presses, character input and during extended waits. Keep expensive control verification separate. Always finish a key or button release already owed. Keep surrogate pairs within a single character. Do not claim that a system call already entered can be retracted.
- Include cancellation, corrections, ownership, observation identity and the observed display size. Preserve existing focus, takeover and permission checks even if continuous physical takeover detection is disabled. A partial effect remains uncertain. Do not restart a cancelled action automatically.
- Exercise mocked Windows event sequences and long holds without injecting input. Add controller regressions for lost ownership, withdrawal, delayed dispatch and revision changes. There is no wire change or new permission. If worker checks regress, keep the affected input disabled or use Guide until the dispatcher is safe again.

## D136 — 2026-12-23 — Release owned input at handoff and task boundaries

**Accepted.** [D135](#d135--2026-12-23--interrupt-windows-actions-between-input-events) stops new events inside one action. A separate key or button down can survive its observation. The model can finish or ask a question without proposing a matching up. Waiting until runtime shutdown leaves that input active during a correction, handoff or another session.

- Keep an explicit hold within the active task. Release only runtime-tracked keys and mouse buttons on stop, correction, takeover, questions, confirmation and task exit. Preserve the overlay. Never press or resend a command during cleanup. A runtime without owned holds has nothing to do.
- On Windows, serialize cleanup with the input worker. Attempt every owed release even if another fails, keep unsuccessful releases pending and report uncertainty. Withhold further actions on a failed cleanup. Do not inject a generic release of the user's physical modifiers. Exercise interruption, partial failure, implicit Shift and repeated cleanup with fake input sinks. Test a normal matching up between observations.
- This adds no action type, permission, storage or model field. No migration. Revert the boundary hook and runtime cleanup together if needed and disable physical holds until verified.

## D137 — 2026-12-23 — Check the isolated page between browser input calls

**Accepted.** A single browser action can issue several Playwright calls. The previous loop checked origin once before typing, then could insert further characters after a navigation or correction. Timed holds slept until the end and an interrupted drag or chord could leave a button or modifier held.

- Apply [D135](#d135--2026-12-23--interrupt-windows-actions-between-input-events) and [D136](#d136--2026-12-23--release-owned-input-at-handoff-and-task-boundaries) at the browser command boundary. Check the active task, page origin and top-level navigation generation between calls, including drag waypoints, key presses and wheel movement. Keep single Playwright calls indivisible. Abort on a new document. Release only tracked holds inside the permitted origin. Do not dispatch releases to a destination outside it.
- Serialize input and cleanup without holding the lock during feedback capture. Keep failed releases pending until acknowledged or the isolated browser closes. Validate the effective shortcut with any already held modifiers so a second action cannot bypass the in-page keyboard allowlist. No DOM data goes to a planner. No action schema, origin permission or route changes.
- Exercise revoked input, same-origin navigation, outside origins, cancellation and failed releases with a fake page. Rerun the isolated form suite. Revert the browser adapter and withhold compound browser actions if the boundary cannot be enforced.

## D138 — 2026-12-23 — Scope macOS and X11 holds to the originating runtime

**Accepted.** macOS release previously issued a generic mouse up and lifted four modifiers, and X11 release lifted three buttons and all common modifiers. Neither backend knew which inputs this runtime owed. In-flight helper sequences could also continue after the user withdrew a proposal.

- Apply [D136](#d136--2026-12-23--release-owned-input-at-handoff-and-task-boundaries) to successfully pressed macOS mouse buttons and X11 keys and buttons. Keep cleanup inside the original permission and display checks. Retain unmatched releases on permission failure. A generic release without owned holds must run no input helper. macOS key holds remain unsupported. Wayland stays read-only.
- Check the task lifetime between helper invocations and inside controlled waits. Treat an already running subprocess as indivisible. Keep timed holds interruptible and keystroke-mode text independently stoppable. No new helper, permission, route, data or protocol.
- Exercise stop, task cleanup, revocation, display changes and partial release failures without host input. Revert the helper path and keep the affected platforms read-only if a release cannot be attributed.

## D139 — 2026-12-23 — Bind Windows observations to the primary display and scale

**Accepted.** Two displays can have identical dimensions but different origins, scales and identity. Comparing width and height alone allowed input based on an old primary monitor. The Windows backend also substituted 1280 by 720 when a metric was unavailable and accepted a fallback capture with different dimensions.

- Keep coordinates in physical pixels relative to the primary display. Require a per-monitor aware input and capture thread, one primary at the origin and consistent geometry. Pin a client-only snapshot of display handles, rectangles and [scale factors](https://learn.microsoft.com/en-us/windows/win32/api/shellscalingapi/nf-shellscalingapi-getscalefactorformonitor). Recheck between capture and input, after confirmation and during compound actions. A failed lookup or changed layout stops old input. Never map the virtual desktop to the primary by stretching a screenshot.
- Use [EnumDisplayMonitors](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-enumdisplaymonitors) with no device context or clip. Do not send topology, handles or scale to a model, session log or recorder. Do not change coordinate protocols, use an active secondary monitor or change settings. A fixed-DPI host that cannot establish consistent geometry may lose physical input until restarted with per-monitor awareness.
- Test two equal-size primary displays, negative origins, mixed DPI, invalid metrics and mismatched fallback frames. Check the native query without taking a screenshot. To roll back, revert display binding and withhold input when display geometry is uncertain.

## D140 — 2026-12-23 — Wait for the current daemon snapshot before enabling HUD input

**Accepted.** A Windows CI replay sometimes timed out waiting for the microphone state immediately after connection. Opening a control socket enabled the input field before the daemon had delivered settings and status. The hotkey could then use an unavailable route on launch or stale speech settings after reconnect. Increasing a test timeout would not make that first attempt safe.

- Bind readiness to the settings and status snapshot of the current control socket. Clear the previous route on disconnect. Withhold task, recording, resume and microphone starts when state is unavailable. Preserve emergency stop. Do not buffer a hotkey or start listening automatically when the route arrives.
- No new network request, audio destination, permission or persisted state. Exercise delayed snapshots on startup and reconnect with the built HUD, real control socket and synthetic audio. Verify zero capture and task submission while waiting, then explicitly start the selected input once. Roll back the readiness change only with voice disabled until the connection is current.

## D141 — 2026-12-23 — Review equivalent keyboard shortcuts consistently

**Accepted.** At `2b77633` balanced policy asked for `win+r` but accepted protocol-canonical `meta+r`, `meta+l` and `meta+q` without a question. Alternate separators and modifier order also bypassed the check. Selection-only scope did not reject `control+x`, `meta+v` or `ctrl+shift+v`.

- Compare the full set of chord tokens using the existing protocol alias maps. Apply the system shortcut policy to equivalent keys and combinations containing those keys, including key-down. Reject cut, paste, delete and system shortcuts during selection-only tasks. A conservative match may ask about an additional modifier that changes a shortcut on one platform. Listing only surface spellings risks different protection for the same key events.
- Preserve policy levels, the displayed proposal, execution spelling and wire validators. No settings migration or extra data. Check aliases, canonical wire forms, selection and ordinary navigation in local tests. Revert the comparison together with its scope checks only while system key proposals are held for review.

## D142 — 2026-12-23 — Require an explicit gesture across held inputs

**Accepted.** At `0c7c82a` both A Direct and Step on the virtual desktop allowed Alt down followed by F4 and a button down followed by a move. The second proposal alone did not describe the system shortcut or drag a native runtime could dispatch. Checking key spelling alone in [D141](#d141--2026-12-23--review-equivalent-keyboard-shortcuts-consistently) cannot cover state from an earlier observation.

- Before review and again at dispatch, compare new input against the runtime's owned holds. Accept an explicit chord that includes every held modifier. Reject a chord that omits a held modifier, any new input under a main key or button, and modified text, pointer and launch actions. Release owned input and end the request on conflict. Keep release, observation, wait and overlay actions available.
- A split drag or implicit modified click now requires a fresh request with a supported gesture. Use a single `drag` or an explicit key chord. Silently releasing before the second action could type an unrelated key. Guessing intent from a hidden combination would change the action the user reviewed.
- No wire, permission, destination or settings migration. Test stale holds, partial releases, review boundaries and cleanup with virtual, browser and native fixtures. Roll back the check only with multi-action holds disabled.

## D143 — 2026-12-23 — Pin isolated browser observations across navigation

**Accepted.** At `fe047f2` a loopback form reloaded at the same URL during inference. Its before and after screenshots were identical. Both A Direct and Step delivered the old click into the new document. [D137](#d137--2026-12-23--check-the-isolated-page-between-browser-input-calls) bound only events inside an action.

- Bind the viewport and main-frame navigation generation to the existing local observation token. Recheck before dispatch and between events. Invalidate decoded and streamed frames on navigation. Discard a snapshot that spans a navigation and require a fresh still before accepting stream frames for the new document. A late response must end the old request even when the pixels match.
- Use browser lifecycle events, without URL history, DOM data, new model input, permissions or stored state. A same-document history change may require a new request. Pixel checks still cover repaint without navigation. A renderer event already dispatched cannot be withdrawn.
- Verify same-URL reload, crossed snapshots, fresh actions and denied origin changes. Revert only with isolated browser input disabled. No protocol migration.

## D144 — 2026-12-23 — Reconcile recorded inputs with independent local checks

**Accepted.** [D117](#d117--2026-12-23--link-redacted-action-evidence-without-changing-the-model-contract) records effects separately from receipts. A terminal controller status still has no independent verification. Repeated step numbers after a correction and identical action shapes in different sessions make an ordinal or coordinate alone an unsafe join.

- Provide an offline benchmark for one explicitly authorized finished recording. Bind independent labels to that session, its end time and the complete evidence index. Require a distinct label slot for each attempted input, including cancellation. Keep unknowns, corrections, local readback disagreements and current-revision false completions visible. A human or isolated verifier must supply the labels. The tool cannot prove the independence of supplied labels.
- Read only the named local metadata, index and optional checks. Check referenced frame files for existence without opening their contents. Write no files, contact no service and print no commands, media, personal paths or session IDs. The blank local review form contains a linkable fingerprint. Keep it private. No automatic discovery, training eligibility, upload or change to product recording.
- Exercise distinct recordings, same-step corrections, partial input, absent frames, revoked or unfinished records and malformed reviews. Omit the offline command to roll back. The original recording schema and task acceptance rules stay intact.

## D145 — 2026-12-23 — Bind positive confirmation to a visible live request

**Accepted.** Extends [D090](#d090--2026-12-22--bind-spoken-document-replacement-to-explicit-approval). At `cf37e40` a nonempty JSON object with a false member evaluated to approval in both control transports. A browser task could accept a generic reply. A category supplied by a second reviewer could change whether a desktop request needed an ID. The headless watcher also supplied an ID automatically for sensitive actions.

- Require an explicit JSON boolean for approval and an exact current request ID for every positive answer on an isolated browser or real desktop. Do not synthesize consent from short replies. Preserve rejection and stop. Keep the legacy string `"false"` for rejection only. A malformed response must leave the original decision pending.
- Allow headless `--yes` on a live target only for an ordinary strict-policy prompt backed by one local strict verdict. Deny protected operations and unreviewed speech unattended. Preserve ordinary virtual demonstrations. Retain the local decision category and explanation when an optional reviewer agrees on the decision. It may still escalate to block.
- This costs hands-free coverage when a user decision is required. Current clients already send booleans and request IDs. No action, endpoint or storage changes. Test stale, missing, reordered, malformed, edited and refused answers and late navigation. To roll back safely, keep non-virtual confirmation manual with the current UI and disable unattended approval.

## D146 — 2026-12-23 — Separate unverified desktop control claims from completion

**Accepted.** Extends [D109](#d109--2026-12-22--bind-single-selection-and-checkbox-requests-to-the-intended-state) and [D134](#d134--2026-12-23--bind-a-spoken-file-selection-to-a-verified-point-or-an-explicit-review). At `214c3f1` two independent Holo Step runs on a private Windows list reported the requested selection after clicking a different row. Both the model and client said they were done. The native verifier read a mismatch. Under local assistance the pilot rejected the off-target point.

- For an explicit single named selection or checkbox on a real desktop, preserve the model's completion event for evaluation. After input, only a matching local state check can complete this request. Report uncertainty to the user and stop when that proof is missing. A user approval, a successful dispatch and a visual change are insufficient. Never issue a second click to gain confidence. The existing rejection of an early completion stays in place.
- This withholds some correct visual selections, including matched results in the independent fixture. Report them as matched but not passed. Do not feed that independent answer to the controller or enable UIA in visual-only mode. Keep browser and virtual results separate. The application benchmark still requires both terminal success and a matching final read.
- No wire, permission or storage change. Test Direct and Step, spoken approval, corrections, late claims and private controls. The existing assisted path can finish on independently read control state. Roll back with Guide or restore model-only review while retaining the one-click cap and explicit uncertainty.

## D147 — 2026-12-23 — Propose an exact foreground state locally with native activation enabled

The selection method for classic lists is amended by [D148](#d148--2026-12-23--choose-a-guarded-pointer-before-activating-classic-windows-list-items).

**Accepted, opt-in.** In the `214c3f1` private list run, Holo selected the requested row on 5 of 15 typed requests. Eight selected another row and two points fell outside the rows. Assistance rejected the mismatched point in the first ten tasks. A model point adds risk on the narrow path where the user named one state and a complete control snapshot already identifies it.

- With A Direct or Step, require both L0 and explicit Windows native activation, local assistance, input policy, takeover and focus guards. Only a single supported state request can take this shortcut. A typed command or final transcript supplies the target. Observe the foreground locally and propose its center only for one exact enabled control with a known binary state. Verify the hit, identity, safety, confirmation and post-state through the shared controller. Keep [D109](#d109--2026-12-22--bind-single-selection-and-checkbox-requests-to-the-intended-state) and [D146](#d146--2026-12-23--separate-unverified-desktop-control-claims-from-completion).
- Do not open a model turn, share control text or correct a name. Missing, ambiguous, stale or revoked targets stop. Do not switch to a physical click or a model after a rejected or uncertain operation. A matching state needs no input. Corrections cannot re-arm this proposal. Keep Guide, B, visual-only mode, other requests and whole audio clips on their existing paths.
- This can miss a visible but inaccessible row. It avoids choosing the nearest label or moving a rejected point. No new setting, endpoint, wire field or default grant. Disable native activation or L0 to restore model proposals. Test both A transports, absent matches, denial, revocation at dispatch, already-matched states and real private Windows controls before relying on it.

## D148 — 2026-12-23 — Choose a guarded pointer before activating classic Windows list items

**Accepted.** Amends the list-item dispatch rule in [D147](#d147--2026-12-23--propose-an-exact-foreground-state-locally-with-native-activation-enabled). On this private Windows desktop, classic ListBox items supplied SelectionItem with an empty framework ID. Each of nine Select calls across normal, message-pumped and MTA checks returned control to the caller after its 1 s limit, then changed the row 4.03–4.11 s after launch. The provider call was already in progress. A longer timeout or a second dispatch cannot cancel it.

- Treat a Win32 or unidentified list item as pointer-only when building the local observation. Preserve its identity, pattern and state for exact hit tests and readback. Choose the guarded single click before dispatch, even if the user allows native activation. Deny any attempt to call the unsupported native pattern. Never substitute a second method after a native call, denial or timeout.
- The opt-in state shortcut still requires the native activation setting. Recheck both grants, the same control and window, and takeover before dispatch. Show the exception in settings. The pointer can move and trigger hover. Stop if it changes the target. No new data, setting or permission. Other supported native patterns retain their checks.
- Reproduce on private controls, independently check the selected index, unchanged rows, and an already-selected second request. Test revocation and unsupported native attempts. Disable L0 or use Guide for rollback. Do not re-enable this provider's Select without bounded cancellation and evidence that it cannot take effect late.

## D149 — 2026-12-23 — Reject conflicting Holo row labels and read selected text without the goal

**Accepted.** At `214c3f1` Holo Step claimed success on eight wrongly selected rows. Replaying the fixed frames showed one proposed name with a different script and stem. A separate single-image question that omitted the requested value transcribed the selected row on 19 of 19 synthetic highlighted states. This small E1 result motivates a stricter proposal check. It cannot certify the final state.

- On Step for one explicit selection, reject a conflicting click label before localization. Use the same name comparison as the local state request. Following input, only one acknowledged matching left click is eligible for visual review. Ask for the highlighted item's text without the reference, history, hints, preferences or coordinates. Require exact agreement to emit a model completion. Missing, ambiguous and inconsistent results abstain. Never repeat the click or feed a transcribed value into input.
- A generic yes/no question with the desired filename risks echoing the goal. This change can withhold good proposals, especially when the extension is hidden. Keep [D146](#d146--2026-12-23--separate-unverified-desktop-control-claims-from-completion), the user approval, foreground and local state checks independent. No new service, permission, callback, protocol or extra model call. Keep B and other tasks separate.
- Test conflicting names, multiple and failed receipts, changed input, blind review and both loopback engines. Restore generic abstention after selection to roll back. Do not authorize an unverified desktop completion.

## D150 — 2026-12-23 — Enlarge small Holo Step frames for named row localization

**Accepted for the local Step adapter.** On the same 15 fixed, 768×416 Windows list images at `214c3f1`, the Holo point request hit the intended row on 5 original frames and 14 each at 1.5×, 2× and 2.5×. Median request times were 243, 357, 482 and 663 ms in that order. This E1 diagnostic used the target from the instruction. It did not measure the controller or include the initial label decision. The 1× request may have benefited from an earlier identical image.

- After an exact label agreement under [D149](#d149--2026-12-23--reject-conflicting-holo-row-labels-and-read-selected-text-without-the-goal), scale the full frame by 1.5 for the first Holo Step selection point only. Limit the source to at most 1024 pixels on either edge and 524,288 pixels in total. Skip degenerate inputs and keep full frame geometry. Do not synthesize hidden detail or infer a point from the reference. Preserve the original snapshot for state review, cancellation and dispatch. Retain the same normalized coordinate system and loopback model.
- Keep other operations, later reviews, larger images, B and client routing unchanged. The larger image may miss a prefix cache hit. The other scales cost more without increasing this sample's hit count. No new data destination, setting, action field or permission.
- Recheck the source bounds, stale frames during scaling, first proposal, effects and wrong inputs separately. Repeat the paired controller trials with the same fixtures. Roll back just the adapter's enlargement if the improvement fails to reproduce or other tasks regress.

## D151 — 2026-12-23 — Propose one pinned Notepad insertion with local macros

The exclusion of append and whole-document replacement is superseded
by [D164](#d164--2026-12-23--verify-two-local-notepad-steps-with-a-fresh-observation).

**Accepted for opt-in A shortcuts.** The private Windows comparison at `214c3f1` withheld eight keyboard insertions in an empty RichEdit surface. A blank surface alone is poor evidence about the application. A client with local assistance already has independent foreground, native caret and accessible text checks. No change to the default route.

- Extend [D147](#d147--2026-12-23--propose-an-exact-foreground-state-locally-with-native-activation-enabled) to a separate proposal under the existing local editor macro grant. Require local shortcuts, macros, control assistance, focus and takeover checks. Only a single explicit current Notepad insertion or the exact value of a completed spoken text review qualifies. A text review never approves execution. No launch, append, selection replacement, implicit voice approval, clip, visual-only mode, Guide or continuous session.
- Use one local observation and the shared dispatcher. Require both native and accessible focus evidence before typing. Keep the original caret and target pin through review, recheck before dispatch and check permissions during input. Verify the range and exact insertion after input. Never send a frame to a model as a recovery path, submit, save or retry an uncertain write. Surface a handoff instead.
- A separate planner would still need the same local checks. Relying on a model to infer the app adds latency and can decline an identifiable target. This option requires an accessible editor and may reject a valid request. No new settings or migration. Disable editor macros to restore model proposals, or revert this extension with its disclosure and tests.

## D152 — 2026-12-23 — Detect silent macOS test workers outside pytest

**Accepted for hosted macOS testing.** The 3.13 job for `cbb6503` remained in the test step through the 35-minute job deadline and returned no log file. The per-case [D121](#d121--2026-12-23--stop-a-hung-ci-test-after-dumping-its-stack) timeout cannot cover every stall in collection or interpreter shutdown. This observation does not identify the stalled code or rule out runner loss.

- Keep the existing 90-second case deadline. Run the same macOS suite in a dedicated process group with unbuffered output and a separate observer. After four minutes without output, request a Python stack, end that group and fail. Keep logs in the normal CI stream only. Include tests for shutdown, exit status and termination. The observer cannot recover a lost host.
- Preserve all test cells and the job budget. A blanket retry would hide an intermittent failure. A long test which is silent outside pytest's own deadline will also fail. Restore direct invocation on macOS to roll back. No runtime or release behavior changes.

## D153 — 2026-12-23 — Withhold unbound spoken edits and selections across script variants

**Accepted for final A transcripts.** On the same 15 generated filename clips, an offline faster-whisper base preflight returned four Mandarin selection verbs as `選重`. Both cached recognizers also produced whole-document changes in Traditional Chinese with damaged application names. Some of these requests reached the unrestricted command path. This extends [D133](#d133--2026-12-23--stop-on-an-unbound-spoken-document-edit) and the constrained selection check.

- Detect the additional command shapes only to stop before observation. Never guess the target, repair a filename, translate a literal, convert a control label into a command or grant a new input. Keep recognized single edits, keyboard scope and the exact control comparison unchanged. A correct instruction can still contain any script in its value.
- Withhold ambiguous spoken selection and no-submit prefixes, explicit whole-document changes and unbound Traditional Chinese entry commands. Keep the original available for manual correction. A fresh utterance immediately after one of these errors requires review in the listening HUD.
- Manual correction costs a turn. Sending the transcript unbounded or transliterating it into an executable request risks changing the destination or operation. Revert the detection-only patterns and review change together if necessary. No data or settings migration.

## D154 — 2026-12-23 — Offer a draft on pre-input spoken target abstention

**Accepted for A.** In the [assisted Step sample](EVALUATION.md#local-shortcuts-against-assisted-step) eleven filename transcripts resulted in an abstention before input. Only a locally rejected target already had a path back to the original words. Extend that path to a Step or Direct abstention for a single explicit spoken control, with the same voice review and approval rules.

- Only a current, unrevised transcript before any attempted input can offer the draft. Preserve the whole user instruction and original source on click. Hold a following final for review. A model suggestion, visible name or later result cannot replace the request. A human must submit any edited draft as a new turn.
- The daemon may include a display-only `edit_range` in its existing `error` event when `cause` is `spoken_target`. It is a pair of zero-based Unicode code point offsets into the original task, end exclusive. Supply it only for one unambiguous occurrence. It never crosses the model or gateway action protocol, grants no authority and contains no extra names. Older renderers ignore the optional range. New renderers accept a missing or invalid range and show the full editable task.
- Asking for a complete new utterance repeats recognition errors. Guessing from nearby filenames can select a different item. Revert the display hint and retry affordance together to restore the earlier manual re-entry path. No persisted setting, action or protocol version changes.

## D155 — 2026-12-23 — Measure file transcription after HUD endpoint detection

The initial file boundary measured here changed in [D157](#d157--2026-12-23--preserve-a-mid-command-pause-on-a-file-transcription).
The draft-only preflight remains unchanged. [D159](#d159--2026-12-23--exercise-an-unchanged-hud-draft-on-isolated-fixtures)
introduces a separate isolated submission test.
The signal and draft checks are unchanged.

**Accepted for the opt-in speech preflight only.** The same 50 generated clips end in at least 665 ms of digital silence. The HUD emits a file after 550 ms of detected silence, so the uploaded file can end before the source. A raw WAV comparison misses this boundary.

- Combine `--hud` and `--asr-mode whisper` only with an explicitly selected loopback HTTP(S) recognizer, synthetic callbacks, a virtual runtime and unsent drafts. Observe the real renderer upload at the daemon. Require one valid mono 16 kHz PCM16 WAV, an unchanged signal, one successful nonempty final and the same text in the draft. Any task submission aborts the run.
- Report byte equality of the complete payload separately from signal equality. For signal equality ignore only whole zero-valued samples at the two ends. A changed or missing nonzero sample, a changed internal pause, silence only or a second upload fails. Keep the exact text gate and existing streaming criteria. Report response time relative to the last callback separately from processing a complete file.
- This measures capture, endpoint detection and draft delivery. It cannot establish physical microphone latency or safe execution. No provider default, credentials, file storage or model protocol changes. Omit `--hud` to return to the raw comparison.

## D156 — 2026-12-23 — Hold superseding file transcripts and incomplete form constraints

**Accepted for A.** A loopback HUD pilot at `2384dfe` emitted two uploads for a single form instruction. When another utterance begins during a file request, the older reply is already discarded. The newer part can still reach automatic submission on its own, without the original restriction. A fast first reply can also contain only the no-submit clause.

- Keep the latest valid transcript editable when that utterance began during a previous upload. Do not automatically submit it as a task or answer. Preserve local onset cancellation, immediate stop handling, session identity, explicit submission and draft protection. Do not concatenate final messages or replay the earlier reply.
- Treat a standalone spoken no-submit clause as a fragment, and withhold a damaged field command following such a constraint. A precise single field can still go through ordinary review. Keep keyboard input and B unchanged. No new data recipient or permission.
- A rapid separate instruction may cost a review. Guessing the boundary could drop a restriction or join two operations. Revert the pending-upload review mark and the form guard to restore the previous behavior. No migration.

## D157 — 2026-12-23 — Preserve a mid-command pause on A file transcription

**Accepted for A transcription from recorded WAVs.** At `2384dfe`, one local base-model run through the built HUD split all 17 synthetic two-clause form commands into two uploads. All other 33 instructions arrived once. An offline capture sweep on the same 50 hashes with 48 kHz callbacks showed 17 splits at 550–800 ms, 16 at 850 ms and none at 900–1100 ms. Varying pre-roll from 350 to 750 ms did not recover the split commands.

- Use 900 ms instead of 550 ms of silence for A file transcription. Preserve 350 ms of pre-roll, the minimum onset, recording limit, explicit stop, microphone choice and recipient. Streaming ASR, native sessions and model audio clips retain their own boundaries. This supplements the [streaming form hold](#d095--2026-12-22--hold-a-possible-form-constraint-before-an-idle-endpoint) and [D156](#d156--2026-12-23--hold-superseding-file-transcripts-and-incomplete-form-constraints).
- After the old boundary, renewed activity makes the whole recording review-only. Sustain the existing local onset check so a new task can still be interrupted. Never splice issued files, reconstruct missing words or infer permission to submit a form. A new recording during a pending upload also remains review-only.
- A silence-terminated instruction costs up to about 350 ms more plus block rounding. An intentional second command can share the draft. A file recognizer has no partial text for semantic endpointing. Explicit stop still exports immediately. Revert the file threshold to 550 ms to remove this hold without changing recognition settings or authorization.

## D158 — 2026-12-23 — Withhold a damaged document operation before planning

**Evidence.** Two synthetic file replays lost parts of otherwise specific
edits. One final started with an English noun phrase and ended with an
active Notepad destination. Another retained a whole-document replacement
and damaged a character in the Chinese word for document. Both bypassed
the speech parser. Checking foreground applications alone cannot establish
the intended edit.

**Decision.** Treat a bounded indefinite phrase directed to the current
Notepad document and a one-character variation after 文 in an explicit
current-document change as detection signals only. Return the original
final for correction. Only the existing exact grammar can authorize an
edit for review. Do not infer a missing verb, app or value. Keep navigation,
questions, literal text and typed commands out of the new speech checks.

**Trade-offs and alternatives.** An unusual dictated noun phrase can now
require an extra interaction. Guessing a likely verb or learning corrections
from test phrases could write the wrong content. Sending every damaged
phrase to a planner would let a proposal decide the missing intent.

**Migration and rollback.** No saved state or protocol changes. Use a
complete instruction or keyboard input. Reverting the two recognition
patterns restores D133 and D153 without changing how valid edits run.

## D159 — 2026-12-23 — Exercise an unchanged HUD draft on isolated fixtures

**Evidence.** At `ecb6924` both local file recognizers delivered 50
unsplit drafts. Neither produced an exact dictated value. The isolated
controller evaluation at `6552bf7` bypasses rendering and capture. Neither
test can tell whether a submitted draft retains voice safeguards, reaches
the right controller and leaves the expected application state.

**Decision.** Combine `--isolated` and `--hud` only for private Windows
controls or headless form fixtures. Use the built renderer and daemon
with a synthetic audio source, explicit loopback endpoints, automatic
submission disabled and no persistent store. Withhold missing, split,
altered or unflushed drafts. Submit a single unchanged draft as speech
through the normal input box. For the typed pair use the same control.
Never approve a review. Preserve the existing input envelope, independent
verifier and failure criteria. Measure post-submit effects separately
from delivery to the draft. Exclude mixed delivery paths from comparisons.

**Alternatives and trade-offs.** Injecting the final at the controller
misses client routing. Automatic submission could send the first half of
a split command. A separate browser per task costs time but prevents
state leakage. This does not measure hands-free completion or physical
microphone, keyboard, focus transfer or takeover.

**Migration and rollback.** No changes to settings, policies, live runs
or the draft-only preflight in [D155](#d155--2026-12-23--measure-file-transcription-after-hud-endpoint-detection).
Omit `--hud` for the existing controller-only run. Omit `--isolated` and use
`--check-speech` to forbid submission.

## D160 — 2026-12-23 — Verify named controls on an isolated browser by explicit opt-in

**Evidence.** A keyboard trial at `6552bf7` correctly entered a value
containing two spaces. The model abstained on the next view. The fixture
verifier could read the value, but its reference state is not available
to the client. An image cannot reliably distinguish spacing, a duplicate
control or a text field that silently lost focus.

**Decision.** Add per-launch `--browser-form-checks` for A on the isolated
`--browser` target. Allow the same explicit option in isolated form trials.
Keep the existing pixel check, task scope, approval and stop policy. For
an exact named checkbox or plain text entry, inspect only the current
top document in an isolated script world. Require one visible labelled
input and a stable document and control identity. A requested click must
land on that control or its simple label. Recheck at dispatch. Only an
empty, focused plain text input can receive the single exact insertion.
Read the resulting checked state or exact text locally before declaring
success. Stop on missing evidence, disagreement or changed focus. Never
use page data as a proposal, permission, replacement text or training
label. No reference task answer enters these checks.

**Trade-offs and alternatives.** Unsupported layouts, nested frames,
custom controls and populated fields may need a handoff. This adds local
access to the associated label, geometry, focus and field state. A DOM
match does not establish submission or a business outcome. Reusing the
benchmark reader would contaminate the evaluation. Relaxing completion
criteria or sending field contents to a model would weaken user control.

**Migration and rollback.** No default, persistent setting, action schema
or provider changes. Reject combinations with vision-only or continuous
operation. Omit the option to restore screenshot-only browser handling.
Measure the two paths separately using the same prompts and a separate
terminal-state reader.

## D161 — 2026-12-23 — Bind early speech corrections to their original request

[D167](#d167--2026-12-23--let-users-name-notepad-in-a-rejected-speech-draft)
adds an explicit draft-only editor choice alongside manual editing.

**Evidence.** In the private 50-instruction runs several Chinese requests
named a different editor after transcription. The HUD could offer the
current task in response to an old dictation error. Unlike the
[D154 selection handoff](#d154--2026-12-23--offer-a-draft-on-pre-input-spoken-target-abstention),
that fallback had no session or revision check.

**Decision.** The controller may mark a pre-observation A voice error
as editable only for the current original transcript. For a rejected
named editor, it may include the bounds of that name in code points.
The HUD rechecks session, revision and task at display and click. Restore
only the original command, keep voice provenance and wait for a separate
submission. Preserve the hold on a subsequent speech fragment. A user
can correct a name manually. No target is inferred from the application,
control labels or evaluation fixtures.

**Trade-offs and alternatives.** This does not recover an exact value or
fix recognition. Guessing the destination or resubmitting would give a
stale or incorrect instruction authority over a document. An unmarked
error may require starting a fresh command. No new permissions, protocol
actions or media destinations.

**Migration and rollback.** Pair the updated HUD with its daemon.
An older daemon still displays its errors. Unmarked failures must not
offer a draft. Disable editable hints to return to fresh manual entry
without changing input guards.

## D162 — 2026-12-23 — Rearm local interruption at a streaming speech boundary

**Evidence.** The built A HUD at 9c4cc85 received the end and final
for the first utterance after ten quiet WebAudio blocks (427 ms at
48 kHz). A review opened. Three new voiced blocks did not interrupt it.
The local energy gate was still waiting for 550 ms of silence. Server
VAD can end earlier and the next server event need not arrive promptly.

**Decision.** A streaming ASR endpoint with an active utterance can
rearm the local onset detector. A matching final without a separate
endpoint can do the same. Neither event can interrupt on its own.
Preserve the 120 ms onset requirement, ordered transcript ownership,
PCM clock, input protections, correction review and cancellation. Never
reset a fresh partial onset merely because a delayed final arrived.

**Trade-offs.** A short pause followed by more sound can now cancel a
task earlier. Preserving the preceding task until a second network
notification risks acting on stale instructions. Lowering the energy
threshold or changing the silence timeout would affect unrelated input.

**Migration and rollback.** No saved setting or service change. This
does not change B, file transcription or native audio. Remove the
endpoint notification to use the silence-only reset. Keep keyboard
entry available when interruption timing is uncertain.

## D163 — 2026-12-23 — Detect quieter interruptions without opening a recording

The waveform checks in [D172](#d172--2026-12-23--check-waveform-shape-for-quiet-cancellation) refine this local detector.

**Evidence.** At 4b571a3 each A route missed 19 of 48 synthetic
interjections in the [onset baseline](../benchmarks/2026-12-23-onset-base.json).
Neither detected any of the 16 phrases attenuated by 20 dB. Cancellation
after detection was fast, but the normal capture threshold prevented
any local interruption on those attempts.

**Decision.** Add a second local detector for the current running or
confirmation session in the A HUD. Require a recent background estimate,
sustained above-background energy for at least the existing onset
duration and a change in level. Count only samples in that session.
A hit may interrupt that task once and hold a later final for review.
It must not create an upload, forward extra audio, start an idle
command or accept a confirmation. Preserve the normal thresholds for
capture and transcription, stop controls, waiting questions and B.

**Alternatives and trade-offs.** Reducing the regular threshold could
upload more room noise or trigger unintended commands. Waiting for a
recognizer introduces endpoint and network delays. This detector can
still mistake other sounds for an interruption or miss a quiet voice.
Measure both errors separately, including synthetic background changes.
Use the same inputs before and after. Real microphone performance is
unknown.

**Migration and rollback.** No saved settings, service, model, action
or destination changes. Remove the additional detector from the two A
capture paths to keep ordinary onset detection and endpoint rearming.

## D164 — 2026-12-23 — Verify two local Notepad steps with a fresh observation

**Evidence.** In the [built HUD runs](EVALUATION.md#holo-and-independent-speech-through-the-built-hud)
eight typed insertions used L0. Five appends and five whole-document
replacements still required model proposals for a deterministic key
and text sequence. None of the spoken document requests completed
without help. A corrected literal still needs a verified path through
the selected application.

**Decision.** Extend [D151](#d151--2026-12-23--propose-one-pinned-notepad-insertion-with-local-macros)
under the same opt-in A editor macro, shortcut, focus, takeover and
local assistance settings. For an explicit typed request or an edited
or accepted spoken draft, A can propose Ctrl+End for append or Ctrl+A
for whole-document replacement. Keep the separate explicit voice
replacement approval from D090 before any selection. Reserve two steps,
require an initial caret, pin window, caption, editor, accessible identity
and native range. Require a verified preparation, fresh observation and
matching range before proposing the exact text once. Recheck grants
during dispatch. Verify native range and exact text afterward.
Stop on any uncertainty. No automatic retry or model fallback.

**Trade-offs.** A canceled write can leave a moved caret or selection.
Do not undo it blindly. A range and an inserted span do not verify an
entire document's previous contents. Preserve independent readback in
the fixture. Model-generated keystrokes would require the same checks.
Reading all document text to infer an operation would expand access.

**Migration and rollback.** No new permission, persisted setting, data
destination or action type. Keep blocked operations blocked and other
typed edits under the existing policy. An unreviewed final transcript
cannot select this shortcut. Disable local editor macros to restore
model proposals or revert the extension with its disclosure.

## D165 — 2026-12-23 — Separate private editor startup from focus verification

**Evidence.** At `fadc360` one of 485 Windows integration checks stopped
at the first RichEdit query after 1200.8 ms. The worker had initialized
COM in 196 ms without touching the control. A local diagnostic across
16 fresh processes found a median 20.1 ms for that first query and
4.6 ms for the next. The hosted delay did not reproduce locally.

**Decision.** During the existing five-second setup for assisted
private editors, also bind the fixture's own UIA provider and require
its text pattern. Discard the node. Read no text, selection or target
answer. Report the time spent on this setup separately. The controller
must still read and verify focus under the normal deadlines. A missing
provider fails setup. A timed-out read fails the trial. Do not extend
dispatch deadlines or retry failed operations. Preserve cold-provider
and timeout coverage independently.

**Migration and rollback.** Only the assisted isolated RichEdit fixture
changes. Compare timings within a single setup profile. Older reports
have no provider setup duration. There is no new input permission,
application read, live route or change to success criteria. Revert this
fixture change to bind the provider on first observation.

## D166 — 2026-12-23 — Require a distinct gesture for spoken replacement in the HUD

**Evidence.** [D090](#d090--2026-12-22--bind-spoken-document-replacement-to-explicit-approval)
requires a second, request-bound decision before selection. In the
built HUD the generic approval button can occupy the same DOM position
after text review. Generic Y handling accepts an unrelated keystroke
when the document body has focus. A request ID alone cannot distinguish
a second intentional approval from repeated input at the same location.

**Decision.** Give each confirmation a new DOM identity. Show the
whole-document effect and the exact reviewed value with preserved
spaces. For `voice_replace` accept a single click on the new button,
native keyboard activation of the focused button, or a fresh Y with
focus on a decision button. Ignore repeated clicks and unscoped Y.
Never carry an approval or selection over from text review. N and Stop
remain available. Recheck the target in the controller.

**Alternatives and rollback.** A timer delays deliberate approvals
and still cannot establish intent. Do not disable accessible keyboard
activation. The server, CLI and web console keep their existing
authorization policy. No new permission, field or data destination.
Revert the HUD-specific handling and disclosure together to restore
the old gestures without removing D090.

## D167 — 2026-12-23 — Let users name Notepad in a rejected speech draft

**Evidence.** Both arms of the 18-task HUD editor replay at
`2e0d527` rejected six unedited transcripts at the destination.
[D161](#d161--2026-12-23--bind-early-speech-corrections-to-their-original-request)
already selects a unique rejected editor name. Correcting that name can
require changing input methods in a one-line voice draft.

**Decision.** Keep manual editing and offer a separate, explicitly
labeled Notepad draft button on an original, rejected A request. Require
assisted mode, a foreground Notepad role verified by the existing
destination check, one unambiguous editor span, and a strict reparse that
would still require text review. Send a fixed display hint and the
existing offsets. Never send a replacement string from the model or the
window. On click, replace only that span in the local draft, select it,
and preserve voice provenance. Require a separate submission, fresh
destination check, text review and any other required approval. No input,
new observation or submission on the draft click.

**Alternatives and rollback.** Automatic phonetic matching could
silently redirect a command meant for another application. A suggestion
can also be wrong, so the old command remains editable and manual
correction is always available. No new destination, permission or action
type. Older clients ignore the hint. Remove the extra button and its
producer to restore D161 alone.

## D168 — 2026-12-23 — Budget one bounded state read after a Windows click

**Evidence.** In 540 private list trials, two successful single clicks
had independent selection evidence but no controller verdict. One
reported a worker timeout after 138.2 ms against a requested 150 ms
budget. The other lacked a timer breakdown. Neither produced a second
click. The local machine also ran recognition and isolated checks.

**Decision.** Allow up to 350 ms for the existing read-only UIA
transition check, matching the text readback budget. Keep four samples
at most, the same short wait intervals and the exact same target and
window checks. Validate the result again on return. Any conflicting,
missing, expired or superseded evidence leaves the result unknown.
Takeover and interrupted tasks cannot use the result.

**Trade-off and rollback.** A blocked provider can delay a verdict by
another 200 ms. Do not extend the deadline for authorizing or dispatching
a click. Do not infer success from a receipt, a frame change or the
independent fixture state. No permission or destination changes. Restore
the 150 ms post-click read budget to roll back.

## D169 — 2026-12-23 — Suppress constant audio before local Whisper inference

**Evidence.** A seven-second, 16 kHz PCM16 clip of digital silence
produced nonempty Chinese text with faster-whisper base on CPU int8
in a local file test. A second prompt also produced words. The test
opened no application and submitted no command. The existing segment
probability filter alone cannot rule out such output.

**Decision.** For the local file recognizer only, inspect the decoded
16 kHz mono signal before loading or running the policy-independent
Whisper model. Return the existing successful empty transcript on a
constant signal, including DC, silence and cancelled stereo channels.
Missing samples and invalid decodes are failures. Retain full-clip VAD
on the codec fallback. Preserve even very quiet changing signals at
this check. Never synthesize text on failure.

**Alternatives and rollback.** A new volume threshold could remove
quiet speech. An exact constant check cannot identify other noise or
rule out hallucinations. Other recognizers, external destinations,
streaming and approval rules are unchanged. Reverting this check
restores the prior inference behavior. Keep automatic voice submission
off while investigating any regression.

## D170 — 2026-12-23 — Decode local files within a PCM sample budget

**Evidence.** A 7 s unsigned 8-bit WAV failed before inference on
Windows with faster-whisper 1.2.1 and PyAV 19.1.0. The dependency's
decoder supplied an unsupported keyword to `av.open`. Both packages
satisfy the declared dependency range. The gateway already limits
file uploads to 15 MiB, but resampling low-rate PCM and decoding
compressed data could exceed that size by a large factor.

**Decision.** Keep the PCM16 path. For other local Whisper files use
the same PyAV dependency directly, convert to mono PCM16 at 16 kHz
and flush the resampler. Consume in-memory data only. Never retry a
failed decode through another service. Limit each gateway local file
decode to the sample count of a 15 MiB 16 kHz mono PCM16 upload,
including resampled PCM for the other local file recognizers. Reject
oversized output before transcription. Never return a partial command.
This does not change live streaming, remote files or action policy.

**Alternatives and rollback.** Pinning an older PyAV would change
other installed packages and leave existing installations broken.
Keeping only PCM16 would lose supported formats. Local files above
491.52 s now need separate, complete shorter utterances. No settings
migration is required. Check PCM, codec and HTTP failures with
synthetic audio, without downloading weights. For rollback use short
PCM16 clips on the previous build with a compatible codec stack.

## D171 — 2026-12-23 — Scope local Mandarin vocabulary to sustained speech

**Evidence.** On fixed SAPI commands outside the 50-task Windows
suite, explicit Mandarin with the previous local file prompt bound
none of 12 edits to the right operation and editor with base or small.
In a CPU int8 pilot, general application vocabulary recovered six and
nine bindings respectively. Four and five literal values also matched.
Applying it to every utterance changed a correct "停" to English on
small and "不对" to an unrelated noun on base. The longest detected
speech interval in eight interjections was at most 0.80 s even with
endpoint padding. Each editor command had an interval of at least
1.60 s. This is one synthetic speaker.

**Decision.** For local faster-whisper, use general desktop vocabulary
only on explicit Mandarin PCM16 commands of at most 15 s with at least
one continuous 1.5 s speech interval. Estimate that interval using
the bundled detector without padding, independently of decoding.
Never trim the clip, concatenate fragments, change recognizers or
rewrite the resulting text. If the detector is missing or uncertain,
retain the earlier prompt. Keep auto-detection, other languages, codec
inputs, streaming, hosted ASR, recognition thresholds, command scope
and all reviews unchanged. Never derive prompts from tasks, active
applications, documents or filenames.

**Alternatives and rollback.** File length includes pauses and leading
silence. A second recognition pass would increase latency and need
a rule for conflicting transcripts. The new vocabulary can bias
names and adds a local detector pass. Compare per-clip hashes, short
interjections, alternate destinations, nonspeech and exact values
with the [offline replay](EVALUATION.md#offline-mandarin-command-and-interruption-check).
Remove the explicit language hint to use automatic language detection
or revert the prompt selection to restore the previous Mandarin
behavior. No configuration migration is needed.

## D172 — 2026-12-23 — Check waveform shape for quiet cancellation

**Evidence.** The [offset replay](../benchmarks/2026-12-23-onset-offsets-before.json)
at `80d3683` missed 18 of 80 quiet interjections and cancelled on
9 of 24 background sounds on each A route. Moving a steady sound
across block boundaries was enough to create the required level
change. A lower energy floor alone produced more false detections
in offline analysis. A 16 kHz callback also spans longer than the
120 ms minimum, leaving only one level to compare.

**Decision.** Amend [D163](#d163--2026-12-23--detect-quieter-interruptions-without-opening-a-recording)
only for local cancellation of an active A request. Preserve at least
120 ms of activity, 10 dB over recent background and a 3 dB level
change. Require multiple blocks with a peak-to-RMS ratio consistent
with varying sound. For levels below the previous floor, down to
−60 dBFS, also require a periodic component and variation in the
ratio of sample differences to signal level. Use shorter analysis
windows when the audio callback is longer than 60 ms. Keep only
summary statistics between callbacks. Do not send more audio,
start an idle task, accept a confirmation or change regular speech
onset, recording, B or the executor.

**Alternatives, checks and rollback.** A second recognition service
would introduce latency, another recipient and a new dependency.
This heuristic can miss unvoiced speech or respond to music.
Replay the same voices at all gains and offsets, include non-speech
and verify that prior detections, session ownership and review
safety hold. The samples helped choose the heuristic. Keep real
device validation separate. Revert the quiet detector to D163
without changing settings, destinations or permissions.

## D173 — 2026-12-23 — Compare decoded observations across training and evaluation

**Evidence.** The single steps in the repository's synthetic UI and
VideoCUA examples share nine screenshot files between the train and
evaluation splits. Of 206 training steps, 13 matched the 66 evaluation
steps by file bytes. After the desktop importer saved the same decoded
observations as PNG, both the mixer and the standalone audit missed all
13. Task texts and identifiers did not overlap in this comparison. A
separate test kept a held-out task ID and changed both image and instruction.
Generating a new desktop ID hid that match from the base-task check.

**Decision.** Extend the image check in
[D093](#d093--2026-12-22--carry-video-review-and-isolation-checks-through-v2-training)
to include exact RGB pixels and dimensions after applying image orientation.
Check all observations, including previous and intermediate frames, before
mixing and during the independent release audit. Report one image overlap
per affected row. Retain the original file hashes for inventory, review
bindings and release verification. Keep desktop proposals separate from
labelled drafts and require a populated external evaluation set when the
desktop export has an empty evaluation file. Preserve the original base-task
match across ID changes with digests, keeping raw source IDs out of the draft.

**Trade-offs and rollback.** Decoding costs CPU time. Cache identities
within a check. A similarity threshold could also exclude legitimate
nearby steps, so resized images and lossy edits remain outside this test.
Re-import older desktop drafts from the source manifests to recover task
identity, then rebuild and check affected mixtures before release. Keep the
last independently verified package for rollback. If the code is reverted,
exclude recoded sources until an equivalent check has run. No desktop
runtime, permission or action protocol changes are required.

## D174 — 2026-12-23 — Import recorded desktop steps and review causal triples

**Evidence.** At 6628f82 the desktop importer rejected all 340 records in the
two example training manifests. The source category was interpreted as a scene
and the action was nested under `target`. Of these rows, 206 describe individual
steps. The rest are alternative windows over those steps. The batch coordinator
only imported desktop singles. The release policy requires three-action rows too.

**Decision.** Accept structured single targets and explicit source units. Keep
source categories distinct from the five scenes. Report supplied windows
separately and rebuild only from individual steps. Retain the single-action
mode. Allow an explicit automatic mode to group three consecutive, linked
steps of one task, emitting remaining steps as singles. Every group gets its
own review binding. Stop at a gap, a terminal action, an application or task
change, uncertain timing or an unverified sequence. Keep the first observation
and its past as the only model input. Bind intermediate observations locally
for review, frozen-set checks and independent release verification under
[D093](#d093--2026-12-22--carry-video-review-and-isolation-checks-through-v2-training)
and [D173](#d173--2026-12-23--compare-decoded-observations-across-training-and-evaluation).

For logged desktop video, count adjacency in recorded events. Two native
frames represent different durations at 5 and 60 fps. Require increasing
native frame indices, an observation strictly between events, and the
existing time and spatial bounds. Keep the sampled-frame limit for specialist
visual extraction. Never form a sequence from unlabelled video proposals.

**Trade-offs and rollback.** Non-overlapping groups reduce the number of
responses and avoid competing targets for the same input. Keep the original
labels and per-step drafts. Pin a new manifest and review the actual grouped
responses. To revert, use the single-action mode and the last verified
package. Never infer coordinate units from their magnitude, issue approvals
from grouping, or relax the release policy to admit an incomplete mixture.
No runtime, data destination or action protocol changes.

## D175 — 2026-12-23 — Keep desktop episodes together during direct mixing

**Evidence.** In a four-step synthetic browser session, the second observation
matched an independent holdout after PNG re-encoding. The coordinator removed
both responses. A direct remix of the staged rows removed the triple but kept
the last action, whose history still described all three earlier steps.

**Decision.** Apply the coordinator's episode boundary to direct imports of
ordered desktop drafts and their staged mixtures. A holdout hit anywhere
excludes earlier and later responses with the same source and episode. Count
the extra exclusions under `related_episode` so the number of direct matches
stays visible. Missing or invalid input evidence blocks the other members of
that episode as `incomplete_desktop_episode`. Keep independent screenshots
and unrelated sources separate. This extends the checks in
[D174](#d174--2026-12-23--import-recorded-desktop-steps-and-review-causal-triples).

**Trade-offs and rollback.** Dropping only a matching row would preserve
more labels while retaining its dependent history. Rebuild affected drafts
from the original recordings and keep the last verified package for rollback.
If direct filtering is reverted, use the coordinator for these sources.

## D176 — 2026-12-23 — Offer bounded manual labelling for unresolved screen changes

**Evidence.** A two-second synthetic browser search with four logged inputs
yielded four correct draft actions with the log. Without the log or a visible
pointer, five of eight sampled windows showed changes that could not establish
an action. One of the five consisted of small compression artifacts. The other
four included a focus change, text appearing, a results update and navigation.

**Decision.** An optional per-video limit can retain ambiguous local changes
in the existing private review queue. Require a persistent component at least
as large as the existing control detector's minimum. Keep static frames,
unverified motion, drawing windows and rejected canvas regions out of this
queue. Save no inferred action. A reviewer must supply an explicit, valid
action and instruction before a single-action draft can be produced.
Record the observation window separately from logged event times. The normal
review and release checks still apply.

**Trade-offs and rollback.** A visual change alone cannot establish the
gesture, text or keys used. Avoid guessing these from the difference mask.
Use original input logs when available. The optional queue costs local storage
and manual inspection time. Set the limit to zero or omit it to revert to the
original behavior. No change to action semantics or automatic admission.

## D177 — 2026-12-24 — Keep action descriptions and spoken instructions distinct

**Accepted for offline experiments.** A desktop step often has a task and an
action but no description. The same task can span a search, typing, a key
press and selection. Repeating the task cannot explain each step. Giving a
policy the description of its target would disclose the answer.

Keep the original v2 rows and actions unchanged. Opt in to a private sidecar
with one description per step. Use the structured action for the verb. A
local Qwen-VL model may identify the pointed control from the observation.
Later frames may describe an unresolved change for human review only.
No generated text supplies an action, task, success signal or approval.
Hide literal typed content in rule descriptions unless explicitly requested.

Bind speech requests to exact text. Narration stays separate from model
inputs. Only speech of the original instruction can populate the input
audio field in a separate, pending multimodal preview. Validate alignment
after filtering or grouping. Keep raw media, weights and synthetic voices
out of the repository and the existing v2 release. Never infer a recording
timestamp from synthesized speech duration.

**Evaluation and rollback.** Compare rules and local model descriptions
against held-out human labels for control names, errors, privacy and cost.
Check speech by listening and reviewing its transcript. Require a separate
release decision before using audio for training. Disable descriptions and
omit speech export to recover the original desktop workflow. No migration
of historical manifests or review decisions is needed.

## D178 — 2026-12-24 — Remove pre-model dictation and macro blockers and decouple streaming ASR

**Supersedes:** [D094](#d094--2026-12-22--review-uncertain-dictation-before-a-planning), [D095](#d095--2026-12-22--hold-a-possible-form-constraint-before-an-idle-endpoint), [D098](#d098--2026-12-22--verify-short-edits-in-the-current-notepad-document), [D133](#d133--2026-12-23--stop-on-an-unbound-spoken-document-edit), [D153](#d153--2026-12-23--withhold-unbound-spoken-edits-and-selections-across-script-variants), [D154](#d154--2026-12-23--offer-a-draft-on-pre-input-spoken-target-abstention), [D155](#d155--2026-12-23--measure-file-transcription-after-hud-endpoint-detection), [D156](#d156--2026-12-23--hold-superseding-file-transcripts-and-incomplete-form-constraints), [D157](#d157--2026-12-23--preserve-a-mid-command-pause-on-a-file-transcription), [D158](#d158--2026-12-23--withhold-a-damaged-document-operation-before-planning), [D164](#d164--2026-12-23--verify-two-local-notepad-steps-with-a-fresh-observation), [D167](#d167--2026-12-23--let-users-name-notepad-in-a-rejected-speech-draft).

**Evidence.** An audit of the runtime and 138 historical sessions in `openskydive.db`, plus real-desktop testing, showed that pre-model dictation parsers, compound launch-and-type macros, Notepad edit gates, and `send_message` dictation locks frequently rejected or held valid typed and spoken commands before they ever reached the vision model. In addition, `capture_block_reason()` matched `"openskydive" in title` even when `owned is None`, blocking ordinary browser tabs and repository windows. `gateway/streaming_asr.py` imported `client/dictation.py` to pause ASR on form/Notepad heuristics.

**Decision.** Remove `_prepare_dictation`, `_local_notepad_edit`, `_start_on_settings`, `send_message` dictation gates, `_SPOKEN_LAUNCH_ALIASES`, and `open+type` compound macro expansion (`154f78f`). Fall back to the VLM when a pre-input L0 shortcut fails. Remove the `owned is None and "openskydive" in name` false positive in `openskydive/client/documents.py` and keep `"desktop control"` in `_PRIVATE_UI` (see D179) so OpenSkydive's own control window stays protected without blocking unrelated windows. Decouple `openskydive/gateway/streaming_asr.py` from `client/dictation.py`, and remove the `"keep"` disposition and `canDraftNotepad` flag from the HUD client. Keep `openskydive/client/dictation.py` on disk for benchmark and test imports outside the live runtime.

**Alternatives and trade-offs.** Retaining the heuristic gates behind opt-in flags would preserve maintenance complexity and conflicting control paths for failures that a vision model can resolve directly from the screen. Removing them trades deterministic Notepad-specific shortcuts for predictable delivery of user commands to the model. Hard safety checks and user confirmations remain active after proposal generation.

**Migration and rollback.** Existing `config.json` files remain readable without schema changes. To roll back, revert commit `154f78f`.

## D179 — 2026-12-24 — Remove post-model UIA/pixel blockers, slim TaskScope, and disconnect dead acceleration hooks

**Supersedes:** [D058](#d058--2026-12-17--bind-a-single-named-click-to-the-users-target), [D061](#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch), [D107](#d107--2026-12-22--recheck-pointer-targets-before-ordinary-input), [D108](#d108--2026-12-22--stop-on-uncertain-input-and-stalled-pointer-progress), [D109](#d109--2026-12-22--bind-single-selection-and-checkbox-requests-to-the-intended-state), [D132](#d132--2026-12-23--preserve-explicit-control-constraints-in-final-transcripts), [D134](#d134--2026-12-23--bind-a-spoken-file-selection-to-a-verified-point-or-an-explicit-review), [D146](#d146--2026-12-23--separate-unverified-desktop-control-claims-from-completion), [D147](#d147--2026-12-23--propose-an-exact-foreground-state-locally-with-native-activation-enabled), [D148](#d148--2026-12-23--choose-a-guarded-pointer-before-activating-classic-windows-list-items), [D149](#d149--2026-12-23--reject-conflicting-holo-row-labels-and-read-selected-text-without-the-goal), [D150](#d150--2026-12-23--enlarge-small-holo-step-frames-for-named-row-localization), [D160](#d160--2026-12-23--verify-named-controls-on-an-isolated-browser-by-explicit-opt-in), [D168](#d168--2026-12-23--budget-one-bounded-state-read-after-a-windows-click).

**Evidence.** Post-model UIA target verification (`TargetConflict`, `controls.verify`), pixel-patch equality checks (`pixels_changed`, blinking cursors, animated UI), window-title equality aborts, overly broad `SafetyPolicy` keywords (`remove`, `reset`, `post`, `email`, `comment`, `apply`, `star`), and `TaskScope` regex micro-machines blocked valid model actions during live desktop sessions. Sub-32px physical mouse jitter triggered false takeover pauses, and `server.frame_loop()` captured frames even with zero subscribers. Dead L1/L2/L3, `TwoTierSafety`, `Monitor`, `Confidence`, `ClarificationPlanner`, `Directions`, `NotepadEdit`, and `browser_forms` runtime hooks added over 6,500 lines of unused or conflicting logic on the active execution path.

**Decision.** Default `grounding_anchor = False` and `monitor = "off"` (`23ccf51`). Narrow `SafetyPolicy` destructive, external, and sensitive-app patterns while preserving catastrophic blocks (`rm -rf /`, `format`, `mkfs`, `DROP DATABASE`, `shutdown`, `TYPED_RISKY`), `guide` read-only downgrade, `system_shortcut`, `held_input_conflict`, and `release_owned_inputs`. Raise `_PhysicalMouseHook` move deadzone to 32 px, remove the per-character `document_range` polling loop inside `_type_win`, and keep `RealRuntime.user_typing_win()` for benchmark compatibility. Fix `_blocked_repeat_after_unchanged` to trigger after 4 consecutive identical actions (16 px tolerance) with exemptions for `scroll`, `wait`, `noop`, `done`, `ask`, `annotate`, and navigation/editing keys; preserve `GuideMarker` / `guide_repeated` protection for duplicate read-only markers within a task revision. Remove post-model UIA/pixel-patch/title-equality dispatch blockers while scoping startup/dispatch `_capture_block()` to continuous mode with a bounded 3-retry `foreground_changed` silent reobserve. Slim `openskydive/client/scope.py` to `STEP_ABSTENTION`, `read_only`, `single_location` (`_CANCEL_MARK`), and `location_question` (`89f5746`, restored in `5e69989`). Remove dead runtime hooks from `agent.py`, `server.py`, `browsers`, and `providers/factory.py` (returning `l3` directly when no L2/mock-L1 tier is configured), skip screen capture in `frame_loop()` when `hub.frame_subscribers == 0`, and delete 11 unused runtime/test files while keeping training/benchmark-imported modules (`dictation.py`, `control_state.py`, `monitor.py`, `confidence.py`, `action_codec*.py`, `grounding_head.py`, `streaming.py`, `tiers.py`, `holo_prefill.py`, `holo_embeddings.py`) on disk.

**Alternatives and trade-offs.** Relaxing each UIA and pixel check individually would keep fragile heuristic coupling between model proposals and OS accessibility trees. Removing them from the hot path reduces false aborts and keeps closed-loop safety anchored on one state-changing action per observation, hard catastrophic blocks, takeover detection, and user confirmation.

**Migration and rollback.** Legacy `config.json` fields (`monitor`, `grounding_anchor`, `browser_form_checks`) remain parseable; invalid `monitor` values normalize to `"off"` with warning logs for unknown providers or corrupt config files (D180). Roll back via reverting `89f5746` and `23ccf51` in reverse order.

## D180 — 2026-12-24 — Tolerant adapter-boundary model decoding, strict wire norm1000, and clean CLI/config wiring

**Evidence.** Small syntax variations from local VLM adapters—such as markdown code fences, trailing commas, `None` optional fields, float-encoded integers, `=` characters inside `type` payloads or click labels, key aliases (`win+r`, `Ctrl + Shift + S`), and 1-to-5-unit boundary rounding at `0`/`1000`—caused immediate turn failures without retrying. Meanwhile, `cli._run_gateway()` mutated process-global `os.environ` to pass CLI flags to adapters, failed to wire `tlive-omni` options (`--adapter`, `--no-4bit`, `--image-max-pixels`), printed a misleading `vllm l2 url` banner when no L2 adapter was registered, `config.py` silently swallowed corrupt `config.json` and unknown providers, and `desktop/src/shared/connection.ts` reported `voiceRoute="shared"` when direct `base_url` was blank.

**Decision.** Keep `validate_v2_action`, `validate_v3_action`, and `actions_v2.pixel_to_norm1000` strictly bounded to integer `norm1000` (`0..1000` inclusive) on the wire (`3cc4b88`). At model/adapter boundaries, add `extract_json_object()` and `sanitize_model_action(..., clamp_boundary: bool = True)` (strips `None` and benign extra fields, coerces int-valued floats, canonicalizes key chords; raw model decoders such as `tlive-omni` clamp `[-5, 0) -> 0` and `(1000, 1005] -> 1000` and reject `<-5` / `>1005`, while normalized gateway adapters via `model_action_to_wire(..., normalized=True)` pass `clamp_boundary=False` so out-of-range coordinates such as `1001` fail closed instead of becoming edge clicks), fix `compact_v2` `type`/`click` key=value parsing and fence tolerance (failing closed on malformed bare tokens), forward `req.user_messages` in `TLiveOmniAdapter`, emit retryable `INVALID_ACTION` (instead of `INTERNAL`) in `sglang_realtime`, and allow 1 bounded retry in `_StepAdapterSession.infer`. Introduce `GatewayAdapterOptions` so `cli._run_gateway()` passes CLI options cleanly into `build_default_registry()` without mutating `os.environ`, wire `tlive-omni` options, gate the `vllm l2 url` startup banner on an actual L2 adapter, log `WARNING` for unknown providers and corrupt `config.json`, default invalid `monitor` to `"off"`, and make `voiceRoute()` return `"unavailable"` for `"shared"` when direct `base_url` is blank (`12d34fd`).

**Alternatives and trade-offs.** Relaxing the wire validator itself would weaken protocol boundaries between gateway and client. Isolating tolerance to adapter decoding preserves strict wire contracts while eliminating brittle parsing failures. Clamping only `[-5, 0)` / `(1000, 1005]` avoids masking wildly invalid coordinates.

**Migration and rollback.** No wire schema version change; older clients and strict wire tests remain compatible. Legacy `OPENSKYDIVE_*` env vars remain respected as fallbacks when `GatewayAdapterOptions` fields are `None`. Roll back by reverting `12d34fd` and `3cc4b88`.

## D181 — 2026-12-24 — Steerable full-duplex continuous speech interruption and pinned frame ring

**Supersedes:** [D161](#d161--2026-12-23--bind-early-speech-corrections-to-their-original-request).

**Evidence.** In continuous full-duplex sessions, a 2-slot gateway frame ring dropped active `obs_seq` frames while background frames arrived during model inference, turning recoverable `STALE_OBSERVATION` / `INVALID_ACTION` / `TURN_IN_PROGRESS` errors into session-terminating disconnects. On speech interruption, cancelling the active read re-raised `CancelledError` instead of cleanly replanning, `send_message()` rejected `source="voice"` while running and woke `_speech_waiting` before appending steering text, and `gateway/continuous.py` refused `media.begin` while a goal was active.

**Decision.** Expand the gateway frame ring from 2 to 8 slots and pin active turn frames in `pinned_frames` for the duration of `infer` (`5e69989`). Keep continuous WebSocket sessions alive on recoverable `ProtocolError` codes (`STALE_OBSERVATION`, `INVALID_ACTION`, `TURN_IN_PROGRESS`, and `BAD_MESSAGE` carrying a `turn_id`). Allow `media.begin` while `self.active` is true to steer an active goal in place. Add `capture_paused`, `interrupt_turn()`, and `steer_goal()` on `ContinuousTurns`, and add `_speech_waiting` (12 s timeout), `_speech_gen` cancellation guard returning `"replan"`, and `pause_for_speech()` in `AgentEngine`—allowing `source="voice"` steering while continuous mode is active and setting `_speech_waiting` only after guidance is recorded and forwarded. Restore `location_question` (`在哪` / `where is`) handling in `TaskScope` and `agent.py`. Route `speech_interrupt` in continuous non-native mode through `pause_for_speech()` and active voice `task` messages through `send_message()`.

**Alternatives and trade-offs.** Tearing down and re-negotiating the continuous session on every interruption added latency and lost context; clearing the goal wiped user intent. Steering inside the same session keeps the pinned visual stream alive and preserves generation-checked cancellation safety without falling back to Route A.

**Migration and rollback.** Route A turn-based behavior and native-audio continuous sessions remain unchanged. No `config.json` or wire protocol version bump is required. Roll back by reverting `5e69989`.

---

_End of archived log (`D001–D181`). Do not append new entries here; add new major decisions under [`docs/decisions/`](decisions/README.md)._
