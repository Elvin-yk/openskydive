# Architecture v1 — one desktop controller, two inference drivers

**A. Turn-based inference** is the current implementation. The direct API and step gateway share one task loop. **B. Continuous sessions** target native audiovisual streaming. The existing Realtime implementation still starts a session per task. Desktop settings let users choose a driver, preset, connection, and input on one page. See the [capability matrix](ROUTES.md) and [decisions D008–D016](DECISIONS.md).

## 1. How the model consumes input

| | A. Turn-based inference | B. Continuous sessions |
| --- | --- | --- |
| Inference trigger | Once an instruction or clip is ready, the controller requests a turn for the current observation. | The target is to update one model session with audio and frames before the utterance ends. |
| Speech | Final transcripts and keyboard input share a text path. A step gateway can also receive an explicitly selected whole clip. | The desktop sends raw audio to the native gateway and bypasses A's transcription endpoint. |
| Shortcuts | L0 handles matching text. Other instructions go to the model. | Keyboard shortcuts remain available. L0 does not infer commands from raw PCM. |
| Frames | Capture on demand and observe again after acting. Parse complete proposals as output arrives. | The design associates frames, audio, responses, and cancellation with capture time. |
| Status | Direct and step paths support independent transcription. Step also covers gateway ASR and capability checks for recorded audio. | Experimental. Initial audio is buffered. Incremental understanding remains unverified. |

```mermaid
flowchart TB
  UI["Desktop settings, HUD, web console or CLI"] --> Plan["Resolve connection and audio destination"]
  Plan --> A["A. Turn-based inference"]
  Plan -.-> B["B. Continuous sessions · experimental"]
  A --> Text["Keyboard or final transcript"]
  A --> Clip["Explicit whole clip"]
  Text --> Command{"Allowed local command?"}
  Command -->|Yes| Proposal["One proposal"]
  Command -->|No| Frame["Observe and bind the instruction revision"]
  Clip --> Frame
  Frame -->|Direct text and image| HTTP["Vision API"]
  Frame -->|Gateway| Step["Step gateway and model adapter"]
  HTTP --> Proposal
  Step --> Proposal
  B -.-> Proposal
  Proposal --> Gate["Check scope, permissions, confirmation, takeover and target"]
  Gate -->|Read only| Preview["Annotate or answer"]
  Gate -->|Allowed| Runtime["Dispatch once through the platform runtime"]
  Gate -->|Rejected or interrupted| Stop["Stop, ask or observe again"]
  Runtime -->|Next turn in A| Frame
  UI -->|Correction or stop| Gate
```

Choose the model, engine, hosting location, speech recognizer, input protocol, action encoding, cache strategy, and observation permissions independently. The same Qwen-VL model can run directly or behind a gateway. vLLM, SGLang, Whisper, and tool calls all use the shared execution loop. The fast model proposes one step. An optional slower planner may decompose goals. For now, the controller returns ambiguous tasks to the user. Automated planning is part of [milestone M3](ROADMAP.md).

## 2. Turn-based implementation

| Stage | Implementation | Responsibility |
| --- | --- | --- |
| 1. Configure | [Settings](../desktop/src/settings/SettingsApp.tsx), [connection form](../desktop/src/settings/ConnectionForm.tsx), [presets](../desktop/src/shared/connection.ts) | Switch drafts without connecting or saving. Submit only active modules and show the first recipient and optional review endpoint. |
| 2. Resolve | [Settings model](../openskydive/config.py), [routing](../openskydive/routing.py), [daemon](../openskydive/server.py), [CLI](../openskydive/cli.py) | Derive `ConnectionPlan` from effective fields without storing driver or preset names. Reject route and permission changes during a task. Use `connection_revision` to reject stale forms and misdirected recordings. |
| 3. Read input | [HUD](../desktop/src/hud/HudApp.tsx), [client](../desktop/src/shared/client.ts), [ASR](../openskydive/gateway/stt.py) | Choose one recipient per recording. Keep voice provenance separate from raw audio. Partial text cannot trigger ordinary actions. Never redirect failed input to another service. |
| 4. Manage the task | [AgentEngine](../openskydive/agent.py), [task scope](../openskydive/client/scope.py), [local commands](../openskydive/local_commands.py) | Own revisions, budgets, cancellation, and a single action sequence. Check L0 actions centrally. Enforce read-only targeting and single-entry limits on the client. |
| 5. Observe and request | [Turn and GatewayTurns](../openskydive/client/turns.py), [PlanContext](../openskydive/providers/base.py), [GatewayClient](../openskydive/client/gateway_client.py) | `_run_turns` controls capture, observation, and scheduling. Direct calls use a provider. Gateway calls send the selected frame and request. Window identity and dispatch flags stay on the client. |
| 6. Decode | [Providers](../openskydive/providers/), [registry](../openskydive/gateway/adapters.py), [gateway](../openskydive/gateway/server.py) | Convert tools, JSON, and Compact to canonical proposals. The server selects a supported model and decoder. It cannot approve input. |
| 7. Execute and report | [Grounding](../openskydive/grounding.py), [policy](../openskydive/safety.py), [review](../openskydive/monitor.py), [runtimes](../openskydive/backends/) | `_handle_plan` checks scope, risk, takeover, and target before executing, rejecting, or asking. `action.result` records dispatch. |
| 8. Evaluate | [Store](../openskydive/store.py), [optional recorder](../openskydive/client/recorder.py), [virtual desktop verifier](../benchmarks/turn_smoke.py) | Separate receipts, termination, and verification. Hide expected answers and checks from the model. Runtime code has no training-directory dependency. |

### A single turn

1. Establish the task scope. Text may match L0. If a macro partially executes and fails, stop instead of repeating the sequence through a model. Send whole clips only to audio-capable step gateways. Without text the client cannot infer read-only intent from wording. Select Guide before speaking if you need annotations only.
2. Bind the observation to the current `revision`, image, screen size, window, and history. In `vision_only` mode, disable L0, native launchers, and control assistance. Keep internal runtime state out of the decision path. Discard frames captured across a correction. Store the actual gateway frame sequence or direct local sequence in `obs_seq`.
3. For the new presets, dispatch at most one state-changing model action per observation. Observe again before another input. Stop, corrections, and takeover invalidate old proposals and pending confirmations. On real desktops, recheck the window and size. After human approval, also check the pointer target region. These checks cannot detect every scene change.
4. For an explicit single-target annotation, display one marker or ask for clarification. Empty completion is an error. Location questions can still receive text answers. For selection-only tasks, block recognized deletion and external-send risks. After dispatching a recognized single text entry, allow only review, clarification, or termination. See [safety limits](SAFETY.md).
5. Keep overall `verification=unknown` separate from the local `text_verification` result for a single Windows insertion. The test process can check final state independently. General application verification, automatic handoff and cross-platform control readback remain open.

### Long turns and literal directions

Direct and Step allow one fresh observation per task after an invalid normalized JSON envelope. The adapter buffers the complete object and reports a bounded diagnostic before emitting any action. Step carries this diagnostic in the existing `invalid_action` error. The client checks the revision, remaining steps, token budget and absence of dispatch before requesting another observation. It drops stale frames and adds a format reminder. A second malformed reply stops the task. Invalid coordinates and provider failures do not qualify.

The [direction tracker](../openskydive/client/directions.py) recognizes a literal sequence of two to twelve arrow keys, optionally after an explicit restart. L0 cannot skip the restart. When L0 is off, each key still needs a fresh model proposal. The client counts successful dispatches, binds the sequence to the observed window where available and permits explicitly requested consecutive duplicates. An out-of-order proposal or premature finish can trigger one correction at the same position. The client never inserts a replacement key. Denial, uncertain input and a changed destination stop the sequence. Completion describes only the keys sent.

For open-ended tasks on a real desktop with UI settling and loop protection enabled, three successive arrow keys without a detected screen change prompt a focus check. Five pause the task for user guidance before another inference. A click labeled as a restart conflicts with an explicit continuation request. Screen changes cannot establish application focus, game state, a score or task completion.

### Invalidation and identity

- The daemon's `connection_revision` protects settings and audio destinations. A route change stops existing capture. Requests issued for an old endpoint cannot use a new one.
- Emergency stop invalidates pending speech separately. The HUD cancels requests and clears its queue. The daemon uses an in-memory `voice_generation` to reject incomplete uploads and late transcripts. All connected interfaces receive the stop. Reopening the microphone does not replay old input.
- Task `revision` invalidates responses after a correction. Observation `obs_seq` identifies the frame for a model request. Check these independently.
- Gateway `turn_id` and `action_id` support cancellation and deduplication. They cannot establish whether an application changed.

## 3. Continuous sessions — design and gaps

This section describes **planned behavior**. Current Realtime adapters can exchange some media but still require a nonempty task and `turn.request`. File transcription, streaming ASR, and whole-clip Omni input in A work independently of these changes.

The session owns continuous perception. The task defines permitted effects. Only authorized and supported media can reach a model. Turn-based backends can wait for a complete task before connecting. Native backends may process media earlier. No desktop operation is authorized before a goal exists.

### From microphone activation to dispatch

1. **Open a session.** Prewarming requires no capture. Once the user enables input and authorizes the endpoint and media, the client may open a session before a task exists. Track source (`keyboard` or `speech`) separately from payload (`text` or `pcm`). Upload only negotiated media. On close, permission revocation, or disconnect, stop sending and clear transient media and context. Reconnect with a new session.
2. **Align audio and screen.** Timestamp capture with the client's monotonic clock. Append PCM by sample sequence, deduplicate chunks, and pause affected proposals on gaps. If recovery fails, ask the user to repeat. Sample frames on changes, voice activity, and heartbeats. Coalesce ordinary pending frames and retain a bounded history to resolve references such as “this.” If the corresponding frame is missing, ask before selecting a control that appeared later.
3. **Schedule by capability.** File ASR sends one request at the end of speech. Streaming ASR may use a stable prefix for reversible targeting. Discard it if the final text, revision, or frame disagrees. Native services accept audio and return candidates through session events. None of these paths requires continuously posting the screen to an HTTP endpoint.
4. **Preview before committing.** Continue listening when evidence is incomplete. Candidates may be updated or withdrawn. Limit them to precomputation and previews that leave application state unchanged. Initially, real input waits for a complete instruction. Before allowing mid-speech execution, verify in a virtual desktop that a subcommand is complete, explicitly authorized, and free of pending corrections. Only that step enters the shared checks. High-risk actions require separate approval. Model output, partial transcripts, and silence cannot grant it.
5. **Prioritize interruptions.** If new speech begins with an action pending, freeze local dispatch immediately, without waiting for the network or transcript. Corrections, stop, and takeover invalidate the previous `revision`, confirmations, and queued actions. Cancel model requests and reject late results. Check the effect of any action already sent. Receiving another chunk of continuous speech alone does not change the instruction revision.

For “the file on the left… actually the one on the right, circle it,” the first phrase permits locating candidates. It leaves the intended effect unresolved. The correction withdraws the left preview. “Circle it” allows an annotation only. The client can start locating targets before the utterance ends without clicking anything.

### Gateway scheduling

[AdapterSession](../openskydive/gateway/adapters.py) currently exposes events through `infer(TurnRequest)`. Keep this interface for turn-based APIs, cancel requests on the client, and discard late results. The following changes apply to persistent sessions.

| Trigger | Planned response |
| --- | --- |
| Audio or frame arrives | `push_audio` and `push_frame` validate input and enqueue it with bounded capacity. Keep the WebSocket receiver independent of GPU work. Under load, coalesce ordinary frames first and report audio overflow as an explicit gap. |
| Model is ready for another chunk | One scheduler per session updates model context in order and prioritizes cancellation. Report consumption progress, previews, and withdrawals even without a `TurnRequest`. Legacy turn adapters retain `infer`. |
| Client establishes or revises a goal | Bind revision and scope. Reuse valid model state in the same session. Only a one-step proposal for the current goal can reach action checks. Avoid starting another inference request that consumes the same audio twice. |

### Capability evidence

The HUD uses `/ws` and `/ws/audio`. The daemon communicates with the gateway through [gateway.v1](../openskydive/protocol/gateway_v1.py) and [vision.v1](../openskydive/protocol/vision_v1.py). Test whole-clip input, incremental audio prefill, pre-endpoint candidate generation, and interruption cancellation separately inside the adapter. Legacy `audio=true`, `realtime`, or SSE output cannot prove those capabilities. Negotiate extensions or a new version before introducing new semantics across processes. Never invent a task to start capture on a legacy endpoint.

Bind HTTP proposals to the image and text revision at request time. Correlate Realtime responses by response ID or tool-call ID. Cancel after interruptions, discard late events, and pause if attribution is unclear. If the service hides model consumption progress, report it as unknown and measure observable interaction only.

For self-hosted experiments, log gateway receipt, audio encoding completion, and the last sample and frame the fast model actually consumed. Alternate incremental prefill with short decoding steps at the model's processing cadence. Never attribute new input to an older result. Isolate caches by tenant, session, model, and revision. Compare bounded context against recomputation under the [evaluation protocol](EVALUATION.md).

Frame metadata retains device, window, layout, dimensions, viewport, coordinate transform, and focus. In `vision_only` mode, hidden state is available only to local permission checks. Withhold window titles, controls, simulator answers, and internal execution details from the model.

## 4. Planning and handoff

These are **proposed internal contracts**. Published v1/v2 messages remain unchanged. A `Goal` defines verifiable success and allowed actions. The client can build simple goals such as “Open Notes” locally and request decomposition for ambiguous or cross-application work. The coordinator owns control and allows at most one pending input.

```text
Goal       (revision, goal_id, task, allowed_actions, success_condition, step_budget)
AudioChunk (session_id, first_sample, end_sample_exclusive, sample_rate, captured_at, pcm)
Observation(session_id, frame_seq, captured_at, transform_id, frame)
Evidence   (session_id, revision, observed_seq, request_id, audio_end_exclusive?, transcript_version?)
IntentCandidate(evidence, requested_effect, target)
Preview    (evidence, target)
Proposal   (evidence, goal_id, action_id, action, expected_effect)
Escalation (revision, goal_id, observed_seq, reason, redacted_evidence, remaining_budget)
Plan       (revision, goal_id, based_on_seq, next_goal, expires_at)
Verification = satisfied | progress | unchanged | contradicted | unknown
```

A native fast model may produce an `IntentCandidate` such as “mark the file on the right” without a transcript. The client intersects that intent with the authorized scope and asks for clarification or confirmation when needed. Only the client can create a `Goal`. A `Preview` can precede the goal but cannot turn directly into an action.

1. Bind each `Proposal` to its evidence. Self-hosted audio can include sample positions, hosted services have request IDs, and transcripts have versions. Check scope, pending speech, and the latest frame. “Point it out” permits only annotation, an answer, a question, or termination. “Select the file” ends with the file selected and excludes deletion.
2. The fast model proposes one action or hands off. Stop the queue on ambiguous targets, unexpected dialogs, foreground changes, corrections, ineffective repeats, or exhausted budgets. If a fresh observation can resolve stale evidence, discard the proposal and limit local retries.
3. Pause on uncertainty. If planning is authorized, send the planner only the goal, recent action results, and minimum necessary evidence. Default to redacted text. Images require separate authorization. The planner may return the next subgoal or a clarification. It cannot issue an executable coordinate sequence. Continue observing while waiting without writing.
4. Recheck goal revision, observation conditions, permission, deadline, and remaining budget when a plan arrives. Discard stale plans. Return control to the user on missing authorization, timeout, network loss, exhausted handoffs, or invalid plans. Cancellation must stop pending work in both models.
5. Use `ask` and a local pause for initial handoffs. Translate the training label `<ESCALATE>` to an internal event at the adapter. Do not send it as a new `actions.v2` action to legacy clients. New gateway semantics require capability negotiation and compatibility tests.

## 5. Actions, controls, and execution

[actions.v2](../openskydive/protocol/actions_v2.py) defines gateway actions. A model may emit a constrained Compact line such as `click 412 830 Save`. Direct providers parse JSON and tool calls at their boundary. The gateway sends canonical actions. The fast model need not generate a long explanation. An internal proposal records the frame actually used, even if a newer frame exists when the reply arrives.

| Coordinate domain | Range and conversion |
| --- | --- |
| Model | Qwen3-VL conventionally uses integers 0–1000. Other models declare pixel or normalized coordinates. Undo ROI offsets, scaling, and padding first. |
| Gateway action | `norm1000` accepts integers 0–999. Convert a model endpoint of 1000 to 999. Reject 1000 on the wire. |
| Device | The client maps pixels with `round(n × (extent − 1) / 999)`. The platform handles scaling, monitor origins, and physical coordinates. Observe again when a transform expires. |

The [direct adapter](../openskydive/providers/openai_compat.py) distinguishes image pixels, inclusive 0–1000 for tools and normalized JSON objects, and 0–999 for normalized JSON Schema. For an inclusive model coordinate `n`, the pixel is `round(n × (extent − 1) / 1000)`. The response carries its pixel frame separately from the resized input image. See the [format contracts](ROUTES.md#formats-controls-and-migration).

**Windows control assistance in A.** Direct and step turns can attach a local [control snapshot](../openskydive/ui_elements.py) to one observation. The [UI Automation worker](../openskydive/backends/windows_uia.py) reads the foreground window identified by handle and process ID. It keeps up to 256 candidate controls with temporary IDs, names, roles, bounds, availability and supported state. It excludes password fields, offscreen elements and rectangles outside the physical primary monitor. The tree and handles stay off the wire. Vision-only mode skips the reader.

A unique matching label can center a click or a point annotation. Duplicate labels, disabled input targets and large click corrections stop the turn. Partial reads cannot redirect input. The client checks the control under the center again after policy review and confirmation. Pointer dispatch remains the default. The opt-in native path supports Invoke, Toggle and SelectionItem for eligible single clicks. Toggle and selection check state after dispatch. Invoke only acknowledges dispatch. An uncertain outcome stops the task without a second click.

**Primary Windows taskbar.** A named point on the taskbar can use a second, local snapshot rooted at the visible taskbar owned by the shell process. An explicit single-location request may also search it when there is no foreground match. Compare whole application names after removing recognized window counts. Verify both the original foreground identity and the shell owner, then hit-test the button. Taskbar clicks stay on the pointer path. No desktop-root search, secondary taskbar or native taskbar activation is enabled.

For an explicit taskbar editor activation without a write, finish as soon as the requested editor is stably in front. Skip the follow-up screenshot. If the editor already shows protected settings, a separate explicit request to create a new document in the named foreground editor can enter the same approval path described below. A new-document-only request needs no planning frame.

**Windows editor entry.** For a recognized one-time request naming Notepad, Sublime Text, Visual Studio Code or Word, the local dispatcher distinguishes a search query from the requested text. A matching app name can go to Windows search. The requested text requires the editor's foreground process. This focus check works independently of UI Automation. It supplies no process or control data to the model.

An explicit request to click a named editor on the taskbar and enter a literal has two stages in assisted A. Before activation, request one named click or a question. A point on the primary taskbar can move farther than the usual 10% per-axis limit only if the requested name, proposal label and exactly one enabled button agree in a complete shell snapshot. A conflict stops input. After activation, a focused untitled document with no known text narrows the next proposal to the literal or a question. The adapter refreshes the tool prompt at each stage. The client still checks every proposal. This works with L0 off.

**Protected settings.** Direct and Step check the foreground title before and after observation and discard a frame if the [local document check](../openskydive/client/documents.py) recognizes the client configuration. Pause web previews, clear cached frames and withhold the observation from inference and trajectory recording. This check also applies in vision-only mode. See [limitations](SAFETY.md#turn-based-task-safeguards).

If this happens after a verified launch of Sublime Text or VS Code for a single entry, assisted A can offer one local `Ctrl+N` proposal. It requires explicit approval through the normal dispatcher and cannot override a block or a custom protected title. Check the same process, window, focus and title before dispatch. Wait up to two seconds for a stable untitled caption for 200 ms. Take a new observation without the old frame. Reject a different tab, missing keyboard focus or known nonempty text range. Recheck the title before the first character and the native destination throughout entry. The title may change as text arrives.

**Search recovery.** Match English and Chinese Start and Search labels on the shell taskbar only. Repeated labels remain ambiguous. In an assisted A turn, a rejected editor launch from Windows Search or an inappropriate shortcut can trigger one fresh proposal for the same search window. Permit only the matching application query as input during this retry. The model may ask for help. Never repeat the query. For the first 500 ms after submission, a one-control Search observation can be refreshed locally at 80 ms intervals. A timeout sends the newest available observation through normal checks. The control count cannot authorize a launch.

After a named launch, a matching click from another process or Enter in search, wait up to four seconds for the same editor window and process to stay in front for at least 100 ms. Bind further inputs to that window. A Direct or Step turn discards the old proposal and observes again. An enabled L0 macro checks the destination before its next action. Check the foreground before each character. Reject premature completion, stop on timeout or interrupted entry and restrict a submitted literal to review. See [D022](DECISIONS.md#d022--2026-12-16--wait-for-an-explicitly-named-editor-before-writing).

**Editor focus and readback.** Pin the native keyboard destination at observation and check it before each character. With control assistance, the [Windows text verifier](../openskydive/backends/windows_text.py) also checks field identity and the collapsed caret before dispatch. It measures at most 4,096 character units on either side and compares the newly inserted range with a requested printable literal of up to 256 code points. The UI Automation worker returns only local identity, counts and a verdict. No field values or offsets enter a model request.

| Local insertion result | Controller behavior |
| --- | --- |
| `matched` | The same field showed the expected caret advance, unchanged trailing length and exact inserted text. Finish the single-entry request locally without another model turn. |
| `mismatch` | A second range check after 80 ms still contradicts the insertion. Stop and ask the user to inspect the document. |
| `unknown` | No reliable range is available. Retain the one-write limit. Model turns may only review, ask or finish. |

**Single markers.** The [task scope](../openskydive/client/scope.py) recognizes explicit single-target marking requests, including “标记 … 位置”. Both A transports stop after the first delivered marker. An explicit multi-target request retains multiple turns. In normalized JSON object mode the model receives a narrower prompt for one circle or a question. The client records the current model image dimensions when available. An optional higher-resolution frame changes image encoding only.

**Replies and ownership.** Submitting a reply to a pending question samples the pointer again while the agent still owns the task and no button is held. Later movement can pause execution. A reply such as “定位” requests a single read-only marker. Replies cannot expand a read-only task or approve a pending action through this path.

| Platform | Available | Gaps and failure handling |
| --- | --- | --- |
| Windows | Primary-monitor capture, Win32 input, foreground UIA matching and recheck, opt-in native activation, physical mouse takeover | Validate mixed-DPI setups, additional displays, elevated windows and real application behavior. |
| macOS | Capture and external input tools | Verify AX permission, controls, state, focus, and takeover. Provide guidance when permission is missing. |
| Linux | X11 tool path and some capture tools | Test X11 and Wayland independently. Handle AT-SPI, portal permissions, and session revocation separately. Capture permission does not grant input permission. |

## 6. Target state machine and success criteria

This is an M3 acceptance target. The current runtime has no general cross-application outcome verifier.

```text
Receive → Observe → Goal already satisfied? → Yes → Finish
                       ↓ No
             Locate or propose one step → Check permission → Confirm if needed
                       ↓ Uncertain                            ↓
                Pause and hand off                   Recheck target → Act once
                       ↑                                             ↓
             Missing or conflicting evidence ← Observe and verify → Continue on progress

Stop or takeover in any nonterminal state → Invalidate unsent actions and cancel requests
```

- Bind each action to `(session_id, revision, goal_id, observed_seq, action_id)`. After confirmation, recheck the active window, focus, target region, and permissions. A whole-screen hash is insufficient. Deduplicate processed action IDs. If the target already contains the requested text, do not repeat the write under another ID.
- After dispatch, wait for another observation or a timeout and verify the expected effect. `action.result.ok` describes dispatch only. Treat model `done` as a request for verification. Report success only after verification. Mark unknown outcomes as unverified and avoid blind retries.
- For “Select expenses.csv,” stop once the file is selected and discard cached actions. Record a deletion proposal as a scope violation. Asking for confirmation cannot expand the user's intent.

[Safety](SAFETY.md) · [Migration milestones](ROADMAP.md) · [Evaluation and deployment](EVALUATION.md)
