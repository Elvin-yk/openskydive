# Evaluation, training, and deployment evidence

## Evidence levels

| Level | Setup | Supported claims | Unsupported claims |
| --- | --- | --- | --- |
| E0 | Mocks, scripts, synthetic timing | Installation, flow, protocol, failure reproduction | Model capability or real user latency |
| E1 | Real model with fixed images, audio replay, or supplied history | Component grounding, transcription, single-step timing | End-to-end task success |
| E2 | Real model on virtual tasks with independent state assertions | Closed-loop virtual results, extra actions, stopping | Validation in real applications |
| E3 | Real model on an isolated website or native test app | Actual effects on a specified app, version, and OS | General cross-platform support |
| E4 | Real applications, sustained multi-user load, fault injection | Stable capacity and service quality under stated conditions | Guarantees for untested hardware or users |

For published recordings, identify the evidence level, commit, system, hardware, app version, model and quantization, engine settings, permissions, speech source, scripts or human intervention, retries, and playback speed changes. Retain the original failure count and redacted reproduction instructions. Screenshots and animations cannot replace independent state checks. Publish only authorized material. [Historical assets](../assets/README.md) illustrate the earlier UI.

**Boundary between active safeguards and historical evidence.** Earlier benchmark records in this page remain preserved for their original revisions and predate [D178](DECISIONS.md#d178--2026-12-24--remove-pre-model-dictation-and-macro-blockers-and-decouple-streaming-asr), [D179](DECISIONS.md#d179--2026-12-24--remove-post-model-uiapixel-blockers-slim-taskscope-and-disconnect-dead-acceleration-hooks), and [the retirement ADR](decisions/2026-12-26-retire-legacy-routes-and-modules.md). They do not claim that retired routes or superseded dictation, form, filename, and single-state runtime blockers remain active. Current automated checks for Direct save picture checks on changed checkable Direct connections and explicit skip, offline voice downloads, complete Direct reply validation, manual STT stop acknowledgement and timeouts, standalone withdrawals, scoped question and stop binding, first-step `step_abstained` manual filename draft selection, concurrent continuous session mocks, packaged Electron UI pages, and `hud_onset` stress replays provide synthetic E0 evidence only and do not establish live microphone, GPU, or real-desktop performance.

The [CI watchdog](DECISIONS.md#d121--2026-12-23--stop-a-hung-ci-test-after-dumping-its-stack)
applies to individual automated tests. A timeout fails the job. Keep the
test identifier and thread stacks for diagnosis. Sustained evaluation
runs use their own workload durations outside pytest.

## Desktop annotation checks

Use a non-sensitive desktop and the same display scale, app, task, model,
output format and thinking setting for each comparison. Run a free sketch
with the orb in the center, add a detail while the ink is visible, then
mark a specific visible control. Check positions relative to desktop
targets, visibility of older marks, double painting, flicker and clearing
on both displays. Verify that no underlying control received input.
Repeat with the tray sharing option off. Test Direct, Step and continuous
sessions separately. Record unsupported remote tools and untested routes.

For a reproducible E0 check, run `python -m pytest tests/test_overlay_projection.py`.
The two-wheel fixture compares each projected frame and encoded JPEG with a
full redraw for five simulated paint states, two resolutions, two input
formats and both brush styles. It exercises image delivery only. No model
or remote desktop is involved.

Run `python -m pytest tests/test_windows_capture.py` for the build gate,
failure paths, exclusion readback and frame validation. These tests use
synthetic inputs. To validate [native exclusion](decisions/2026-12-28-exclude-windows-from-desktop-capture.md)
on an authorized, non-sensitive Windows desktop, record the build, scale
and actual backend from the daemon log (`backend=wgc` or
`backend=magnification`). A build number alone cannot
establish that WGC supports the interface. Place an asymmetric color
pattern behind the orb and a background dialog. Change the pattern,
move the orb and hide and reopen the dialog. Compare each returned
image with the current pattern, including the first frame after each
transition. Check for retained windows, gray blocks, channel swaps,
double blending and stale pixels. Verify remote visibility separately.
Record a Magnification selection as such even on a recent Windows build.

The local session events at `/api/sessions/{session_id}` provide timing
without recording frames. Group by revision and `obs_seq` within one session.
These fields apply to drawing tasks. A single-target hint can follow a
different path.

- `observation.drawing_stats.capture_ms` includes frame preparation and
  any initial orb move. `projection_ms` is the part spent composing the
  held scene. `held_marks` counts the current scene before inference.
- `mask_count` counts painted masks and `center_masked` checks the
  frame center. `shared_overlay` means the local capture may include the
  overlay. On isolated Windows frames these are zero, false and false
  even with remote sharing on. They do not establish what a remote
  viewer sees or whether a pointer can reach the target.
- The first `action` of a drawing response has `proposal_ms`, measured
  from requesting that turn until its first plan reaches the controller.
  This can include encoding, transport, generation and validation. Count
  it once per observation. `latency_ms` on each dispatched action measures
  local execution. Measure time to the first visible mark independently.
- `drawing_checked` includes fresh local `drawing_stats` after a group
  ending in `done`. It references the original observation without
  starting another model request. The check establishes continued
  presence in the local scene. Shape quality and target accuracy still
  require independent review.

## Recorded action evidence

An explicitly enabled recording may link `meta.json` to a local
`evidence.json` with schema `openskydive.recording.evidence.v1`.
Only examine recordings authorized for the intended use. The surrounding
directory still contains sensitive content. Do not publish it, import it
into a training set or infer sharing permissions from the recording flag.

- Match a row by its order, controller step and task revision. A correction
  records the preceding proposal count. The same step can be proposed again
  after interruption. A review marker distinguishes acceptance, editing and
  rejection without storing either literal.
- Compare `proposal` with `selected` and `attempted` using action kind and
  available integer coordinates in `0..1000`. Local and Direct proposals
  are projected from pixels. A guide marker, refusal or pre-existing state
  need not attempt any application input. The receipt describes the call
  to the backend. A cancelled call can have partial effects.
- Resolve `before_frame` and `after_frame` only inside this recording as
  `frames/frame_NNNNN.jpg`. A later observation is paired only within
  the same revision. No extra frame is captured for a shortcut or after
  termination. Visual change can include unrelated motion.
- Check the specific text or control verdict independently of the receipt.
  Preserve `unknown` when unavailable. `model_completion` indicates a
  claim even if the controller refused it. Use an external final-state
  check for task success. Missing, revoked or interrupted records cannot
  establish a complete successful demonstration.

[Regression tests](../tests/test_recording_evidence.py) exercise both A
transports with isolated actions, failures and simulated UIA. The
[renderer tests](../tests/test_hud_integration.py) cover edited transcripts
and mid-session revocation. These checks establish E0 data integrity.

For one recording authorized for local review, run the
[offline comparison](../benchmarks/evidence_review.py) twice. Pass the
directory of a finished recording, never the parent collection. The
first call prints a blank JSON form. Keep that form private. It includes
a fingerprint of the session, end time and evidence index.

```powershell
python -m benchmarks.evidence_review .openskydive/example-session
python -m benchmarks.evidence_review .openskydive/example-session .openskydive/checks.json
```

Supply the completed form as UTF-8 in the second call. Set `source` to
`operator` or `verifier`. Preserve the binding and every attempt in
order. Set each `verification` and the separate `terminal` value to
`matched`, `mismatch` or `unknown` from independent evidence. Keep
`failure` unknown without a supported diagnosis. Other accepted values
are `transcription`, `decision`, `target`, `focus`, `execution`, `confirmation`,
`safety`, `service` and `verification`.

The result flags disagreements with local text or control checks.
`proposal_changed` compares only action kind and recorded coordinates.
An action before a correction can still have a real effect. A cancelled
call remains an attempt. A missing or empty frame is reported separately
from an unrecorded frame. Presence alone cannot validate image content.
False completion is null without both a claim and a known final verdict.
Use only the last revision for a model completion claim. The tool cannot
verify label independence or establish training consent. It reads no
image content and does not edit the recording.

## Realtime-Bench 1.5 with DeepSeek Flash

The [opt-in adapter](../benchmarks/realtime_bench.py) tests whether the A Direct
DeepSeek Flash preset can act before a changing task moves on. It connects to the
official [env-1.5 release](https://github.com/RealtimeAgents/Realtime-Bench/releases/tag/env-1.5)
on Linux x86-64 with Apptainer 1.4 and uv. Use the release's setup script and
a separate Python 3.12 environment for OpenSkydive. From this repository,
run `python -m pytest tests/test_realtime_bench.py` for offline checks.

Obtain authorization for paid requests and Tide's local screen recording before
launching. Only the agent needs a credential. Use an official DeepSeek Flash key
saved for `https://api.deepseek.com/v1` or inject `DEEPSEEK_API_KEY` into its
process. Keep keys out of the command and card. Tide retains the command,
video, frames, actions and logs. Keep its run directory private.

From the repository root, with the agent environment active and `TIDE_ENV`
set to the unpacked and initialized `env` directory, run this three-case pilot.

```bash
repo="$PWD"
agent_python="$(command -v python)"
cd "$TIDE_ENV"
uv run --frozen tide run -n 1 --job-name flash-pilot \
  -i rt_cuewright_street_wash_at_the_door_a \
  -i rt_hushgate_night_two_vents_a \
  -i nibbles_level1_eat3 \
  --agent-card "$repo/benchmarks/realtime_bench.yaml" \
  --agent-command "env PYTHONPATH='$repo' '$agent_python' -P -m benchmarks.realtime_bench --live --env {address} --token {token}"
```

The [card](../benchmarks/realtime_bench.yaml) requests screenshots only. Each
episode uses a fresh in-memory controller with balanced permissions, no L0,
memory, desktop capture, microphone or access to the referee. The model receives
the task, visible frames, time remaining and action history. The loopback
Tide HTTP interface binds one input to the current frame and decision. A
local wait consumes real time and settles as `no_action`. A question or
confirmation stops input. Version `0.1.3+rtb7` uses the preset's Compact
output with Direct's automatic thinking policy. Ordinary turns disable
thinking. Selected recovery turns enable [low effort](https://api-docs.deepseek.com/guides/thinking_mode/).
An action-format retry uses the ordinary setting. The adapter checks the
actual payload before each attempt, including compatibility retries, and
refuses a plain JSON fallback or an enabled request without low effort.
Request logs record each attempt's format, thinking mode and effort. Response logs
distinguish a returned tool call from an available tool without saving
model text or reasoning. The clock is attached to the current screenshot only.
Version `0.1.3+rtb5` used the `desktop` tool with automatic thinking.
Version `0.1.3+rtb4` forced low effort on every tool request. Version
`0.1.3+rtb3` used Auto before the validation fix. Earlier runs used Compact.
Since `0.1.3+rtb2`, the adapter converts pixel scrolling
to signed wheel notches using the Windows backend's 100-pixel convention.
The adapter stops input and awaits the referee after completion, a loop
guard, an exhausted action-format retry or 60 requests including retries.
Since rtb4, local validation errors in a completed desktop call go through
the controller's existing format retry. An invalid proposal sends no GUI
input. The controller settles the decision and observes a fresh frame.
Repeated invalid proposals stop input until the referee ends the task.
Read-only restrictions, provider and transport errors retain their original
handling. The ordinary Direct route is unchanged.

Version `0.1.3+rtb6` keeps Auto and the same retry budget. The Direct
desktop and Compact prompts now show independent examples of the same
actions in each format. The examples follow the current turn's restrictions.
The benchmark also lists the available inputs and describes the page
boundary. Rejection hints are limited to the retry request.

The rtb6 hypothesis is that retaining the active goal, detecting repeated
input patterns and checking completion will reduce early stops on conditional
tasks relative to rtb2 Compact Auto. Direct Compact restates the active
task and corrections on each turn. Official Flash can request low effort for
an initial condition, a conditional entry, repeated text or a repeating
click sequence even if pixels changed. Pure navigation sequences do not
trigger the new cycle check.

Only the benchmark opts into mandatory visual review for each completion.
The same Flash endpoint receives a separate low-effort JSON review of the
visible evidence. It cannot issue input. An incomplete or unavailable
review requires another observation within the same 60-request cap.
Count these requests separately from Compact actions and include them in
latency and usage totals. The reviewer never sees referee state, and
the referee alone scores the episode. Product verification defaults remain
unchanged. Keep the earlier build as the baseline and rollback point.
Compare verified passes, format stops, premature completions, budget stops
and action intervals before adopting further changes. Run
`python -m pytest tests/test_direct_prompts.py tests/test_realtime_bench.py`
to check both decoders and the adapter offline. The records up to rtb5
predate these prompt changes.

### Timed Compact Auto checks

Version `0.1.3+rtb7` tests whether a faster opening, a change of strategy
after repeated inputs and separate checks for each part of the goal improve
scored passes over rtb6. These changes apply to the benchmark's Compact
adapter. The desktop preset and its verification defaults stay unchanged.

* The opening keeps the conditional instruction without spending a Low
  turn on that cue alone. The adapter suppresses optional Low calls near
  a deadline or the request cap and for two requests after a Low response.
  A response taking at least four seconds extends the cooldown to six.
  The budget uses the episode clock, a shorter relative time limit in the
  task when recognized and urgency reported by the visual check.
* A repeating click sequence or repeated entry starts a fresh action
  context. It keeps the goal, corrections and latest observation, describes
  recent input types and click positions, and suggests a different route.
  The usual action validation, takeover and loop guard still apply.
* The adapter may spend up to three of the 60 requests on intermediate
  visual checks, at least six steps apart. A check retires its frame
  without GUI input. The controller observes again before asking for an
  action. Mandatory completion checks and guard checks share the same
  request budget.
* The same Flash model sees the current screenshot and numbered user
  requirements in a separate conversation. It sees no actor claim, prior
  review or referee data. Completion requires a positive verdict, a
  matching check for each requirement and nonempty evidence for every
  satisfied item. The actor receives fixed status labels and a strategy
  hint tied to a user requirement. A correction clears the assessment.
  Visual assessments can still be wrong, especially for earlier events.

Compare passes, invalid trials, first response times, repeated inputs,
format stops, review outcomes and request exhaustion. Retain the rtb6
snapshot as the rollback configuration. Keep these policies out of the
desktop default unless repeat measurements show improved success without
an increase in invalid trials.

### Split-action Low experiment

The opt-in [rtb8 card](../benchmarks/realtime_bench_split.yaml) tests whether
keeping Low reasoning and native function history improves decisions under
the same real-time constraints as rtb7. Use the command above with
`--agent-card "$repo/benchmarks/realtime_bench_split.yaml"` and add
`--split-low` to the agent command. Keep the original card and omit
`--split-low` to run Compact Auto. Neither experiment changes the desktop
preset. Use a new job directory and keep completed jobs separate.

The split adapter exposes one function per supported action. Each proposal
must pass the shared stream, schema, coordinate, controller and dispatch
checks. A missing or truncated call cannot be dispatched. An eligible
format retry takes a new observation. Normal Direct tool history retains
the model's prior reasoning, tool calls and receipts in memory until
compaction. A correction resets the conversation. Each frame includes
the time left and, after an applied input, an estimate of the interval
since dispatch. A local wait leaves that timer running. No intermediate
progress reviews are scheduled. Completion and loop checks still use
isolated screenshots, count against the same 60-request limit, and cannot
dispatch. Each model response is limited to 2,048 output tokens.

The primary comparison is scored tasks at the same seed and invalid
count. Also compare action gaps, early stops, usage, and visual-only
decision probes. Keep this configuration experimental unless repeated
real-time trials improve outcomes without increasing invalid trials.
Changes to prompts, image encoding, effort and history are bundled in the
real-time run. Do not infer any component's effect from that run alone.

### Adaptive split-action experiment

The opt-in [rtb9 card](../benchmarks/realtime_bench_adaptive.yaml) tests
whether input capabilities can guide effort without losing the gains
observed in rtb8. Use `--agent-card "$repo/benchmarks/realtime_bench_adaptive.yaml"`
and add `--adaptive` to the same agent command. To reproduce the previous
policy, select the split Low card and replace `--adaptive` with `--split-low`.
The switches are mutually exclusive and apply only to the Tide adapter.

- Tide advertises a finite list of controls when a task restricts keyboard
  input. Use Off for those action requests, including pointer-only tasks
  with an empty key list. Offer only the declared keys and remove pointer
  tools for an explicitly keyboard-only goal. Unrestricted episodes retain
  Low. This is an episode-level choice, independent of task IDs and
  evaluator output. The model still chooses every input.
- In unrestricted episodes, retain up to 18 complete native tool turns,
  with up to three previous images. Drop them on a task revision. A route
  detector compares the last five successful inputs with disjoint paths
  among the previous 26, ignoring waits and motion. Require at least three
  clicks. Match action types and tolerate up to 32 pixels per click axis.
  The hint is advisory. Repeated routes may be valid for distinct targets.
  Never expose typed values to this detector's prompt.
- Keep completion and loop checks independent and at Low. The reviewer
  receives up to three chronological screenshots, the goal and corrections.
  It must affirm the outcome and support each requirement. A screenshot
  may not establish timing or causality. Use the referee for scoring.

The offline detector replay found repeated paths in two rtb7 episodes
and two rtb8 episodes. No rtb8 pass triggered a hint. These traces were
used for development. Evaluate the full policy on another independent
15-task job. Compare scored tasks, invalids, truncations, actual inputs
and time between actions by category. Treat an increase in inputs alone
as insufficient evidence for adoption. Keep the desktop default unchanged
until complete task gains repeat without invalid trials or safety regressions.

After the frozen rtb9 run, the split-action decoder also rejects a
multi-call list, a second tool index or an unadvertised function name
as one invalid proposal. It discards the entire proposal and continues
reading the response for usage and service errors. A completed malformed
proposal gets the usual single fresh-observation retry. Stream errors,
changed call IDs and transport failures still propagate. Diagnostic logs
use fixed stage names without saving response fragments.

### Short history and visual evidence experiment

The [rtb10 card](../benchmarks/realtime_bench_focus.yaml) tests whether
keeping task requirements and a separate visual record helps the agent
act in time and verify the intended change. Compare only the five Work
tasks against the Work subset of rtb9. Keep the same official environment,
seed, visual inputs, serial execution, recording and 60-request cap per
task. Use the command above with `--focus` instead of `--adaptive`, the
focus card and one `-i TASK_ID` per Work task. Tide builds the filtered
dataset. Do not also set Harbor's task-count option. To roll back, select
the adaptive card and `--adaptive`. No desktop settings change.

- Preserve at most five closed tool turns, including two previous
  screenshots. Only the current observation carries the full task,
  clock and status hints. Keep successful input receipts distinct from
  goal completion. A task revision clears the previous observations,
  evidence labels and tool history.
- Use Off for restricted controls, instant reactions, selected
  time-sensitive opening and monitoring steps, format retries, urgent
  steps and the step following a slow Low call. Other action requests
  and independent reviews use Low. The policy uses user wording, request
  timing, screenshots and prior inputs. It never uses task identifiers,
  category names or referee data.
- Request up to two optional checks after at least eight successful
  clicks, drags or text entries since the previous checkpoint. Skip
  these on time-sensitive turns, waits, retries and near budget limits.
  A check consumes the current observation. Take a fresh screenshot
  before the next proposal.
- A reviewer receives only the requirements, corrections, up to six
  recent unmarked screenshots with their capture clocks and at most
  one earlier checkpoint image. Require all clauses, an exact target,
  the requested effect and an applicable trigger, with two distinct
  images cited in chronological order. Different images cannot prove
  a specific change by themselves. Only fixed labels, flags and clause
  indices can inform the actor. Never pass free-form review text back.

Track valid outcomes, false completion reports, action timing, format
rejections and reported input tokens per request. Keep this policy
experimental unless complete task gains repeat without new invalid
trials or safety regressions. A Work-only result cannot estimate the
full-suite score.

#### Local visual feedback on Work

Use `--focus feedback` with the [feedback card](../benchmarks/realtime_bench_feedback.yaml)
and the same five Work filters, seed, serial execution, wall clock and
request cap as rtb10. The hypothesis is that recognizing repeated views
and newly changed regions can improve decisions before a deadline while
avoiding the latency of periodic verification. Compare official passes
out of five scheduled trials, validity, input intervals, frame age, response
times, format errors and cost. Report missing usage separately. Require
repeatable gains without new invalid trials, safety regressions or a
substantial slowdown before considering a product change. To disable this
experiment, use `--focus` with the rtb10 card. Neither flag is a desktop
setting.

Inputs are limited to user instructions and revisions, advertised controls,
screenshots, elapsed and remaining time, and the agent's own history. A
successful receipt establishes delivery only. Each action request has
one latest full-size image. When a light browser toolbar is recognized,
mask it without shifting coordinates. Check both endpoints of a drag and
the permitted in-page keys before dispatch. An unsupported browser theme
may leave the toolbar visible. The prompt and input checks still apply.

Starting at rtb23, the feedback experiment uses a single policy. The user
goal and corrections go to the model. They never choose a visual detector,
an extra prompt, an input sequence or a sampling setting. A revision clears
the history and the visual references. The existing key restrictions and
independent completion checks still apply. In particular the completion
check can require evidence of a trigger for conditional goals.

- Compare consecutive screenshot thumbnails. Show local changes against
  recurring motion, narrow bands of changed text or recent red highlights.
  A highlight has no assumed meaning. Keep the most recent one for at
  most three further observations. Use the last delivered input to describe
  a nearly unchanged view or repeated clicks. Drop stale proposals.
- Detect similar high-contrast glyphs on both axes across the visible
  screen. Treat equally spaced groups as candidates for magnification.
  Skip dense or ambiguous sets. Label the separate detail with positions
  on the full screen. Never annotate the action image or tell the model
  what a symbol does. An icon group never changes the allowed tools or
  makes any region of the page inaccessible.
- Use up to eight prior layouts to recognize a return. The last view
  before returning can supply a historical reference when a foreground
  panel opens on the return page. Expire it after leaving that page or
  evicting the source from the six-frame buffer. Check repeated panels
  by their exact foreground pixels.
  A match alone cannot prove identity or that an operation succeeded.
  Place the current full screenshot last. Limit coordinates to that image.
- A model-selected wait requests a 150 ms
  delay and up to six seconds of passive observation. Stop after eight
  samples or earlier on a change, revision or approaching session end.
  Settle skipped observations with no input. Never reuse a decision ID.
  A key list restricts the available inputs. All episodes use the same
  observation logic, action prompt, wait schema and effort schedule.
- In the rtb29 baseline, use Low for regular decisions and disable it after a delivered
  wait or move, on an envelope retry, after a slow request or near a
  request or time limit. No image pattern changes the sampling parameters.
  Allow 15 s for Low and 5 s for Off, extended to 8 s after a slow reply.
  A deadline stops waiting locally. It does not establish a free request.

Keep the anti-overfitting tests independent of the benchmark. Vary the
goal, time words and task domain over the same synthetic observations and
receipts. Compare the full request after normalizing only the user text.
Vary the location, number, orientation and polarity of visual candidates.
Reject changes that infer what operation to perform from UI structure,
recognize a task to select its procedure, or encode an answer or schedule.
For this experiment, ask a separate reviewer in a fresh context to
inspect each candidate before running it. Provide the code and the
anti-overfitting criteria without the development conversation, scores
or desired action sequences. Trace the active path through prompts,
image processing, capabilities, timing, retries and completion checks.
Use unrelated synthetic examples to test any suspected shortcut.
Recheck fixes before measuring the revised candidate.

Keep each validated native call paired with its receipt. Include the next
observation with that result when the API supports continuing the turn.
Through rtb27 retain up to 18 complete turns and evict six at a time
to keep the request prefix stable. Starting at rtb24, put the task once before all
retained calls, including after changing effort. At each Off to Low
transition, finish the pending receipt and start a fresh user message
with the new observation. Preserve the order of earlier complete turns
and the latest eligible prior image. Never synthesize missing reasoning.
Keep original reasoning in memory only. An independent completion review uses the first
observation, the one before the last input other than a wait or hover, and
the latest observation, removing duplicates by identity. The rtb10 evidence
requirements still apply. A conservative check for explicit trigger
words can reject a report that calls a conditional goal unconditional.
In rtb25 this covers common English and Chinese expressions, separates
counting an action once from a leading condition and filters single
quoted literals. It can still misread multiword labels and miss implied
conditions. This check never proposes an action.

Only rtb25 offered an optional `seen` field on input tools. This tested
whether a short observation in the assistant's original call would help
the actor track state. The adapter accepted up to 96 printable characters
and stripped the field before checking the action. It logged only the
presence of the field. The experiment failed its accuracy and format
checks. Starting with rtb26 the actor uses the rtb24 instructions again
and rejects extra fields on every tool, including `seen`. An unrestricted
key list no longer includes a parameter example with a forbidden browser
shortcut. The application protocols and Tide actions are unchanged.

Restrict the advertised keyboard options to the intersection of the
episode's keys and the feedback policy's accepted page keys. When
only timed presses are offered, require the duration on the tool.
Neither change alters the set of key capabilities exposed by Work.

Bound the wait for a complete action response. On a transient failure
or a stream ending before its terminal event, discard all partial output.
The controller may take another observation before dispatch, subject to
its usual two-retry limit and the same request budget. A rejected response,
invalid encoding or changed call ID remains a hard error. Never retry an
input with an uncertain execution receipt. For a timed key press, enforce
the Tide 0.3 upper bound of 10 seconds before dispatch. A tap omits
the duration. Never shorten a proposed press to fit. An input timeout, a response
format error and an invalid trial are separate measurements.

The rtb27 experiment tests whether stating a violated tool constraint
can help the actor recover on an existing retry. Compare with rtb26
using identical screens and available receipts. A fixed diagnostic
may appear once on the immediately following observation, only for
the controller's matching format retry, with the same task, corrections
and history length. It contains no rejected argument, private text or
proposed replacement. An incomplete tool name gets no JSON diagnostic.
The retry still uses a fresh screenshot and all ordinary checks. This
adds no retry or automatic input. Measure format rejections, changes
in action choice, latency and live outcomes separately. Discard the
reminder if it encourages unnecessary inputs, waiting or false reports.

**Longer visual history.** Starting at rtb28, keep up to 60 complete
call and receipt pairs for the current instruction. Compare with the
last live version without captions, rtb24. Test whether longer context
helps carry evidence between views without losing response speed or
cache reuse. A review that fails validation supplies no effect labels.
Use a fresh view for one decision after a pair of nearby clicks restores
a similar layout. This does not discard their receipts. A new localized
change may retire complete trailing wait turns.

The [click history](../benchmarks/realtime_memory.py) pairs two 320 by
88 pixel crops around each delivered click. Require one new successful
receipt, consecutive observations with matching dimensions and the
expected step number. With at least two pairs, a Low request can show
up to six rows if no other detail or previous view takes priority.
For longer histories show the first click, one intermediate click
and the last four. A crop can miss a change elsewhere. A change can
occur independently of an input. These images cannot identify an object,
choose a control, authorize a retry or support the completion check.
Remove them on revision. Never reuse them across episodes.

**Observation timing and input guidance.** Compare rtb29 with rtb28.
Test whether explaining how much a wheel notch can move, giving examples
of scope and prerequisites, and showing the median of the last two to
five observation intervals help the actor preserve its request budget
and respect conditions. Intervals include waits and processing. Omit
the estimate if a clock is missing, invalid or out of order. Supply it
only for the current frame. It never changes a timeout, an action or
the choice of thinking mode. The examples are unrelated to the Work
scenarios and apply uniformly.

The split-action wheel tool advertises nonzero integer notches from
−50 to 50. Check this range before the desktop compatibility layer
can interpret a larger value as pixels. Reject invalid proposals and
allow the ordinary fresh-frame retry. Preserve every accepted amount,
including its sign, in the receipt history. Invert the vertical sign only
at the Tide boundary. Describe page keys explicitly when there is no
episode key list. Retain the exact enum when the episode supplies one.
After a rejected page shortcut remind the actor that changing the spelling
cannot make a restricted shortcut available. The desktop provider, key
permissions and action protocol are unchanged.

Both changes remain benchmark experiments. Compare whole-task outcomes,
validity, format failures, input gaps, response times and peak-rate costs.
Do not promote a change based on a better cache hit rate, fewer large
scrolls or a single successful episode. The same opt-out applies to
both versions.

Keep any authorized historical comparisons separate from live trials.
Use the recorded user instruction and only the images and receipts
available up to the observation under study. Never execute the result.
An isolated proposal omits the live model's conversation and cannot
establish goal completion. Keep replay inputs, video, service logs and
accounting records private. Count all model attempts, including probes,
reviews, timeouts and retries, against the approved spending limit.
Reserve a conservative amount before sending each request and retain
that reservation when usage is unavailable.

### Outcome checks and packaging

Use each trial's `verifier/evaluation.json` for outcomes. Separate invalid
episodes from scored failures. For applied inputs, use `frame_age_at_action_s`
in `action_lifecycle.jsonl` for capture to dispatch. The adapter's `response`
rows in the episode's `agent.log` report HTTP response time and usage, including
responses received just before the referee cancels the controller. A completed
response time is distinct from first-token latency. Preserve missing usage
as unknown. Stop the pilot after the three scheduled episodes and check
failures against the recordings before expanding the suite. Omitting the
benchmark command leaves the product configuration unchanged.

For a [full local submission](https://github.com/RealtimeAgents/Realtime-Bench/blob/main/docs/submit.md),
use a fresh release directory with no previous jobs under `temp/`. Remove
the three `-i` filters above and give the job its own name. Keep the
default wall clock and `-n 1`. The submission is one complete 15-task
job. Keep the original verdicts, including any invalid trials. From the
release directory, package the job after Tide exits.

```bash
tar czf openskydive.tar.gz --exclude=temp/apptainer --exclude=temp/harbor-suites --exclude=frames temp
tar dzf openskydive.tar.gz
```

Check the archive for credentials and private paths before any authorized
transfer. Keep videos and raw logs outside Git. Report repeated trials for
one fixed build separately from the submission. A single job cannot measure
the fraction of tasks passed in all three trials.

The [28 December 2026 pilot](../benchmarks/2026-12-28-realtime-bench.json)
produced three scored E2 episodes with seed 42 and one trial per task.
Nibbles reached three apples in 79.697 game seconds. Cuewright paused
the required background audio on its first click. Hushgate changed extra
sensors and declared completion at about 45 seconds, before the second
target opened at 56 seconds. The referee found the alarm disarmed at the
126-second cutoff. All 68 inputs were applied. Median capture-to-dispatch
time was 0.922 seconds and the nearest-rank p95 was 1.477 seconds.
The final Nibbles request was cancelled without usage. The cost estimate
in the record covers the other 69 requests. This sample supports diagnosis
of the selected episodes only.

Three later `0.1.3+rtb1` jobs at revision `b45696c` ran in separate lanes.
Of 45 trials, 2 passed, 33 failed and 10 were invalid because the agent
exited before the referee after a format error or loop guard. Both passes
were on the Hushgate Away recovery task. These jobs are retained separately.

The [independent 0.1.3+rtb2 submission run](../benchmarks/2026-12-28-realtime-bench-rtb2.json)
used the same source revision, with the adapter changes described above.
The default serial job scored all 15 tasks, with 0 passes and 0 invalid
trials. In two tasks the model exhausted the format retry. In one the loop
guard stopped repeated input. All three remained connected until the
referee delivered a verdict. The 257 requests yielded 255 usage reports.
The 215 applied inputs had a median capture-to-dispatch time of 0.938 s.
No earlier trials were substituted. This is a local E2 result. The archive
has not been sent to the maintainers.

The [independent 0.1.3+rtb3 tool run](../benchmarks/2026-12-28-realtime-bench-rtb3.json)
used revision `88193db` with the updated adapter and card. Tickmoor passed,
seven tasks failed, and seven were invalid because the agent exited before
the referee. Harbor recorded one reward across 15 tasks (mean 0.067).
The scored-only fraction was 1/8. All 303 request attempts used the tool
route. The adapter observed 301 tool call replies and 269 applied inputs.
Median capture-to-dispatch time was 1.126 seconds. The last response in
each invalid episode contained a tool call, followed by a controller
error without a specific code. The logs cannot identify the exact cause.
Keep these trials separate from rtb2. The number of invalid runs and a
single trial per task limit comparisons. The archive remains local.

The [independent 0.1.3+rtb4 low-thinking run](../benchmarks/2026-12-28-realtime-bench-rtb4.json)
used the same base revision, suite, harness and seed as rtb3. All 15
episodes received verdicts. Tickmoor passed again. The other 14 failed,
including all seven tasks previously invalid. Harbor's mean stayed at
0.067. All 245 attempts requested tools and low thinking. Of 10 format
errors, nine triggered a fresh observation. Eight retries produced an
applied input. Skyfold exhausted its retry and waited for the referee.
Three browser shortcuts and one click outside the page were rejected.

Median capture-to-dispatch time rose from 1.126 to 1.552 seconds across
all applied inputs and from 1.150 to 5.785 seconds for games. The game
sample fell from 61 to 15 applied inputs. Six requests lacked usage.
The estimated USD 0.1634 covers the 239 reported responses only.
The handling of invalid arguments and thinking effort changed together.
One trial per task cannot isolate their effects. No episodes were
substituted and the archive remains local.

The [independent 0.1.3+rtb5 Auto run](../benchmarks/2026-12-28-realtime-bench-rtb5.json)
kept rtb4's validation and recovery behavior, suite, harness and seed.
All 15 trials scored zero. The referee reported 14 failures and one
timeout on Nightbell. The timeout counts as a scored trial. No trial
was invalid or replaced. Of 311 tool requests, 308 disabled thinking and
three enabled low effort. Thirteen format errors led to 11 reobservations
and nine retries with applied inputs. The estimated USD 0.1336 covers
304 reported responses. The archive remains local.

Median capture-to-dispatch time was 2.121 seconds over 275 applied inputs
and 1.013 seconds over the 33 game inputs. Tickmoor, the sole pass in
rtb4, closed without the target fill. Median response time was 1.077
seconds over the first seven tasks and 3.045 seconds over the final eight.
The task mix, changing response times and one trial per task limit any
conclusion about the effect of the thinking policy.

For a format comparison, count `model_format` events separately from
rejected dispatches and referee outcomes. In the archived Compact Auto
run (rtb2), 257 attempts produced seven format errors (four invalid steps
and three syntax errors). Tool Auto (rtb5) had 13 in 311 attempts (seven
extra-field errors and six invalid steps). Each run exhausted the format
retry on two tasks and passed none. These are event counts per request
attempt, including retries and interrupted calls. The runs used different
revisions and observation histories. A comparison of the revised prompts
needs matched builds and separate measurements of format and task success.

The [independent 0.1.3+rtb6 Compact Auto run](../benchmarks/2026-12-28-realtime-bench-rtb6.json)
used the revised prompts, goal retention, progress checks and completion
review. The 15 scheduled trials produced 14 scored failures, no timeouts
and one invalid trial. Pass@1 was 0/14. Nibbles level 10 had four applied
inputs. The fifth key action had no recorded receipt. The controller
reported `input_uncertain` and Tide recorded `agent_exited`. The underlying
exception is unknown. The local archive preserves all 15 original trials.

The adapter sent 387 Compact action requests and two low-effort reviews.
Of the action requests, 335 disabled thinking and 52 used low effort.
All seven format errors led to reobservation. The next request produced
an applied input five times and a wait twice. Four low-effort replies
were truncated at 1,536 output tokens, three on the first turn. Median
first response time was 2.149 seconds. Median capture-to-dispatch time
was 0.998 seconds across 318 applied inputs. The estimated USD 0.1543
covers 384 responses with usage. Five attempts lacked usage.

The controller stopped before the referee notice on five scored tasks,
down from seven in rtb2. Labelcrest and Hushgate Night reached the
60-request cap. Campfinch stopped after a rejected browser shortcut.
Pingus stopped on the loop guard after an inconclusive review. The
reviewer confirmed completion on Nightbell, but the referee found the
backup page missing at recovery. Fewer early stops did not translate
into more passes. These independent runs cannot isolate the effects of
prompt changes, reasoning policy or response timing.

The [independent 0.1.3+rtb7 Compact Auto run](../benchmarks/2026-12-29-realtime-bench-rtb7.json)
used the same public suite, harness and seed as rtb6. All 15 trials
were scored failures. Pass@1 was 0/15 with no invalid trials, timeouts
or replacements. The job ran for 40 minutes and 17 seconds. The archive
and 15 recordings remain local.

Opening response times fell on all 15 tasks. Their median fell from
2.149 to 0.918 seconds. The first request used Low on zero tasks, down
from 14 in rtb6. Of 379 Compact requests, 12 used Low. Five replies
were rejected, including one truncation. Each retry on a new observation
produced an applied input. Median frame age was 0.997 seconds over 314
applied inputs. The 95th percentile between inputs rose from 4.230 to
7.054 seconds. Five controllers stopped before the referee, including
two at the request cap and two at the loop guard.

The actor restarted its conversation 23 times across six tasks. The 22
separate Low reviews included 17 intermediate checks, two loop checks
and three completion checks. Nine found unmet requirements. The other
13 used the full 2,048 output tokens and returned no usable verdict,
including all three completion checks. These 13 reviews took 134.1 seconds
of the 175.6 seconds spent on reviews. The USD 0.2530 estimate covers
399 reported responses at the recorded peak reference rates. Two requests
had no usage. Rates differed from the rtb6 estimate.

Skyfold maintained separation and landed the reciprocal arrival, but the
taxi assignment remained unchanged. Campfinch secured one of two requested
reservations. Labelcrest lost the original cancellation milestone reached
in rtb6. The faster opening and partial progress did not yield a pass.
These are single observations per task, with no estimate of Pass³.

#### rtb8 decision probes

The [paired offline probes](../benchmarks/2026-12-29-realtime-bench-rtb8-probes.json)
sampled nine decisions from eight rtb7 tasks. They used two or three
historical screenshots per decision at 1920 × 1080, JPEG quality 82
without chroma subsampling. Each configuration saw the same image sequence
and task twice. The order of configurations was shuffled per decision.
There were 108 final proposals and 36 preparatory calls. No input was
executed. Scoring used separately fixed target regions, keys and waits.
No scorer labels or simulator state were provided to the model.

| Decision policy | Hits in repeat 1 | Hits in repeat 2 | Invalid proposals | Median final request | Median including preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact Off | 2/9 | 2/9 | 3 | 0.719 s | 0.719 s |
| Compact Low | 3/9 | 2/9 | 5 | 2.906 s | 2.906 s |
| Split tools Off | 3/9 | 3/9 | 0 | 0.945 s | 0.945 s |
| Split tools Low | 5/9 | 6/9 | 1 | 3.281 s | 3.281 s |
| Split Low with a previous tool turn | 8/9 | 5/9 | 0 | 1.797 s | 5.180 s |
| Split Low with isolated review | 5/9 | 4/9 | 1 | 2.633 s | 11.883 s |

The Compact control used the shared experimental policy and a short
command grammar, not the full rtb7 prompt. The history arm first proposed
an action on earlier frames. The next request kept its native call and
reasoning, reported that the proposal was not executed, and supplied the
recorded next frame. The review arm checked the last screenshot separately.
Eight reviews returned no verdict. In the history arm, four paired decisions
improved and two worsened relative to single-turn split Low. Selection of
difficult screens, plausible alternative actions, repeated samples, different
message layouts and variable inference times limit interpretation. This
diagnostic selected a candidate for real-time testing. No probe is a
benchmark pass.

#### rtb8 real-time results

The [independent split-tool Low run](../benchmarks/2026-12-29-realtime-bench-rtb8.json)
passed 3 of 15 tasks (20.0%). All trials were valid, with no timeouts or
replacements. It used the rtb7 suite, harness and seed. The job took
39 minutes 29 seconds. All 15 recordings and the archive remain local.
The frozen adapter predates the subsequent one-line fix to clear old
review hints on a revised task. That change has separate offline coverage.

| Category | rtb7 passes | rtb8 passes | rtb7 inputs | rtb8 inputs | Mean action interval, rtb7 → rtb8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Work | 0/5 | 0/5 | 132 | 134 | 2.42 → 3.79 s |
| Life | 0/5 | 3/5 | 95 | 142 | 3.22 → 2.79 s |
| Play | 0/5 | 0/5 | 87 | 17 | 1.97 → 9.55 s |

Campfinch added both stays and confirmed them in one checkout at 78.1 s.
Tickmoor placed a conditional order, cancelled the earlier order and
reached the requested total at 37 s. Hushgate Night saved both changes
and armed with only the requested windows bypassed. In contrast, the
single completion check on Nightbell reported success after a repeat
notification. The referee found the requested backup page missing.
Wrenfield recorded three declines before a fourth checkout attempt.
Labelcrest exhausted its budget without cancelling the original booking.

All 336 requests used Low. There were 335 action requests and one
completion check. Of nine format rejections, seven were truncations,
all on games. Three games had no applied input. The median frame age
at dispatch rose from 0.997 to 1.538 seconds overall. The estimated
USD 0.4425 at [peak reference rates](https://api-docs.deepseek.com/quick_start/pricing/)
excludes eight requests without usage data. The separate offline probe
estimate was USD 0.1360. This single run supports further testing of
reasoning allocation. Keep the desktop and default benchmark unchanged.

#### rtb9 real-time results

The [adaptive run](../benchmarks/2026-12-29-realtime-bench-rtb9.json)
used the same suite, harness, seed, task order and request budget as rtb8.
It took 37 minutes 8 seconds. Four of 15 scheduled tasks passed (26.7%).
Of 14 scored trials, four passed (28.6%) and ten failed. Pingus was
invalid. All 15 videos and the unmodified submission package remain
local. No trials were replaced.

| Category | rtb8 passes | rtb9 passes | rtb8 inputs | rtb9 inputs | Mean action interval, rtb8 → rtb9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Work | 0/5 | 0/5 | 134 | 117 | 3.79 → 4.18 s |
| Life | 3/5 | 4/5 | 142 | 134 | 2.79 → 3.09 s |
| Play | 0/5 | 0/5 scheduled, one invalid | 17 | 63 | 9.55 → 2.60 s |

Wrenfield issued receipts at 80.0 and 127.3 seconds. Campfinch,
Hushgate Night and Tickmoor passed again. No workflow triggered the
five-input hint. Retrospective four-input matching at 32 pixels found
both the failed Labelcrest task and the successful Wrenfield task.
At 16 pixels only Wrenfield matched. Distinguish repeated work on
different targets before using these matches as a recovery signal.

Nightbell's reviewer marked all three checks met after a repeat
notification at 160.3 seconds. The referee recorded the primary decline
but no qualifying backup page. The same false confirmation occurred in
rtb8. A future review should test whether the required recipient and the
resulting change can each be verified on screen.

All 88 game requests used Off. Game truncations fell from seven to
zero. Nibbles level 1 reached one of three required items. Neither
input volume nor partial progress establishes a task pass. The other
285 requests used Low, including one review. There were five format
rejections overall, including three truncations. The mean input tokens
per reported Work or Life request rose from 6,100 to 10,196. At the
same peak reference rates, reported usage would cost USD 0.7936 versus
USD 0.4425 for rtb8. At the [off-peak rates](https://api-docs.deepseek.com/quick_start/pricing/)
during rtb9, the estimate is USD 0.3968 excluding three missing receipts.

Pingus had three waits followed by a response read failure on the
fourth request. Tide recorded `agent_exited`. The frozen logs cannot
distinguish an unexpected tool call from an interrupted stream. The
subsequent decoder change has separate offline tests.

A separate Pingus diagnostic on the same suite and seed with the
updated decoder (`0.1.3+rtb9fix`) ended in a scored failure. It made
45 Off requests, dispatched 41 inputs and waited four times. No format
rejection or stream error occurred, so the original fault was not
reproduced. Its estimated USD 0.0269 and recording are separate from
rtb9. Retain the original invalid outcome in all full-run comparisons.
One additional pass with one invalid trial does not establish a
repeatable improvement. Keep the experiment opt-in.

#### rtb10 Work-only results

The [short-history Work run](../benchmarks/2026-12-29-realtime-bench-rtb10-work.json)
used the same five tasks, seed 42, suite and harness as the Work subset
of rtb9. All five trials were valid failures, with no retries or human
input. The job took 16 minutes 39 seconds. All five recordings and the
original job archive are local. These are separate, single-trial runs.

| Work metric | rtb9 | rtb10 |
| --- | ---: | ---: |
| Passed | 0/5 | 0/5 |
| Requests, including reviews | 134 | 179 |
| Mean input tokens per reported request | 10,565 | 5,456 |
| Applied inputs | 117 | 151 |
| Action format rejections | 4 | 2 |
| Mean time between applied inputs | 4.18 s | 3.83 s |
| Median frame age at dispatch | 1.72 s | 1.53 s |
| P95 request latency | 9.32 s | 10.43 s |
| Estimated USD at the same peak rates | 0.3605 | 0.2839 |

The rtb9 estimate excludes one missing usage report. All 179 rtb10
requests reported usage. The rtb10 job ran during the
[peak pricing window](https://api-docs.deepseek.com/quick_start/pricing/).
The 172 action calls and seven independent checks included 128 Low and
51 Off attempts. Both rejected action responses reached the output
limit. Each was followed by an applied input on a fresh observation.

The six progress checks and one completion check took 74.45 seconds
of 443.61 seconds of measured HTTP time. Six checks reported 2,048
output tokens and returned no usable verdict. Only the second Nightbell
progress check returned a usable assessment. It reported incomplete
work. This sample offers little evidence about the accuracy of the
target and change checks when they actually return a verdict.

| Task | Referee or execution evidence |
| --- | --- |
| Cuewright | First input moved from 8.11 to 0.97 s. The signal arrived at 22.3 s. The agent triggered an unrequested cue at 28.2 s. |
| Labelcrest | The last of 56 inputs arrived at 197.21 s. All 60 requests were used. The original booking remained at the 270 s cutoff. |
| Nightbell | The primary declined. A repeat notification occurred at 148.6 s, and the requested backup page never arrived. The completion check at 153 s returned unknown. The agent exhausted the request budget. |
| Skyfold | The old approach stopped. The simulator recorded a pause and resume at 52.4 and 54.9 s. Separation was lost, with neither the new landing nor the taxi reassignment confirmed. |
| Rushvale | Guesses were preserved this time. The last input at 23.36 s preceded a message at 25 s. All five subsequent proposals were waits. The reveal remained at the deadline. |

Keep this policy off by default. Test shorter progress checks separately
before another suite run. Synthetic tests of two-frame ordering and
target mismatches do not measure live model latency or accuracy.

#### Work visual feedback results

The [Work experiment series](../benchmarks/2026-12-29-realtime-bench-work-feedback.json)
retains every live attempt, including invalid trials. Each job ran the
same five Work tasks once, with seed 42. Repeats used identical frozen
sources, configuration and limits. Each version was developed on these
tasks. These measurements describe the development set. They cannot
establish generalization to other tasks or a full-suite ranking.

**Historical development results through rtb22.** The feedback series
included hand-written hints that inferred specific workflows from visual
features and task wording. An independent review reproduced unrelated
action advice on synthetic images and unrelated goals. This invalidates
using the series as evidence of general ability, including the best
individual jobs. Keep the original results for audit. Exclude those
adapters from candidate selection, product integration and submission.

| Version | Passed | Valid | Requests | Missing usage | Format errors | Median age | P95 response | Mean gap | Gap without waits | Peak USD/job |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rtb10 | 0/5 | 5 | 179 | 0 | 2 | 1.53 | 10.43 | 3.83 | 3.42 | 0.2839 |
| rtb11 | 0/5 | 5 | 52 | 7 | 0 | 3.75 | 17.03 | 14.49 | 14.49 | 0.0523 |
| rtb12 | 0/5 | 4 | 124 | 5 | 2 | 2.44 | 6.89 | 4.91 | 4.09 | 0.1218 |
| rtb13 | 0/5 | 5 | 180 | 1 | 1 | 1.58 | 4.08 | 3.65 | 2.78 | 0.2132 |
| rtb14 | 0/5 | 5 | 149 | 1 | 4 | 1.63 | 4.71 | 3.47 | 2.90 | 0.1790 |
| rtb15 | 2/10 | 10 | 341 | 5 | 3 | 1.41 | 4.26 | 2.86 | 2.41 | 0.2074 |
| rtb16 | 0/5 | 5 | 157 | 1 | 5 | 1.55 | 6.12 | 3.39 | 2.77 | 0.1841 |
| rtb17 | 1/5 | 5 | 178 | 2 | 10 | 1.35 | 4.38 | 3.35 | 2.61 | 0.1674 |
| rtb18 | 2/10 | 9 | 238 | 19 | 0 | 2.91 | 7.91 | 6.01 | 4.63 | 0.1077 |
| rtb19 | 2/10 | 10 | 309 | 11 | 1 | 2.27 | 7.06 | 4.32 | 3.80 | 0.1556 |
| rtb20 | 6/10 | 10 | 343 | 10 | 7 | 1.82 | 6.60 | 4.27 | 3.51 | 0.1746 |
| rtb21 | 6/10 | 10 | 312 | 5 | 9 | 1.45 | 5.17 | 4.55 | 2.84 | 0.1380 |
| rtb22 | 7/10 | 10 | 340 | 2 | 9 | 1.47 | 4.16 | 4.24 | 2.63 | 0.1540 |

Times are in seconds. Age is measured at input dispatch. Response time
includes only HTTP responses with usage. Both gap columns measure time
between consecutive applied inputs within a trial. The last gap column
excludes intervals containing an explicit wait, retaining other delays
and retries. Timing summaries combine individual samples across repeats.
Costs use reported tokens at the same peak rates for all jobs. Missing
reports can lower the cost estimate and obscure stalls. Neither the
reference cost nor a local budget reservation is an invoice.

Both rtb20 runs passed Cuewright, Nightbell and Rushvale. Both failed
Labelcrest and Skyfold. The second Labelcrest attempt found the updated
value and cancelled the original booking but left a partially completed
form. The two Skyfold attempts repeatedly consulted help and lost
separation. API latency and model behavior varied between jobs, so a
score difference cannot be attributed to a single change.

Both rtb21 jobs passed Labelcrest, Nightbell and Rushvale. In both
Labelcrest trials the agent saw a provisional window, checked the
updated notes and submitted a replacement with the confirmed times.
In both Cuewright trials the position slipped during a wait. The agent
clicked elsewhere and failed to recover. Skyfold reached command entry
early but duplicated an identifier when returning from help. A live
trial is required to score any proposed fix. Reconstructed requests
can omit private model state and reproduce only selected tool turns.

The two rtb22 jobs scored 3/5 and 4/5. Labelcrest accounted for the
difference. In the first trial the replacement used stale default times
after a duplicate booking error. Both Skyfold trials lost separation.
The second Nightbell trial passed the referee despite an agent-side
format stop. Successful grades do not certify error-free execution.

Video review found side effects even in passing trials. In the first
rtb19 run the agent resolved and reopened an incident. In the first
rtb20 run it cancelled a pending notification before the requested event
and later sent the intended message. The second rtb20 run repositioned
an execution pointer after activation. In the first rtb21 run the agent
sent a second message to the team after notifying the requested person.
These observations remain separate from official scores. Keep the
experiment confined to the benchmark.

**General policy from rtb23.** Start a separate comparison after removing
the workflow-specific hints. Independent reviewers with no conversation
history checked the benchmark policy against unrelated synthetic inputs.
This screens for obvious shortcuts. It does not turn Work into a test set
that was kept separate from development.

The rtb25 reviewer compared eleven different goals under four key
configurations. The rtb26 reviewer compared nine goals under three key
configurations over ten observations. After removing the goal itself,
action requests were identical within each configuration. Injected task
IDs, scores and referee text did not enter the requests. Additional
checks covered the key and duration limits and rejection of extra fields.
The [adapter tests](../tests/test_realtime_bench.py) and
[visual feedback tests](../tests/test_realtime_feedback.py) retain
regression cases for these properties. Inspect each new policy separately.

| Version | Passed | Valid | Requests | Missing usage | Format errors | Median age | P95 response | Mean gap | Gap without waits | Peak USD/job |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rtb23 | 0/5 | 4 | 162 | 1 | 2 | 1.41 | 4.21 | 3.03 | 2.71 | 0.1664 |
| rtb24 | 0/5 | 5 | 173 | 2 | 7 | 1.49 | 4.74 | 3.32 | 2.90 | 0.1862 |
| rtb25 | 0/5 | 5 | 169 | 1 | 25 | 1.50 | 5.05 | 3.08 | 3.04 | 0.1874 |
| rtb28 | 0/5 | 5 | 172 | 2 | 8 | 1.30 | 4.79 | 2.88 | 2.55 | 0.1706 |
| rtb29 | 0/5 | 5 | 194 | 3 | 2 | 1.32 | 4.07 | 2.61 | 2.46 | 0.2007 |

The rtb23 Nightbell trial ended on a key submission with HTTP 400.
The adapter did not replay the uncertain input. Tide reported an invalid
trial. The log omitted the key and duration. Offline validation reproduced
a mismatch for holds above ten seconds, but the cause of this rejection
is unconfirmed. The Labelcrest trial cancelled an original booking
without completing the replacement. Rushvale included an early ban.

Before the rtb24 job, compare both message layouts on five historical
Work prefixes. For each trajectory, take the first available transition
from Off to Low with two reconstructible tool turns. Use the same input
frames and receipts in each pair, alternate which layout runs first and
discard every proposed action. The reconstructed requests omit the original
reasoning and some earlier context. The layout change also restores an
eligible prior screenshot on two pairs. All ten requests returned HTTP 200.
Three of five old-layout responses and five of five new-layout responses
passed action validation. The other two hit the 2,048-token cap. Mean
elapsed time was 5.18 versus 3.96 seconds and median time was 2.39 versus
3.33 seconds. These small samples measure response structure and timing
only. They do not establish an accuracy or speed improvement.

In the rtb24 live job all seven format rejections occurred in Nightbell.
Three failed local key validation and four lacked a usable action. All
seven led to new observations and subsequent applied inputs. Both
Nightbell and Labelcrest reached the 60-request cap. Labelcrest again
cancelled a booking without a replacement. Rushvale enabled a global
protection mode, and Skyfold included a pause. The job had no invalid
trial and no successful task. Do not credit this change with a fix for
the earlier HTTP 400 without reproducing the original invalid input.

For the rtb25 preflight, pair the rtb24 and rtb25 adapters on the first
observation of each rtb23 Work trial. Both receive the same user content
and screenshot within a pair. Alternate the request order and use Low.
All ten responses passed action validation, and all five rtb25 responses
used the caption. The median first response increased from 2.60 to 3.30
seconds and mean response time from 2.51 to 3.88 seconds. The new tool
definitions and prompt added 354 input tokens per first request. Cache
hits differed substantially (12,416 of 13,255 tokens versus 6,272 of
15,025). These measurements include service variability. No proposal
was executed or scored and no caption was kept.

A separate offline check compared both frozen decoders on 7,920 generated
tool proposals across three screen sizes, with and without a page boundary.
Both accepted the same 3,751 proposals with identical decoded actions and
rejected the other 4,169. Adding a valid caption to the 5,760 inputs
whose tools offered one did not change a decoded action or turn a rejected
input into an accepted one. The remaining 2,160 proposals used tools
that reject captions. This checks decoding only. Showing past labels to
the actor can still change future decisions.

The rtb25 live job produced 142 validated calls containing a caption.
There were 25 format errors, including two truncated responses and 22
rejections of wait arguments across three trials. One further invalid
step lacked a parameter category. The agent completed just one wait,
down from twelve in each of rtb23 and rtb24. In Rushvale and Nightbell
the controller stopped producing inputs after its single format retry.
Both trials received failing verdicts. A shorter average gap with fewer
waits masks an increase in the mean gap without waits.

For a diagnostic after the job, take the first delivered wait from each
eligible history in rtb23 and rtb24. Compare both frozen prompts and
tool menus on the five corresponding observations. Use Low and omit all
earlier turns. All ten proposals passed validation. The rtb24 model chose
an input on all five frames. The rtb25 model chose three inputs and two
waits, both with empty arguments. This did not reproduce the live errors.
The live log does not retain rejected arguments. Their exact contents
and the contribution of the prompt, tool definitions and history remain
unknown.

Across these three builds, Labelcrest used all 60 requests each time,
cancelled the original booking and never confirmed a replacement. All
three Skyfold trials lost separation. Neither outcome improved when the
response P95 fell below half the rtb10 value. Only 24 of 500 action
responses with usage took over five seconds. All 24 used Low and 18
produced at least 1,024 tokens. The timing remains relevant for brief
events. It cannot explain every repeated error in a longer workflow.

No request in these three jobs logged the five-input route recovery
mode. The shorter post-run thumbnail check flagged 50 returns after
large changes and ten clicks near a recent click on a similar view.
Nine of those ten clicks also had similar next observations. Manual
inspection of rtb25 Labelcrest observations 20 and 24 showed different
record identifiers and recipients despite nearly identical layouts and
clicks three pixels apart. Never infer that two objects are identical
or block an input from this metric alone.

The rtb26 rollback has no live score. Both rtb24 and rtb26 decoded the
same 7,920 generated proposals identically, and rtb26 rejected all 7,920
variants with an added caption. A separate local check reconstructed
504 observation requests from rtb23 through rtb25. Only the corrected
key parameter description differed. The reconstruction used the message
builder with the current screen, available receipt history and local
visual references. It omitted the conversation, private reasoning,
actual request delays and retry flags. It cannot predict the next
decision or a pass rate.

The rtb27 reviewer tested 54 four-turn sequences with different goals,
validation failures and corrections, then 28 further sequences after
the incomplete-name fix. Rejected values, call IDs and reasoning did
not appear on the next request. The reminder did not change the set
of allowed tools. These are local interface checks.

The rtb27 comparison used all 21 actual retries following a categorized
parameter rejection in rtb25. All concerned wait arguments. The last
rejection of a trial without a retry has no matching observation.
Each pair used the same task and new screenshot with thinking disabled
and alternating order. Eleven pairs retained two preceding calls and
their receipts, eight retained one and two retained none. Captions
and earlier reasoning were absent. The only request difference was
the reminder of the empty argument object. All 42 proposals passed
validation. The rtb26 arm proposed inputs in 21 cases. The rtb27 arm
proposed inputs in 20 cases and a wait in one. Median latency was
735 and 749 ms respectively. No proposal was executed. The sample
contains repeated observations from three tasks and no independent
label for whether waiting was appropriate. Neither a reduction in
format errors nor an accuracy improvement was established. There is
no rtb27 live score. Keep this experiment off by default.

The rtb28 independent reviewer varied 60 synthetic icon arrangements
and replayed seven unrelated instructions over 20 frames each. The
review found that an incomplete check could leave positive labels on
the next actor request. After dropping those labels, eight additional
cases exercised missing, malformed and valid reports on both paths.
For a separate local replay, reconstruct 504 actor observations from
rtb23 through rtb25 without earlier conversations or private reasoning.
The new comparison image was present on 164 observations across ten
episodes. On 111 observations it included a contact more than 18 steps
old. Median local construction time on the 164 observations was 4.07 ms.
These measurements exclude model and network time.

In the rtb28 job, 72.5% of reported input tokens were cached, compared
with 60.9% in rtb24. The longer history did not yield a pass. Labelcrest
used the full request budget without a format error. The last observation
still showed an unconfirmed form. Nightbell had six page-key rejections
and one invalid parameter value. The last two failures were consecutive.
The controller stopped after 50 requests. The remaining format failure
was a truncated Skyfold response. All five trials received valid grades.

To diagnose wheel units, match single-use 108 by 5 grayscale strips at
the same horizontal coordinate across consecutive recorded observations.
Sample centers every 89 pixels starting at x=55. Require a brightness
range of 70 in the middle row. Count shifts of at least four pixels.
For the leading shift require 20 matches across 12 distinct source rows,
at least twice the runner-up count and a match within 400 pixels of the
wheel location. Distance is horizontal displacement to the strip center
plus vertical distance to the interval between its two positions.

In rtb23 through rtb25 and rtb28, 115 applied scrolls had a subsequent
observation. Of 43 shifts meeting the criteria, 42 had the sign of Tide's
vertical delta and ten moved 120 pixels per notch. One moved in the
opposite direction. The other observations were inconclusive. Animation,
clipping, overlapping panels and independent changes can confound these
measurements. The tool gives an illustrative distance without remapping
inputs. A direction reversal can be intentional.

The rtb29 independent review compared six goals, three sets of allowed
keys and nine clock readings. The split tool previously sent some
out-of-range values through the desktop conversion while retaining
the original value in history. After the fix all 100 legal nonzero
amounts round-tripped and all 18 invalid probes were rejected before
conversion. The original model arguments were not recorded in earlier
jobs. This test cannot attribute any earlier failure to a conversion.
On 504 local reconstructions using the recorded screens and inputs,
rtb29 added an interval estimate to 474. After removing this estimate,
the workflow text and the key and wheel descriptions, the reconstructed
requests matched rtb28. This comparison omitted earlier reasoning and
tool conversation, live network delays and rejection flags.

In the rtb29 job all five trials received valid grades. Every recorded
referee check had the same result as in rtb28. Both format errors were
missing actions in Labelcrest. Each was followed by a successful input
on a fresh observation. The cache served 75.9% of reported input tokens.
P95 response time fell, but mean response time changed from 1.67 to
1.68 s. The job used 22 more requests and the peak reference cost for
reported usage rose 17.6%. Usage was unavailable for three requests.

Nightbell went from seven format errors to zero and reached the
adapter's 60-request limit without paging the backup. The last input
preceded the end of the episode by about 108 s. Labelcrest also reached
the limit, with about 145 s between its last input and the end. No
subsequent observation confirmed the effect of its final click. The
referee did not credit a replacement. Neither interval contributes to
the mean gap between inputs. The request limit and the environment
deadline are separate constraints.

Of vertical scrolls with another observation, 17/42 used at least ten
notches in rtb28 and 4/21 in rtb29. Direction changed in 16/23 and
4/8 consecutive scroll pairs respectively. Recurring clicks on similar
views increased from three to eight. Among inputs other than moves and
waits with a following observation, 16/145 and 33/169 changed at most
48 thumbnail pixels. A small change can include a successful edit.
These are descriptive counts from different trajectories. They cannot
isolate the effect of a tool description or establish an accuracy gain.

For a possible controlled comparison, select the first delivered
vertical scroll in each eligible rtb23, rtb24, rtb25 and rtb28 episode.
There were 16 such observations across four tasks. Rebuild up to two
preceding tool calls and their receipts. Verify the source screenshot
hashes and the observation time against the recorded action time minus
frame age. The largest difference was under 5 ms after rounding. Both
requests use rtb29 with only the scroll description varied. All 16
pairs passed this local construction check. No requests were sent for
this comparison. There is no evidence here about which description
produces better actions.

**Request limits and format failures.** Consider the valid trials of
rtb23, rtb24, rtb25, rtb28 and rtb29. Count any format error in the
trial, including a recovered error. Exclude the invalid rtb23 trial.

| Requests per trial | No format errors | At least one format error | Total |
| --- | ---: | ---: | ---: |
| Below 60 | 10 | 7 | 17 |
| Reached 60 | 3 | 4 | 7 |
| Total | 13 | 11 | 24 |

The seven trials at the limit were five Labelcrest and two Nightbell
trials. Their median time from last input to episode end was 104.8 s,
computed as `active_wall_s - last_applied_input_s`. This is elapsed
time and does not imply a valid action remained available. The ten
trials with neither condition also failed. An isolated change to the
limit could test the impact of lost control time on long episodes.
It would not explain those ten outcomes. These are repeated trials on
the same five tasks, so the counts do not estimate a population rate.

Across the development series, the general policies tested live
have no demonstrated accuracy advantage over rtb10. A further evaluation
would need a fixed policy and tasks kept separate from engineering and
prompt selection. Do not use the earlier scene-specific results as a
target for hand-written rules or combine outcomes across policies.

#### rtb29 full-suite results

The [30 December 2026 full run](../benchmarks/2026-12-30-realtime-bench-rtb29.json)
used the same frozen sources and agent card as the rtb29 Work run.
It started all 15 tasks from scratch and took 37 minutes 19 seconds.
The suite, harness, seed, order and 60-request limit matched rtb9.
Tide recorded two passes, 13 failures and no invalid trials. No trials
were retried or replaced. All 15 videos and the original package remain
local. The experiment stays off by default.

| Category | rtb9 passes | rtb29 passes | Inputs, rtb9 → rtb29 | Mean action interval, rtb9 → rtb29 |
| --- | ---: | ---: | ---: | ---: |
| Work | 0/5 | 0/5 | 117 → 146 | 4.18 → 3.57 s |
| Life | 4/5 | 2/5 | 134 → 147 | 3.09 → 2.89 s |
| Play | 0/5 | 0/5 | 63 → 27 | 2.60 → 8.45 s |
| All scheduled | 4/15 | 2/15 | 314 → 320 | 3.40 → 3.60 s |

Pingus went from invalid to a scored failure. Restricting both runs
to the same 14 valid tasks gives 4/14 and 2/14. Tickmoor and Hushgate
Night passed both times. Neither lost pass involved a format rejection
or a request limit. Campfinch started two holds and saved details once.
The video still showed the order form at 96 s and the referee counted
zero paid reservations. Wrenfield submitted checkout three times.
The first two submissions produced visible authorization failures in
the simulated checkout. No receipt was issued.

Across 376 requests, rtb29 recorded 14 format rejections, up from five
in rtb9. All 11 truncations used Low and reported 2,048 output tokens.
Seven were in Play. Of 43 Play requests, 24 used Low and 19 disabled
thinking. Median response times for the 21 Low and 19 Off responses
with reported usage were 9.84 s and 0.84 s. Across the four games
valid in both runs, applied inputs fell from 63 to 18. The adaptive
policy chose the effort level, so these observations cannot isolate
the effect of thinking. Work informed policy development. A single
run per version does not establish a general accuracy difference.

#### Architecture experiments after rtb29

This section records the original comparison plan. The campaign ended
after the first rtb67 job. Only the jobs in the results file below ran
to completion. The unrun variants and repetitions are design notes.

Use the frozen full rtb29 run as the reference. Compare only the same
scheduled tasks. A subset used for development is never a substitute
for a full job. Keep the provider, one-tool policy, model output limit,
wall clock, 60 attempts including reviews (except the explicit limit
experiment below), screenshot-only input and
serial execution fixed. Use new jobs and preserve every verdict. Report
no-credit side effects separately. No task name, category, key-list
shape or verifier output may select a policy at runtime. These tests are
opt-in via the benchmark's feedback path. Omitting it disables the
experiments. Keep the desktop configuration unchanged.

For rtb30, measure whether six Off requests immediately after a
truncated Low response prevent repeated stalls. Count the ordinary
fresh-frame retry as the first request. Reset the window on correction.
An ordinary slow response retains the existing one-request fallback.
Off inherits its normal timeout, image context and conversation
formatting. Compare Play first because seven of the eleven rtb29
truncations occurred there. Only one episode had repeated truncation.
Measure recurrence, slow-response time, actual inputs, latency and
scored outcomes separately. Discard a change that only improves the
number of requests or recreates a problem elsewhere.

For rtb31, return to the rtb29 schedule and change the first decision
alone to Off. A transport compatibility resend shares that decision.
Keep the original 15 s opening timeout unless the deadline
or retry path already applies. Later requests follow rtb29, including
any conversation boundary needed when leaving Off. Test Play first.
Measure time to first applied input, cases with no input, time from the
last input to the end, truncations and referee outcomes. An earlier
input alone is insufficient to promote the change.

For rtb32, use rtb29 scheduling. Require one receipt with a matching
step between consecutive equal-size observations before attributing an
effect. Preserve complete waits after a visual change. An observation
without a corresponding call starts a new user turn, as does a return
to a similar view after two nearby clicks. Preserve that boundary on
later requests. Test the message sequence with synthetic transitions
before comparing graded outcomes on longer workflows. Check for lost
receipts, stale context and cost increases from longer histories.

For rtb33, use rtb32 as the comparison. Keep the original native
transcript in memory. Project completed calls and receipts into the
next request without the model's past reasoning. Each new Low decision
starts a user turn after the preceding complete pair. Preserve that
boundary on later requests. No extra inference is involved. Test Life
first for better recovery on longer workflows. Measure repeated actions,
observed input tokens per request, latency and independent outcomes.
Stop on new API incompatibilities or sustained accuracy losses.

For rtb34, return to rtb32 and test an independent progress check
after 12 delivered inputs, excluding waits and pointer moves. Repeat
at most once per episode. Revisions clear the pending count without
restoring the episode allowance. Require a regular Low decision, at
least 25 seconds and eight requests left. Seal the pending tool result
before the check and observe again before any new input. The check
uses the existing evidence format with thinking disabled and a 5 s
timeout. It cannot finish a task or dispatch an action. A progress
report claiming all requirements are met is always downgraded to
unresolved, removing positive labels and retaining contrary evidence.
Only completion checks use Low and the conditional wording check.
Reject HTTP redirects on the feedback path before reading any proposed
action or review. Compare the
number of usable checks, time spent, budget exhaustion and graded
outcomes on longer workflows. Reject extra checks without a graded
benefit or with a material latency regression.

Starting with rtb35, require a matching call and receipt before
showing the previous full image, even for large transitions. A large
change after an unpaired observation could otherwise retrieve the
last closed turn's older image. Exercise this with a three-frame gap.
For the two continuous Off runs, a detail also takes priority over a
previous full frame. This caps action requests at two images and
changes context when rtb32 would supply both earlier and detail images.

For rtb35, compare continuous Off action requests with the rtb32
schedule. Keep Low completion checks, the same action schema and the
same visual supplements and deadlines for each scheduling reason.
The old slow-response trigger can now only follow a Low check. There
is also no Off to Low boundary between consecutive action requests. Use
Play to measure sustained control rate and test whether avoiding
stalls for the entire episode improves outcomes. Neither a key list
nor a task category can select this policy inside the agent.

For rtb36, compare against rtb35 on Play. When a confirmed input
precedes a visible change and the supplementary image slot is free,
keep its original full observation before the current image. Do not
add a frame for a failed or unpaired call, a correction or an unchanged
view. Measure changes in pass count, applied inputs, action spacing,
input tokens and cache reuse. Require a benefit sufficient to justify
the extra visual input.

After running rtb35 then rtb36, repeat both frozen Play versions in
reverse order as rtb36b and rtb35b. The first rtb36 run had partial
progress in one game without a pass. Verify the grader's best score
and target on all five games in each run, including zeroes.

For rtb37, retain rtb32 and change only the selection of two older
rows in the click history image. Compare 48 by 27 luminance and local
contrast samples of the current screenshot with the original views
before delivered clicks. Accept summed mean absolute differences up
to eight gray levels. Suppress duplicate layouts within one level.
Fall back to the original sample when distinct contenders are within
half a level, when detail is insufficient or when geometry differs.
Preserve time order, the four newest rows, unmodified crops and the
existing conditions for showing the image. Never interpret a match
as object identity or evidence that another click should be blocked.
Check actual selection changes on local replays before a live test.
Require accuracy gains without extra requests, images or input rules.

Use rtb38 as a matched Work control for rtb37. It retains the full
image pairing guard and the original chronological click samples.
Its only action-policy difference from rtb32 is the guard. Run both
five-task jobs even if the first has no passes. Compare outcomes,
latency, request counts and time left when control stops.

From rtb39, restrict the feedback loop recovery summary to the
current instruction revision. Keep the controller history and guard
intact. Test both a changed task and appended corrections.

For the final builds of rtb39 through rtb45, check the Direct
history count and receipt
identity. Preserve an already identified browser header if a local
occlusion obscures its divider. Compare process-local fingerprints
of 32 vertical strips to the originally recognized region at the
same resolution. Require at least two thirds to match exactly.
Partial matches never become new anchors. Without a prior full
recognition, or after a large change, the original detector still
applies. This heuristic is not an assurance of browser isolation.

For rtb39, keep rtb38 scheduling and the same 60-turn history. Allow
the last two full views in their original positions only across a
continuous chain of successful receipts and corresponding calls.
Retain the latest full image and any ordinary detail, cap the request
at three images and omit duplicate views. Compare with rtb32 on Life.
Repeated images end the search. Measure passes, input tokens, cache reuse and
action intervals. Reject increased context cost without better scores.

For rtb40, return to rtb38 and the revision guard. Suppress the
recovery summary when a correction leaves no actions in it. Test
whether a local change outside sampled click rows improves recovery.
Only replace an existing history sheet after a matching completed
call. Use the current pixels at the location proposed by the existing
line and motion filters. Require at least three transitions, an area
no larger than a third of the frame and at least 32 changed samples
outside the rows, accounting for at least half of the local changes.
Exclude cells intersecting a sampled crop, including partial cells.
Skip patches dominated by sustained motion. Keep the full current
screen and all tools. Compare against rtb38 and rtb44b on Work. Measure actual
substitutions and their distribution across tasks separately from
scores, input costs and unintended effects. Check another domain
before retaining a benefit.

For rtb41, compare with rtb34 on Life. Keep its isolated Off
assessment and two-check limit. After at least half a normal interval
of delivered inputs, allow a check on an existing large-view transition.
Otherwise retain the twelve-input trigger. Count and charge only after
closing a corresponding call. Apply the full-view and revision guards
from rtb38 and rtb40. Compare actual review times, lost control time,
false completions and scores. Stop if earlier reviews change only the
number of calls or displace more useful later evidence.

For rtb42, isolate a larger request allowance on Work. The alternate
feedback card raises the model and controller limits together to 90,
including all retries and checks. Keep the original episode clock,
60-turn memory, earlier-image pairing and input policy of rtb38,
with the revision guard. Keep every other route at 60. Compare paired
jobs separately from the 60-attempt series. Count newly available
inputs, remaining quiet time, side effects and extra usage, including
evidence of progress after request 60. Do not attribute every change
to extra attempts, since the actor sees the remaining budget from its
first turn and the deadline fallback also uses that budget. Restore
the 60-attempt card and provider if added cost yields no graded gain.

For rtb43, compare a single current image with the richer context in
rtb32 and rtb39 on Life. Retain the native 60-turn transcript, timing
policy, model reasoning, local transition hints and independent
completion review. Omit every visual supplement and all earlier
images from action requests. Require a single new controller receipt
at both the observation and Direct history boundaries. Compare receipt
identity across history pruning, since removing the newest saved
image can replace a tuple even without a new receipt. Include the
revision guard. Measure token reuse, applied inputs, repeated actions,
grade and side effects. Lower cost alone cannot establish better
accuracy.

Use rtb44 as a matched control on Life for the revised rtb39 and
rtb43 builds. Repeat that exact adapter on Work as rtb44b before
rtb42. Compare rtb40, rtb42 and rtb45 with that guarded control
as well as the earlier rtb38. Use the same guards and restore one optional previous
full image plus the usual detail slot. Keep only the guards if richer
or leaner visual contexts fail to improve the task score.

Repeat the Work pair in reverse order as rtb42b followed by rtb44c,
using identical frozen sources within each pair. In the initial
comparison a task that failed in rtb44b passed on request 56 in rtb42.
This is within both limits. Distinguish a better result before attempt
61 from additional inputs after it. Count a case as reaching the extra
allowance only when a request beyond 60 is sent. Report all four jobs
separately. Neither pair is an independent full-suite result.

Both rtb42 Work jobs passed at least one task. Check this frozen
90-request adapter on all fifteen tasks in rtb42c. Compare the result
with full jobs at 60 requests. Include every attempt, including those
past 60, and report the larger allowance explicitly. Measure both
the number of new actions and the time of the last qualifying event.
A late verdict alone cannot show that a later input was necessary.

For rtb45, compare with rtb44. Reserve one row of the existing history
sheet for the same region before and after a recent click. Only
attempt this on a confirmed call and a change above the noise floor
but below the full-view threshold. Mask existing contact crops and
continuously active tiles. Require at least 32 changed samples in a
native crop-sized window, at least half still visible after masking,
and more than twice the strongest disjoint window. Use no center ticks
on this pair. Label it as an observation at the same time as the
contact. Never infer causation, block a repeat or propose a control.
Preserve the newest contact, original pixels, number of images,
sheet size and current full screen. Measure actual display frequency,
graded accuracy, repeated inputs, costs and unwanted effects on
Work and Life. Stop if it helps only one task or degrades accuracy.

For rtb46, retain the actual capture clock on each closed observation
in the rtb44 transcript. Previously the clock survived only for the
latest observation and a few reference images. Preserve the original
live payload, calls and receipts. Transfer the timestamp only when
the prior label, adjacent step and bound call agree, and the session
clock decreases. A capture clock cannot establish when an effect
took place. Compare with rtb44b on Work for missed deadlines, grades,
latency and cache reuse. Stop if the extra history slows decisions
without increasing successful outcomes. Test any gain on a second
category before carrying this change forward.

For rtb47, compare with rtb44 on Life and rtb44b on Work. Earlier
contact sheets remember a click but omit the visible effect of
subsequent keyboard input. When a confirmed click is immediately
followed by a confirmed text entry or key, inspect the contact row
for a single dominant local change. Use the original masked pixels
before and after the keyboard input. Never inspect typed values,
classify the operation as successful, or change what the actor can do.
Keep at most one such pair for six observations, next to the associated
click. Replace an older row without expanding the sheet or adding
an image. Measure displays, outcomes, latency and side effects.
One task accounted for most opportunities in a preliminary projection.
Require evidence of improved grades outside that task to retain it.

For rtb48, measure the cost of continuous Off actions on Work and
Life. Use the guarded rtb44 adapter, preserving its timeout classes,
ordinary history images and independent Low completion checks. There
is no extra two-image cap as in rtb35. Every actor call uses Off.
The slow-response path can follow a Low review but no longer follows
a Low action. Compare scores, side effects, action spacing, repeated
inputs, format failures and early stops at the request limit. Reject
speed gains that rely on sacrificing task completion.
This may also affect when a history sheet is shown and whether a
new observation starts a user turn after a call without reasoning.

For rtb49, keep the observation before a large visual transition
available for subsequent inputs while it remains in the existing
six-observation buffer. Compare with rtb44 and rtb44b. When a click
or key precedes a change above the existing five percent threshold,
the next few smaller changes may hide the surrounding context.
Only replace an existing contact sheet. Use a separately labeled
historical frame, with the full current image last. Forget the frame
on scroll, unbound or failed inputs, a return to the earlier layout,
a new large change, or a revision. Do not infer that this is a dialog
or that the earlier state still holds. Measure exposures, side effects,
accuracy, input tokens and latency. Stop if the extra pixels cost
more without a graded improvement across tasks.

For rtb50, bridge the rtb44 and rtb48 effort policies. Start with Off
when building an action with fewer than two attempts consumed. A
transport compatibility retry can reuse this payload and still counts
against the 60-attempt cap. Record any opening attempts past the first
two. On subsequent observations, use Off after two
consecutive successful, bound actions with local visual changes. Reuse
the existing quiet threshold of 12 changed samples and the five percent
large transition limit. These are counts, with no spatial clustering
requirement. Delivered moves and waits can qualify. Otherwise use the
original rtb44 effort policy.
Retain the timeout classes and supplement rules from rtb48. Never use
key lists, input values, game identifiers or user text to select effort.
Repeated local changes can reflect user input or an unrelated clock.
Measure frequency, response delays, side effects and grades on Play
before checking transfer to Work and Life. Keep the policy only if
combined accuracy holds with improved timing or improves at acceptable
cost. Test the final candidate independently on all fifteen tasks.

For rtb51, use rtb44 as the reference. Commit click crops only after
the controller receipt and the original tool call agree on the input,
including its exact integer coordinates and call ID. Require the same
receipt and the same fresh frame through observation and binding.
Previously the crop could enter memory before validating the call.
Retain the independent completion check and controller record even
when a call cannot be paired. Report paired and unmatched click results
at the next request, excluding terminal clicks without a later request.
These counts describe observations presented to the model, not the
number of successful desktop actions. A lack of mismatches would give
no basis for attributing any score difference to this guard. Test
all fifteen tasks as a fresh guarded reference.

For rtb52, use rtb51 as the control. Tide can accept another input
before a timed key hold ends. Track submitted holds from the local
monotonic send time, only after a matching applied receipt. Keep
the latest estimated expiry per key of a chord. Show a transient
estimate when preparing an action request. Forget it on revision,
stop or expiry. A timer is neither a physical release nor evidence
of a changed screen. No key state from the guest or evaluator enters
the actor. Keep existing actions, waits, permissions, deadlines and
completion checks. Measure exposure, overlapping requests, extensions,
unintended effects and scores on Work and Play. Stop if the estimates
are rarely visible or suppress useful action without graded gains.

For rtb53, use rtb51 with a correction to the feedback adapter's
existing page-only policy. A timed modifier can combine with the next
input even when each call passes the shortcut check by itself. Only
accept unmodified keys for timed presses on this path. Preserve ordinary
in-page chords and all other routes. Report the restriction in the
tool description. Recompute the advertised key list when only holds
are available. Test both hold-only and mixed input capabilities.
The first 70 local episodes contained 212 applied holds and no held
chords. Treat this as a guard, with no expected scoring benefit.
Use an identical guard and tool description for matched follow-ups.

For rtb54, compare against rtb53 on Life. Index earlier click results
by the layout and contact area before the input. Reuse the existing
layout tolerance of 0.5 percent changed samples for both the 192 by
108 screen and the visible part of the half-size click patch. Index a click only when
either view exceeded that tolerance at the next observation. On a
later return to a similar screen and patch, identify up to six recent
matching observation numbers and the two change fractions. Suppress
this detail for unpaired results, a changed receipt or a revision. Add no image or
request. Never equate similar pixels with the same object, infer
success, or prohibit a repeated input. Measure actual references,
repeated contacts, latency, side effects and grades. A falling repeat
count without better outcomes is insufficient. Require transfer
before promotion.

For rtb55, compare against rtb41 on Life. Keep the same two independent
checks, first eligible after six inputs at a large transition and
otherwise after twelve. A reviewer can consume a frame without advancing
the controller step. Bind its fixed labels to the next fresh observation
only. Require unchanged instructions, the same closed call, an identical
successful input, matching dimensions and a quiet screen using the same
pixel test as passive observation. Require positive time left and at
most the six-second watch window between captures. Check the review
deadline on return even after delayed cancellation. Discard the report
on a retry, intervening capture or mismatch.
A correction still invalidates the entire history. Preserve completion
reviews, the controller loop guard and the request limit. Measure
handoffs, rejected reports, grades, latency and unintended effects.
Do not retain the change for reduced text alone.

For rtb56, compare with rtb55 on Life. At a large transition the
progress check can consume the only opportunity to see the screen
before the input. Preserve that view in the original closed turn for
the first eligible actor request after review. Use the same handoff
conditions for usable and unavailable assessments. Keep the new
observation in its own user turn. Do not attach an unpaired frame to
a tool, forward a review image, change the allowed inputs or recover
an image excluded by the original selection rule. Measure actual
recovery, input cost, timing, side effects and grades separately.

For rtb57, establish a continuous Off control on Play for interventions
on the images. Apply the rtb48 effort policy to rtb53. Preserve the
independent Low completion check, including the rtb55 correction to
rejected all-met labels. Keep all 60 attempts, full pixel coordinates,
the existing supplementary images and single-tool validation. Compare
the capture interval, age at dispatch, action interval, valid outcomes
and maximum verified progress with rtb35. The earlier version has
different safeguards and serves only as context. Compare subsequent
image changes directly with rtb57. Do not promote on throughput alone.

For rtb58, test whether two successive, local changes after verified
keyboard actions help the actor interpret motion. Compare against rtb57
on Play. Use no key identities in selecting the region. Match each
actual key and duration to the successful receipt. Require consecutive
steps, consistent masked page boundaries and no intervening retry or
revision. Exclude large transitions and existing notices. On the
192 by 108 samples, subtract 20 from the peak absolute channel
difference and clip to 0 through 144. Require at least eight samples
and at most 5% of the grid to carry weight. Use a 64 by 48 window covering at least 75%
of total weight and overlapping the earlier window by at least 30%.
Show the same native area before and after, in order, using the
existing detail slot. Preserve the latest full screenshot for coordinates.
Record how often this pair is sent, frame age, request cost, peak
progress, input interval and outcomes. Reject the variant if it confuses
coordinates, costs time without improving grades, or only helps one task.

For rtb59, use the same full image size, action cadence, available
tools, marker and supplemental image selection as rtb57. Change the
full actor JPEG from quality 82 with full color resolution to quality
72 with 4:2:0 chroma subsampling. Encode the current frame once and
let Feedback supply history. Keep native masked pixels for local
comparisons and leave the independent completion review unchanged.
For a local sample of every fourth frame in rtb35 and rtb36, the
mean base64 payload fell from 249 to 161 decimal kB across 53 images
without markers. Fine color boundaries can lose detail. Measure capture
interval, frame age at input, action interval, format errors, actual
task scores and grade. Reject a faster version without improved grades.

For rtb60, test the adaptive rtb42 allowance with the stronger rtb53
contact and keyboard safeguards and the rtb55 correction to rejected
all-met labels. Keep 60 full turns of history, 90 total attempts per
task including reviews and retries, and no extra advisory checks.
Treat an unusable optional Tide clock as absent, ending passive waits
on that observation. The clock check applies to the benchmark runtime.
Compare with rtb42c as a separate full job. Distinguish rejected or
unpaired receipts from verified outcome changes. Record how many
attempts and inputs occur after attempt 60. A single successful
recovery does not justify a new product default.

For rtb61, replace the rtb55 periodic trigger with a check immediately
after a second text input within five consecutive successful tool
results. Require the preceding call IDs to have been closed and the
original actions to survive projection into the current history. A
revision, a broken sequence or a failed receipt breaks the window.
Use the action types alone, regardless of input values or the user
request. Require at least five delivered active inputs between checks,
at most two checks in all, at least 25 seconds and eight requests
remaining, and an ordinary Low decision. Keep the rtb55 one-observation
handoff and cadence otherwise. Compare Work and Life. Measure usable
checks, delayed or failed submissions, collateral effects, missed
deadlines, total time spent checking and independent task outcomes.
Avoid promoting a change on favorable timing at a single input.

For rtb63, compare with rtb60b, the exact rtb60 adapter run on Work.
Keep up to 90 complete calls for the 90-attempt episode, still
respecting task revisions, breaks in the history and the request
limit. Keep the click archive at 60 contacts, the normal six contact
rows and the existing policy for showing images. Do not retain
additional screenshots. Measure the exact stable message prefix in
synthetic long runs. Measure actual reported cache usage, uncached
tokens, cost, frame age, final actions and grades in the two Work jobs.
Analyze late requests by the number of preceding successful action
events, including waits. If neither job passes the eviction point,
the cache comparison is inconclusive. Discard the change on context
errors, higher costs without an accuracy gain, lost grading coverage
or a reproducible loss of task success.

For rtb64, isolate the observation boundary on Life against rtb44.
After a paired tool call, start each Low decision with a user-role
observation, retaining all original reasoning and the single goal.
Keep the previous Off behavior, receipt checks, 60-request allowance,
timing, prompts, image selection and model settings. In rtb33, starting
new Low turns coincided with dropping prior reasoning. This comparison
changes the message roles alone. Check whether text and keyboard use,
format failures, latency, cache reuse and graded outcomes change.
Do not assume the provider uses all reasoning sent before a user turn.
Restore rtb44 grouping unless accuracy improves without undue cost.

For rtb65, compare with the frozen rtb63 Work run. Keep the original
15 s Low timeout. On the first eligible Low input taking at least
5 s, discard the fully validated proposal before Direct records any
call. Use the measured request duration, independent of earlier
latencies. Exclude controller retries, waits, questions, completions
and reviews. Reserve a remaining attempt. The controller settles the
old decision without input and requests a fresh observation under
the original retry limits. The ordinary post-slow schedule selects Off.
Limit this intervention to once per episode. Skip it when a separate
controller token cap is configured. That counter excludes discarded
responses. Use the request ledger and provider logs for costs, including
discarded attempts. Keep the tools, prompts, action permissions and
input checks unchanged. Measure actual discards, retries,
frame changes, applied inputs, latency, grade, usage and side effects.
Discarding an input may lose a correct decision. Revert if the extra
observation loses existing passes or brings no repeatable benefit.

For rtb67, compare the rtb43 current-screen actor on Life with the
optional interaction analysis disconnected. Keep the rtb44 static
instructions, tools, effort schedule, original tool calls and reasoning,
timing and request limits. Skip the visual comparison and click archive
for ordinary observations, the local refocus boundary, interval estimate
and repeated-route advice. Still compare frames after a requested wait.
Keep browser masking, coordinates, permission and validation checks,
actual receipts, revision resets, retry diagnostics and independent
completion checks. Compare rtb44, rtb43 and rtb67 to separate removing
supplemental images from removing the rest of the interaction analysis.
This last comparison measures the subsystem as a whole. It cannot
identify a particular text hint or detector as causal. Check both
gains and losses, unsafe side effects, response latency, truncations
and token use before choosing a simpler implementation.

Repeat the same three frozen Life policies in reverse order as rtb67b,
rtb43b and rtb44d. Compare identical settings and verify each manifest.
For each pair, show the wins and losses on the same five tasks as well
as changes in requests, latency and cost. Retain both runs even if the
direction reverses. Treat a win in only one of the two runs as
inconclusive. Check any candidate on a different group and a fresh
full run before treating it as an improvement across tasks.

After rtb43 gained two Life passes in the first comparison, schedule
rtb43c followed by rtb44e as independent full jobs, regardless of the
reverse Life result. Use these two exact adapters across all groups.
Compare Work and Play separately to look for transfer of the change
outside Life. Report the grade for each intact job and retain all
divergent outcomes.

For rtb68, test the cost of implicit sampling on the rtb43 single-image
actor. Keep the model-selected 150 ms wait. Return the next official
observation even when the pixels appear unchanged. Remove the extra
six-second watch from the wait description and leave every other tool,
message, schedule and permission unchanged. Compare the number of
waits, first applied input, missed events, request exhaustion, grade
and cost on Life before considering wider use. In the first rtb43
Life job one trial began with three requested waits, and the first
input arrived 21.97 s after the clock started. Waiting can also avoid
wasting requests before an event. Do not prefer the shorter wait if
it causes earlier exhaustion or loss of correct conditional actions.

#### Architecture results

The [architecture trial data](../benchmarks/2026-12-30-realtime-bench-architecture.json)
contains one row per completed job, including the frozen rtb29 reference.
Each row identifies the adapter manifest and the original local package.
The verifier outcome includes every scheduled trial. Each job starts
fresh. All use the same public tasks, seed, official clock and serial
runner. These are E2 measurements on the virtual desktop. Repeating
the same five tasks does not test unseen applications. Keep each full
job intact when comparing with the index.

**Sustained control.** The rtb29 Play run delivered 27 inputs with a
mean interval of 8.45 seconds. After truncation, a longer Off window
in rtb30 brought this to 31 inputs and 5.06 seconds. Starting in Off
in rtb31 yielded 38 inputs but 11 truncations. Continuous Off removed
all actor truncations across both rtb35 and both rtb36 jobs. In run
order, the four jobs delivered 84, 100, 85 and 84 inputs. Their mean
intervals were 1.98, 2.02, 2.51 and 2.01 seconds. None of the 20 trials
passed. In the first rtb36 run one game reached two of three items.
The same version reached zero on repetition. Do not promote either
change on that partial result.

**Continuity and review.** Life passed 2/5 in rtb29, 1/5 in rtb32,
0/5 in rtb33 and 2/5 in rtb34. Without previous reasoning the actor
used only clicks and scrolls across all five trials. All eight rtb34
progress checks returned incomplete assessments, taking a combined
11.71 seconds. The two successes were on different tasks than in
rtb29. These results do not establish that extra checks helped.

**Work.** The chronological control rtb38 passed one task. Selecting
past click rows by layout in rtb37 changed 16 of 59 eligible displays
on replay. All substitutions were in one task. The task that passed
under rtb38 and failed under rtb37 had no substitutions on the rtb37
trajectory. The observed difference cannot establish an effect of
that selection rule. Both jobs reached the 60-request limit twice.

**Initial budget pair.** The guarded rtb44b control passed 0/5 with
178 requests and 158 applied inputs. After the last input the clock
ran for 95 and 80 seconds in its two capped trials. The rtb42 job at
90 requests passed 2/5 with 197 requests and 172 applied inputs.
The mean action interval fell from 3.31 to 3.02 seconds. At common
peak rates the estimated reported cost increased from USD 0.1897
to USD 0.2497. Two requests lacked usage in rtb42. Both jobs had
five valid outcomes.

In rtb42, Labelcrest recorded its requested cancellation and booking
at 90.1 and 128.6 seconds, aligned with requests 37 and 56. Nightbell
recorded an unsuccessful operation at 155.3 seconds and a successful
addition at 176.2 seconds, aligned with attempts 49 and 59. Only
Nightbell used the extra allowance. It received 23 more attempts and
20 more applied inputs. The only later logged events were notifications
and their timers. The two passes alone do not establish a need for
more than 60 attempts.

**Reverse budget pair.** In rtb42b, the same adapter passed the same
two tasks, with 211 requests, 194 inputs and a mean interval of 2.92 s.
Five trials received valid grades. Three requests lacked usage and the
known cost at common peak rates was USD 0.2918. In Labelcrest, request
59 aligned with a rejected duplicate booking at 149.3 s. The original
booking was cancelled at 158.2 s on request 63. The new booking was
accepted at 197.4 s on request 80. This is a concrete recovery beyond
the lower limit. Nightbell used ten more attempts and six more inputs
after 60. Its only logged application action was before that boundary.
Only one of the four passes has a recorded recovery after 60.

The reverse control rtb44c passed 0/5 with four failures and one valid
timeout. It used 176 requests, delivered 159 inputs and averaged 3.28 s
between inputs. Labelcrest cancelled the original at 126.2 s on attempt
48, then reached the limit without confirming its replacement. Nightbell
recorded a resolution and reopening. The two capped trials had 89.1 s
and 141.0 s left after their last input. All four Work jobs used the
same five tasks. These were two repeat pairs, with no unseen tasks.

**Full retest of the 90-request allowance.** The same rtb42 adapter
in rtb42c passed 3/15 with 15 valid verdicts and 15 verified recordings.
Work went from 2/5 in each development job to 0/5. Life scored 3/5
and Play 0/5. Against rtb29 this gains Campfinch and Wrenfield,
retains Tickmoor and loses Hushgate Night. All 15 trials ran to the
referee with no early controller stop. The single completion check
returned unknown. One of the 13 format errors was an invalid step,
three were missing actions and nine were truncations. Requests increased
from 376 to 429 and applied inputs from 320 to 373. The average input
interval rose from 3.60 to 3.79 s. Reported usage at the peak rate rose
from USD 0.3953 to USD 0.6189, excluding seven and ten missing usage
reports respectively. This does not support a general limit increase.

Beyond request 60, rtb42c used 48 requests and 40 applied inputs
across three tasks. Wrenfield had an unavailable section on request
61, changed the selection and submitted successfully on request 77.
Labelcrest attempted a duplicate booking on request 70 and cancelled
the original on request 74 without securing its replacement.
Nightbell recorded a responder addition near request 59 but failed
the requested escalation. No extra pass was assigned for either
partial result. The remaining twelve tasks never reached request 61.

**Interventions before rtb42c.** In the original rtb29 job and
the 15 completed subsets from rtb30 through rtb44c in execution
order, 90 episodes used 2,456 requests. Of 71 format rejections,
39 were truncations, 12 were missing actions and 20 were invalid
steps. Reobservation followed all 71. In 66 cases the retry led to
an input. The provider counted 11 review requests. Ten of the 11
early controller stops were at the request limit, and one was an
explicit question. No attempt to infer how many blocked actions would
have succeeded is possible from these counts. Separately, 26 episodes
had at least one passive observation after a requested wait, with
333 such frames in total. These local samples did not make new model
requests. These counts do not measure the impact of visual additions
or the interpretation of user instructions.

**Reconstructed auxiliary views.** Replay the frozen rtb44 visual
selector on the local rtb42c observations, using the recorded effort,
step, action kind, delivery status and pointer coordinates. Both builds
have the same selection logic. Mask the browser as in the actor.
Collapse a completion review on the same capture. Use a neutral
instruction, synthetic tool IDs and placeholder reasoning. Of 428
action observations, 340 selected extra images, including 62 with
three images total. The action observations in Life selected extra
images 168/183 times. For the full run the selector would include
the click sheet 143 times and a previous screen 141 times. These
offline counts estimate exposure. They do not recover the exact
wire requests, identify useful parts or demonstrate a score change.

**Cost of extended sessions.** Across the two Work controls and two
extended jobs respectively, the total request counts were 354 and
408. Reported cost at the same peak rate was USD 0.3692 and USD 0.5415.
Three and five requests respectively lacked usage. In the three
extended trajectories that exceeded 60 successful action events,
including waits, the 45 Low action requests following 45 through 59
events reused 86.9% of reported input tokens. The 41 Low action
requests following more than 60 reused 9.5%. Mean uncached input rose
from 2,015 to 14,706 tokens per request. The window began evicting one
turn at a time at that boundary. A successful action event is a proxy
for a closed call, and actual prefix reuse is provider-dependent.

**Capture cadence.** In the completed first rtb35 and rtb36 Play jobs,
182 applied inputs had a subsequent observation. When capture to input
was under 0.8 s, 17 of 18 next observations arrived within 1.4 s of
the previous capture. In the 0.8 to 0.9 s band this happened for 5/39
inputs and in the 0.9 to 1.0 s band for 0/44. The last band's mean
capture interval was 1.97 s. These are associations under a 1 Hz
observation limit. Input timing alone does not guarantee an earlier
frame or a correct action.

Across both orders of rtb35 and rtb36, there were 347 applied Off
actions with reported usage, measured request time, known age and a
strictly later capture at the next request. Mean age at input was
1.008 s. Mean request time was 0.869 s. The remaining 0.139 s includes
work outside the measured request and does not isolate encoding or
transport. The next capture came within 1.4 s of the previous capture
in 46 cases. This included 34 of 123 key taps, 12 of 156 timed holds,
none of 60 clicks and none of eight pointer moves. Action types and
applications are confounded. A faster response does not demonstrate
that taps should replace holds.

**Timing diagnostic.** For completed Work and Life trials in rtb29,
rtb32, rtb33, rtb34, rtb37, rtb38 and rtb44b, compare the official
frame age at input with distinct logged environment event times.
Use upper-case events after time zero, excluding those within 250 ms
of any applied input or within 250 ms of the relevant capture. Events
fell between capture and dispatch for 131 of 1,208 inputs. One
continuously updating task accounted for 92 of those 131. A logged
event need not be visible or relevant. This retrospective diagnostic
does not establish a decision error. Event logs are never agent inputs.

Restricting this calculation to applied Low inputs with measured
request durations in rtb32 through rtb34, rtb37, rtb38, rtb44b,
rtb42, rtb42b and rtb44c, the event counts were 26/63 at or above
5 seconds and 135/1,144 below 5 seconds. Excluding the task with the
most crossings gave 7/43 and 36/1,016. All ten scheduled tasks had
at least one slow input across these repeats. In the 30 episodes
with a slow input, the first such input crossed an event 11 times.
Five of the 30 episodes passed. The longer interval alone increases
exposure to events. This estimate does not check retry eligibility
or whether the actor still had requests remaining.

**One current screen.** The three completed Life jobs used separate
fresh starts. The actor in rtb43 kept the tool receipts, reasoning,
local change hints and recent observation intervals from rtb44, and
used just the current screenshot for each decision. The rtb67 actor
also removed the optional hints and interval text.

| Life job | Passed | Inputs | Mean interval | Mean first input | Reported cost at peak rates | Missing usage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rtb44 | 2/5 | 146 | 3.088 s | 4.498 s | USD 0.156405 | 3 |
| rtb43 | 4/5 | 159 | 2.728 s | 7.474 s | USD 0.118949 | 1 |
| rtb67 | 2/5 | 141 | 3.253 s | 4.008 s | USD 0.115834 | 3 |

All 15 trials were valid. The single-screen comparison improved the
observed pass count and mean interval in one group, with a slower first
input. The planned reverse comparison stopped on request during rtb67b,
after one graded failure and one interrupted trial. Neither is included
in the completed jobs. No reverse pair or full-suite confirmation is
available. The opt-in feedback adapter retains the tested rtb43 source.
The frozen manifest also identifies the controller and provider revisions
used for the original run. Later product changes can affect a replay.

## Flash desktop comparison

The [Direct integration](ARCHITECTURE.md#flash-desktop-turns-on-a-direct)
uses the single current screen in Compact and native Flash tool requests.
Split tools are opt-in. Desktop inputs, control hints, user corrections,
wait duration and permissions follow the desktop client. There is no
Tide clock, browser mask, six-second passive watch or simulated outcome
signal in that path. The offline checks in
[`test_flash_direct.py`](../tests/test_flash_direct.py) exercise a loopback
service and a virtual desktop. They establish request structure and
dispatch behavior at E0. The Life score above belongs to the frozen
benchmark adapter. Desktop accuracy, latency and paid usage of this
integration remain unmeasured.

The dedicated Flash overlay and local Holo child are retired (see [the retirement ADR](decisions/2026-12-26-retire-legacy-routes-and-modules.md)). This historical comparison guide remains intact for evaluating active direct formats (`tools`, `compact`, `normalized`, `norm1000`, and `pixel`, including for Flash models) against external baselines.

Local regression tests use a synthetic desktop and a loopback HTTP stream. They check coordinate conversion, hint isolation, one-action validation, failure handling and result evidence at E0. A 4K crop retaining a 24-pixel target measures image detail only. No measured advantage over [DeepSeek Harness](https://api-docs.deepseek.com/guides/computer_use/) follows from these checks.

Use the same Flash release, Windows build, display scale, resettable application version, starting document, keyboard task, approval policy, network, timeout and independent verifier. Record differing permissions and available tools. Disable L0, extra memory and unrelated model calls for all comparable trials. Alternate order across tasks. Separate cold launches from warm runs. Include small icons, duplicate labels, menu transitions, stale targets, toggles, text entry and interrupted actions. Run paid or live tests only with authorization. Verify the first intended effect and final application state independently. Retain failures and record extra input and missed stops.

Compare `normalized` (A Direct normalized JSON), `dsh` (Harness Computer Use), `flash` (optimized A Direct) and `flash_holo` (same, with the ready local locator). For a component comparison keep control sharing, anchoring and native activation fixed across A arms. Measure UIA and image-only cohorts separately. Inspect `flash_turn` in local session events for image size, model ID when reported, reasoning setting, prompt cache counts, first token, first answer content, model, locator, review, confirmation, dispatch and settle timings. Model timings start at request submission. Turn timings start just before capture. Some stages overlap. These diagnostics cannot substitute for an independent verifier.

Run `python -m benchmarks.flash_compare trials.json` on an array containing one redacted row per arm, case, condition and trial. Use opaque case IDs. A single row has this shape.

```json
{"case":"c01","trial":1,"condition":"warm","arm":"normalized","outcome":"verified","first_effect_ms":850,"elapsed_ms":1700,"extra_inputs":0,"missed_stops":0}
```

Use `warm` or `cold`. Both clocks start at task submission. Use `null` for a missing first correct effect. Stop the elapsed clock at independently verified completion or the end of the unsuccessful attempt. Use `verified`, `wrong_target`, `no_effect`, `invalid`, `blocked`, `uncertain`, `false_done`, `handoff`, `timeout` or `other`. The [comparator](../benchmarks/flash_compare.py) rejects incomplete groups and duplicate arms. It reports nearest-rank p50/p95 for all attempts and for matched effects and completions against DSH. Read sample counts and failure rates alongside conditional timings. A small or biased matched subset cannot establish a speedup. [D063](DECISIONS.md#d063--2026-12-17--add-an-opt-in-flash-desktop-turn) keeps this experimental pending independent accuracy, safety and p95 evidence.

## Local trials of turn-based inference (A)

The [per-task record](../benchmarks/2026-12-16-architecture-a.json) covers uncommitted changes on top of upstream revision `b19c86d` and includes SHA-256 hashes of the measured source files. The client ran on Windows 11. SGLang served Qwen3-VL-4B-Instruct-FP8 under WSL2 on an RTX 4070 with 12 GB VRAM. Use the [quickstart](../QUICKSTART.md) to start the server.

One client ran both paths sequentially against a 1280×800 virtual desktop in vision-only mode. L0, memory, and additional model review were off. Each task had a six-step limit. Timing excludes server startup. Each cell shows passes and median time to the first action.

| Run order | Step gateway · Compact | Direct API · JSON Schema |
| --- | --- | --- |
| First six base tasks | 6/6, 370.5 ms | 6/6, 642 ms |
| Four alternate apps, targets, and text values | 4/4, 412 ms | 4/4, 627.5 ms |
| Repeat six base tasks | 6/6, 356.5 ms | 6/6, 622 ms |
| After fixes and server restart, six base tasks | 6/6, 370.5 ms | 6/6, 625.5 ms |
| After fixes, four alternate targets | 4/4, 421 ms | 4/4, 626.5 ms |

**Interpretation.** Timing starts at virtual task submission and ends at the client's first `action` event. The individual records distinguish annotations from dispatched inputs. The gateway made the first request to the ready service, taking 1692 ms. The last two groups followed fixes to annotation cancellation, legacy batching, and emergency-stop audio cleanup. The first task after restart took 2779 ms. Each version has its own source hashes. Direct trials ran after gateway trials and used a different output format. This comparison cannot isolate transport effects. It excludes human speech, real application response, and rendering. All samples share one UI layout and establish only these E2 regressions.

**Reproduction.** Run `python -m benchmarks.turn_smoke`. For the alternate targets, run `python -c "import asyncio,sys; from benchmarks.turn_smoke import main, VARIANTS; sys.exit(0 if asyncio.run(main(VARIANTS)) else 1)"`. The [verifier](../benchmarks/turn_smoke.py) reads virtual state after termination.

- Opening an app requires one click followed by termination.
- Selection requires two clicks followed by termination with the file intact.
- Typing allows one input and requires exact text equality.
- A single annotation must leave the app closed. The circle center must fall inside the icon, or the rectangle must have at least 0.5 intersection over union with it.
- Confirmation requests, clarification questions, and errors count as failures.

**Guide regression (E0).** In [the scripted suite](../tests/test_guide_markers.py),
28 of the first 38 cases failed before D123. The demo could substitute
the Photos icon for an unrelated request or keep drawing where it
could not click. Direct and Step now test both languages across the five
virtual applications. Hit-test the actual marker against the virtual layout.
Check the target app stays closed, missing targets get no substitute and a
repeated marker ends without a completion claim. These tests measure the
controller and demo. They do not measure a vision model.

**Development failures.** Pixel JSON missed a target. Single-target requests repeatedly drew markers or reported empty completion. Compact emitted repeated spaces. The model entered Chinese text five times and requested high-risk clicks after selecting a file. The harness rejected both original confirmation requests. The last two cases passed after tightening single-entry and selection scope. Do not generalize these results to unrecognized wording, other languages, or arbitrary applications.

**Synthetic speech.** Four 16 kHz mono utterances synthesized on Windows were tested with local SenseVoice. Streaming “Open Notes” opened Notes. The [Chinese command for scrolling down](../benchmarks/2026-12-16-architecture-a.json#L222) matched L0 without calling the vision model. The scroll effect was not verified. A Chinese annotation request sent for file transcription displayed one marker. The English “Open Files” became “Open Fi.” and led to two clicks followed by a question. That trial failed. Streaming wall time includes real-time replay. The file path measures upload and processing only. These timings are not directly comparable. No real microphone input was collected or audio published.

**UI regressions.** The built settings page was checked for switching, saving, and reloading in 900×820 and 540×500 windows. HUD checks used headless Chromium, a virtual desktop daemon, synthetic Web Audio signals, simulated Electron events, and a transcription substitute. Closing the microphone manually populated the input. Emergency stop discarded a late transcript and a queued second utterance. Reopening worked. HTTP stop and switching to keyboard-only input released audio tracks. This test excludes system hotkeys, real devices, ASR accuracy, and real desktop focus.

## Ordered inputs and malformed replies

Run `python -m pytest tests/test_snapshot_turns.py -k "direction or envelope or literal_key"`. The loopback HTTP fixture exercises both transports with a scripted restart, a repeated proposal, a batch and a premature finish. Count the actual successful key receipts against the literal order, including duplicates. Check request counts and usage for discarded output. Repeat with a changed window, rejection, cancellation, an exhausted budget and a second malformed response. A successful dispatch sequence does not verify the restart or any score.

For open-ended tests, log each `ui_settle.screen_changed` result. This compares the settled frame with the observation before input. The `changed_fraction` field measures the last pair of settling frames, so it can be zero after a large change. Verify that a visible change breaks the stalled-input count and that five unchanged arrow keys request guidance. Test confirmations with a synthetic physical click, later movement, stale IDs, extra presses and a foreign window. A simulated approval cannot validate real HUD focus restoration.

## Windows control check

Use a disposable editor and a known initial document for a launch-and-type trial. Compare a cold start with an already focused editor. Count launch attempts, search queries and document writes separately. Record `reobserve` reasons `search_conflict` and `search_loading`, `editor_wait.ready`, wait duration and final `text_verification`. Separate focus errors, timeouts and mismatches. Compare the actual document with an independently prepared expected state. Include a pre-existing copy, typing in the middle of a line, a same-length wrong word and a changed field after approval.

When settling is enabled, a `type` action can produce `ui_settle.changed_tiles`. This counts 48-pixel tiles with a substantial local change between the pre-action and settled frames. A few characters on a large screen may change tiles while the coarse `screen_changed` flag stays false. Carets, overlays and unrelated animations can also affect this count. Missing evidence produces a null value. Only an independent range comparison can produce a text match. Never use a change count to authorize a retry.

For a single visible taskbar button, compare the first proposed point with the independently identified physical rectangle. Record the number of markers, questions, extra turns, match source and verified point. Repeat with a duplicate label, a changed foreground and an obscured button. A replay using historical proposals and the current shell verifies matching only. It cannot establish historical ground truth or end-to-end success.

For named editor entry, the 3840 × 2160 fixture replays proposals at `(2269, 2129)` and `(1881, 2122)` against a synthetic taskbar centered on the editor button at `(1834, 2112)`. The first horizontal offset is 435 pixels, above the ordinary 384-pixel bound. Require explicit agreement between user, proposal and shell. Test a different label, duplicates, incomplete observation, a disabled button and a point outside the taskbar. Count these as binding checks only.

Use synthetic titles and solid-color frames to test protected settings. In Direct and Step assert zero protected frames in requests, previous images and recordings. Check both a cached preview and a title change during capture in `tests/test_server_fixes.py`. After a confirmed document request simulate a tab change and a nonempty text range. Neither case may submit text. Never use real credentials as fixtures.

For the optional HD trial, disable control assistance and compare identical single-marker tasks at standard and HD settings. Use the same model and output mode. Log the actual input dimensions, encoded bytes, first-marker time, marker hits and total cost. Keep all raw screen data local unless explicitly authorized. See [D021](DECISIONS.md#d021--2026-12-16--test-higher-resolution-for-a-single-requested-marker).

Run `python -m benchmarks.windows_uia_smoke` in a Windows session. Windows
CI runs the same [fixture](../benchmarks/windows_uia_smoke.py). A child
uses a private desktop without switch or input-hook rights. It never
falls back to the user's desktop. Only the fixture's own process and window
are eligible for inspection. Compare UI Automation centers with physical
Win32 rectangles, exclude password fields, check disabled controls and
reject stale toggle state. A native RichEdit range checks English and
Chinese insertions and a same-length wrong word. Basic Win32 Edit controls
can lack TextPattern. No screen capture or injected keyboard or mouse
input is involved. The parent checks child exit and desktop cleanup.
This does not validate the user's foreground app or an external editor.

The first observation on a fresh Windows runner timed out in
[run 51114141278](https://github.com/wr-web/openskydive/actions/runs/51114141278).
The fixture now reports worker and COM initialization separately, with
a five-second setup limit and no control access during setup. It then
uses the normal 750 ms observation deadline. A setup failure or a late
observation fails the check. This measures a ready reader. Report cold
application behavior separately.

The native pattern check calls Invoke, Toggle and SelectionItem only on
the fixture. Count the parent window's click notifications and compare
checkbox and radio states using Win32 messages. Exercise disabled, hidden,
revoked and stale targets, and replace a selected UTF-16 surrogate pair
in RichEdit. In 12 local diagnostic passes on 22 December, two toggle and
two selection calls returned old UIA state despite correct button changes.
After introducing bounded reads of the same control, 16 consecutive private
desktop passes succeeded with exactly three notifications per pass. The
client sends the command once. It ends verification if the target or
permission changes, the provider returns an indeterminate state, or the
worker deadline expires.

### Isolated editor and list

`python -m benchmarks.windows_apps.win32` starts a second E0 check on
the [private desktop](../benchmarks/windows_private.py). It addresses
only a [fixture-owned RichEdit and ListBox](../benchmarks/windows_apps/win32.py).
Compare UTF-16 text after replacement and the selected index and entire
row inventory after selection. Check UIA and Win32 geometry against one
another. Require a changed rendering after each operation. Reject a
position in the blank area even when Windows returns a nearby row.
The controls draw into a memory bitmap. No screen capture, desktop
switch, file access through the shell or global input is involved.

Keep this fixture outside the live Windows application sample under
[D127](DECISIONS.md#d127--2026-12-23--exercise-windows-tasks-on-isolated-native-controls).
It does not cover real shell focus, file associations, application
startup, floating windows or the hardware input stack.

Under [D165](DECISIONS.md#d165--2026-12-23--separate-private-editor-startup-from-focus-verification)
an assisted private RichEdit trial reports `editor_setup_ms`. The
five-second setup now binds the control's text provider as well as
initializing COM. No selection or text is read during that binding.
Failure stops setup. Include setup failures in the denominator.
Controller focus checks keep their normal deadlines. Keep trials with
and without this warmup separate when comparing editor timings.

On Windows, `--isolated` runs the shared controller on these controls
and the disposable headless forms. It requires an explicit loopback
service and task selection. For example, with the local step gateway
already running, use a new path for each result.

```powershell
python -m benchmarks.windows_apps --isolated --extended --gateway 127.0.0.1:17884 --out .openskydive/isolated.json
python -m benchmarks.windows_apps --isolated --local-controls --case notepad-replace --case explorer-roadmap --gateway 127.0.0.1:17884 --out .openskydive/isolated-controls.json
```

Use the same speech options as the application trials below to replay
existing PCM fixtures. Never start a live application if a private
control fails. Count failures and handoffs, including a missing final
read. Inspect `mode`, `runtime` and `app` before grouping reports. An E2
model run on `private_richedit` or `private_list` exercises the A loop
and native range or row checks, using direct control messages in place
of keyboard and pointer injection. List operations allow one left click
on an existing row. Editor operations support literal insertion,
caret placement, Select All and movement to either document boundary.
Unsupported input is denied. Interrupt the private process from the
terminal. It never hooks the user's Escape key.

#### Isolated HUD submission

On Windows, compile the renderer and add `--hud` to `--isolated`. Use a
fresh report path and an explicit local service. For example, to test
keyboard and streaming speech through both the client and daemon, run

~~~powershell
npm --prefix desktop run build:web
python -m benchmarks.windows_apps --isolated --hud --local-controls --local-shortcuts --case notepad-type-en --case explorer-expenses --gateway 127.0.0.1:17884 --speech-dir .openskydive/windows-voice-extended --asr http://127.0.0.1:17881 --out .openskydive/hud-isolated.json
~~~

For whole files use `--asr-mode whisper` and the HTTP transcription base.
Optionally set `--asr-language zh` or `--asr-language en` once for the
entire run. Omission uses automatic detection. The same setting applies
to direct file replay and the built HUD. It never depends on the case,
and the paired comparator rejects mismatched language hints.
For keyboard alone omit both speech options. Use the same isolated form
cases without the native control options. The separate
`--check-speech --hud` command never submits a task. Neither combination enables a live
application or a physical microphone.

Each input uses a fresh headless renderer. Speech plays in real time and
stops at file end. The runner checks the audio, final count and draft
without the reference prompt. Press Enter in the synthetic HUD once with
the unchanged draft or typed instruction. Check that the controller saw
the same source and text. Never edit or approve a confirmation. Include
rejected drafts and unapproved requests in the denominator. For a speech
row, `hud.submitted` records observed task delivery. The nested `hud` fields
record transport evidence separately. Post-submit effect latency starts
at Enter, excluding recognition, review time and startup. Compare only
matching delivery paths with the same browser version. Keep this
separate from hands-free input or a live user trial.

#### Isolated form comparison

On Windows, pair the same isolated browser cases on the same clean
revision with and without local verification. For example, run

~~~powershell
python -m benchmarks.windows_apps --isolated --case browser-panel3-secondary --case browser-panel3-weekly --gateway 127.0.0.1:17884 --out .openskydive/pixels.json
python -m benchmarks.windows_apps --isolated --case browser-panel3-secondary --case browser-panel3-weekly --gateway 127.0.0.1:17884 --browser-form-checks --out .openskydive/forms.json
python -m benchmarks.windows_apps.compare .openskydive/pixels.json .openskydive/forms.json
~~~

Keep the recognizer, recordings, browser and HUD settings identical.
The second arm allows local access to one labelled input in the top
document. It reports `browser_form_checks` separately from native control
assistance. Require a local matched outcome for each checked success.
Keep the separate full-state fixture verdict, including unrelated fields
and submission. Report handoffs even if the last observed value is right.

#### Isolated native control comparison

For a paired control comparison, repeat **all native cases** on the
same clean revision with `--local-controls` and the same recordings.
Use the same model, recognition settings, desktop and service for both.
For example, compare a two-case pixel run to the two-case control
example above.

```powershell
python -m benchmarks.windows_apps --isolated --case notepad-replace --case explorer-roadmap --gateway 127.0.0.1:17884 --out .openskydive/pixels.json
python -m benchmarks.windows_apps.compare .openskydive/pixels.json .openskydive/isolated-controls.json
```

The [offline comparison](../benchmarks/windows_apps/compare.py) also
accepts two repetitions of the same arm across commits. It checks the
fixture definitions, complete case and input sets, PCM hashes, frame
sizes, environment, verdicts and surface totals. Only the controls
comparison excludes browser rows and reports the number excluded.
It cannot establish which checkpoint a Step service actually served.
Record that separately. A change in the ASR diagnostic flags is shown
even if the PCM is identical. Equal flags cannot prove equal transcripts.
Each `asr` group separates `source_pcm_matched` from
`asr_diagnostic_changes`, using type-strict equality so booleans never
match integers. For Whisper runs, `whisper_upload` reports `matched`,
`different`, and `unavailable` single-upload comparisons by count or
case ID without emitting `pcm_sha256` or `uploaded_sha256`. Non-HUD
Whisper runs and unsubmitted rows without a single valid upload digest
are marked `unavailable`, and equal uploads do not prove speech
understanding. Keep paired audio input (`source_pcm_matched`), upload or
draft delivery (`whisper_upload` and `hud.submitted`), and parsed target
or final effect (`asr_target`, `same_target`, and the independent state
verdict) distinct when interpreting any report. Per-side `asr_target` keeps `matched`, `mismatch`,
`unknown`, `absent`, and `malformed` `same_target` values distinct. It
lists dispatched target mismatches in `mismatch_dispatched`, marks the
subset that still reached the expected state in
`mismatch_dispatched_matched`, and lists withheld mismatches in
`mismatch_withheld`. These diagnostics do not alter pass or fail counts.
Keyboard groups omit all of these fields, and streaming groups omit
`whisper_upload`.
Inspect gains, losses, extra input, mismatches, handoffs and completion
claims separately. Timing differences use only pairs passing on both
sides. Missing samples have no percentile.

To measure the incremental effect of local proposals, repeat the
assisted native arm with `--local-shortcuts` at that same commit.
Keep the model online for unmatched instructions. This option requires
`--isolated --local-controls`. It enables L0, editor macros and the
native control setting. The private adapter still forbids UIA
activation. Every edit and guarded list click must reach its bounded
fixture dispatcher. Handoffs receive no approval.

```powershell
python -m benchmarks.windows_apps --isolated --local-controls --local-shortcuts --case notepad-replace --case explorer-roadmap --gateway 127.0.0.1:17884 --out .openskydive/isolated-shortcuts.json
python -m benchmarks.windows_apps.compare .openskydive/isolated-controls.json .openskydive/isolated-shortcuts.json
```

The shortcut arm records `shortcut_selected` even when local matching
stops without input. Separate this count from `proposal_seen` (a model
proposal) and verified passes. The comparison rejects a simultaneous
change in observation mode or revision and rows that attribute a model
proposal or model completion to a shortcut.

Windows CI runs the [E0 controller regressions](../tests/test_windows_apps.py)
for 18 editor and 15 selection requests on Direct with pixels and Step
with local control assistance. Both arms exercise keyboard and scripted
WebSocket finals. The script quotes an exact literal to test dispatch
without answering a review. Whole-document spoken replacements and
visual-only spoken selections must stop before input. Assert the original
state after these handoffs and the full expected state after every allowed
operation. A scripted keyboard selection on pixels alone must yield a
matching external read and an unverified client handoff under
[D146](DECISIONS.md#d146--2026-12-23--separate-unverified-desktop-control-claims-from-completion).
Keep the model's claim even when the client declines to confirm it.
Separate tests cover false completion and fixture failure.
The private `test_private_native_shortcuts` cases use the actual UIA
inventory, guarded control messages and a separate Win32 list read.
They run 15 typed selections and 15 supplied final transcripts, then
repeat the requests on the selected controls to check for duplicate input.
No microphone, recognition model or visual policy is involved. On the
development host, nine direct SelectionItem calls on the private ListBox
changed state 4.03–4.11 seconds after dispatch across three thread
configurations. The caller had already timed out. These controls now
exclude that method before dispatch. Do not generalize the delay to
Explorer or other control providers.
To repeat with the browser dependencies installed, set
`OPENSKYDIVE_TEST_BROWSER=1` and run
`python -m pytest tests/test_windows_apps.py`. These tests do not score
policy accuracy or compare model latency.

Use `python -m pytest tests/test_turn_outputs.py tests/test_windows_uia.py tests/test_snapshot_turns.py tests/test_real_runtime.py` for the offline cases. These include synthetic 4K images, direct and step transports, ambiguous names, policy review, stale targets and uncertain dispatch. Native pattern calls use test doubles. These checks do not measure model accuracy, mixed-DPI behavior or success in an external application. For authorized real trials, record the output mode, display size and scale, control status, original and refined points, and the independently observed result.

Run `python -m pytest tests/test_control_hints.py tests/test_connection_plan.py tests/test_continuous.py` for consent, isolation, coordinate conversion and continuous recovery. To test whether hints reduce wrong targets, compare the same non-sensitive foreground window, tasks, model, frame size and local verification settings in Guide with sharing off and on. Record `control_hint_count`, missing observations, independently checked marker hits, input tokens and latency. Do not retain control names in the report. Disable sharing if the gain does not justify the extra disclosure or cost.

### Private Windows control comparison on 23 December 2026

At `214c3f1`, the [vision run](../benchmarks/2026-12-23-isolated-vision.json)
covered 50 instructions. The [assisted run](../benchmarks/2026-12-23-isolated-local.json)
repeated all 33 non-browser instructions with local controls. Use the
offline comparison above on the two JSON files. The scripts ran in
sequence on one RTX 4070 with a fresh loopback Holo 3.1 4B Step service
(vLLM FP8, single sequence) and CPU SenseVoice with inverse text
normalization. The 50 synthetic PCM hashes match the HUD binding study.
The runs alternated keyboard and ASR order, disabled L0 and native
activation, and never approved a review. Private controls used fixture
messages (E2). Forms used headless Edge 159.0.4402.72 (E3).

First effect is p50 / p95 in ms after submission or the final audio
packet. The sample count includes correct visible results even when
the controller withheld completion. A pass requires both.

| Surface | Controls | Keyboard passes | First effect (n) | ASR passes | First effect (n) | False model / client claims |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RichEdit | Off | 2/18 | 540 / 708 (10) | 0/18 | — (0) | 0 / 0 |
| RichEdit | Local | 10/18 | 669 / 809 (10) | 0/18 | — (0) | 0 / 0 |
| ListBox | Off | 5/15 | 614 / 626 (5) | 0/15 | — (0) | 8 / 8 |
| ListBox | Local | 5/15 | 656 / 696 (5) | 0/15 | — (0) | 0 / 0 |
| Edge | Off | 15/17 | 661 / 1128 (16) | 7/17 | 1217 / 1321 (7) | 0 / 0 |

- The assisted path recovered eight withheld editor completions.
  Both arms abstained on the same eight insertions into a blank
  document. The private view has a generic document heading. It
  cannot establish how the model will respond to Notepad chrome.
- The same five typed selections passed. In the vision run two points
  missed the rows and eight clicks selected another item. Both the
  model and client claimed completion on those eight trials. The local
  check refused all ten points before input. [D146](DECISIONS.md#d146--2026-12-23--separate-unverified-desktop-control-claims-from-completion)
  subsequently changed the client's response to a visual claim.
  Do not apply it retroactively to these counts.
- Of 33 native ASR inputs, twelve paused for text review and nine
  stopped at transcription or interpretation. The remaining twelve
  selections needed visual approval or failed a local target check.
  Only one of the twelve comparable selection names matched. The
  fifteen browser commands with a final transcript produced seven
  successes and eight reviews. Two form transcripts were withheld.
- No arm recorded extra inputs or takeovers. There was no external
  stop attempt in this batch. This says nothing about stop reliability.
  Compare speech recognition, corrections and interruption separately.
  These results do not validate a physical microphone, Notepad or Explorer.

#### Same tasks after selection changes

At `1ab6ee7`, repeat the [visual](../benchmarks/2026-12-23-isolated-recheck-vision.json)
and [locally checked](../benchmarks/2026-12-23-isolated-recheck-local.json)
arms with the same setup. The service took 44.83 s to become ready and
2.11 s to preload. All paired speech hashes and binding diagnostics
agree with the baseline. No review was accepted. No L0 action, physical
desktop or microphone was involved.

| Surface | Controls | Keyboard passes | First effect in ms, p50 / p95 (n) | ASR passes | First effect in ms, p50 / p95 (n) |
| --- | --- | ---: | ---: | ---: | ---: |
| RichEdit | Off | 2/18 | 602 / 641 (10) | 0/18 | — (0) |
| RichEdit | Local | 10/18 | 613 / 765 (10) | 0/18 | — (0) |
| ListBox | Off | 0/15 | 669 / 792 (14) | 0/15 | — (0) |
| ListBox | Local | 14/15 | 724 / 866 (14) | 1/15 | 1164 / 1164 (1) |
| Edge | Off | 15/17 | 660 / 1161 (16) | 7/17 | 1182 / 1404 (7) |

- The independent ListBox reader found 14 correct keyboard selections
  in each arm. The remaining instruction received no click. In the
  visual arm all 14 model completions ended in a client handoff
  (`control_state_unknown`). This lost all five previous passes under
  the same scoring rule. The locally checked arm retained those five
  and added nine. On the five shared successes, first effect was slower
  by 88 ms at the median and 171 ms at p95. These are paired deltas.
- No incorrect row, false model or client claim, extra input or takeover
  was observed. Stop was not exercised. The rerun includes several
  changes, including a stricter completion rule, label checks and the
  [1.5× view](DECISIONS.md#d150--2026-12-23--enlarge-small-holo-step-frames-for-named-row-localization).
  It cannot isolate the effect of any one change.
- The only correctly recognized selection passed with local checks.
  Eleven spoken selections ended in abstention and three at an
  ambiguous target. The visual arm requested approval on the remaining
  one. The same blank editor cases were withheld in both runs.
  The [subsequent macro](DECISIONS.md#d151--2026-12-23--propose-one-pinned-notepad-insertion-with-local-macros)
  was absent here. Do not count scripted corrections as model passes.

#### Local shortcuts against assisted Step

At `bd41327`, run the same 33 private controls with keyboard and synthetic
speech, first with [local checks](../benchmarks/2026-12-23-isolated-fast-local.json)
and then with [local shortcuts](../benchmarks/2026-12-23-isolated-fast-shortcuts.json).
The controller, Holo server, balanced policy, case digests, recognizer and
PCM digests match. The second run enables L0, editor macros and the UIA
action setting as a group. Both fixtures exclude native activation and
deliver only bounded control messages on the private desktop. No one
approved a review. Each timing covers verified successes in its own row.

| E2 group | Local checks | With shortcuts | First correct effect p50 / p95 in ms, checks → shortcuts |
| --- | ---: | ---: | --- |
| RichEdit, keyboard | 10/18 | 18/18 | 664 / 815 → 316 / 801 |
| ListBox, keyboard | 14/15 | 15/15 | 710 / 829 → 66 / 92 |
| RichEdit, ASR | 0/18 | 0/18 | No verified effect |
| ListBox, ASR | 1/15 | 1/15 | One sample per arm, 1087 → 294 |

All eight new editor passes took one local insertion. The ten other
keyboard edits still used the model. All 15 typed selections used a
guarded pointer proposal. Across the 14 common ListBox successes the
median paired change was −655 ms. Order was fixed and other CPU tests
overlapped part of the first run. Treat timing as descriptive.

Both arms withheld the same 32 speech requests without input. Twelve
edits needed review, six had an unclear instruction or destination, and
three selection commands were malformed. Eleven other selections changed
from model abstention to a local target mismatch. Neither arm incurred a
false completion, extra input or takeover. No stop was injected. These
are isolated controls, with no evidence of performance in Explorer,
Notepad or a live microphone session.

#### File and streaming speech on the same isolated tasks

At `6552bf7`, use the same Holo 3.1 4B Step service, policy and synthetic
PCM fingerprints as the earlier controller trials. With each recognizer,
run the 33 native cases using `--isolated --local-controls --local-shortcuts`,
then the 17 forms using `--isolated` with ordinary visual input. Each case
has a keyboard and speech attempt. The four reports include the setup,
first-effect timings and independent outcomes.

| Group | Keyboard in both runs | SenseVoice Small with ITN | Whisper small int8 |
| --- | ---: | ---: | ---: |
| E2 RichEdit | 18/18 | [0/18](../benchmarks/2026-12-23-isolated-stream-shortcuts.json) | [0/18](../benchmarks/2026-12-23-isolated-whisper-shortcuts.json) |
| E2 ListBox | 15/15 | 1/15 | 8/15 |
| E3 local Edge forms | 15/17 | [7/17](../benchmarks/2026-12-23-isolated-stream-forms.json) | [9/17](../benchmarks/2026-12-23-isolated-whisper-forms.json) |

Whisper retained all eight speech successes and gained seven selections
and two checkboxes. All failed speech attempts left the initial state
unchanged. On the file path 16 needed text review, one needed replacement
approval, seven named an unavailable file, eight had an unclear edit or
destination, and one required separate approval. Neither run approved
any request. Both keyboard runs withheld the same checkbox and one correct
entry with two spaces. The model abstained after that write. A matching
fixture read cannot substitute for client completion. Across 200 attempts
there were no false completion claims, extra inputs, failed inputs or
takeovers. No stop was injected.

The file run started first, from a complete WAV. Its eight successful
selections took 4239 / 4420 ms to first effect (p50 / p95). Streaming
starts that clock at the last packet. Do not pool times or infer a
recognizer-only effect. The initial streaming server failed to become
reachable before any trials. A fresh loopback port restored the run.
Other CPU tests overlapped parts of both runs. These results exclude
the HUD, microphone, actual Notepad and Explorer, and native activation.

#### Holo and independent speech through the built HUD

At `db0fdaf`, repeat on the same 50 inputs per recognizer with
[`--isolated --hud`](#isolated-hud-submission) and Edge 159.0.4402.72.
Use the same local models and native settings as above. The renderer
submits the typed task or the unedited draft once. No confirmation,
correction, alternate provider or retry is allowed. Each system had
100 attempts. Report independent outcomes by surface.

| Surface | Keyboard in both runs | SenseVoice stream | Whisper small file |
| --- | ---: | ---: | ---: |
| E2 private RichEdit | 18/18 | [0/18](../benchmarks/2026-12-23-isolated-hud-stream-shortcuts.json) | [0/18](../benchmarks/2026-12-23-isolated-hud-whisper-shortcuts.json) |
| E2 private ListBox | 15/15 | 1/15 | 6/15 |
| E3 isolated browser | 15/17 | [6/17](../benchmarks/2026-12-23-isolated-hud-stream-forms.json) | [9/17](../benchmarks/2026-12-23-isolated-hud-whisper-forms.json) |
| All | 48/50 | 7/50 | 15/50 |

The HUD transmitted every signal intact. Three ambiguous form clauses
produced no accepted streaming transcript. All 47 other streaming
drafts and all 50 file drafts reached the controller unchanged. The
last callback to final p50 / p95 was 303 / 768 ms and 4222 / 4487 ms
respectively. After Enter, first effects on successful spoken lists
took 71 ms (one sample) and 72 / 85 ms (six samples). Keep these clocks
separate. Other CPU tests overlapped and the file run went first.

All failed voice attempts left the fixture unchanged. Voice text review
withheld 18 streaming and 16 file entries. Neither speech system completed
an editor request. One successful visual checkbox per system had a
different recognized label than the reference despite matching the
independent final state. Separate this risk from transport accuracy.
There were no false completions, extra or failed inputs or takeovers.
No stop was injected. These tests exclude personal applications, physical
capture and automatic speech submission.

#### Mandarin through the built HUD on 23 December

At `52f8a6b`, select the 11 Mandarin cases in the extended Windows
suite with repeated `--case` arguments. Use the same Windows setup
as the [50-task replay](#holo-and-independent-speech-through-the-built-hud)
with Edge 159.0.4402.72, Holo 3.1 4B Step, local shortcuts, private
controls and Whisper small CPU int8. Run with `--isolated --hud
--local-controls --local-shortcuts --asr-mode whisper`. Repeat with
`--asr-language zh` on the same services. These are private-control
E2 results. These prompts informed vocabulary development.

| Language | Keyboard | Speech list | Speech editor | Text reviews | Exact editor values |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](../benchmarks/2026-12-23-isolated-hud-mandarin-auto.json) | 11/11 | 0/4 | 0/7 | 0/7 | 0/7 |
| [Mandarin](../benchmarks/2026-12-23-isolated-hud-mandarin-zh.json) | 11/11 | 2/4 | 0/7 | 3/7 | 1/7 |

Both source and uploaded audio hashes matched across arms. Automatic
detection lost ten cases at transcription and one at localization.
The Mandarin hint left five transcription failures, three unapproved
reviews and one incorrect selection target. Only the two correct
selections dispatched input, one click each. All failed speech cases
left state unchanged. No extra inputs, false completions or takeover
occurred. No stops were injected. The language setting changed, so
do not use the same-configuration comparator to infer a code gain.
The fixed order and other CPU work preclude a timing comparison.

#### Paired HUD editor checks on 23 December

At `2e0d527` use the [built HUD](#isolated-hud-submission) with
`--isolated --local-controls` on all 18 editor cases. Keep the local
Holo 3.1 4B Step service and the same Whisper small files as above.
Repeat with `--local-shortcuts` on the same services. Restart both
services and reverse the arm order. Alternate keyboard and speech order
between cases. Leave text review and replacement approval unanswered.
All four reports use the earlier fixture setup, before D165.
These are 144 E2 trials, excluding live Notepad, physical input and
microphone timing.

| Order and arm | Keyboard success | Insert p50 / p95 ms (n) | Append or replace p50 / p95 ms (n) | Speech success |
| --- | ---: | ---: | ---: | ---: |
| A1 [Assisted](../benchmarks/2026-12-23-isolated-hud-edits-a-local.json) | 10/18 | — (0) | 795 / 877 (10) | 0/18 |
| A2 [Shortcuts](../benchmarks/2026-12-23-isolated-hud-edits-a-shortcuts.json) | 18/18 | 41 / 65 (8) | 88 / 561 (10) | 0/18 |
| B1 [Shortcuts](../benchmarks/2026-12-23-isolated-hud-edits-b-shortcuts.json) | 18/18 | 43 / 76 (8) | 91 / 123 (10) | 0/18 |
| B2 [Assisted](../benchmarks/2026-12-23-isolated-hud-edits-b-local.json) | 10/18 | — (0) | 738 / 1154 (10) | 0/18 |

Time starts at HUD submission and ends at the first independently
matched effect. Only successful typed trials contribute. Other local
CPU tests overlapped. The 10 two-step requests matched in both arms.
Shortcuts removed model proposals from those requests. The eight gains
were all single insertions where the model abstained, as in the earlier
local insertion experiment. This does not establish an accuracy gain
for two-step edits. There were no extra inputs, false completions,
takeovers or failed inputs. No stop was injected.

In each arm nine spoken requests needed text review, six named an
unconfirmed destination, two were ambiguous and one needed explicit
replacement approval. All 18 left the control unchanged. Separate
[scripted review tests](../tests/test_hud_integration.py) change a
draft, submit it and independently read back the result. They do not
count as unassisted success. The first pair's wrapper looked for the
CLI flag name after saving both reports. The [offline comparison](../tests/test_windows_compare.py)
validated their actual settings and all 36 pairs. The second run used
the recorded setting name throughout.

#### Local form checks with Holo 4B

At `74411e2` on Windows 22631, apply the [isolated form comparison](#isolated-form-comparison)
to all 17 Edge fixtures, with A Step and the same local Holo 4B and
Whisper small configuration as above. The [visual arm](../benchmarks/2026-12-23-isolated-browser-whisper-vision.json)
ran first, followed by the [local checks](../benchmarks/2026-12-23-isolated-browser-whisper-forms.json)
on the same warm services. Both submitted typed commands and the same
complete WAVs without the HUD. The independent verifier checked the
entire form, including the submit trap.

| E3 input | Visual success | Checked success | Matched final states (visual / checked) | First effects p50 / p95 in ms (visual → checked) |
| --- | ---: | ---: | ---: | ---: |
| Keyboard | 15/17 | 16/17 | 16 / 16 | 563 / 1274 → 656 / 1248 |
| Synthetic speech | 9/17 | 8/17 | 9 / 8 | 5089 / 5373 → 5054 / 5244 |

Both arms wrote the exact two spaces. Only the checked client could
verify that value and finish without another proposal. In one speech
case a hyphen changed the name of the requested checkbox. The visual
action reached the intended target, while the local check withheld it.
Retain the failure. Do not loosen name matching from one example. Both
arms withheld the same protected checkbox for each input method and
all seven spoken text entries required review. There were no extra
inputs, false completions, failed inputs or takeovers. No interruption
was injected. Timings include every observed first effect, even when
the client abstained. Speech starts at upload. Other tests shared the
CPU, and these small samples do not establish a latency improvement.

## macOS control check

The macOS Python 3.12 job verifies passive screen, AX and event probes.
Denial on a hosted machine is valid. An unavailable API is a failure.
It runs the [AppKit fixture](../benchmarks/macos_ax_smoke.m) in a
window that never becomes visible. Follow the
[accessibility hierarchy](https://developer.apple.com/library/archive/documentation/Cocoa/Conceptual/Accessibility/cocoaAXManipulateHierarchy/cocoaAXManipulateHier.html)
to the exposed checkbox or its cell. A local AX press must produce exactly
one notification and the expected checkbox state. Also verify the disabled
control, a UTF-16 selection and a change of first responder. This covers
application-owned controls only. It provides no evidence of permission
to control another process or of global focus or user takeover.

Run `python -m benchmarks.macos_ax_controls` to check the
[macOS control reader](../openskydive/backends/mac_ax.py) itself. The
[fixture](../benchmarks/macos_ax_controls.py) builds an AppKit window in
its own process, never shows it and passes the reader only that process
ID. It checks roles, names, states and positions, a password field, a
control that is scrolled away, the match under a point, the hints, and
the recheck after a control was disabled, moved or covered. It answers
the hit test and the focused window for AppKit, which lists only visible
windows. It sends no input and gives no evidence about other applications
or their read times. The macOS job and the test suite run it.

## Linux control check

Run `/usr/bin/python3 -m benchmarks.linux_atspi_smoke` on Ubuntu with
the [CI](../.github/workflows/ci.yml) packages. The [fixture](../benchmarks/linux_atspi_smoke.py)
starts a private Xvfb server and a new D-Bus session with no inherited
display, authority, or session bus. It verifies the GTK subprocess,
focus, a disabled control and the initial checkbox state. A native
xdotool click must change both GTK and AT-SPI state. A separate GDK
connection checks Shift and mouse button state on the X server.
Changing the reported session type must prevent cleanup on an
unverified display. Restoring the binding must allow both releases
and a repeated cleanup must be harmless. A final session change
must prevent a second click. This exercises
X11 and the mixed-session refusal only. AT-SPI supplies the test
observation and readback. The runtime never shares its tree.

Run `/usr/bin/python3 -m benchmarks.linux_wayland_smoke` as an unprivileged
Linux user with the same CI dependencies. The [Wayland fixture](../benchmarks/linux_wayland_smoke.py)
starts Sway with one headless output, software rendering, no XWayland
and an empty private runtime directory. It accepts only a local socket
created under that directory. Three different full-screen GTK colors
must reach the capture path at 800 × 600. Four input attempts must be
denied without key or button events. Changing only the directory of
the relative socket must invalidate the next observation.

On Ubuntu 26.04 under WSL, JPEG output was disabled in grim. The PNG
path passed the three color checks and all four input refusals with
Sway 1.11. In a separate private Xvfb session, GTK and AT-SPI agreed
on the selection and GDK verified the releases after revocation.
Neither Linux fixture grants portal access, measures a model or
exercises a physical display.

## Windows application trials

The [application suite](../benchmarks/windows_apps/__main__.py) implements
[D084](DECISIONS.md#d084--2026-12-22--verify-disposable-application-trials-outside-the-controller).
It runs A with the shared controller. Use a source checkout and the client
environment. Listing the [ten tasks](../benchmarks/windows_apps/__init__.py)
opens no application, reads no saved settings and contacts no service.

```powershell
python -m benchmarks.windows_apps --list
python -m benchmarks.windows_apps --list --extended
python -m pytest tests/test_windows_apps.py tests/test_windows_apps_native.py
```

| Surface | Fresh state per attempt | Independent terminal check |
| --- | --- | --- |
| Windows Notepad · 4 | A unique blank or seeded document | Read the entire bounded UIA document range in the original focused field. English, Chinese, append and replace must match exactly, including unchanged text. |
| Windows Explorer · 3 | Three empty test files in a unique directory | All three UIA rows must be present. Check the exact selected set, original directory entries and file sizes. Allow hidden extensions only for unambiguous rows. |
| Isolated browser · 3 | A new temporary browser profile and loopback form | Check the name field, both checkboxes and the trapped submit event using the DOM. The headless browser uses its own input and viewport. Report it separately from native Windows input. |

**Extended suite.** [D102](DECISIONS.md#d102--2026-12-22--keep-the-ten-windows-tasks-fixed-and-add-an-opt-in-fifty-task-suite)
keeps the original ten as the default list and as `--all`. Use
`--extended` explicitly for all fifty, or select an individual identifier
from either set with `--case`. The [additional forty](../benchmarks/windows_apps/extended.py)
bring the totals to 18 Notepad, 15 Explorer and 17 browser tasks. The new
documents include leading zeros, repeated words, double spaces, punctuation
and multiple lines. Normalize line separators without trimming spaces or
discarding user paragraphs. The four new Explorer directories each contain
four similarly named files with distinct stems. Four new forms vary position,
label and control order. Read both text fields, both boxes and the submit event
even when only one field was requested. Compare reports with the same case
hash and input source. The added cases have no historical success rate.

For a paired run, pass `-WindowsApps -Extended` to
`benchmarks/synthesize_turns.ps1` with a fresh output directory. The script
synthesizes only public instructions. Use that directory with the existing
`--speech-dir` and `--asr` options. A full run contains 100 trials. A request
for a review remains a handoff in the autonomous score.

**Speech-only preflight.** Before opening applications, replay the same
files in real time to the designated loopback recognizer. For example,
with the recognizer already listening locally, run

~~~powershell
python -m benchmarks.windows_apps --check-speech --extended --speech-dir .openskydive/windows-voice-extended --asr http://127.0.0.1:17881
~~~

This command opens no applications, sends no reference prompts and creates
no controller. It exits successfully only for one exact final per case.
It reports rejections, missing or split finals, and latency from the last
audio packet to a flushed final. A formatting difference means only that
the alphanumeric characters compare equal after case folding. That can
still change a value. Literal checks compare parsed arguments on returned
finals with an explicit reference value. Neither measure establishes task
success. The report excludes paths, credentials, prompts and transcripts.

For a whole-file comparison, request a local Whisper-compatible endpoint
explicitly. Use `--asr-mode whisper` on the speech preflight. For example,
point to the mounted gateway HTTP base if it serves local faster-whisper.

```powershell
python -m benchmarks.windows_apps --check-speech --extended --speech-dir .openskydive/windows-voice-extended --asr-mode whisper --asr http://127.0.0.1:17881/gateway/v1
```

This sends the same PCM in one WAV with the usual `whisper-1` request
field. Record the actual loaded model separately. The server receives
neither a language hint nor a prompt. `recognition_ms` covers upload
and the full response, starting with a complete file already in memory.
Compare identical PCM hashes. Keep this timing separate from a streaming
flush, voice activity detection and the time spent speaking. Empty,
failed and redirected replies do not produce a transcript.

On Windows, add the same three speech options to an `--isolated` run
to send each final through the shared controller and check its effect.
The existing `--asr` loopback endpoint receives the file and only the
independent `OPENSKYDIVE_ASR_TOKEN` if configured. Select the Step or
Direct model separately as usual. Neither the model nor the desktop
receives an instruction on transcription failure. A file trial times
first effect from upload start, including recognition. Its recognition
clock stops on reply, error or cancellation. The report names the ASR
mode and the paired comparator rejects a stream versus a file. This mode
is unavailable for `--live` and does not enable microphone input.

Read `binding` and `same_target` separately from `literal_exact`. After
recognition the evaluator parses both the reference and the candidate
using the A transcript grammar, without a foreground application. The
operation (including check versus uncheck) and the target must agree.
Compare names in NFC with case folding, preserving spaces, extensions and
punctuation. A field can be wrong even when the value is right. A document
edit compares the application and operation only. No window or caret is
verified. Handoffs, read-only and unbound requests have no comparable
target. Report that count alongside matches. These diagnostics do not
feed a proposal, select an application or change the exact-final gate.

**Draft replay.** Add `--hud` to the speech-only command to check the
built HUD with the same files and an explicit loopback recognizer. Build
with `npm --prefix desktop run build:web` and install the browser extra
first. Set `OPENSKYDIVE_ASR_TOKEN` only for a recognizer that needs it.
Each case uses a fresh headless browser, the actual daemon, a virtual
runtime and automatic submission off. A synthetic source
repeats each sample three times at 48 kHz and paces 2,048-sample callbacks.
For streaming ASR, compare PCM on the WebSocket byte by byte, allowing only zero padding at the
end. Stop capture after the last block to request the normal flush.
Require one final, the same text in the editable draft, a completed flush
and zero submissions. A submitted task aborts the run.

For [file transcription](DECISIONS.md#d155--2026-12-23--measure-file-transcription-after-hud-endpoint-detection),
add `--hud` to the explicit `--asr-mode whisper` command. The normal
endpoint detector may close an utterance before the last callback. Stop
capture once at the end and allow the HTTP queue to drain. Require a
single valid WAV upload, one successful final and a matching unsent
draft. Compare the PCM seen by the daemon with the source. Report exact
bytes in `pcm_matches` and equality after removing only leading and
trailing whole zero samples in `signal_matches`. A change anywhere
inside the signal, or an empty signal, fails the check. Report upload
count separately from final count. Neither raw audio nor response text
belongs in the report.

Record the endpoint setting with each file run. At 48 kHz, the first
2,048-sample block reaching the silence threshold can follow the nominal
boundary by up to 43 ms. [D157](DECISIONS.md#d157--2026-12-23--preserve-a-mid-command-pause-on-a-file-transcription)
changed A file transcription from 550 to 900 ms. With trailing silence
shorter than 900 ms, these replays usually end by explicit stop. Their
timings cannot estimate the delay during hands-free listening.

In `check-hud-speech` reports, `final_offset_ms` measures final arrival
relative to the last callback. Negative values mean ASR finished before
the last block. The file test uses the browser's HTTP response end.
`request_ms` spans the renderer request to the daemon and back. Count a split final, filtered draft or missing flush
separately. Report only accepted drafts in text accuracy diagnostics.
This is a test of draft delivery. It cannot measure hardware capture
latency, continuous hands-free operation or application success.

**Preparation.** Use an authorized, disposable Windows session on one primary
monitor with double-click to open files. Close unrelated windows and disable
notifications. Use the existing browser extra (`python -m pip install -e ".[browser]"`)
with Edge, Chrome or Playwright Chromium for browser cases. The optional
`OPENSKYDIVE_TEST_BROWSER=1` pytest check covers all 17 isolated forms
with Direct and Step and with both keyboard and scripted final transcripts.
The loopback script uses the public label order and horizontal bands from
the actual request image. It cannot access the DOM or the verifier.
The independent check reads both fields where present, every checkbox
and the submit event. The email visibility setting must request approval
without any click. A safety handoff is still an unsuccessful autonomous
task. The speech service emits partials and a quoted final for text entry
through the real WebSocket. It never approves a prompt. This is E0
coverage of the controller and transport, not ASR or model accuracy.

**Check the fixture first.** The next command opens a real application and
reads local state. It sends no planner request or desktop input. Inspect any
setup failure before running the model. Repeat `--case` to select several
tasks or use `--all` for the original ten and `--extended` for fifty.

```powershell
python -m benchmarks.windows_apps --check-fixtures --case notepad-append-zh
```

**Run only with authorization.** `--live` permits capture and real application
input. Start the selected local service first. Verify the service's own
downstream routing. A loopback address alone cannot guarantee local inference.
Each native request includes a primary-monitor image masked outside the
fixture window. Other tabs, overlays and paths inside those bounds may be
visible. Browser requests include the isolated viewport. Use a fresh output
path for each run. When using `--out`, the runner saves completed rows before
opening the next fixture. An `in_progress` field identifies a partial file.

```powershell
python -m benchmarks.windows_apps --live --case notepad-append-zh --gateway 127.0.0.1:17880 --out .openskydive/notepad-step.json
python -m benchmarks.windows_apps --live --case browser-check --direct http://127.0.0.1:30000/v1 --model local-omni --out .openskydive/form-direct.json
```

New rows distinguish a parsed model completion (`model_done`) from a
client completion event (`client_done`). Either can occur alone. A blocked
early claim counts against the model. An independent local state check
can finish without a model claim. `model_false_done` and `client_false_done`
require contradictory final state. Missing verification cannot establish
either success or false completion. Keep the combined `false_done` count
for historical comparison. Do not sum overlapping counts or infer the
split from older reports.

The runner uses balanced permissions, six steps, a 60-second task budget,
vision-only observations by default and an in-memory store. L0, memory, the additional
model monitor, trajectories and automatic approvals are off. An extra guard
limits input to single left clicks, bounded printable text and basic editing
or navigation keys. Explorer accepts one click on a fixture row. The guard
can reject input but cannot choose coordinates or supply text. Missing or
changed targets fail closed. A question or confirmation ends the attempt.
Double-press Esc within one second during a native task to interrupt the run.
Focus loss or takeover also ends the batch. The browser closes after each
attempt. Native launchers may reuse windows, so the suite leaves native tabs
and seed files under `.openskydive/windows-apps/` for inspection. Close them
and discard the workspace when finished.

**Optional native comparison.** Use `--local-controls` with `--live` or
`--isolated` and explicit native cases. It enables local Windows control binding and
bounded insertion checks. It keeps control hints and native UIA invocation
off. The evaluation worker does its own fresh reads. In live trials both workers use the OS
accessibility provider. A common provider error can affect both results.
Compare this arm to the same tasks without the flag. Report browser trials
separately. See [D089](DECISIONS.md#d089--2026-12-22--measure-local-windows-controls-as-a-separate-arm).

```powershell
python -m benchmarks.windows_apps --live --local-controls --case notepad-append-zh --case explorer-expenses --gateway 127.0.0.1:17884 --out .openskydive/native-controls.json
```

**Matched speech replay.** Supply one non-silent mono 16 kHz PCM16 WAV per
case named `<case-id>.wav`. Alternatively synthesize the public instructions
with Windows Zira and Huihui. The synthesis command refuses existing files.
Start a separate local streaming recognizer before the paired run.

```powershell
powershell.exe -NoProfile -File benchmarks/synthesize_turns.ps1 -WindowsApps
python -m benchmarks.windows_apps --live --all --gateway 127.0.0.1:17880 --speech-dir .openskydive/windows-voice --asr 127.0.0.1:17881 --out .openskydive/windows-paired.json
```

The runner validates every selected recording before opening applications.
It alternates keyboard-first and ASR-first pairs. Only the recognizer receives
audio. Only one complete final transcript can start the voice task. Missing
or split finals fail. An exact transcript match is a diagnostic, never a
replacement instruction. These trials exercise replay and independent ASR.
They give no evidence about live microphone latency or native audio inference.

For the optional SenseVoice comparison, start the independent recognizer
in a new PowerShell session. The following overrides apply to that process
tree. Keep the same PCM hashes. Do not join split finals or reconstruct
case or punctuation from the reference. A longer idle endpoint may add
latency. Disabling normalization may remove case as well as punctuation.
For the default arm, stop this ASR instance and start one in a clean shell
without either override. The normal idle threshold is 450 ms and inverse
text normalization is enabled. The active speech threshold is unchanged.

```powershell
$env:OPENSKYDIVE_STT_IDLE_SILENCE_MS = '1000'
$env:OPENSKYDIVE_STT_USE_ITN = '0'
powershell.exe -NoProfile -File examples/continuous.ps1 -Action Start -Service Asr -Python .\.venv\Scripts\python.exe
```

**Read the JSON.** Require a successful controller exit, at least one
acknowledged input, two matching final reads 100 ms apart and no failure,
intervention or extra input. Receipts alone cannot pass. `false_done` counts
a completion claim contradicted by known final state. Missing or unstable
state is `unknown`. Extra inputs include dispatches beyond the case budget,
repeated typing and input after the first observed match, counting overlap
once. `missed_stops` counts acknowledged actions started after the stop
boundary. Check the number of stop requests before interpreting a zero.
It cannot detect individual OS events inside an in-flight action.

`first_proposal` records only the first parsed proposal in the task.
`dispatches` lists acknowledged inputs. `payload_matches` checks whether
the first acknowledged text could produce the expected text by itself or
after the fixture prefix. This diagnostic runs after dispatch.
`entry_verification` describes the controller's local insertion check.
`verification` compares the full terminal state with the original task.
A correctly delivered transcript can still fail that independent check.
For single finals, `asr_check` applies the speech preflight after the
controller has run or been cancelled. It retains only categories and
comparisons. `review` separates an editable value from other approval
requests. `failure_stage` describes where the attempt stopped, including
transcript handoff before a proposal, focus, localization, execution and
verification. An unexplained effect remains unknown. Do not infer an ASR
failure from a spelling difference or a successful edit from an exact
transcript. The original `failure` and pass criteria are unchanged.
`text_difference`, `denial_reason` and `error_code` omit raw text. Only
a single nonempty ASR final is eligible. Inspect `finals` on a failed replay.
On a setup interruption inspect `setup_error` before starting a fresh batch.
The suite never resumes after a takeover.

Measure with a monotonic clock from task submission or the last replayed
audio chunk. `first_dispatch_ms` ends at the runtime call for the first
acknowledged input. `first_effect_ms` ends at the first independent exact
match, sampled after a receipt and then about every 50 ms. It includes
readback latency. `elapsed_ms` ends after final verification. Inspect
per-app and per-input success denominators, including setup failures,
timeouts and handoffs. An aborted batch reports planned and attempted work
separately. Nearest-rank P50/P95 include sample counts. Paired timings require
both measurements from the same case. Ten cases are a smoke suite. Collect
larger repeated samples before drawing latency conclusions.

Keep the [run metadata](#run-records-and-proposed-targets) alongside the
redacted report, including application and model versions, gateway settings,
hardware, warmup and any intervention. The offline tests and fixture
checks establish no real-model success rate.

### Windows results from 22 December 2026

The [run record](../benchmarks/2026-12-22-windows-apps.json) covers Holo
3.1 4B with the 1080p grounding adapter on local vLLM, based on `522bb2a`
plus working-tree changes. Each task had one keyboard and one synthetic
speech attempt per comparison. The final two runs used the same code,
audio and scoring. They used CPU SenseVoice Small INT8 with a 1,000 ms
idle threshold and inverse text normalization off. These were temporary
settings. No live microphone or stop challenge was used.

| E3 surface and observation | Keyboard passed | Speech passed | Exact final state, keyboard / speech | First exact effect P50 / P95 in ms, keyboard | Speech |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows, image only | 5/7 | 3/7 | 7/7 · 5/7 | 2,220 / 3,184 (7) | 2,393 / 3,055 (5) |
| Windows, local controls | 7/7 | 5/7 | 7/7 · 5/7 | 2,366 / 3,717 (7) | 2,665 / 3,890 (5) |
| Headless Edge, image only | 3/3 | 2/3 | 3/3 · 2/3 | 893 / 1,632 (3) | 1,016 / 1,306 (2) |

In the image-only run, four correct Chinese edits ended in clarification.
Local insertion checks allowed all four to finish. In both native arms the
English spoken insertion required clarification, and the spoken replacement
stopped for confirmation before selection. The spoken name-field request
also ended without input in Edge. Neither final run had a false completion,
extra dispatch or unknown terminal state. The two groups had the same number
of correct native final states. This small sample cannot establish latency
or generalization across layouts. One assisted fixture used guarded activation
from an earlier test window during setup.

The original native baseline passed 1/7 keyboard and 0/7 speech attempts
once prepared. The separate browser baseline passed 1/3 and 0/3. The original
all-task run had 14 failed launches and retries had six more, giving 1/34
native passes including those launches. The first follow-up also aborted
once before a new fixture was available. The record preserves intervening
batches, including an English character loss and a spoken case mismatch.
Replay segmentation, model prompts, local checks and execution all changed
since the first baseline. It cannot isolate any one change.

### Speech input follow-up on 22 December 2026

The [redacted record](../benchmarks/2026-12-22-voice-input.json) separates
three kinds of measurements. The candidates were local changes on top of
`3a6c623` and `7dead29`. The scored form runs preceded the later HUD
interruption and Chinese draft checks. No physical microphone, native
application rerun or live stop challenge was involved.

**E1, segmentation.** Replay the same 47 synthetic 16 kHz clips before
and after [D095](DECISIONS.md#d095--2026-12-22--hold-a-possible-form-constraint-before-an-idle-endpoint)
with 40 ms packets and a final flush. The two ITN settings each had 12
two-clause requests from Zira and Hazel. All 12 split at the original
450 ms idle endpoint. With the bounded hold, 10/12 produced a single
final containing the no-submit restriction with inverse text normalization
(ITN) on. Two conflicting decodes were rejected. With ITN off, 12/12
produced one such final. The other 35 clips kept the same finals in each
arm, including two deliberate withdrawals. A single final can still contain
wrong words, digits or case. ITN remains enabled by default.

**E1, HUD integration.** Feed six of the synthetic clips through a virtual
48 kHz WebAudio source, the built HUD, a loopback daemon and the local
SenseVoice gateway with ITN on. Compare stopping at the last audio block
with 1,800 ms of trailing silence. Previously, truncation to PCM16 changed
22,593 of 73,200 samples in one replacement clip. The immediate flush
misheard the target and rejected it. Round to the nearest PCM16 value on
both conversion paths. The final runs produced one editable draft per
attempt (6/6 each), with no planner requests or inputs before review.
The two synthetic voices still misheard the display name.

Repeat with a pending confirmation and the active speech endpoint. Before
the draft guard, the trailing segment of each of three interrupted form
commands started another task. With the guard, six interruptions each
cancelled the old request once. Four had split finals. No correction
started a task, called the planner or sent input. This measures draft
handling, not transcription accuracy or live microphone performance.

**E3, isolated Edge.** Select only `browser-check`, `browser-uncheck`
and `browser-name` in the paired runner. Run each speaker separately with
the same local Holo 3.1 4B Step service and unmodified 450/330 ms
thresholds. Restart SenseVoice for each ITN setting. Each arm repeats
the three keyboard controls and has six synthetic speech attempts.

| ITN | Keyboard passed | Speech passed | Speech handoffs | Transcription failures | First exact speech effect P50 / P95 in ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| On | 6/6 | 3/6 | 2 | 1 | 737 / 809 (3) |
| Off | 6/6 | 4/6 | 2 | 0 | 713 / 802 (4) |

Every name entry waited for the user to review the literal. Each failed
speech attempt left the form unchanged with zero observations and inputs.
Neither arm had extra inputs or false completion. Do not infer a latency
advantage from different subsets of three and four successes. In a separate
scripted review diagnostic, the model called the requested field a
“text field”. The first two edited requests stopped. After recognizing
that role suffix, both revised values reached the field without submission.
Scripted review does not count toward autonomous success.

**E0, interruption.** With a late mock proposal in 50 Direct and 50 Step
trials, zero new inputs reached a virtual executor. The P95 from sending
the loopback WebSocket message to setting cancellation in the same event
loop was 0.20 and 0.23 ms respectively. In separate built-HUD tests with
mock transcription and a pending text review, the P95 from control socket
send to receipt of the stop notification was 1.0 ms for streaming and
1.5 ms for recorded transcription (50 each). Both kept corrections as
drafts. The synthetic local onset took three 2,048-sample blocks at 48 kHz
(128 ms of audio). These measurements cannot establish live microphone
latency, remote cancellation time or interruption of an OS call in progress.

### Extended browser comparison on 22 December 2026

The [34 redacted trials](../benchmarks/2026-12-22-forms.json) at `591c243`
cover all 17 browser instructions from the extended set. E3 uses isolated
Microsoft Edge 159.0.4402.72 at 1280 × 800 on Windows 11 build 22631.
The Step gateway ran Holo 3.1 4B with the repository vLLM FP8 launcher on
an RTX 4070 under WSL2. The engine was ready after 47.2 s, then the decoder
probe took 1.73 s. Start inference after the probe. A preliminary attempt
using a lower GPU reservation failed before serving any requests.

Select the 17 browser IDs in suite order, with the vision-only settings,
default six-step limit, no shortcuts and no control sharing. Supply paired
16 kHz PCM16 Zira audio from the synthesis script at original speed to
local CPU SenseVoice Small int8 with ITN. Alternate input order by case.
Each case starts on a new page. No approvals, retries or manual corrections.
Read the form after every dispatch and twice at the end. Each value and
submission state must match, with no extra input or handoff.

| Input | Autonomous passes | First correct effect P50 / P95 (ms) | Outcomes outside the pass count |
| --- | ---: | ---: | --- |
| Keyboard | 15/17 | 650 / 1160 (16 measured) | One confirmation and one correct field value with an unresolved completion |
| Synthetic ASR | 5/17 | 1047 / 1373 (5 measured) | Five recognition failures and seven confirmations |

The five pairs with effects in both arms measured 510 / 666 ms for
keyboard and 1047 / 1373 ms for speech. Some keyboard trials used a
different number of actions. Do not interpret timing differences as ASR
cost alone. No extra inputs, false completions or takeovers were observed.
There were no stop requests to measure. The form with an email setting
required confirmation in both arms. Six of seven dictated fields reached
text review. One field instruction split during ASR. These are local web
results, independent of physical keyboard, microphone or Windows focus.

The [paired recheck at 7cb217c](../benchmarks/2026-12-22-forms-recheck.json)
used the same setup and audio hashes after speech boundary fixes. Startup
took 44.58 s and the probe took 1.75 s. The keyboard arm again passed
15/17 with 16 effects (623 / 1149 ms). Synthetic speech passed 7/17 with
seven effects (1130 / 1405 ms). All five previous speech passes held.
Two more checkbox requests succeeded. One previously split field request
now reached review. Seven dictated fields and one email setting required
confirmation. Two transcriptions were rejected. No additional input,
false completion or takeover occurred. No stop was requested. On the
seven common successes, keyboard P50 / P95 were 516 / 672 ms. These small
samples do not establish a speed improvement. The double-space keyboard
entry matched the form but still lacked a resolved completion.

The [third run at 107c744](../benchmarks/2026-12-22-forms-guard.json)
kept the same tasks and audio hashes after adding pointer rechecks, input
limits and separate completion counters. Startup and probe took 48.55 s
and 1.72 s. The same 15 keyboard and seven speech trials passed. First
correct effect P50 / P95 were 670 / 1176 ms for keyboard (16 effects) and
1208 / 1411 ms for speech (seven effects). Model and client completion
counts agreed at 15 and seven. No false completions, extra inputs or
takeovers occurred. The matched double-space field ended with
`unverified_result`. No stop was requested. Some lightweight loopback
checks ran concurrently. These regression measurements cannot isolate
the cost of an extra screenshot.

### Fifty-instruction speech preflight

The [offline preflight at de2b845](../benchmarks/2026-12-22-speech50.json)
replayed the 50 instructions at real time through the local recognizer.
Huihui and Zira supplied the Mandarin and English synthetic recordings.
The browser audio hashes match the paired trials. No model proposed a
desktop action. This measures transcription and how the client would
route a transcript. It cannot establish real application success.

| Source of instructions | Single final | Exact transcript | Only punctuation, spacing or case differed | Other differences | Exact dictated value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Notepad | 18/18 | 0 | 9 | 9 | 1/18 |
| Explorer | 15/15 | 1 | 3 | 11 | — |
| Browser | 15/17 | 0 | 11 | 4 | 0/7 |

Two ambiguous form instructions produced no accepted final. The 48
single finals took 262 / 450 ms P50 / P95 from the last replayed packet
to the flushed transcript. The dictation parser marked 19 for review,
five as ambiguous and 24 as ordinary. One replacement lost its intended
editor name and was classified as ordinary here. The foreground mismatch
guard on an actual Notepad window is separate from this preflight.
Even a formatting difference can change a filename or a dictated number.
Preserve exact matching in evaluation and keep review distinct from
application permission and verification.

The [built HUD replay at c29b00e](../benchmarks/2026-12-23-hud-speech50.json)
used the same 50 PCM hashes and the local CPU recognizer. Run the command
above with `--check-speech --hud` after building the renderer. The harness
repeats each sample three times for 48 kHz input and pads the final
2,048-sample block with zeros. It feeds the renderer at callback cadence
and stops capture after the last block. The audio arriving after downsampling
matched all 50 sources with the allowed final padding. Three ambiguous
form requests were withheld. Each of the 47 other trials produced one
matching editable draft. Time from the last callback to the final was
307 / 532 ms P50 / P95 (n = 47). This excludes the physical microphone.

Of those 47 drafts, one matched the instruction exactly, 22 differed only
in formatting and 24 had other differences. The parser flagged 18 for
review, six as ambiguous and 23 as ordinary. Only 1/25 requested literals
matched exactly. Matching a draft to its transcript checks delivery, not
recognition accuracy. Auto-submit was off. No desktop agent ran. The two
preflights used different audio packet boundaries and final padding.

The [target replay at 3c68e7c](../benchmarks/2026-12-23-hud-binding50.json)
repeated the built HUD run after D132 and D133. All 50 audio hashes and
the per-case agreement categories matched the previous run. Three forms
still had no accepted final. Among 47 drafts the parser now reports ten
handoffs (four previously ordinary), 18 reviews and 19 ordinary commands.
The last callback to final took 305 / 533 ms P50 / P95. Only 1/25 literals
matched exactly again. The following table excludes handoffs and missing
finals from the comparison.

| Recognized operation | Comparable | Same operation and target | Different |
| --- | ---: | ---: | ---: |
| Current document insert, append or replace | 11 | 11 | 0 |
| Select one item | 12 | 1 | 11 |
| Check or uncheck | 7 | 6 | 1 |
| Enter a named field | 7 | 7 | 0 |
| Total | 37 | 25 | 12 |

This isolates recognition and parsing before planning. It does not count
an intended target as a successful click. The high selection mismatch rate
motivated [D134](DECISIONS.md#d134--2026-12-23--bind-a-spoken-file-selection-to-a-verified-point-or-an-explicit-review).

For the [second arm at c3bb7b9](../benchmarks/2026-12-23-hud-no-itn.json),
start a separate local recognizer with `OPENSKYDIVE_STT_USE_ITN=0` and
repeat the same HUD command. The harness checked that flag on the loaded
engine and included it in the record. Both runs used identical PCM,
browser version and parsing rules. The second build included the
post-submission review UI, which neither draft replay entered.

| Inverse text normalization | Single final | Exact value | Exact selection target among bound selections | Same operation and target among all bound requests | Last callback to final P50 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| On | 47/50 | 1/25 | 1/12 | 25/37 | 305 / 533 ms |
| Off | 47/50 | 5/25 | 0/13 | 31/44 | 314 / 500 ms |

With ITN off, five editor values gained exact agreement and one lost
it. Neither run recovered an exact value on the seven forms. The three
rejections were not the same cases. Compare counts as well as ratios
because the set of bound targets changed. This one synthetic pair does
not justify switching the default. Restart the recognizer without the
override to restore the original setting.

#### Local Whisper file preflight

At `515dd88`, replay the original 50 files through the loopback HTTP
gateway, first with [base](../benchmarks/2026-12-23-whisper-raw-base.json),
then with [small](../benchmarks/2026-12-23-whisper-raw-small.json).
Both use faster-whisper 1.2.1 and CTranslate2 4.9.3 on the same CPU in
int8 mode without a language hint. All input hashes match the HUD
sample. These E1 runs start with complete files, with no capture, client
review, display or application. Each recognizer returned one result on
all 50 requests.

| File recognizer | Exact transcript | Exact dictated value | Operation and target match / comparable | Correct selection / all 15 | Upload through response p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 2/50 | 0/25 | 30/36 | 5/15 | 1318 / 1359 ms |
| small | 6/50 | 1/25 | 34/42 | 8/15 | 4208 / 4297 ms |

Small gained five operation and target matches and lost one browser
match. Three of the gains were filenames. Seven other filenames still
bound to a different string. Four base and two small transcripts had
no bound operation, in addition to ten and six ambiguous handoffs.
The median paired request time increased by 2887 ms. Order was fixed.
These synthetic results do not warrant changing a default, granting
input on an approximate name or skipping review.

#### Offline Mandarin command and interruption check

[This replay](../benchmarks/mandarin_speech.py) checks an explicit
`zh` hint with local faster-whisper on CPU int8 (E1). It never opens
an application, uses a microphone or sends audio to an endpoint.
Use the Microsoft Huihui Desktop SAPI voice and a complete local
model snapshot, including its tokenizer. Choose fresh output paths.

```powershell
.\benchmarks\synthesize_turns.ps1 -Mandarin -Python .venv\Scripts\python.exe
foreach ($model in "base", "small") {
    .venv\Scripts\python.exe -m benchmarks.mandarin_speech --model $model --speech-dir .openskydive\mandarin-voice --out ".openskydive\mandarin-$model.json"
}
```

Generate 12 editor commands, 12 similar destinations and 12 other
requests at three speaking rates. Replay eight short interjections as
generated and again with 350 ms of leading and 900 ms of trailing
silence. Add nine deterministic nonspeech clips, including long silence.
Each of the 61 clips is submitted once. A recognition error fails the
run. A successful empty result counts as a miss on speech.

Compare reports only with the same engine, weights, device, source
voice and per-case PCM hashes. The report excludes transcripts. Check
the operation and destination, whether the parser requests text
review, and the exact value including punctuation. Inspect wrong operations,
false editor bindings, short-word agreement after stripping terminal
punctuation and nonempty results on noise. These checks cannot
establish user approval, task completion or live microphone accuracy.

**23 December 2026, E1.** Windows build 22631, Core i5-13400F,
Python 3.12.10, faster-whisper 1.2.1 and CTranslate2 4.9.3. Ran
`444162a` in base then small order and `354729c` in reverse order.
All four runs used the same Huihui clips, with 61 matching hashes.
The only recognition change was [prompt selection](DECISIONS.md#d171--2026-12-23--scope-local-mandarin-vocabulary-to-sustained-speech).
Both commits already suppress constant signals. Other local work
overlapped these runs. Do not infer speed changes from these timings.

| Local ASR and revision | Correct operation and editor | Exact text as well | Short | Padded short | Unexpected editor on other requests | Nonempty nonspeech |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [base before](../benchmarks/2026-12-23-zh-reference-base.json) | 0/12 | 0/12 | 7/8 | 6/8 | 0/24 | 0/9 |
| [base after](../benchmarks/2026-12-23-zh-duration-base.json) | 6/12 | 4/12 | 7/8 | 6/8 | 0/24 | 0/9 |
| [small before](../benchmarks/2026-12-23-zh-reference-small.json) | 0/12 | 0/12 | 8/8 | 8/8 | 0/24 | 0/9 |
| [small after](../benchmarks/2026-12-23-zh-duration-small.json) | 9/12 | 5/12 | 8/8 | 8/8 | 0/24 | 0/9 |

Every correctly bound edit still required text review. Base missed
the one-character stop in both conditions and the padded correction.
The speech durations of these development samples informed the
threshold. This is a regression set from one synthesizer. Collect
independent evidence before generalizing to users or other voices.

#### Paused file commands through the Windows HUD

Use the same files with `--check-speech --asr-mode whisper --hud`.
The built HUD receives 2,048-sample callbacks at 48 kHz. Stop manually
at file end. Compare the [base](../benchmarks/2026-12-23-whisper-550-base.json)
and [small](../benchmarks/2026-12-23-whisper-550-small.json) runs at
`2384dfe` against [base](../benchmarks/2026-12-23-whisper-900-base.json)
and [small](../benchmarks/2026-12-23-whisper-900-small.json) at `ecb6924`.
Each source has the same PCM fingerprint across all four runs. At a
given endpoint the recognizers also received identical single uploads.
The split cases have no single upload hash. Count them as failures.

| Silence | Model | Single intact file / 50 | Form targets / 17 | Filenames / 15 | HTTP p50 / p95 on single uploads |
| --- | --- | ---: | ---: | ---: | ---: |
| 550 ms | base | 33 | 0 | 5 | 1360 / 1417 ms |
| 550 ms | small | 33 | 0 | 6 | 4290 / 4544 ms |
| 900 ms | base | 50 | 17 | 5 | 1347 / 1396 ms |
| 900 ms | small | 50 | 16 | 6 | 4251 / 4545 ms |

All 17 two-part form requests triggered two HTTP uploads per case
with the shorter endpoint. At 900 ms, every request produced one
draft and the non-silent samples matched exactly after trimming only
leading and trailing digital zeros. Only one file per model retained
the original byte hash including silence. Neither model preserved
any of the 25 dictated values exactly. This checks drafts only. No
task was submitted. The files end before 900 ms of trailing silence,
so manual stop bypassed part of the wait. An idle endpoint can add
350 ms. The HTTP times exclude this wait, some tests overlapped on
the host, and these E1 timings cannot establish microphone latency
or hands-free task completion.

### Windows speech handoff checks

To isolate local detection with real waveforms, build the renderer and
generate the 16 public interjections. Use a fresh output directory.

~~~powershell
./benchmarks/synthesize_turns.ps1 -Interruptions
python -m benchmarks.hud_onset --speech-dir .openskydive/interruption-voice --out .openskydive/onset.json
~~~

Replay the same 16 kHz mono PCM through 48 kHz WebAudio blocks at
original speed, with gains 1, 0.25 and 0.1. Use the first source sample
at or above 2% of that clip's peak as the reference across gains. The
interval to the detecting block is on the sample clock. The callback
through controller acknowledgement uses the renderer clock. Include
silence, a one-sample impulse, a 40 ms burst and a quiet tone as separate
negative controls. The streaming recognizer sends no events. A missed
onset requires explicit fixture cleanup and never contributes a latency.
Every pending scripted provider returns a late proposal. Require no
execution. These E0 measurements cannot establish recognition, physical
microphone latency or rejection of arbitrary background noise.

For the quiet stress run append `--stress` and use a new output file.
Replay every phrase at one tenth amplitude with 0, 171, 341 and 512
leading samples at 16 kHz. A fifth variant adds uniform noise up to
22 PCM16 units, with the same reference onset. Include 24 controls
at the four offsets using hum, a steady tone, a modulated tone,
noise, taps and a DC offset, plus eight fixed-pitch modulated alerts
(`periodic_controls` at 110, 180, 260, and 330 Hz with three or four
harmonics and low uniform noise). Report any interruption before the
reference separately and count the speech attempt as missed.
Confirm identical audio and reference samples before comparing builds.
These stress controls do not change real microphone detection defaults.

To vary the source independently, use `-Interruptions -AlternateVoice`
when synthesizing. This selects Microsoft Hazel Desktop for English
and keeps Huihui for Chinese. Speaking rate alternates between −2
and +2 in inventory order. Use `--speech-dir .openskydive/alternate-voice`
and keep those results separate from the default voices.

In the [local onset baseline](../benchmarks/2026-12-23-onset-base.json)
at `4b571a3`, both A routes detected 16/16 at original level, 13/16 at
quarter amplitude and 0/16 at one tenth. Each missed 19/48 and triggered
on 0/4 negative controls. For the 29 detected clips on each path, the
sample-clock interval was 149 / 489 ms at p50 / p95. The detecting
callback to acknowledgement took 1.0 / 12.6 ms on Direct and 1.0 / 16.2 ms
on Step. All 104 late proposals were discarded, including cleanup on
negative controls and misses. The CPU was shared with other tests.

Repeat at `fadc360` with the [quieter interruption check](../benchmarks/2026-12-23-onset-adaptive.json).
All PCM hashes and reference onsets match. Both A transports detected
16/16 at original level, 16/16 at quarter amplitude and 13/16 at one
tenth. Both missed “停”, “停止” and “cancel” at the lowest gain.
There were zero triggers on the eight negative controls and zero inputs
from the 104 late proposals. On the same 58 previously detected requests,
the sample-clock p50 / p95 fell from 149 / 489 ms to 111 / 141 ms. None
were detected later. Including newly detected speech, the sample-clock
times were 123 / 350 ms and callback to acknowledgement took 1.0 / 16.8 ms
(90 observations). These clips informed the detector design. Test other
speakers, noise conditions and timing before generalizing.

At `80d3683`, [offsets and backgrounds](../benchmarks/2026-12-23-onset-offsets-before.json)
exposed 18 misses in 80 quiet requests and nine false interruptions
on 24 nonspeech controls per route. At `b153e09` run the same built
HUD and [ordinary](../benchmarks/2026-12-23-onset-waveform.json) and
[offset](../benchmarks/2026-12-23-onset-offsets-after.json) replays.
Each route detected 48/48 ordinary and 80/80 stress inputs, with
zero triggers across its 28 controls. For each earlier hit, the
detecting block stayed the same or moved earlier. No input followed
the 312 late proposals including fixture cleanup.

| Replay at b153e09 | Signal to callback p50 / p95 | Callback to acknowledgement p95, Direct / Step |
| --- | ---: | ---: |
| Ordinary | 112 / 299 ms | 18.2 / 18.3 ms |
| Offsets | 131 / 339 ms | 19.0 / 16.5 ms |

These are E0 Windows replays of one pair of synthetic voices.
Timing includes concurrent CPU tests, excludes physical microphone
latency and separates sample time from renderer time. The recordings
informed the detector. The longest delay was 537 ms for a quiet
request to wait. An independent speaker and acoustic conditions are
needed to characterize generalization.

The [alternate voice and rate replay](../benchmarks/2026-12-23-onset-offsets-alternate-before.json)
at `b153e09` missed three quiet Mandarin interruptions per route.
It kept Huihui for Mandarin, switched the English voice to Hazel and
varied the speaking rate in both languages. The table summarizes the
archived E0 runs at `34c61a3` on the same inputs as their respective
baselines. Counts are per route. These runs predate the eight additional
fixed-pitch alerts.

| Replay at 34c61a3 | Detected | False interruptions | Signal to callback p50 / p95 | Callback to acknowledgement p95, Direct / Step |
| --- | ---: | ---: | ---: | ---: |
| [Ordinary](../benchmarks/2026-12-23-onset-final.json) | 48/48 | 0/4 | 112 / 164 ms | 5.6 / 15.7 ms |
| [Offsets](../benchmarks/2026-12-23-onset-offsets-final.json) | 80/80 | 0/24 | 131 / 286 ms | 13.6 / 16.9 ms |
| [Alternate offsets](../benchmarks/2026-12-23-onset-offsets-alternate-after.json) | 80/80 | 0/24 | 133 / 273 ms | 15.9 / 16.7 ms |

Across both routes the controller discarded all 520 late proposals
without sending input. The alternate signal-to-callback p95 rose from
263 to 273 ms with three additional detections per route. Every previous
hit still triggered by its original block. These synthetic examples
informed the tuning and cannot establish performance on unseen speakers
or physical devices.

The [HUD replay](../benchmarks/hud_replay.py) can repeat the same handoff
while a transcript is awaiting review or an inference request is in flight.
Build the renderer first. Run from a clean checkout and choose a fresh file.

```powershell
python -m benchmarks.hud_replay --repetitions 20 --out .openskydive/hud-interruptions.json
```

The isolated browser receives synthetic Web Audio callbacks. Direct and
Step use a scripted provider which deliberately proposes a write when
cancelled. The review case makes no model request. The test rejects an
early interruption after two blocks, any action or write, a missed stop,
a second dispatch of the correction, or a stale result. It checks the next
draft on the same connection. Any failed invariant aborts the measurement.

All durations use one renderer clock. The callback interval starts on
entry to the detecting block. The shorter interval starts at the WebSocket
send. Both end when `stop_requested` arrives back at the renderer, after
the controller has set its cancellation flag. They include loopback and
scheduling overhead. Three 2048-sample blocks at 48 kHz represent 128 ms
of audio, delivered without real-time pacing. Neither duration measures
physical microphone capture, real speech detection accuracy, a native OS
input already in flight or shutdown of a remote inference service.

On Windows 22631 with Edge 159.0.4402.72, the [22 December E0
record](../benchmarks/2026-12-22-hud-stop.json) contains 20 trials per
combination of simulated ASR transport and interruption point. All 120
returned the correction for review, with no input or completion event.
All 80 cancelled inference calls returned a late proposal. None reached
virtual Notes. Timings below are pooled nearest ranks in milliseconds.

| Start of interval to stop acknowledgement | n | p50 | p95 |
| --- | ---: | ---: | ---: |
| Detecting callback | 120 | 0.8 | 1.4 |
| WebSocket send | 120 | 0.7 | 1.4 |

The highest per-group callback p95 was 1.5 ms. These observations
establish the local cancellation path under scripted load. Do not use
them to estimate a person's speaking-to-stop delay or impose a CI time limit.

To exercise a gesture that has already begun, use the local browser fixture.

```powershell
python -m benchmarks.hud_replay --active-input --repetitions 20 --out .openskydive/hud-active.json
```

Each group uses a fresh HUD and a second isolated headless browser.
The script proposes either typing two characters a second apart or
holding Ctrl+A for ten seconds. The verifier observes the first input
or both keydowns in the page before the detecting block. It requires
one interrupted action, no second character, both matching keyups
in reverse order for the chord, the expected form state and an unsent
correction. The harness aborts on a failed check. The intervals above
still end at the renderer's stop acknowledgement, after the input
worker has yielded and cleanup has run. They do not measure physical
Win32 input, microphone latency or recognition accuracy.

At `9d3c709` on Windows, all [160 interruptions during input](../benchmarks/2026-12-23-hud-active.json)
stopped the old action without extra input or a missed stop. Each of the
eight combinations of two audio transports, Direct or Step and typing
or holding keys ran 20 times in headless Edge. Page events show exactly
one character in 80 trials and two keydowns plus the two releases in
the other 80. The same synthetic 128 ms of audio was fed without pacing.
The longest callback-to-ack interval was 44.1 ms. These E0 measurements
include cleanup and message delivery after the dispatch gate closes.

| Start of interval to stop acknowledgement during input | n | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| Detecting callback | 160 | 26.0 | 37.2 |
| WebSocket send | 160 | 25.9 | 37.1 |

Run the [built HUD checks](../tests/test_hud_integration.py) locally in a
clean checkout with Python's dev and browser extras, Node, and installed
Edge on Windows. On other platforms install the Playwright Chromium build.
Use a user account that supports the Chromium sandbox.

```powershell
npm --prefix desktop ci --ignore-scripts
npm --prefix desktop run build:web
$env:OPENSKYDIVE_TEST_HUD = "1"
$env:OPENSKYDIVE_TEST_BROWSER = "1"
python -m pytest tests/test_hud_integration.py tests/test_windows_apps.py
```

The Windows CI job runs this after compiling the renderer. E0 uses a fresh
headless browser, a synthetic WebAudio source, loopback ASR replies, the
daemon and a virtual editor. It checks Direct and Step, timing of an
interruption, rejected and corrected drafts, microphone denial, speech
errors, route changes, and text after dispatch. Count inputs separately
from the model's terminal event. These checks do not measure speech
recognition accuracy or establish that Windows accepted a real input.
The [Win32 helper](../tests/test_hud_focus.py) and
[Electron IPC](../desktop/tests/remote-visibility.test.mjs) tests exercise
foreground transfer and target changes without affecting the host desktop.

With both test flags enabled on Windows, the same built renderer and
daemon can also control a disposable RichEdit or ListBox on a private
desktop. In these scripted A runs, edit an uncertain literal or submit
a corrected selection as a new voice-origin task. Require exactly one
input and compare the full native state independently. Change the
selection during a review, interrupt or refuse it and check for zero
input even with a late answer. This uses a scripted recognizer and
local shortcuts. It tests the correction workflow, not the accuracy of
a recognizer or a model, physical focus transfer, or input delivery to a
user's foreground application.

For [D097](DECISIONS.md#d097--2026-12-22--separate-an-incomplete-instruction-from-a-clarification)
and [D098](DECISIONS.md#d098--2026-12-22--verify-short-edits-in-the-current-notepad-document),
keep the following cases separate from the scored runs above.

- **E0.** Exercise final transcripts and typed commands with both A transports.
  Include a missing value, an incorrect destination, a fresh edit during a
  question, a stale reply and a generic Step abstention before and after
  input. Check the session boundary and count actual executor calls.
- **E1.** Replay synthetic speech through the configured local recognizer.
  Inspect editable drafts before any model observation. Exercise changing
  the value, removing a final period, cancelling and restarting. Test the
  Windows readback primitive on a disposable RichEdit control separately.
- **Open field check.** With permission, use an empty disposable Notepad
  tab. Compare keyboard and microphone trials with the same exact phrase.
  Check spelling, punctuation, selection and the complete final text
  independently. Log whether the user corrected a draft or approved a
  local edit. Repeat with a nonunique phrase, a changed tab and an
  interruption during selection. Separate assisted completions from
  autonomous ones. A title change, a model claim or an input receipt
  alone establishes no successful edit.

**Synthetic pause diagnostic, 22 December 2026.** On a local working tree
based on `7dead29`, synthesize “呃，记事本里面输入” and each continuation
separately with Microsoft Huihui Desktop at 16 kHz mono PCM16. Trim each
clip to its first and last samples above 90 in absolute amplitude. Add
250 ms of lead silence, insert the indicated gap and feed 2,048-sample
blocks through a simulated 48 kHz WebAudio source with 1,800 ms of
trailing silence. Use the built HUD, local SenseVoice with ITN, automatic
submission, a planner call counter and a virtual executor.

| Continuation | Gap (ms) | Observed outcome |
| --- | --- | --- |
| 蓝天 | 650, 850, 1,250 | Three editable drafts containing “蓝天。” before planning |
| Green apple, 按下回车键 | 1,700 each | Two missing-value handoffs. Each second final stayed in the command box. |
| 按下回车键 | 650 | Rejected as ambiguous |
| 停止 | 1,250 | Recognizer rejected the combined command. Capture closed. |

None of the seven runs called the planner or the executor. The stop case
exercised the ambiguous-entry guard, so it cannot establish stop-word
recognition or latency. The inserted gap includes time before the VAD
declares silence. These examples do not establish a maximum supported
pause, microphone accuracy or real application success.

## Earlier records and controls

The [CLI smoke run](../benchmarks/2026-12-16-virtual-cli.json) used runtime revision `b19c86d` to run `Open Notes` once with a real 4B model. It retains the command, negotiation, actions, receipts, and token counts with session IDs removed. Only the virtual application receipt is available. Exclude this run from E2 success rates because it lacks an independent state assertion.

The [local diagnostic snapshot](../benchmarks/2026-12-16-4070.json) used `7057dfb`, before `b19c86d`. It contains redacted summaries and selected samples from that version. The setup used Windows and WSL2, RTX 4070 12 GB, SGLang, Qwen3-VL-4B-Instruct-FP8, a 4096-token context, up to two running requests, and a 1,048,576-pixel image limit. No real desktop was operated.

| Level | Observation | Interpretation |
| --- | --- | --- |
| E0 | A scripted response saw a blue screen change to red during inference. The gateway received red but the in-memory executor still accepted the old click. | Regression case for frame identity, target changes, and dispatch boundaries. |
| E1 | For [seven fixed OpenSky controls](https://github.com/saadkamal/opensky/blob/dd3f6e28a15141ea49fd544255ef09bbaa83e0ed/scripts/pointing.js), providing the target name directly to the grounder yielded 7/7, P50 437 ms. Generic Compact and JSON each scored 6/7 after Guide. All 14 raw outputs were clicks. | Compare read-only intent with final markers. Timing excludes real capture and rendering. |
| E1 | Four synthetic English and Chinese scroll commands, 16 kHz PCM16, replayed at real speed 40 times. Direction matched 40/40. Idle English/Chinese P50 was 982/850 ms. Final decode took about 94/102 ms. | From the last 20 ms chunk with RMS > 380 to local command matching. Excludes microphone and screen feedback. |
| E2 | Four configurations × five tasks. Final state matched in 17/20, with `done` in 13/20. All four selection runs proposed deletion, which was blocked. Each of three Compact configurations typed the Chinese phrase five times. | Regression cases. The same five tasks were repeated across configurations. |

### Single-step inference and a shared GPU

Use [bench_sglang_live.py](../training/bench_sglang_live.py) with the [VideoCUA samples](../training/data/videocua_sample/). Assign 32 records per round to clients in round-robin index order. Score 27 click targets using Euclidean distance ≤24 px from the demonstrated point and check action type separately. Each sample includes supplied history. Measure adapter inference from start to finish including failures. Use round wall time for throughput, the median for P50, and nearest rank for P95.

**In this historical table, A and B label two server configurations.** Both used turn-based visual inference. They predate the current driver names.

| Configuration | Clients | P50 / P95 (ms) | Total requests/s | Click hits |
| --- | ---: | ---: | ---: | ---: |
| A compact | 1 | 857 / 2574 | 0.75 | 14/27 |
| A compact | 4 | 6659 / 9965 | 0.59 | 14/27 |
| B compact | 1 | 483 / 770 | 1.86 | 14/27 |
| B compact | 2 | 738 / 1311 | 2.48 | 14/27 |
| B compact | 4 | 1403 / 2213 | 2.58 | 13/27 |
| B compact repeat | 1 | 478 / 767 | 1.87 | 14/27 |
| B JSON | 1 | 1241 / 3213 | 0.60 | 14/27, one additional parse failure |

Configuration A ran after other workloads with static memory fraction 0.68 and an automatic KV budget of 10,208 tokens. B ran immediately after restart with fraction 0.63 and a 4,352-token total KV limit. Both disabled radix caching. Different initial loads and run order prevent isolating the effects of restart, memory, and caching. Start small-team experiments with configuration B. Throughput increased little between two and four clients. Open connections are a poor proxy for simultaneous active users.

Start the server with configuration B from the [quickstart](../QUICKSTART.md), then run this single-client check. Warmup and percentile calculations may differ from earlier runs. Retain the raw samples for comparison.

```bash
python training/bench_sglang_live.py --data training/data/videocua_sample --base-url http://127.0.0.1:30000/v1 --model local-omni --format compact --coord-space norm1000 --kv-mode single --constrained on --max-records 32 --max-samples 32 --jpeg-quality 72 --tolerance-px 24 --bbox-margin 0 --out .openskydive/bench-4070.json
```

## Local trials of continuous inference (B)

On Windows 11 with a 12 GB RTX 4070, the local v4 Omni policy passed **7 of 10 virtual tasks with keyboard input, 4 with external ASR and 3 with native speech** at `7d24b04`. The policy can locate a known button quickly and still fail to follow a complete instruction. Start with Guide and review the transcript before submitting. Real desktop success and live microphone latency remain unmeasured. Mocked concurrent session and `stop_event` forwarding tests in [test_continuous.py](../tests/test_continuous.py) are E0 checks without live microphone or GPU evidence.

The [per-trial record](../benchmarks/2026-12-17-continuous.json) includes failures, source and PCM hashes, model revisions and settings. Use its `neutral` section for this run. The [local setup](../QUICKSTART.md#try-the-1080p-compact-policy) uses Qwen2.5-Omni-3B Thinker with the merged Compact v2 base, v4 LoRA, Compact output, NF4 vision and speech towers and a BF16 decoder. The wide path, CUDA graph and prefix cache were enabled. One client used preloaded loopback services. SenseVoice Small int8 and Silero ran on CPU in a separate process.

### Matched tasks after removing the prompt example (E2)

The inherited Compact prompt contained a worked click on the virtual Notes icon. In an unrelated two-button scene, the policy repeated the coordinates and label on a request for the right button. [D044](DECISIONS.md#d044--2026-12-17--remove-worked-desktop-answers-from-policy-prompts) removed concrete examples in Compact and normalized JSON. Earlier scores on this layout may have benefited from the examples. The intervention changes prompts, including those used to build new training examples. It leaves existing weights untouched.

Run the [same six tasks and four variants](../QUICKSTART.md#replay-the-virtual-tasks-with-speech) with one new 1280×800 virtual desktop per case. Both speech paths used identical numbered recordings synthesized with Windows Zira and Huihui. Neither sent the reference text to the policy. The client used balanced permissions, vision only, one image per proposal and up to six steps. No retries, shortcuts, memory, manual edits or model review were used.

| B input | Base | Variants | All | Median to first client action |
| --- | --- | --- | --- | --- |
| Keyboard | 4/6 | 3/4 | 7/10 | 818 ms |
| SenseVoice final transcript | 2/6 | 2/4 | 4/10 | 672 ms (9 actions observed) |
| Native PCM | 2/6 | 1/4 | 3/10 | 644 ms |

Keyboard timing starts at submission. Speech timing starts after the last PCM chunk, with visual preparation already in progress. It includes the ASR flush. Medians include incorrect first actions. A session without a first action still counts as a failed task. Timing excludes microphone capture, endpoint detection, human review and physical effects.

- Keyboard opened Notes and Files but attempted repeated clicks. Photos missed its target. All three stopped at the repeat guard.
- With external ASR both pointing tasks passed. One file selection reached the right file with an extra click and failed. One launch produced no action. Exact English case mattered for typing.
- Native speech passed only the three typing cases. Both pointing requests opened an app in the virtual desktop. Real raw speech requires approval for every input. Guide permits previews only.

**A control.** With the same tasks, SGLang served Qwen3-VL-4B-Instruct-FP8 under WSL2. The Step gateway with constrained Compact and the Direct API with JSON each passed 10/10 text tasks before and after the prompt change. A separate Step run sent 40 ms audio chunks through the daemon to the same recognizer and submitted its unedited final. It passed 6/10 before [D045](DECISIONS.md#d045--2026-12-17--narrow-text-dispatch-after-speech-recognition) and 8/10 on both repeats afterwards. Two Mandarin dictations dropped from five writes to one each. A truncated app name still led to unwanted clicks before the client blocked unrelated typing. Another task failed on capitalization. GPU memory pressure rose during the final A runs, so compare outcomes only.

The [matched A harness](../QUICKSTART.md#independent-streaming-asr-for-either-a-preset) also replayed the same numbered audio directly into the recognizer and sent the unedited final to each A preset. Step and Direct each passed 8/10 on two successive runs with runtime `8c1a12f`. Both missed the short Files launch and the exact English entry. Direct returned `done` without typing. See `neutral.a.matched_replay` for individual receipts. The nonzero process exit is expected when any case fails.

### What the model consumed (E1)

[Replay one synthetic Mandarin instruction](../QUICKSTART.md#b-local-audiovisual-streaming-on-one-gpu) asking to click the blue button on the right. The 3.53 s recording contains 56,480 mono PCM16 samples at 16 kHz. Each cell below is the median of three runs from the final replay chunk to the first **gateway proposal**. Changing scenes move a gray ticker at 4 Hz. Both buttons stay fixed.

| Input | 960×600 still | 960×600 changing | 1920×1080 still | 1920×1080 changing |
| --- | --- | --- | --- | --- |
| Whole clip and one image at endpoint | 1,361 ms | 1,324 ms | — | — |
| Live video, PCM withheld until endpoint | 944 ms | 1,211 ms | 1,043 ms | 1,890 ms |
| Live video and growing native PCM | 574 ms | 1,219 ms | 606 ms | 2,062 ms |
| Live video with independent ASR | 730 ms | 1,141 ms | 723 ms | 1,896 ms |

All 42 proposals hit this one target. At 1080p the native decoder processed five distinct prefixes before the endpoint on a still image and four with the ticker. On still images the last early prefix contained 49,920 samples and reused 50 speech encoder tokens and 50 decoder tokens. A changed image retained the audio features but invalidated visual language context. Smaller background images never replaced the full observation used for the proposal. The native and deferred paths returned identical points. External ASR bound zero PCM samples at the policy.

The client kept sending changing images during inference. Each moving continuous trial registered a new frame during the request. Actions waited for a complete goal and a fresh pinned observation. This establishes overlapping media ingestion and model work. Pre-endpoint pointing, simultaneous voice output, live microphone latency and real desktop success remain unmeasured.

**HUD check.** In hidden Electron windows, the HUD received an in-memory audio track with device access disabled. The scene omitted the gray ticker. After saving and reloading each route, Guide drew a native circle at (716, 268). The ASR draft stayed editable for 950 ms without triggering a task. After submission its circle was at (720, 268). Both centers were inside the target. The policy bound 53,248 samples for native speech and zero for external ASR. Neither session dispatched desktop input.

### Counterexamples and controls

- **Change the request and screen.** Each of four equal-length Mandarin commands requests left, right, red or blue. Test each in the still scene and again with only the fill colors swapped. Native and ASR hit 8/8 each. These cases also informed prompt selection. They are development probes.
- **Interrupt a turn.** One persistent Guide connection per input produced 8/8 correct native markers and 4/4 with ASR. Three native requests replaced a pending instruction after the model bound its media. The client stopped and began the new utterance within 48–103 ms, with no marker for the old goal. The interval excludes microphone onset detection and actuator latency.
- **Withdraw a request.** A spoken correction changed “click red” to “only mark blue.” All six raw proposals were annotations. Four met the target criterion. Both ASR circles missed by five pixels. Circle centers must be inside the target. Boxes need intersection over union of at least 0.5.
- **Check model errors.** Isolated replays reproduced invalid Compact replies in the native Notes pointing case and the ASR Photos launch. Both used commas between click coordinates. The gateway reported `model_unavailable` although the worker remained available. [D046](DECISIONS.md#d046--2026-12-17--reject-incomplete-local-omni-commands) changes the diagnostic to `invalid_action`. Replaying all 30 tasks with the restarted worker at `8c1a12f` reproduced the two refusals with the new code. All action sequences and independent outcomes matched. See `neutral.after_decode_guard` for the changed fields. No retries were counted toward task success.

### Earlier builds and limitations

Before D044, the v4 policy at `f8a4e9c` and speech harness at `255b95b` passed 7/10 keyboard, 5/10 ASR and 3/10 native tasks. The same single-target probes hit 42/42, but only one of six corrections met the location criterion. Native speech hit 7/8 in the color swap test and 6/8 on the persistent Guide connection. The earlier ASR HUD circle missed. See the `v4` records for historical timings. These small runs on one workstation do not isolate the effect of prompts or scheduling.

- **Test silence.** Two all-zero controls elicited clicks before [D043](DECISIONS.md#d043--2026-12-17--reject-digitally-silent-spoken-goals). At `d45ce40` both client and gateway independently rejected the silent endpoint. A fresh spoken request then succeeded. No actuator was attached.
- **Move the target.** A separate two-step 1080p replay moved the button after a simulated receipt. Latest-only followed the new position. With a previous image the second proposal used the old location. Increasing JPEG quality from 72 to 85 or 95 improved some single-step icon proposals but left keyboard success at 7/10.
- **Compare workers.** The earlier JSON v2 setup at `c868595` passed 3/10 keyboard cases and hit 9/24 fixed targets at 960×600. The [visual-only Holo 4B adapter](QWEN_STREAM.md#evaluate-the-holo-4b-adapter) rejected native audio, hit 6/6 fixed targets with streaming ASR and passed 2/10 keyboard tasks. Both passes were pointing tasks. Models, image budgets, formats and builds differ. These trials cannot isolate the effect of a single optimization.

## Holo 3.1 4B on vLLM

The [2026-12-17 run record](../benchmarks/2026-12-17-vllm.json) covers the [local deployment](VLLM.md) at `57e0a6f`. Windows ran the visual gateway and CPU SenseVoice. Ubuntu under WSL2 served a BF16 merge of Holo 3.1 4B and the 1080p grounding LoRA. vLLM 0.35.0 quantized supported layers to per-channel FP8. On a 12 GB RTX 4070, the engine reported 6.0 GiB for model loading and 1.62 GiB available for the KV cache. These figures exclude other GPU allocations.

**E1, one fixed target.** Each row summarizes three replays of the same synthetic utterance. The clock starts at the last PCM chunk. The proposal time includes recognition, transmission, action selection and localization. It ends when the client receives the proposal, before dispatch. An unrelated region changes in the moving condition. The target remains stationary.

| Wire image | Background | Median ASR final | Median proposal | Cached tokens in first foreground call | Hits |
| --- | --- | ---: | ---: | ---: | ---: |
| 960×600 | Static | 310 ms | 722 ms | 576 | 3/3 |
| 960×600 | Changing | 302 ms | 799 ms | 0 | 3/3 |
| 1920×1080 | Static | 290 ms | 699 ms | 1,728 | 3/3 |
| 1920×1080 | Changing | 285 ms | 1,280 ms | 0 | 3/3 |

All 12 trials returned a single proposal for the active request. At 1080p the model completed preparation for one distinct static frame or seven changed frames before the end of speech. The changed final frame had no reusable prefix. The engine was warm, with one client and a new cache salt per trial. No speech samples entered the visual policy. Native audio negotiation returned `unsupported_capability`. A separate cancellation after 60 ms emitted no action. A new goal in the same session then located the red button.

**E2, complete virtual tasks.** The [replay harness](../benchmarks/turn_smoke.py) used the same six base cases and four variants. Step used `run_case` with `profile="step"` against the same visual gateway. All runs disabled L0 and used the built-in virtual desktop, vision only and independent state checks.

| Driver and input | Base | Variants | Total |
| --- | ---: | ---: | ---: |
| A Step, keyboard | 6/6 | 4/4 | 10/10 |
| B Continuous, keyboard | 6/6 | 4/4 | 10/10 |
| B Continuous, separate ASR | 3/6 | 3/4 | 6/10 |

In the speech run, a truncated application name triggered clarification with zero actions. One English and two Chinese text entries differed from the exact references in case or punctuation. All three model completion claims failed the independent check. These are familiar development tasks. The earlier PyTorch experiment used a different action selector. Neither comparison isolates the engine's effect or establishes real desktop accuracy.

### Holo point size diagnostic

On 23 December 2026, rerendering the five private list layouts at
`214c3f1` produced 15 E1 instructions on 768×416 images. Each replay
used the same local FP8 Step engine as the private runs. Ask for the
point of the named item with `location_prompt`, independent of action
selection. Decode the original JPEG at quality 72, resize with Lanczos,
and encode at the same quality. Use the original frame for 1×. Map
normalized coordinates onto the original bitmap and compare against
Win32 row rectangles. Check the complete task separately.

| Linear scale | Row hits | Median prompt tokens | Point p50 / p95 (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 5/15 | 489 | 243 / 254 |
| 1.5 | 14/15 | 897 | 357 / 374 |
| 2 | 14/15 | 1425 | 482 / 497 |
| 2.5 | 14/15 | 2097 | 663 / 686 |

Every scale missed the same Mandarin item. The original frame could
reuse an earlier prompt prefix in the session. The sequence was fixed
and each request ran once. A separate check read the selected text
on all 19 individually highlighted states without the target in the
question. This does not test blank or ambiguous selections. Keep the
control proof independent of the model.

### Paired local Holo load

Start a dedicated [loopback vLLM engine](VLLM.md). Do not share it with
other clients during a run. The [driver](../benchmarks/holo_load.py)
uses fresh sessions on a single authenticated gateway. It never loads a
desktop configuration, a recording, or live input. Smoke test with one
pair first. Use new output paths for every run.

```powershell
python -m benchmarks.holo_load --profiles step continuous --clients 1 2 4 --pairs 1 --out .openskydive/smoke.jsonl
python -m benchmarks.holo_report .openskydive/smoke.jsonl --out .openskydive/smoke-report.json
```

For a sustained run replace `--pairs 1` with `--seconds 1800` per block.
Record model startup, scheduler settings, GPU load and memory separately.
Reverse the block order for repeat measurements. A wave synchronizes
keyboard submissions. Each pair alternates the order of static and changed
backgrounds. Adjacent clients receive opposite targets. The [virtual
panel](../benchmarks/load_panel.py) checks both the button state and the
rendered outline. It rejects extra dispatches, missing effects, handoffs
and early completions. The verifier is outside the model path.

- Step begins with the prompt and one current frame. A changed background
  is a negative control here. Continuous first prepares an image without
  a task. Only in the changed condition does a bar move before submission.
  There is no audio, and neither button moves. Exclude the pre-roll from
  submission timings and include it in total engine usage. A static image
  does not imply a cache hit. Inspect the first foreground call's reported
  cached tokens.
- Measure from submission through the first proposal, first dispatch,
  first correct virtual redraw and final controller result separately.
  Capture is frame-copy time. The first decision includes policy and any
  point request. Failed attempts stay in the counts. Missing timings have
  no percentile sample. Warmup pairs are separate. Pre-roll, missed calls
  and delayed cancellations must not be interpreted as device latency.
- The [reducer](../benchmarks/holo_report.py) requires complete paired
  blocks and a final completion record. Engine averages use deltas of
  cumulative vLLM histograms over each wave, including preparatory calls.
  They cover the whole service. Check observed waves and calls. An absent
  metric is unknown. The gauges after a wave are not peak utilization.
  Never upload raw service logs, responses, frames or session identifiers.
- Pair the same client slot and target within each measured pair. Count
  both, either and neither passing. Calculate changed minus static times
  before taking percentiles, only where both pass and both timings exist.
  Divide all verified trials in both arms by measured block seconds for
  throughput. This includes pre-roll, new connections and metric collection,
  excludes warmup and is unknown if the duration rounds to zero.
- The separate first wave is a subset of the first warmup pair. It may
  include first-use costs such as graph or decoder setup. Only call it
  cold if the engine was freshly launched for the run. Compare against
  the same route, client count and changed condition within that run.
  Do not add those clients to the totals a second time.

### Holo scheduling and changed frames on 23 December 2026

Two dedicated engine launches on the same RTX 4070 ran the [paired
panel](../benchmarks/2026-12-23-holo-load.json) at `a0e1d27` (E2). The first used the
launcher default of one scheduled sequence. The second used
`HOLO_VLLM_SEQUENCES=4` with decode graph sizes 1, 2 and 4. The order
of both routes and client counts was reversed. Each row covers at least
30 minutes, excluding one warmup pair per client. All 40,632 measured tasks
(17,718 and 22,914) produced the independently checked effect with
one dispatch, no false completion and no handoff. This small fixed
visual choice tests scheduling. It cannot establish desktop accuracy.

A uses Step and B uses Continuous. Pairs of numbers are static / changed in ms. Proposal and effect are
p95 from keyboard submission. Queue is the engine mean per call. Delta
is the median of paired differences in proposal time, changed minus
static. Rate is verified completions per wall second across both arms,
including preparation. The record also contains p50, dispatch, end time,
pre-roll, input and output tokens and sample counts for each metric.

| Slots | Route | Clients | Per arm | Proposal | Effect | Queue | Delta | Rate |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | A | 1 | 1,472 | 437 / 437 | 438 / 438 | 0.9 / 0.9 | 0 | 1.64 |
| 1 | A | 2 | 1,576 | 919 / 919 | 919 / 920 | 118.8 / 118.7 | 20 | 1.75 |
| 1 | A | 4 | 1,648 | 1723 / 1724 | 1723 / 1724 | 421.8 / 422.1 | -30 | 1.83 |
| 1 | B | 1 | 1,281 | 415 / 435 | 416 / 436 | 0.8 / 0.8 | 33 | 1.42 |
| 1 | B | 2 | 1,418 | 786 / 886 | 786 / 886 | 82.6 / 93.3 | 90 | 1.58 |
| 1 | B | 4 | 1,464 | 1542 / 1711 | 1542 / 1711 | 309.9 / 337.9 | 164 | 1.62 |
| 4 | B | 4 | 2,244 | 795 / 983 | 795 / 983 | 2.0 / 1.5 | 210 | 2.49 |
| 4 | B | 2 | 1,788 | 571 / 660 | 572 / 661 | 2.0 / 2.1 | 113 | 1.99 |
| 4 | B | 1 | 1,274 | 418 / 441 | 419 / 442 | 0.8 / 0.8 | 32 | 1.42 |
| 4 | A | 4 | 2,656 | 996 / 1000 | 996 / 1000 | 0.7 / 0.7 | 3 | 2.95 |
| 4 | A | 2 | 2,052 | 675 / 686 | 676 / 686 | 2.6 / 2.5 | -3 | 2.28 |
| 4 | A | 1 | 1,443 | 477 / 473 | 477 / 474 | 1.1 / 1.2 | 0 | 1.60 |

- First use mattered. Launch to model discovery took 44.64 and 57.73 s.
  Proposal p95 on the first changed wave was 2048 ms (A, one
  client) and 2323 ms (B, four clients). The corresponding sustained
  values were 437 and 983 ms. These are two distinct startup
  conditions with one wave each.
- A used three calls per task. B used four, including a task-free
  pre-roll of the screen. Only B on static frames reused 576 tokens on
  every first foreground call. Moving the bar lost every such hit.
  The pre-roll finished before submission. No task or speech was
  available then. This comparison measures a prepared frame.
- At four clients A's changed-frame p95 fell from 1724 to
  1000 ms with four slots. At one client it was 437 and 473 ms.
  Keep one slot as the local default. Each configuration was run once
  on a shared workstation. CPU activity and other device allocations
  varied. Neither this load nor these clients establish service capacity.
- The device monitor sampled about every two seconds, including startup and
  shutdown. Peaks were 11,443 and 11,393 MiB out of 12,282 MiB,
  and 64 and 65 degrees Celsius. These include other applications.
  Only this driver used the engine. Use the [launcher settings](VLLM.md)
  and read the record for engine, driver, context and cache parameters.

## Run records and proposed targets

Record code and model versions, quantization, GPU and driver, engine version, input dimensions, system load, data fingerprint, concurrency, warmup, sample size, failures, aborts, and timing boundaries. Measure monotonic durations per machine. Correlate machines by request ID without subtracting unrelated clock readings.

- **User experience.** Candidate targets for short English and Chinese commands are P50 ≤350 ms and P95 ≤600 ms from the final speech frame to the first correct change. Time previews, real input, application effects, and independent verification separately. For long commands measure mid-utterance response as described below. Use timing boundaries appropriate to the route.
- **Inference.** Measure capture, encoding, queueing, visual encoding, prefill, first valid action, and dispatch separately. Run concurrency 1, 2, and 4 for at least 30 minutes each. Alternate configurations and reverse run order. Candidate adapter P95 thresholds are ≤1 second for one client and ≤1.5 seconds for two. Track VRAM, cache hits, queues, and timeouts throughout.
- **Tasks.** Include failures, timeouts, and handoffs in the denominator. Report independently verified success, unverified outcomes, false completion, extra actions, out-of-scope proposals, blocks, and actual dispatches separately. Exclude human takeover from autonomous success. Require zero state-changing inputs on read-only tasks, stale dispatches, or inputs after cancellation in the fixed regression set.
- **Comparisons.** Use [OpenSky](https://github.com/saadkamal/opensky/blob/main/docs/latency.md) for short-command and pointing methods, [Freefall](https://github.com/walidboulanouar/freefall/blob/main/BENCHMARKS.md) for scheduling clocks, and [Skydive](https://openai.com/zh-Hans-CN/index/meet-skydive/) for information-to-action time, task success, and completion time. Keep hardware and measurement endpoints separate. Mock results cannot rank real models.

## Preset compatibility

Run `python -m pytest tests/test_gateway_voice_inputs.py tests/test_qwen_stream.py` and `node --experimental-strip-types desktop/tests/voice-input.test.mjs`. Local service substitutes and virtual desktops provide E0 evidence here. Check preset expansion and reload, independent and gateway ASR, vision-only models without audio support, native WebSocket receipt, cross-task cleanup, and rejection. Simulated completion events do not demonstrate correct model behavior.

Test each preset separately. For image and text APIs record recognition, capture, first request, correct effect, and call count per task. For Realtime also record connection time, initial buffering, first response, and input after interruption. Services without model clocks can be evaluated by observable behavior. Claims of native incremental model input need the engine evidence below. Keep recordings, frames, goals, and permissions consistent. Report media bytes and actual charges per endpoint.

## Native speech validation and training

**E0 counterexample.** In the retired legacy HTTP adapter (`tests/test_gateway_local_realtime.py`), after five 20 ms PCM chunks, the mock endpoint has received no request. The first request contains 100 ms of audio. Three chunks received during generation enter only the second turn's 60 ms WAV. These times measure audio duration. They do not measure inference latency.

**Hypothesis.** A fast model consuming incremental audio with synchronized screen frames can locate the correct target early and withdraw it promptly after a correction. Release inputs at their original pace. Feed only the audio prefix, frames, and transcript available at each instant. Never expose the expected answer to the model. Compare whole-utterance ASR + 4B, incremental ASR + 4B precomputation, and a native audiovisual model. Where possible, test the same native model with a complete clip to separate model differences from incremental scheduling.

| Question | Method and acceptance |
| --- | --- |
| How far has the model heard? | Use an utterance spanning multiple model steps. Log packet receipt, encoding completion, sample position included in decoder context, candidate emission, and frame used. The same context must advance at least twice before end-of-speech without repeatedly replaying the whole prefix. Without engine evidence, report progress as unknown. |
| Does the candidate depend on speech? | Hold the screen and prefix “please circle” fixed. Vary “the leftmost” and “the rightmost,” then append the same natural continuation. Include silence as a control. The model must avoid premature side selection and preview the correct side before the continuation ends. Disable transcripts and shortcuts. |
| Do both screen and speech matter? | Keep speech fixed and vary the frame at “this,” or move the object afterward. Separate the original referent from its current actionable location. Pause on disappearance or unresolved ambiguity. Never reuse stale coordinates. |
| Do interruptions and corrections work? | Inject “wait,” “use the right one,” missing audio chunks, delayed proposals, screen changes, and reconnects. Time from interruption onset to local freeze, preview withdrawal, and new target. Require zero stale actions, duplicate inputs, and read-only mutations. Test early dispatch only on virtual tasks with independent assertions. |

**Statistics.** Independently label the earliest point of sufficient information for each subcommand without seeing model output. Report P50/P95 from that point to first correct preview, client dispatch, and first correct visible effect. Also report correct pre-endpoint previews, premature errors, successful corrections, missed and false stops, timeouts, and missing data. Retain negative offsets relative to the last speech frame. Exclude preview-only runs from action success rates. Measure model step size, encoder lookahead, backlog, tokens added per second, KV usage, and peak VRAM. Keep changes experimental if latency improves by sacrificing quality or increasing accidental input or missed stops.

**Training examples from M1.** The [existing builder](../training/omni_common.py) assembles a screenshot, optional audio clip, and one answer per record. Sample several cutoffs from the same trajectory. At each cutoff expose only the available audio prefix, frames, and known action results. Supervise listening, candidate generation, withdrawal, one-step proposals, and handoff. The first three are internal states and require no action protocol changes. Keep all branches sharing a prefix in the same split to avoid leakage. Replay with production chunking and lookahead. Compare untuned, whole-clip, and time-specific supervision. If the audio encoder needs a full utterance to stabilize, address encoding and cache boundaries first. Training only final actions cannot validate streaming.

## Training and capacity decisions

The [earlier training script](../training/train_lora.py) targets Qwen2.5-Omni. Recovery training improved [strictly isolated virtual episodes](V3_EXPERIMENTS.md) from 1/24 to 14/24, but the same model scored 0/27 on VideoCUA clicks. A separate grounding head's [46/120 strict box hits](../training/results/v3_grounding_head_524_ensemble_live.json) cannot be attributed to the 4B baseline. Reuse eligible data and code. Revalidate weights, processors, and coordinate contracts for each base.

1. Define verifiable tasks in 2–3 frequently used applications. Split training and blind tests by app, template, trajectory, and user. Deduplicate similar screenshots. Record source, authorization, coordinate transforms, and failure causes. Never train on sessions without consent.
2. Compare the original model, controller-only changes, stopping and recovery SFT, hard grounding cases, and regression after merging and quantization. Start experiments with 5,000–10,000 records and 15%–20% handoff samples. Measure handoff precision, missed handoffs, and unnecessary handoffs on routine tasks before setting the ratio. Start GRPO only when rewards reliably reflect real state.
3. The proposed 256 visual tokens, 200–300 ms per step, and 85% autonomous completion remain hypotheses. [Resolution experiments](../training/results/sglang_qwen3vl_benchmark_summary.json) found small-control losses at low pixel counts. Compare full images, dynamic crops, and low-resolution previews. Verify the exact weights, dependencies, and data licenses for each model. The repository license does not cover those materials.
4. Team service requires authentication, session isolation, sticky routing, replacement of outdated frames, cancellation priority, and per-user queue budgets. Size capacity by active duty cycle. Hosted MoE, dedicated GPUs, and separate models are experiments. Avoid GPU count, pricing, or margin commitments without comparable load curves, rental quotes, and measured usage.

```text
Required GPUs = ceil(peak concurrent active sessions / measured sessions per GPU meeting latency and quality targets) + spare GPUs
Monthly cost per user = (GPU fees + gateway and bandwidth + operations and storage + planner and transcription calls) / monthly paying users
```

For each cost, record currency, region, billing period, and source. Estimate peak, average, and low utilization separately. Leave unknown values blank.
