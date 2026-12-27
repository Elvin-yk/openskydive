# Client Compatibility Protocol v2.1

- Protocol identifier: `openskydive.client_compat.v2.1`
- Status: fixed, normative (current)
- Canonical output contract: `openskydive.actions.v3.1` (norm1000 integers `0..1000`, 40 action types)
- Paired model protocol: [Model Output Protocol v2.1](model-output-v2.md)
- Supersedes for new work: [Client Compatibility Protocol v1](client-compat-v1.md) (archived)

## 1. Scope

This protocol defines how an OpenSkydive client, gateway, or adapter **accepts model
output that is not in the canonical wire encoding** and normalizes it safely into the
canonical `openskydive.actions.v3.1` action set. It is a strict superset of v1: the four
coordinate spaces, v1 action semantics, MTP/action-sequence rules, and the single
response-level confidence scalar are unchanged. v2 adds validation and conversion rules
for the 19 new action types and new optional fields on `click`/`move`/`drag`/`scroll`/
`type`/`key`/`wait`/`annotate`.

Model output is untrusted. All permission, scope, safety, target checks, and execution
scaling run on the client after canonicalization. The client is the only component that
authorises input.

## 2. Capability negotiation

### 2.1 Model profile

The model service (or adapter configuration) supplies:

```json
{
  "protocol": "openskydive.model_output.v2.1",
  "format": "json",
  "coord_space": "unit_float",
  "frame": {"width": 1280, "height": 720},
  "supported_action_types": ["click", "middle_click", "move", "drag", "scroll", "type", "key", "done"],
  "confidence": true,
  "max_actions": 3,
  "strict": true
}
```

Required fields: `protocol`, `format`, `coord_space`, `supported_action_types`.
`frame` is required when `coord_space` is `pixel`. `max_actions` is `1..8`, default
**3**; `max_actions >= 3` is required for first-party OpenSkydive MTP / M action P
3-action sequence support, while `1..2` are third-party/legacy compatibility values.
`confidence: true` declares optional confidence metadata support. Supported formats are
`json`, `compact`, and `action_tokens`. Supported coordinate spaces are `norm1000`,
`unit_float`, `pixel`, and opt-in `grid100`.

### 2.2 Client capabilities

The client advertises:

```json
{
  "protocol": "openskydive.client_compat.v2.1",
  "accepted_formats": ["json", "compact", "action_tokens"],
  "accepted_coord_spaces": ["norm1000", "unit_float", "pixel"],
  "supported_action_types": [
    "open_app", "click", "double_click", "right_click", "middle_click", "move", "drag",
    "mouse_down", "mouse_up", "release", "scroll", "type", "key", "key_down", "key_up",
    "wait", "annotate", "ink", "ink_move", "ink_down", "ink_up", "stroke", "hold",
    "append", "fill", "canvas", "canvas_list", "clear", "inspect", "review",
    "confirm", "confirm_cancel", "stop", "hangup", "task_activate", "task_dismiss",
    "task_finish", "ask", "done", "noop"
  ],
  "allow_grid100": false,
  "allow_legacy_aliases": false,
  "clamp_policy": "reject",
  "max_actions": 3,
  "accept_confidence": true,
  "closed_loop_reobserve": true,
  "max_frame_width": 4096,
  "max_frame_height": 4096
}
```

- The client MUST support canonical `norm1000`. A v2 client MUST advertise the subset of
  the 40 canonical action types it can actually validate and realize; it MAY omit
  action types whose execution backend it does not implement.
- For any action type a client declares, it MUST implement all canonical fields of that
  type or fail closed with `unsupported_action` when an optional field or tool/op it
  cannot realize is used. It MUST NOT silently ignore a field or substitute a
  different gesture (for example, mapping `middle` to `left`, dropping `speed`, or
  treating pixel scroll as notch scroll).
- `unit_float` and `pixel` are standard compatibility spaces and SHOULD be supported by
  standard clients. `grid100` is MUST-reject by default.
- `max_actions` is `1..8`, default **3**. The client accepts a multi-action response only
  when both the negotiated model profile and client capability declare
  `max_actions >= len(actions)`. OpenSkydive clients and first-party models MUST
  support MTP and declare/negotiate `max_actions >= 3` (default 3).
- `accept_confidence` defaults to `true`; confidence is validated and passed through as
  advisory metadata.
- `closed_loop_reobserve` defaults to `true`: after dispatching one action from a
  multi-action proposal, the client obtains a fresh observation and revalidates the next
  action before dispatch. Open-loop chunk execution requires explicit negotiation.
- `clamp_policy` is `reject` by default; `clamp` is an explicit opt-in repair policy.
- `allow_legacy_aliases` is `false` by default.

### 2.3 Negotiation algorithm

1. Require exactly `openskydive.model_output.v2.1` and `openskydive.client_compat.v2.1`.
   Fail closed with `unsupported_profile` on a different identifier. The gateway
   requires `openskydive.actions.v3.1` at connection and resume. No downgrade is available.
2. Select exactly one `format` and one `coord_space` present in both profiles; never
   choose by inspecting sample values.
3. Verify `coord_space == "pixel"` includes valid `frame` dimensions matching the actual
   model input frame for every turn; otherwise fail `frame_mismatch`.
4. Intersect `supported_action_types`. The negotiated set is the model's declared set,
   limited to the client's declared set; every emitted action must be in both.
5. Negotiate `max_actions = min(model.max_actions, client.max_actions)` (both default 3;
   first-party minimum 3) and `accept_confidence` as the conjunction of model
   `confidence: true` and client `accept_confidence: true`.
6. Record the negotiated profile (protocol version, format, coord_space, frame,
   action types, max_actions, confidence acceptance, strict/clamp policy, re-observe
   policy) in session metadata. A later response echoing a different
   `coord_space`/`schema` is rejected with `ambiguous_coord_space`.
7. A model that emits mixed coordinate spaces (for example pixel on some screenshots
   and norm1000 on others) is non-conforming; the client rejects it rather than guessing.

## 3. Frame and screen contract

The client sends the model a frame whose dimensions are `frame.width × frame.height`.
The logical desktop dimensions are `screen.width × screen.height`.

- `vision.v1` scaling is uniform: the frame aspect ratio must match the logical screen
  within 1%.
- For `coord_space: "pixel"`, model coordinates are relative to **the exact frame sent
  to the model**; convert using `frame.width/height`, never `screen.width/height` unless
  they are identical.
- For normalised spaces, canonical `norm1000` is resolution-independent; at execution
  time the client converts canonical norm1000 to native screen pixels using
  `screen.width/height`.
- If frame association is stale or missing, reject with `frame_mismatch`.
- Non-coordinate model fields that name logical screen units (`move`/`drag` `speed`,
  `scroll.dx`/`scroll.dy` pixels, `size`, `width`) are interpreted on the native logical
  screen and are never divided by the frame scale. `radius` is a norm1000 x-axis scalar
  and follows the x-axis frame/screen conversion.

## 4. Validation and canonicalisation

### 4.1 Pipeline

For every model response:

1. Parse using the negotiated `format`; reject malformed output (`malformed_output`).
   In `compact` v2, any invalid non-comment command line rejects the whole response.
2. Validate the envelope: optional `thought` and `message`; exactly one of `action` or
   `actions` (non-empty, length `1..max_actions`); reject `confidences`.
3. Validate `confidence` when negotiated: one optional response-level finite number in
   `0..100`, valid with either `action` or `actions`. It is advisory and never bypasses
   validation or safety.
4. For every action, validate `type` against the negotiated and client-supported set
   (`unsupported_action`) and reject unknown fields. Validate every coordinate against
   the profile's numeric type and range and convert to canonical `norm1000` using §4.2.
   Reject non-finite values, booleans, wrong types, or out-of-range values (`invalid_action`
   / `coordinate_out_of_range`) unless `clamp_policy: "clamp"` was negotiated; clamping
   repairs must be logged.
5. Validate all non-coordinate fields (labels, text lengths, key chords, scroll/wait
   ranges, annotate shape/style/geometry rules, ink tool/op rules, canvas/task rules,
   confirm/review durations, etc.) using the canonical `actions.v3.1` validator.
6. Validate the complete response before dispatch. If any action in a sequence is
   invalid, reject the entire response and execute nothing. Emit canonical
   `openskydive.actions.v3.1` action(s) (norm1000 integers `0..1000`) plus canonicalisation
   metadata.
7. Execution policy for sequences: with `closed_loop_reobserve: true` (default), dispatch
   at most the next validated action, obtain a fresh observation, and revalidate the next
   predicted action against it; if the observation changes incompatibly, execution fails,
   or a safety check rejects, discard the remaining predicted actions. Open-loop prefix
   execution requires explicit `closed_loop_reobserve: false` and a verifier for each
   step.

### 4.2 Coordinate conversion table

Per axis, with canonical output in `0..1000`. `round` is nearest-integer, ties to even
(Python `round`).

| Model `coord_space` | Accepted model value | Canonical `norm1000` | Notes |
|---|---|---|---|
| `norm1000` | strict integer `0..1000` | `n = v` | Identity; endpoints `0` and `1000`. |
| `unit_float` | finite number `0.0..1.0` | `n = round(v * 1000)` | `0.0 → 0`, `1.0 → 1000`. |
| `pixel` | finite number, `0 ≤ x ≤ frame.width-1`, `0 ≤ y ≤ frame.height-1` | `n = round(v * 1000 / (extent - 1))` | Requires negotiated `frame`. |
| `grid100` | strict integer `0..99` cell index | `n = round((v + 0.5) * 1000 / 100)` | Maps cell center; opt-in. |

Relative deltas (`move.dx`, `move.dy`) use the same space as absolute coordinates but
without endpoint offset/clamping:

- `pixel`: `delta_n = round(delta * 1000 / (extent - 1))`
- `unit_float`: `delta_n = round(delta * 1000)`
- `norm1000`/`grid100`: strict integer; canonical range `[-1000,1000]`.
- Canonical `move.dx/dy` must be within `[-1000,1000]` and not both zero.

`radii`, points, paths, and anchors of new actions are converted with the same axis
extents as their x/y fields. `scroll.dx`/`scroll.dy` are logical screen pixels and do
not use the coordinate-space conversion table.

### 4.3 Action-specific rules

- **click / double_click / right_click / middle_click:** `x`,`y` converted; `label`
  optional ≤200 chars. `click` accepts `button` ∈ `left|right|middle` (default left)
  and `click_count` integer `1..3` (default 1). `double_click`/`right_click`/
  `middle_click` remain canonical convenience forms and do not accept `button`/
  `click_count`.
- **move:** either absolute `x`,`y` or relative `dx`,`dy` (not both). Optional `speed`
  finite `[1,100000]` logical points/s; absent = client preset. Clients unable to
  control speed must reject a present `speed` with `unsupported_action` rather than
  silently ignoring it.
- **drag:** convert `x`,`y`,`to_x`,`to_y` and every `path` point; `path` length 2..64.
  Optional `button` `left|right|middle`, optional `speed`.
- **mouse_down / mouse_up / key_down / key_up / release:** held-input lifecycle.
  `mouse_down` optional `x`,`y` (both or neither) and `button`; `mouse_up` optional
  `button`; `key_down` requires canonical `keys`; `key_up` optional canonical `keys`
  (absent = release all held keys); `release` takes no arguments and releases all held
  keys, modifiers and mouse buttons. Clients must track holds and must fail closed or
  release safely on interruption/takeover. `release` MUST be accepted whenever the
  client supports any hold-capable action.
- **scroll:** notch mode (`amount` in `[-50,50]` non-zero; optional `axis`/`fingers`) or
  pixel mode (`dx`/`dy` integers in `[-100000,100000]`, at least one non-zero;
  `axis`/`fingers` invalid). Modes are mutually exclusive. Optional `x`,`y` anchor both
  or neither. `fingers` `1..5` requires a matching gesture backend, otherwise fail
  `unsupported_action` rather than substituting another gesture.
- **type:** `text` ≤16,384 chars. Optional `mode` `literal|keystrokes`; optional
  `interval_ms` `0..1000` only with `mode=keystrokes`. Clients without per-character
  typing must reject `mode=keystrokes` with `unsupported_action` rather than silently
  treating it as literal insertion.
- **key:** canonical lowercase chord syntax with modifiers ordered `ctrl`, `alt`,
  `shift`, `meta` followed by at most one main key; lone modifier permitted. Optional
  `hold_ms` `0..30000` (0 = tap; >0 = hold then release). Aliases (`return`→`enter`,
  `escape`→`esc`, etc.) normalize only with `allow_legacy_aliases: true`.
- **wait:** exactly one of `duration_ms` (integer `0..30000`) or `until_monotonic`
  (finite seconds `0..10^9`). Clients without a monotonic clock aligned with the
  model-visible monotonic time must reject `until_monotonic` with `unsupported_action`
  rather than guessing wall-clock time.
- **annotate:** validate `shape` and shape-specific required fields, points/geometry,
  style fields and optional `ttl_ms` in `[500,60000]`; convert coordinates with §4.2.
  Unknown shapes/styles, invalid colors/fonts/sizes, or geometry outside the frame are
  `invalid_action`.
- **ink:** validate `tool` and tool-specific fields (`points`, `op`, `x`,`y`, `text`,
  colors, width/size/speed); convert `points`/`x`/`y` with §4.2. `selection` accepts
  `op` `select|copy|cut|paste`: `select` requires a 3–512 point closed polygon
  (`points`), `copy`/`cut` take no geometry, and `paste` accepts optional `x`,`y`.
  `bg` accepts `op` `on|off|move|down|up|lift` (`lift` takes no arguments). Ink is
  overlay-only; clients without an overlay/ink backend must reject `ink` with
  `unsupported_action` rather than silently dropping it.
- **low-level ink family (`ink_move`, `ink_down`, `ink_up`, `stroke`, `hold`, `append`,
  `fill`):** stateful streaming ink over the client's active ink session. Validate
  `ink_move` (`x`,`y`; optional integer `speed` 1..10000); `ink_down` (`x`,`y`;
  optional low-level `tool` ∈ `pen|pen2..pen7|eraser|selection|bg`, `color`,`width`,
  integer `speed`, `id`,`canvas_id`; tool-specific restrictions: eraser no color,
  selection no color/width/speed, bg no speed); `ink_up` (optional `x`,`y` both/neither,
  integer `speed` only with `x`,`y`; idempotent when idle); `stroke` (optional `tool`
  among 11 ink tools plus `color`,`width`,`size`,`speed`,`id`,`canvas_id`, at least one
  present); `hold` (integer `duration_ms` 1..30000; optional `x`,`y` both/neither;
  `speed` only with `x`,`y`); `append` (`points` 1–512 norm1000 points; optional
  integer `speed`); `fill` (optional `color`,`id`,`canvas_id`). Clients MUST enforce
  state rules: at most one low-level tool down; `append` requires a down tool; no silent
  implicit lift; `release`/`stop`/interruption/takeover lift safely and preserve ink per
  overlay policy; low-level ink state persists across consecutive actions in an MTP
  chunk and across re-observations while the session remains valid; invalid transitions
  reject with `invalid_action`/`unsupported_action` and discard remaining chunk actions.
  Clients without low-level ink support reject these types with `unsupported_action`;
  they MUST NOT silently emulate them by dropping segments.
- **canvas / canvas_list / clear:** `canvas.op` ∈ `create|select|clear|close`; `id`
  pattern `^[A-Za-z0-9_-]{1,64}$` (required except `create`); optional `title` only for
  `create`; client enforces its canvas limit (32) and fails `invalid_action` when
  exceeded. `canvas_list` and `clear` take no arguments. `clear` clears model-created
  overlays only. Annotations/ink are rendered in client-owned floating overlay/canvas
  windows above applications, never inside target-app views or content; users may
  dismiss/erase overlays locally; overlay pixels are not guaranteed to be in the model
  frame or remote-mode video stream.
- **confirm / confirm_cancel / review / inspect:** model requests, not authorization.
  `confirm` requires `x`,`y` and positive `duration_ms` `1..60000`; optional `label`.
  `review` accepts optional `x`,`y` (both/neither) and optional `duration_ms` `1..60000`.
  `confirm_cancel` and `inspect` take no arguments. The client may approve, deny, defer
  or time out; these actions never bypass safety or approval rules.
- **stop / hangup:** terminal requests with no arguments. The client may obey or reject
  per session policy; they never imply success verification.
- **task_activate / task_dismiss / task_finish:** positive integer `task_id`; optional
  `text` ≤500 only for `task_finish`. Clients without a task queue reject with
  `unsupported_action`.
- **open_app / ask / done / noop:** as v1.
- **confidence:** single finite `[0,100]` per response; advisory only.

### 4.4 Confidence calibration by output length (client policy)

The wire protocol still carries exactly **one** response-level scalar `confidence`
in `[0, 100]` per inference (`action` or `actions`); the value estimates the **joint**
probability that the complete response succeeds. Calibration is still independent per
output length `n_actions = len(actions)` (1..`max_actions`, default 3), but L1→L2
routing compares **equivalent per-step quality**, never one raw joint threshold across
lengths:

- Under the default `raw_semantics: "joint"` (protocol v2), the scalar is already a
  whole-response probability and MUST NOT be raised to `n` again in a fallback. For
  `n` actions the routing target is `target_joint(n) = target_per_step ** n`
  (default `target_per_step = 0.90`), equivalently comparing the geometric-mean
  `calibrated_per_step(raw, n) = calibrated_joint(raw, n) ** (1 / n)` against
  `target_per_step`. For example, 95% per-step success is 0.95 joint for 1 action and
  `0.95^3 = 0.857375` joint for 3 actions; both stay on L1 at `target_per_step = 0.90`
  (and at `0.95`). A legacy `raw_semantics: "per_step"` table is converted once via
  `(raw/100) ** n` and is not the default.
- Fit a reliability table per length (isotonic/PAVA over held-out closed-loop success
  labels). If a length has no table, apply the length-1 table on the joint-probability
  scale, or use `raw/100` directly when no table exists (joint semantics) — no extra
  nth power. Legacy `per_step` semantics imply joint input `(raw/100) ** n` once.
- Raw thresholds for equal per-step quality at `target_per_step = 0.90`: **90 / 81 /
  72.9** for lengths 1/2/3 under joint semantics (because 0.90**3 = 0.729), or
  **90 / 90 / 90** under explicit per-step raw semantics. The earlier 90 / 94.87 /
  96.55 joint-target-on-per-step conversion is obsolete and must not be used.
- A client MAY supply explicit per-length **joint** targets via `target_by_length`
  (`{n_actions: target_joint_success}`); lengths absent from that mapping fall back to
  `target_per_step ** n`. Thresholds are computed from held-out calibration data; the
  blind test never contributes to fitting.
- Confidence remains advisory; calibration never bypasses validation, safety, or
  permission checks. Reference implementation: `openskydive/confidence.py`
  (`LengthCalibrator`, `decide_route`), serialized per-length tables to JSON and
  loaded by `AgentEngine` via `confidence_calibration_path` (or
  `OPENSKYDIVE_CONFIDENCE_CALIBRATION_PATH`), which emits `confidence_decision`
  events with route (L1/L2) and calibration metadata.

### 4.5 Legacy aliases and profiles

- Archived profiles describe older data only. Upgrade both peers together.
- Follow the [drawing contract](model-output-v2.md#211-annotate-shapes-11) for native ellipses.
  Convert both corners before rotation. Leave angles unchanged under coordinate conversion.
- Legacy pixel JSON and compact profiles remain explicit `coord_space: "pixel"`
  compatibility profiles.
- Type aliases (`left_click`→`click`, `hotkey`→`key`, `box`→`rect`, `pen1`→`pen`, etc.)
  are accepted only with `allow_legacy_aliases: true`; canonical output always uses v3
  names.

## 5. Error model

A failed validation produces a structured error and **no action is executed**. Partial
actions, combined canonical+unvalidated fields, and best-effort guesses are forbidden.

| Code | Meaning |
|---|---|
| `unsupported_profile` | No common protocol/format/coord_space/action-type profile. |
| `ambiguous_coord_space` | Coordinate space cannot be determined or a response contradicts the negotiated profile. |
| `frame_mismatch` | Pixel-space response has missing/stale/wrong frame dimensions. |
| `malformed_output` | Format parse failure, both/neither `action`/`actions`, unknown envelope/action field, malformed sequence, or length mismatch. |
| `too_many_actions` | `actions` length exceeds negotiated `max_actions` or `8` absolute limit. |
| `invalid_confidence` | Confidence missing when required, wrong type, non-finite, out of `[0,100]`, or a per-action `confidences` array is supplied. |
| `unsupported_action` | Action type not declared/supported, or a declared type uses an optional field/tool/op the client cannot realize. |
| `invalid_action` | Missing/invalid field, bad key chord, invalid scroll/wait/annotate/ink/canvas/task/confirm/review values, unknown fields. |
| `coordinate_out_of_range` | Coordinate lies outside the declared space/frame or is non-finite/non-integer. |

After an error, the client may request a fresh observation with a format reminder, but
it must not execute any partial output. Invalid actions or invalid members of an action
sequence never authorize retries with stale frames.

## 6. Reference test vectors

| Profile | Model emits | Canonical `norm1000` / result |
|---|---|---|
| `norm1000` | `{"type":"click","x":322,"y":634}` | `(322, 634)` |
| `unit_float` | `{"type":"click","x":0.25,"y":0.5}` | `(250, 500)`; on 1920×1080 → `(480, 540)` |
| `pixel` 1280×720 | `{"type":"click","x":412,"y":456}` | `(322, 634)` |
| `unit_float` | `{"type":"click","x":1.2,"y":0.5}` | reject `coordinate_out_of_range` unless explicit clamp |
| `pixel` 1280×720 | `{"type":"move","dx":+64,"dy":-36,"speed":1200}` | `dx=50, dy=-25, speed=1200` |
| `norm1000` | `{"type":"scroll","dy":120,"dx":-40}` | pixel scroll preserved (logical screen px) |
| `norm1000` | `{"type":"scroll","amount":4,"dy":120}` | reject `invalid_action` (mixed modes) |
| `norm1000` | `{"type":"wait","duration_ms":500,"until_monotonic":12.5}` | reject `invalid_action` (both modes) |
| `norm1000` | `{"type":"click","x":500,"y":500,"button":"middle","click_count":2}` | canonical click with button/count |
| `norm1000` | `{"type":"ink","tool":"pen3","points":[[100,200]],"speed":500}` | canonical ink |
| `norm1000` | `{"actions":[{"type":"ink_down","x":100,"y":200,"tool":"pen3","color":"red"},{"type":"append","points":[[200,300],[300,400]]},{"type":"ink_up"}]}` | low-level ink sequence accepted (state enforced by client); fits 3-action MTP |
| `norm1000` | `{"type":"ink_down","x":100,"y":200,"tool":"selection","color":"red"}` | reject `invalid_action` (selection down has no color/width/speed) |
| `norm1000` | `{"type":"stroke"}` / `{"type":"append","points":[]}` | reject `invalid_action` |
| `norm1000` | `{"type":"ink","tool":"eraser","color":"red","points":[[100,200]]}` | reject `invalid_action` (color invalid for eraser) |
| `norm1000` | `{"actions":[...3 actions...],"confidence":82.4}`, `max_actions=3` | accepted; single response confidence `82.4` |
| `norm1000` | `{"actions":[...4 actions...]}`, `max_actions=3` | reject `too_many_actions` |
| `norm1000` | `{"actions":[{...}],"confidences":[86.0]}` | reject `invalid_confidence` |

Reference helpers in OpenSkydive:
`openskydive.protocol.actions_v3` (`validate_v3_action`, `action_pixel_to_v3`,
`action_v3_to_pixel`, `pixel_delta_to_norm1000`, `norm1000_delta_to_pixel`),
`openskydive.action_codec_v2` (2,052-token inventory), and
`openskydive.compact_v2` (compact v2 parser/encoder).

## 7. Security boundary

- Canonicalization is not authorization. The client applies scope, permission, risk,
  confirmation, target, and stale-observation checks only after canonicalization and
  before dispatch.
- Model `confidence`, `thought`, `message`, annotations and ink never override safety
  rules. `confirm`, `confirm_cancel`, `review`, `inspect`, `stop`, `hangup`, `canvas`,
  `canvas_list` and `task_*` are model requests only.
- Held-input actions (`mouse_down`, `key_down`, `mouse_up`, `key_up`, `release`) must be
  cleaned up on user takeover, interruption, error, or session end; `release` is always
  safe to accept.
- `clear` only removes model-created overlays and never alters application content.
- In `vision_only` mode, control trees, DOM, files, and simulator data remain outside the
  decision path; model output cannot expand permissions.
- Send/delete/pay/other high-risk actions retain independent confirmation rules regardless
  of protocol compliance.

## 8. Versioning

- `openskydive.client_compat.v2.1` is fixed. Unknown protocol major versions fail closed.
- Adding optional envelope fields is backward compatible; changing coordinate conversion
  formulas, canonical action names, validation semantics, or error codes requires a new
  protocol version and coordinated updates to both protocol documents and client tests.
- New model adapters should prefer canonical `norm1000`; legacy spaces remain supported
  only through explicit profiles and policies. All active profiles require the current identifiers.
