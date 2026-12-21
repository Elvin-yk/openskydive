# Client Compatibility Protocol v1

- Protocol identifier: `openskydive.client_compat.v1`
- Status: fixed, normative (frozen; superseded for new work by [Client Compatibility Protocol v2](client-compat-v2.md))
- Canonical output contract: `openskydive.actions.v2` (norm1000 integers `0..1000`)
- Paired model protocol: [Model Output Protocol v1](model-output-v1.md)

## 1. Scope

This protocol defines how an OpenSkydive client, gateway, or adapter **accepts model
output that is not in the canonical wire encoding** and normalizes it safely into the
canonical `openskydive.actions.v2` action set. Models may emit different formats and
coordinate spaces (for example `unit_float` 0..1, pixels relative
to the model frame, or a coarse `grid100` cell). The client negotiates one model output
profile, converts coordinates deterministically, validates every field, and never guesses
an unstated coordinate space.

Model output is untrusted. All permission, scope, safety, target checks, and execution
scaling run on the client after canonicalization. The client is the only component that
authorises input.

## 2. Capability negotiation

### 2.1 Model profile

The model service (or adapter configuration) supplies:

```json
{
  "protocol": "openskydive.model_output.v1",
  "format": "json",
  "coord_space": "unit_float",
  "frame": {"width": 1280, "height": 720},
  "supported_action_types": ["click", "double_click", "right_click", "type", "key", "done"],
  "confidence": true,
  "max_actions": 3,
  "strict": true
}
```

Required fields: `protocol`, `format`, `coord_space`, `supported_action_types`.
`frame` is required when `coord_space` is `pixel`. `max_actions` is `1..8`, default
**3**; `max_actions >= 3` is required for first-party OpenSkydive MTP / M action P
3-action sequence support, while `1..2` are third-party/legacy compatibility values.
`confidence: true` declares optional confidence metadata support. Supported formats are `json`,
`compact`, and `action_tokens`. Supported coordinate spaces are defined in
[Model Output Protocol §3](model-output-v1.md#3-coordinate-spaces-model-output-profiles):
`norm1000`, `unit_float`, `pixel`, and opt-in `grid100`.

### 2.2 Client capabilities

The client advertises:

```json
{
  "protocol": "openskydive.client_compat.v1",
  "accepted_formats": ["json", "compact", "action_tokens"],
  "accepted_coord_spaces": ["norm1000", "unit_float", "pixel"],
  "supported_action_types": [
    "open_app", "click", "double_click", "right_click", "move", "drag",
    "scroll", "type", "key", "wait", "annotate", "ask", "done", "noop"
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

- The client MUST support canonical `norm1000` and all 14 canonical action types.
- `unit_float` and `pixel` are standard compatibility spaces and SHOULD
  be supported by standard clients.
- `grid100` is MUST-reject by default; clients accept it only with `allow_grid100: true`
  and must surface the precision warning.
- `max_actions` is `1..8`, with default **3**. The client accepts a multi-action response
  only when both the negotiated model profile and client capability declare
  `max_actions >= len(actions)`. **The OpenSkydive client and every first-party
  OpenSkydive model MUST support MTP, MUST declare/negotiate `max_actions >= 3` (default
  3), and MUST train/evaluate a 3-action prediction window; `max_actions < 3` is legacy
  or third-party compatibility only.**
- `accept_confidence` defaults to `true`; confidence is validated and passed through as
  advisory metadata. A client that does not consume it still validates types/ranges and
  ignores its value.
- `closed_loop_reobserve` defaults to `true`: after dispatching one action from a
  multi-action proposal, the client must obtain a fresh observation and revalidate the
  next action before dispatch. Open-loop chunk execution is allowed only when the session
  explicitly negotiates `closed_loop_reobserve: false` (for example a deterministic
  short-sequence verifier).
- `clamp_policy` is `reject` by default. `clamp` is an explicit opt-in repair policy.
- `allow_legacy_aliases` is `false` by default; see §4.4.

### 2.3 Negotiation algorithm

1. Verify both protocol identifiers are supported. Fail closed with
   `unsupported_profile` on unknown major versions.
2. Select exactly one `format` and one `coord_space` present in both the model profile and
   the client capabilities. If there is no intersection, fail with `unsupported_profile`.
   If multiple profiles are offered, the session/configuration MUST select one explicitly;
   never choose by inspecting sample values.
3. Verify `coord_space == "pixel"` includes valid `frame` dimensions matching the actual
   model input frame for every turn. Otherwise fail with `frame_mismatch`.
4. Intersect `supported_action_types`; the negotiated set is the model's declared set, and
   the client validates every emitted action against both the model declaration and the
   client-supported set.
5. Negotiate `max_actions = min(model.max_actions, client.max_actions)` (both default
   `3`; protocol range `1..8`; first-party OpenSkydive profiles default/require `3`).
   MTP / M action P sequences are accepted only up to this negotiated number.
   Negotiate `accept_confidence` as the conjunction of model `confidence: true` and client
   `accept_confidence: true`; if false, any confidence field is rejected as malformed.
6. Record the negotiated profile (protocol version, format, coord_space, frame,
   action types, max_actions, confidence acceptance, strict/clamp policy, re-observe
   policy) in session metadata. A later message that echos a different
   `coord_space`/`schema` is rejected with `ambiguous_coord_space`.
7. If a model's output is not deterministic in its coordinate space (for example it emits
   pixel coordinates on some screenshots and 0..1000 coordinates on others), it is
   **non-conforming**. The client rejects it rather than guessing; the model must be
   retrained, re-prompted with constrained decoding, or wrapped by a model-specific
   adapter that exposes one deterministic profile.

## 3. Frame and screen contract

The client sends the model a frame whose dimensions are `frame.width × frame.height`. The
logical desktop dimensions are `screen.width × screen.height`.

- `vision.v1` scaling is uniform: the frame aspect ratio must match the logical screen
  within 1%. The client records both sizes with the turn.
- For `coord_space: "pixel"`, model coordinates are relative to **the exact frame sent to
  the model**. Convert using `frame.width/height`, never `screen.width/height` unless the
  frame and screen are identical. Using native screen extents for a downscaled frame
  compresses the action into the wrong region.
- For normalised spaces (`norm1000`, `unit_float`, `grid100`), canonical
  `norm1000` is resolution-independent. At execution time the client converts canonical
  norm1000 to native screen pixels using `screen.width/height`.
- If the client cannot verify the frame associated with a model response (stale or
  missing frame metadata), it rejects the action with `frame_mismatch`.

## 4. Validation and canonicalisation

### 4.1 Pipeline

For every model response:

1. Parse using the negotiated `format`; reject malformed output (`malformed_output`).
2. Validate the envelope: optional `thought` and `message` (strings); exactly one of
   `action` (single) or `actions` (non-empty ordered array, length `1..max_actions`).
   Supplying both/neither, too many actions, or a `confidences` array is
   `malformed_output` / `too_many_actions` / `invalid_confidence`. Optional
   `schema`/`coord_space` echoes must match the negotiated profile.
3. Validate `confidence` when negotiated: one optional response-level finite number in
   `0..100`, valid with either `action` or `actions` and representing the whole
   response/chunk. Per-action/per-token confidence arrays (`confidences`) are invalid.
   Confidence is advisory; it never bypasses validation or safety checks.
4. For every action in the response, validate its `type` against the negotiated and
   client-supported set (`unsupported_action`), validate every coordinate against the
   profile's numeric type and range, and convert to canonical `norm1000` using §4.2.
   Reject non-finite values, booleans, wrong types, or out-of-range values
   (`coordinate_out_of_range` / `invalid_action`) unless `clamp_policy: "clamp"` was
   negotiated; clamping repairs must be logged.
5. Validate all non-coordinate fields for every action (labels, text lengths, key chords,
   scroll range, wait duration, annotate shape rules, etc.) using the canonical
   `actions.v2` validator.
6. Validate the complete response before dispatch. If any action in a sequence is
   invalid, reject the entire response and execute nothing. Emit canonical
   `openskydive.actions.v2` action(s) (norm1000 integers `0..1000`) plus canonicalisation
   metadata. Only canonical actions may enter safety checks and execution; the single
   response-level confidence scalar is passed through as advisory metadata.
7. Execution policy for sequences: with `closed_loop_reobserve: true` (default), the
   client dispatches at most the next validated action, obtains a fresh observation, and
   revalidates the next predicted action against it; if the observation changes
   incompatibly, execution fails, or a safety check rejects, the remaining predicted
   actions are discarded. Open-loop prefix execution is permitted only when explicitly
   negotiated with `closed_loop_reobserve: false` and a verifier for each prefix step;
   every dispatched action still passes independent client validation and safety checks.

### 4.2 Coordinate conversion table

Per axis, with canonical output in `0..1000`. `round` is nearest-integer, ties to even
(Python `round`).

| Model `coord_space` | Accepted model value | Canonical `norm1000` | Notes |
|---|---|---|---|
| `norm1000` | strict integer `0..1000` | `n = v` | Identity; endpoints `0` and `1000`. |
| `unit_float` | finite number `0.0..1.0` | `n = round(v * 1000)` | `0.0 → 0`, `1.0 → 1000`; no 0-100 percent values unless declared as a different profile. |
| `pixel` | finite number, `0 ≤ x ≤ frame.width-1`, `0 ≤ y ≤ frame.height-1` | `n = round(v * 1000 / (extent - 1))` | `extent` is `frame.width` for x and `frame.height` for y. Requires negotiated `frame`. |
| `grid100` | strict integer `0..99` cell index | `n = round((v + 0.5) * 1000 / 100)` | Maps cell center, not edge. Opt-in only; coarse precision warning. |

Rules:

- Integer spaces reject floats (`500.0` is not a strict integer) unless a model-specific
  adapter explicitly converts it; canonical `norm1000` output is always strict integers.
- `pixel` values equal to `frame.width` or `frame.height` are out of range (the last valid
  pixel is `extent - 1`). Off-by-one values are rejected by default; `clamp_policy:
  "clamp"` maps them to the endpoint and logs a repair.
- `unit_float` values such as `1.2`, `-0.1`, `NaN`, or `Infinity` are rejected by default;
  clamping is allowed only under the explicit repair policy.
- All coordinates of one action (including both drag endpoints, drag path points, scroll
  optional position, annotate corners) use the same declared space and are converted with
  the same axis extents.
- The canonical action is then denormalised to native screen pixels at execution with
  `round(n * (screen_extent - 1) / 1000)`, clamped to `[0, screen_extent - 1]` by the
  client's safety/execution layer.

### 4.3 Action-specific rules

- **click / double_click / right_click / move:** `x`, `y` converted; optional `label`
  preserved as a string (max 200 chars); missing label allowed by the canonical schema,
  but a client/model profile may require descriptive labels for training/eval.
- **drag:** convert `x`,`y`,`to_x`,`to_y` and every `path` point; `path` length 2..64.
- **scroll:** `amount` is a signed integer `[-50, 50]` and non-zero. `axis` is optional
  `"vertical"` (default; positive = down, negative = up) or `"horizontal"` (positive =
  right, negative = left). `fingers` is optional integer `1..5` (default `2`); clients
  without a matching touch/multi-finger gesture backend MUST fail closed with
  `unsupported_action` for finger counts they cannot realize rather than silently
  mapping them to a different gesture. Optional `x`,`y` must both be present or both
  absent and are converted like pointer coordinates.
- **type / open_app / ask / done / noop:** text/string fields are not coordinate
  converted. Enforce canonical length rules (`type` ≤ 16,384; `open_app` ≤ 500;
  `annotate` text ≤ 500; `ask` non-empty).
- **key:** canonicalise to lowercase chord syntax with modifiers ordered
  `ctrl`, `alt`, `shift`, `meta` followed by at most one main key. Unknown keys and
  malformed chords fail with `invalid_action`. Common aliases (`return`→`enter`,
  `escape`→`esc`, arrow name variants, etc.) may be normalized only when
  `allow_legacy_aliases` is enabled; canonical output is always the canonical chord.
- **annotate:** validate shape-specific required fields and coordinate conversion;
  `ttl_ms` in `[500, 60000]`.
- **confidence:** optional single finite number `[0, 100]` per model response/inference,
  valid with either `action` or `actions`, representing the confidence for the whole
  emitted sequence/chunk. It is passed through as advisory metadata; non-finite,
  out-of-range, wrong-type values, or a `confidences` array fail `invalid_confidence`.
  It never blocks or authorises execution on its own.

### 4.4 Legacy aliases and profiles

For backward compatibility with existing OpenSkydive providers and SFT data:

- `openskydive.action.v1` JSON objects with pixel coordinates are accepted under the
  explicit profile `{"format":"json","coord_space":"pixel"}`; they are **not** canonical
  model output and must not be mixed with norm1000 actions in the same profile.
- `compact` text with pixel coordinates (legacy OpenSkydive compact DSL) is accepted under
  `{"format":"compact","coord_space":"pixel"}`.
- Type aliases (`left_click`→`click`, `hotkey`→`key`, etc.) and non-canonical key aliases
  are accepted only with `allow_legacy_aliases: true`; normalization is deterministic and
  logged. New model profiles MUST emit canonical names and key chords.

## 5. Error model

A failed validation produces a structured error and **no action is executed**. Partial
actions, combined canonical+unvalidated fields, and best-effort guesses are forbidden.

| Code | Meaning |
|---|---|
| `unsupported_profile` | No common protocol/format/coord_space/action-type profile. |
| `ambiguous_coord_space` | Coordinate space cannot be determined or a response contradicts the negotiated profile. |
| `frame_mismatch` | Pixel-space response has missing/stale/wrong frame dimensions. |
| `malformed_output` | Format parse failure, both/neither `action`/`actions`, unsupported envelope field, malformed sequence, or length mismatch. |
| `too_many_actions` | `actions` length exceeds negotiated `max_actions` or `8` absolute limit. |
| `invalid_confidence` | Confidence missing when required, wrong type, non-finite, out of `[0,100]`, or a per-action `confidences` array is supplied. |
| `unsupported_action` | Action type not declared/unsupported. |
| `invalid_action` | Missing/invalid field, bad key chord, invalid scroll/wait/annotate values. |
| `coordinate_out_of_range` | Coordinate lies outside the declared space/frame or is non-finite/non-integer. |

Retry policy is owned by the client/agent loop, not by this adapter protocol: after an
error, the client may request a fresh observation with a format reminder, but it must not
execute any partial output. Invalid actions or invalid members of an action sequence never
authorize retries with stale frames.

## 6. Reference test vectors

`W,H` below are logical screen extents; frame dimensions are given where relevant.

| Profile | Model emits | Canonical `norm1000` | Notes |
|---|---|---|---|
| `norm1000` | `{"x":322,"y":634}` | `(322, 634)` | Identity. |
| `unit_float` | `{"x":0.25,"y":0.5}` | `(250, 500)` | `round(0.25*1000)=250`, `round(0.5*1000)=500`. On 1920×1080 execution → `(480, 540)`. |
| `norm1000` | `{"x":1000,"y":500}` | `(1000, 500)` | Right edge 1000 is valid canonical coordinate. |
| `pixel` on 1280×720 frame | `{"x":412,"y":456}` | `(322, 634)` | `round(412*1000/1279)=322`, `round(456*1000/719)=634`. |
| `grid100` | `{"x":0,"y":99}` | `(5, 995)` | Cell centers; opt-in only. |
| `norm1000` | `{"x":322,"y":634}` | `(322, 634)` | On 1920×1080 execution → `(618, 684)`. |
| `unit_float` | `{"x":1.2,"y":0.5}` | reject `coordinate_out_of_range` | Unless explicit `clamp_policy: "clamp"` → `(1000,500)` with repair log. |
| `pixel` on 1280×720 frame | `{"x":1280,"y":720}` | reject `coordinate_out_of_range` | Last valid pixel is 1279/719. |

MTP / M action P and confidence vectors:

| Input | Result |
|---|---|
| `{"actions":[{"type":"click","x":500,"y":500},{"type":"key","keys":"enter"}],"confidence":82.4}` with `max_actions>=3`, `coord_space=norm1000` | Two canonical actions preserved; single response-level confidence `82.4` passed through advisory. |
| `{"action":{...},"actions":[{...}]}` | reject `malformed_output` (exactly one form allowed). |
| `{"actions":[...3 actions...]}` with `max_actions=3` | canonical sequence accepted; first-party target window. |
| `{"actions":[...4 actions...]}` with `max_actions=3` | reject `too_many_actions`. |
| `{"actions":[{...},{...}],"confidences":[86.0,71.5]}` | reject `invalid_confidence` (per-action array not allowed). |
| `{"confidence":101,"action":{...}}` | reject `invalid_confidence` (outside `0..100`). |

Reference conversion helpers in OpenSkydive:
`openskydive.protocol.actions_v2.pixel_to_norm1000`, `norm1000_to_pixel`,
`validate_norm1000_action`, `action_pixel_to_norm1000`, `action_norm1000_to_pixel`.

## 7. Security boundary

- Canonicalization is not authorization. The client applies scope, permission, risk,
  confirmation, target, and stale-observation checks only after canonicalization and
  before dispatch.
- Model `confidence`, `thought`, `message`, and annotations never override safety rules.
- In `vision_only` mode, control trees, DOM, files, and simulator data remain outside the
  decision path; model output cannot expand permissions.
- Send/delete/pay/other high-risk actions retain independent confirmation rules regardless
  of protocol compliance.

## 8. Versioning

- `openskydive.client_compat.v1` is fixed. Unknown protocol major versions fail closed.
- Adding optional envelope fields is backward compatible; changing coordinate conversion
  formulas, canonical action names, validation semantics, or error codes requires a new
  protocol version and coordinated updates to both protocol documents and client tests.
- New model adapters should prefer canonical `norm1000`; legacy spaces remain supported
  only through the explicit profiles and policies defined here.
