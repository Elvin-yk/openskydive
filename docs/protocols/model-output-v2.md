# Model Output Protocol v2.1

- Protocol identifier: `openskydive.model_output.v2.1`
- Status: fixed, normative (current)
- Canonical action wire schema: `openskydive.actions.v3.1`
- Companion protocol: [Client Compatibility Protocol v2.1](client-compat-v2.md)
- Supersedes for new work: [Model Output Protocol v1](model-output-v1.md) (archived)

## 1. Scope

This protocol defines what a computer-use model emits under the v2 capability set,
separating the **semantic action** from its **coordinate encoding**. It is a strict
superset of `openskydive.model_output.v1`: the 14 v1 action types, coordinate
conversion formulas, MTP/action-sequence rules, and single-response confidence
scalar are unchanged; v2 adds the remaining action surface needed to express the
full real-time desktop-control command set (pointer buttons and speed, held input
and release, monotonic waits, confirmation/review/inspection handshakes, extended
overlay drawing and ink tools, canvases, session control, and task-queue control).

A model declares one *output profile* (format + coordinate space + supported
action types) out of band; its responses use exactly that profile and never mix
coordinate spaces between samples. The client converts the model output into
`openskydive.actions.v3.1` using the companion compatibility protocol.

The model proposes actions only. It never authorises execution, changes
permissions, approves its own `confirm`/`review` request, or bypasses client safety
checks.

## 2. Canonical semantic action schema

Canonical action object: `openskydive.actions.v3.1`. Type names, required fields,
constraints and ranges are fixed as follows. Unknown fields are invalid.

### 2.1 Action types (40)

| Type | Required fields | Optional fields | Meaning / constraints |
|---|---|---|---|
| `open_app` | `text` | — | Open a named application, folder, or URL. Non-empty, ≤500 chars. |
| `click` | `x`, `y` | `label`, `button`, `click_count` | Single click at `(x, y)`. `button` is `left` (default), `right`, or `middle`. `click_count` is an integer `1..3` (default `1`). |
| `double_click` | `x`, `y` | `label` | Double left click; equivalent to `click` with `click_count=2`. |
| `right_click` | `x`, `y` | `label` | Right click; equivalent to `click` with `button=right`. |
| `middle_click` | `x`, `y` | `label` | Middle click; equivalent to `click` with `button=middle`. |
| `move` | `x`, `y` **or** `dx`, `dy` | `speed` | Absolute move (`x`,`y`, norm1000) **or** relative move (`dx`,`dy`, signed integer norm1000 deltas in `[-1000,1000]`, not both zero; not both modes together). `speed` is a finite rate in `[1, 100000]` logical screen points per second; omitted = client cursor-speed preset. |
| `drag` | `x`, `y`, `to_x`, `to_y` | `path`, `label`, `button`, `speed` | Press at `(x,y)`, move through optional `path` (2–64 norm1000 points), release at `(to_x,to_y)`. `button` defaults `left`. `speed` as for `move`. |
| `mouse_down` | — | `x`, `y`, `button` | Press and hold a mouse button. `x`,`y` both present or both absent (move pointer to point then press). `button` defaults `left`. |
| `mouse_up` | — | `button` | Release a held mouse button (default `left`). |
| `release` | — | — | Release all held keys, modifiers and mouse buttons. No arguments. |
| `scroll` | `amount` **or** `dx`/`dy` | `axis`, `fingers`, `x`, `y` | **Notch mode:** signed integer `amount` in `[-50,50]`, non-zero; optional `axis` `vertical` (default, positive = down) or `horizontal` (positive = right); optional `fingers` `1..5` (default 2). **Pixel mode:** signed integer `dx`/`dy` in `[-100000,100000]` screen pixels (positive `dx` = right, positive `dy` = down), at least one non-zero; `axis`/`fingers` are invalid in pixel mode. Modes are exclusive. Optional `x`,`y` anchor must appear together. |
| `type` | `text` | `mode`, `interval_ms` | Type literal text (Unicode, newlines preserved), ≤16,384 chars. `mode` is `literal` (default; equivalent to text insertion) or `keystrokes` (per-character typing). `interval_ms` in `[0,1000]` is valid only with `mode=keystrokes`. |
| `key` | `keys` | `hold_ms` | Press a key or chord in canonical chord syntax (lowercase, modifiers ordered `ctrl`, `alt`, `shift`, `meta`, at most one main key, joined with `+`; a lone modifier is permitted). `hold_ms` in `[0,30000]`; 0/omitted = tap, >0 = hold then release. |
| `key_down` | `keys` | — | Press and hold a canonical key or chord until released. |
| `key_up` | — | `keys` | Release the specified canonical key/chord; omit `keys` to release all held keys (mouse buttons unaffected; use `release` for all input holds). |
| `wait` | `duration_ms` **or** `until_monotonic` | — | Exactly one. `duration_ms` integer in `[0,30000]` = relative sleep. `until_monotonic` finite number in `[0,10^9]` seconds = wait until the model-visible monotonic timestamp (the clock supplied in the model's context). |
| `annotate` | `shape` + shape fields | style fields | Overlay annotation. See §2.1.1. |
| `ink` | `tool` + tool fields | tool fields | Freehand ink/overlay tool action. See §2.1.2. |
| `ink_move` | `x`, `y` | `speed` | Low-level ink pointer move to `(x,y)`. Extends the active stroke/marker/selection when a low-level ink tool is down; otherwise positions the tool anchor. `speed` integer `1..10000`. |
| `ink_down` | `x`, `y` | `tool`, `color`, `width`, `speed`, `id`, `canvas_id` | Low-level ink press at `(x,y)`: starts a stroke/marker/selection gesture. `tool` ∈ `pen|pen2..pen7|eraser|selection|bg` (defaults to active tool, then `pen`). `color`/`width`/`speed` restrictions depend on tool (eraser: no color; selection: no color/width/speed; bg: no speed). `speed` integer `1..10000`. |
| `ink_up` | — | `x`, `y`, `speed` | Low-level ink lift. Optional `x`,`y` (both) add a final segment point before lifting. `speed` integer `1..10000` (only with `x`,`y`). Idempotent when no tool is down. |
| `stroke` | — | `tool`, `color`, `width`, `size`, `speed`, `id`, `canvas_id` | Configure the active ink tool/stroke style without drawing; at least one field required. `tool` ∈ the 11 ink tools; `width`/`size`/`speed` constraints as for `ink`. |
| `hold` | `duration_ms` | `x`, `y`, `speed` | Hold the active ink tool/anchor for `duration_ms` in `[1,30000]`; optional `x`,`y` (both) move/extend to the point first; `speed` integer `1..10000` only with `x`,`y`. Does not lift. |
| `append` | `points` | `speed` | Append 1–512 norm1000 points to the active ink stroke/selection gesture without lifting (batch of `ink_move` steps). Requires an active tool down. `speed` integer `1..10000`. |
| `fill` | — | `color`, `id`, `canvas_id` | Fill the active closed selection/path (or the drawing addressed by `id`) with `color` (default active ink color); overlay-only. |
| `canvas` | `op` | `id`, `title` | Manage overlay canvases (client max 32). `op` is `create`, `select`, `clear`, or `close`. `id` matches `^[A-Za-z0-9_-]{1,64}$`; required for `select`/`clear`/`close`, optional for `create` (client may assign). `title` (≤200 chars, non-empty) is valid only with `create`. |
| `canvas_list` | — | — | Request the list of available canvases; no arguments. |
| `clear` | — | — | Clear model-created annotations/ink overlays; no arguments. Never alters application content. |
| `inspect` | — | — | Request a fresh inspection/observation; no arguments. |
| `review` | — | `x`, `y`, `duration_ms` | Request a client safety review. `x`,`y` both present or both absent. `duration_ms` integer in `[1,60000]`. The client decides whether/how to review. |
| `confirm` | `x`, `y`, `duration_ms` | `label` | Request a confirmation handshake at target `(x,y)` for `duration_ms` in `[1,60000]` (positive). The request never approves itself; `label` ≤200 chars. |
| `confirm_cancel` | — | — | Cancel/dismiss a pending confirmation or review; no arguments. |
| `stop` | — | — | Request stopping the current task; terminal; no arguments. |
| `hangup` | — | — | Request ending the session/connection; terminal; no arguments. |
| `task_activate` | `task_id` | — | Activate queued task `task_id` (positive integer). |
| `task_dismiss` | `task_id` | — | Dismiss queued task `task_id`. |
| `task_finish` | `task_id` | `text` | Mark task `task_id` finished; optional summary `text` ≤500 chars. |
| `ask` | `text` | — | Ask the user a non-empty question; terminates the current step. |
| `done` | — | `text` | Report task completion; optional summary text. |
| `noop` | — | `text` | No operation; optional reason text. |

Terminal action types: `done`, `ask`, `stop`, `hangup`. Non-mutating overlay/control
types: `move`, `wait`, `annotate`, `ink`, `canvas`, `canvas_list`, `clear`, `inspect`,
`review`, `noop`. Every other type can change input, session, or task state and is
subject to the client's normal safety and confirmation rules.

#### 2.1.1 `annotate` shapes (11)

`shape` is one of `circle`, `ellipse`, `arrow`, `rect`, `highlight`, `text`, `line`, `arc`,
`polyline`, `label`, `platter`. `box` is a legacy input alias for `rect`; canonical
output is always `rect`.

| Shape | Required | Shape-specific optional | Notes |
|---|---|---|---|
| `ellipse` | `x`, `y`, `to_x`, `to_y` | `rotation_degrees` | Opposite corners in either order of the unrotated bounding box. Both extents must be nonzero. Rotate about the center clockwise in desktop pixels. The optional angle is finite in [-360, 360] degrees and defaults to 0. Radius, arc angles and point lists are invalid. |
| `circle` | `x`, `y` | `to_x`,`to_y` (both) **or** `radius` | `(x,y)` is the center. `radius` is integer `0..1000` in norm1000 x-units; cannot combine with `to_x`/`to_y`. |
| `rect` | `x`, `y` | `to_x`,`to_y` (both) | Opposite corners. |
| `highlight` | `x`, `y` | `to_x`,`to_y` (both) | Highlight box; opposite corners. |
| `arrow` | `x`, `y`, `to_x`, `to_y` | — | Arrow from `(x,y)` to `(to_x,to_y)`. |
| `line` | `x`, `y`, `to_x`, `to_y` | — | Straight line. |
| `arc` | `x`, `y`, `radius`, `start_degrees`, `end_degrees` | — | `radius` integer `1..1000`; angles finite degrees in `[-360,360]`. `to_x`/`to_y` invalid. |
| `polyline` | `points` | — | 2–64 norm1000 `[x,y]` points; `x`/`y`/`to_x`/`to_y` invalid. |
| `label` | `x`, `y`, `text` | — | Text label anchored at `(x,y)`; non-empty `text` ≤500. |
| `platter` | `x`, `y`, `to_x`, `to_y` | `tint`, `radius` | Tinted rounded platter behind/for labels; `radius` integer `0..1000`. |
| `text` | `text` | `x`, `y` (both) | Plain text overlay; non-empty `text` ≤500. |

Common optional fields accepted on `annotate` (validated when present): `text`
(≤500 chars), `style` ∈ `largetitle|title1|title2|title3|headline|body|callout|subheadline|footnote|caption1|caption2`,
`font` (non-empty string ≤120), `size` (logical points, `0 < size ≤ 400`), `color`,
`fill`, `stroke`, `tint` (color name or `#RRGGBB`/`#RRGGBBAA`), `width` (logical
points, `0 < width ≤ 1000`), `emphasized` (boolean), `id`/`canvas_id`
(`^[A-Za-z0-9_-]{1,64}$`), and `ttl_ms` integer in `[500,60000]`.

#### 2.1.2 `ink` tools (11)

`tool` is one of `pen`, `pen2`, `pen3`, `pen4`, `pen5`, `pen6`, `pen7`, `eraser`,
`selection`, `bg`, `text1` (`pen1` is a legacy input alias for `pen`).

| Tool | Required | Optional / rules |
|---|---|---|
| `pen`, `pen2`..`pen7` | `points` (1–512 norm1000 points) | `color`, `width` (`0<width≤1000`), `speed` integer `1..10000`, `id`, `canvas_id`. |
| `eraser` | `points` (1–512) | `width`, `speed` integer `1..10000`, `id`, `canvas_id`. `color` invalid. |
| `selection` | `op` ∈ `select|copy|cut|paste` | `select`: required `points` (3–512 norm1000 points, closed polygon; client closes at the first point); `copy`/`cut`: no geometry; `paste`: optional `x`,`y` (both) position. `id`, `canvas_id`. |
| `bg` | `op` ∈ `on|off|move|down|up|lift` | `on`: optional `color`; `off`/`up`/`lift`: no other fields (`lift` is the marker-lift form); `move`: required `x`,`y`, optional `speed`; `down`: optional `color`,`width`. `id`, `canvas_id`. |
| `text1` | `x`, `y`, `text` | Non-empty `text` ≤500; optional `color`, `size` (`0<size≤400`), `id`, `canvas_id`. |

All ink/annotation actions are overlay-only and never mutate application content;
`clear` removes model-created overlays.

For a complete pen stroke, emit the points the curve passes through.
One point draws a dot, two draw a segment and longer paths use smooth
interpolation through the supplied points. Consecutive duplicate points
may be coalesced for rendering. Repeat the first point to close a loop.
Use `annotate.polyline` for corners. Keep sampled down/move/up events
separate when exact event replay matters. The wire retains the source
points, with no control points or synthetic samples.

#### 2.1.3 Low-level stateful ink actions

The atomic `ink` action (tool + complete `points`/op) remains the canonical compact
form for whole strokes and tool operations. The seven **low-level ink actions**
(`ink_move`, `ink_down`, `ink_up`, `stroke`, `hold`, `append`, `fill`) expose the
Skydive-style stateful command stream for incremental/streamed ink, dot/pressure holds,
selection lassos and fills. They operate on a client-owned active ink session per
display/canvas:

1. Optional `stroke` configures active `tool`, `color`, `width`, `size`, `speed`,
   `id`, `canvas_id`.
2. Optional `ink_move` positions the anchor (e.g. before a `bg` marker down).
3. `ink_down` presses the active/tool-specified tool at `(x,y)`; while down,
   `ink_move` or `append` extend the stroke/selection/marker, and `hold` pauses or
   dwells at the current/anchor point.
4. `ink_up` lifts the tool (optionally moving to a final `x,y` first). For a
   `selection` gesture, lifting closes the polygon at its starting point and makes it
   the active selection for `ink selection op=copy|cut|paste`; for pen/eraser it commits
   the stroke; for `bg` it lifts the marker.
5. `fill` fills the active selection or closed path (or the drawing given by `id`);
   overlay-only.

State rules (client-enforced; violations fail closed):

- Only one low-level tool can be down at a time. `ink_down` while another low-level
  tool is down is invalid unless the client supports implicit lift, which it MUST NOT
  perform silently. `ink_move`, `append`, `hold` are valid while down; `append` requires
  an active down tool. `ink_up` and `release` always lift safely; `ink_up` when idle is
  an idempotent no-op. `release`/`stop`/interruption/takeover lift any low-level ink
  tool and preserve completed/partial ink according to the client overlay policy.
- `selection` tool sessions accept no `color`/`width`/`speed`; `eraser` accepts no
  `color`; `bg` down sets `color`/`width` but no `speed` (`ink_move`/`append` carry
  speed). `text1` is atomic only (use `ink`); it is not a low-level down/up tool.
- Low-level ink state is session-local and persists across consecutive actions of an
  MTP chunk (`ink_down` → `append`/`ink_move` → `ink_up` fits a 3-action window).
  With `closed_loop_reobserve: true` the client may re-observe between actions while
  keeping the ink session open; stale/incompatible frames, user takeover, safety stop,
  or a new `ink_down` reject/discard the remaining low-level actions and lift safely.
- Every low-level ink action is overlay-only and non-mutating with respect to
  application content; its coordinates use the negotiated coordinate space.

#### 2.1.4 Overlay rendering semantics

Annotations (`annotate`) and ink (`ink`) are rendered by the **client** in its own
floating overlay/canvas windows **above** application windows. They are not drawn
into a target application view (for example a Paint document), not injected into the
app's data model, and never modify application content; interaction with an app's own
canvas still requires `click`/`drag`/`key`/`type` actions.

- Overlays are per display and can be grouped into named canvases (`canvas_id`,
  `canvas` action); clients SHOULD support up to 32 canvases and fail closed or report
  a client-side error when the limit is exceeded.
- `id` identifies a drawing within its overlay/canvas. Clients SHOULD make annotations
  dismissible/erasable by the user (Skydive parity: plain left click dismisses an
  annotation) and MAY report clearing via observation/events; user dismissal never
  requires model permission.
- Overlay windows should be click-through for normal desktop input and must not block
  user takeover. Annotation/ink rendering never grants permission and never implies
  the target application changed.
- Whether the model's input frame includes the overlay is a client/profile policy
  (Skydive exposes `includeSkydiveUI` / "Let the model see Skydive's UI"). A model MUST
  NOT assume that overlay pixels are present in its frame; clients that hide the overlay
  should describe relevant labels/annotations through the ordinary observation channel.
- In remote-desktop/mirroring modes an overlay may be visible only in the user's remote
  window and absent from the model video stream (Skydive parity: ink appears only in the
  user's remote desktop window). `clear` removes model-created overlays on the active
  display/canvas scope; it never clears application content.

### 2.2 Coordinate fields

Coordinates are integers in the canonical space:

- `norm1000`: closed interval `0..1000` for both axes (1001 bins per axis).
- Pointer fields: `x`, `y`, `to_x`, `to_y`; `scroll` x/y; `annotate` x/y/to_x/to_y,
  `radius`, `points`; `ink` points/x/y; `ink_move`/`ink_down`/`ink_up`/`hold` x/y;
  `append` points; `confirm`/`review` x/y; `drag.path[i]`.
- Origin is the top-left of the declared model input frame; x increases right, y down.
- Relative `move` deltas `dx`,`dy` are signed integer norm1000 deltas in
  `[-1000,1000]`; they are not clamped to the frame and use the delta formulas in
  §3.2. `scroll` pixel deltas `dx`,`dy` are **logical screen pixels** (not norm1000)
  and are not rescaled by the frame/screen ratio.
- `move`/`drag` `speed` is in logical screen points per second (finite, `1..100000`);
  absent means the client's configured cursor-speed preset. Ink-family `speed`
  (`ink`, `ink_move`, `ink_down`, `ink_up`, `stroke`, `hold`, `append`) is an integer
  tool-speed unit in `1..10000` (Skydive `@1..@10000` parity).
- `radius` is an integer in `0..1000` norm1000 x-units; clients map it to screen
  pixels with the x-axis extent so circular shapes remain circular.
- `size` and `width` are logical screen points (positive finite; `size ≤ 400`,
  `width ≤ 1000`).
- `start_degrees`, `end_degrees` are finite degrees in `[-360,360]`, measured from
  the positive x-axis toward the positive y-axis (clockwise on screen).
- Out-of-range, non-integer or non-finite canonical values are rejected; the
  canonical wire contract never silently clamps.

### 2.3 Response envelope

A model response describes either **one action** or an ordered **action sequence**
(MTP / M action P: multiple consecutive actions proposed in one model inference):

```json
{
  "schema": "openskydive.model_output.v2.1",
  "thought": "Optional short reasoning, not executed.",
  "message": "Optional user-facing update.",
  "action": {"type": "click", "x": 322, "y": 634, "label": "Save"},
  "confidence": 87.3
}
```

Multi-action (MTP / M action P, 3-action window) form:

```json
{
  "schema": "openskydive.model_output.v2.1",
  "thought": "Optional short reasoning.",
  "actions": [
    {"type": "click", "x": 1259, "y": 45, "label": "Profile"},
    {"type": "move", "x": 1125, "y": 414, "speed": 1200},
    {"type": "key", "keys": "enter"}
  ],
  "confidence": 82.4
}
```

- Exactly one of `action` (single action) or `actions` (non-empty ordered sequence) is
  required. Supplying both or neither is malformed.
- `actions` has length `1..max_actions`. `max_actions` is declared in the model profile
  (default **3**; protocol range `1..8`). The client and model negotiate the effective
  maximum. The first-party OpenSkydive default and required window is 3 actions;
  sequences shorter than 3 are allowed only for terminal/short tasks.
- Every action in `actions` uses the same canonical action schema, coordinate space,
  frame, and rules as a single action. Sequences are consecutive proposals from the same
  observation, in execution order.
- `thought` and `message` are optional strings and never affect execution.
- `confidence` is an optional finite number in `[0, 100]` **with exactly one scalar per
  model inference/response**, for either `action` or `actions`. It estimates the
  probability that the complete emitted response (the single action or the whole action
  sequence/chunk) passes verification. There is **no per-action/per-token confidence
  array**; `confidences` is not part of v2 and is invalid. Confidence is **advisory
  extension metadata**: it is our protocol's own addition (other providers may omit it),
  must be validated when present, and MUST NOT be used to bypass validation or safety
  checks.
- `schema` and `coord_space` are optional echo fields. If present they MUST match the
  negotiated model profile; mismatch is a protocol error.
- A sequence is a **proposal, not permission**. The client validates every action in the
  sequence; dispatch policy (re-observe after each action, or accept a verified prefix)
  is defined by the client compatibility protocol. If any action in the sequence is
  malformed, the whole response is rejected.
- Safety/control actions (`confirm`, `confirm_cancel`, `review`, `inspect`, `stop`,
  `hangup`, `release`, `clear`, `canvas`, `canvas_list`, `task_*`) are **requests to
  the client**; the client may reject, defer, or answer them and remains the sole
  authority for permissions and input. `release` always executes as a fail-safe
  release when the client accepts it; it can never press or authorize input.

## 3. Coordinate spaces (model output profiles)

A model MUST declare exactly one coordinate space in its profile. The client converts it
to canonical `norm1000` (`0..1000`) according to the companion protocol.

| `coord_space` | Model emits | Valid range | Canonicalization to `norm1000` (per axis) | Notes |
|---|---|---|---|---|
| `norm1000` | JSON integers | `0..1000` closed (1001 values) | `n = v` | Preferred canonical space. |
| `unit_float` | JSON numbers | `0.0..1.0` closed, finite | `n = round(v * 1000)` | Reject NaN/inf and out-of-range by default. |
| `pixel` | JSON numbers | `x ∈ [0, frame.width-1]`, `y ∈ [0, frame.height-1]` | `n = round(v * 1000 / (extent - 1))` | Relative to the exact input image frame; requires `frame`. |
| `grid100` | JSON integers | `0..99` cell index | `n = round((v + 0.5) * 1000 / 100)` | Opt-in coarse classification; unsuitable for precise targets. |

### 3.1 Frame contract

- The frame is the exact image supplied to the model for this turn.
- The frame must preserve the logical screen aspect ratio within 1% (`vision.v1`
  uniform scaling). No crop, rotation, or letterbox offsets are allowed unless the model
  profile explicitly declares a pre-processing transform that the adapter undoes.
- `pixel` coordinates are relative to the frame dimensions. `norm1000` and other
  normalised spaces are resolution-independent; the client converts them to native screen
  pixels only at execution time using the logical screen dimensions.
- `radius` is converted with the same x-axis extent formula as `to_x`/`x` for pixel
  profiles.

### 3.2 Rounding and delta conversion

Absolute conversions use nearest-integer rounding with ties to even (Python `round`):

- pixel 0 ↔ norm1000 0; pixel extent-1 ↔ norm1000 1000.
- At width 1920, one norm1000 bin is `1919 / 1000 ≈ 1.92 px`.

Relative deltas use the same ratio **without endpoint clamping**:

- pixel delta → norm1000 delta: `round(delta * 1000 / (extent - 1))`
- norm1000 delta → pixel delta: `round(delta * (extent - 1) / 1000)`
- `move.dx`/`move.dy` follow the declared coordinate space like absolute coordinates
  (pixel deltas under `pixel`, float deltas under `unit_float`, integers under
  `norm1000`/`grid100`, with canonical range `[-1000,1000]`).
- `scroll.dx`/`scroll.dy` are always logical screen pixels and bypass coordinate-space
  conversion.

## 4. Output formats

A profile declares `format` as one of `json`, `compact`, or `action_tokens`.

### 4.1 `json` (default)

One JSON object per response matching §2.3, with either `action` or `actions`.
Additional top-level fields are reserved and ignored only if they start with `x_`; all
other unknown fields are invalid. The action object itself accepts no unknown fields.
`confidence` is a single optional response-level scalar valid with either `action` or
`actions`; `confidences` arrays are not allowed.

### 4.2 `compact`

Line-oriented text DSL. One action is one command line; an MTP/M action P sequence is
multiple consecutive command lines in execution order (at most `max_actions`), plus one
optional `think: ...` line at the start. Coordinates use the profile's declared
`coord_space`. A response carries at most one response-level confidence scalar as a
trailing `conf=NN.N` token on the final command line (only the final line may carry it).
Unknown/malformed non-comment lines reject the whole response (fail closed for v2).

```text
think: <optional free text>
open_app TEXT
click X Y [button=left|right|middle] [count=1..3] [label...]
double_click X Y [label...]
right_click X Y [label...]
middle_click X Y [label...]
move X Y [speed=N]                         # absolute
move +DX +DY [speed=N]                     # relative (both tokens carry +/- signs)
drag X Y TO_X TO_Y [button=...] [speed=N]
mouse_down [X Y] [button=...]
mouse_up [button=...]
release
scroll AMOUNT [X Y] [axis=vertical|horizontal] [fingers=1..5]   # notch mode
scroll px DY [DX] [x=..] [y=..]                                # pixel mode
type TEXT                                       # literal text
type mode=keystrokes [interval_ms=N] TEXT       # per-character typing
key KEYS [hold_ms=N]
key_down KEYS
key_up [KEYS]
wait MS                                         # relative sleep
sleep MS                                        # alias for wait MS
wait_until TIMESTAMP                            # absolute monotonic seconds
annotate SHAPE X Y TO_X TO_Y [options] [TEXT]   # circle/arrow/rect/highlight/text (-1 = absent)
box X1 Y1 X2 Y2 [options] [TEXT]                # rect annotation
line X1 Y1 X2 Y2 [options]
circle CX CY R [options] [TEXT]
ellipse X1 Y1 X2 Y2 [rotation_degrees=N] [options] [TEXT]
arc CX CY R START END [options]
polyline X1,Y1 X2,Y2 ... [options]
label X Y [options] TEXT
platter X1 Y1 X2 Y2 [options]
pen[2..7] [options] X,Y X,Y ...
eraser [options] X,Y ...
ink_move X Y [speed=N]
ink_down X Y [tool=pen|pen2..7|eraser|selection|bg] [color=..] [width=..] [speed=N] [id=..] [canvas_id=..]
ink_up [X Y] [speed=N]                         # alias: lift
stroke [tool=..] [color=..] [width=..] [size=..] [speed=N] [id=..] [canvas_id=..]
hold DURATION_MS [X Y] [speed=N]
append X,Y X,Y ... [speed=N]
fill [color=..] [id=..] [canvas_id=..]
selection select X,Y X,Y X,Y ... [options]     # 3+ points; closed polygon
selection copy|cut [id=..] [canvas_id=..]
selection paste [X Y] [id=..] [canvas_id=..]
bg on [COLOR] | bg off | bg move [speed=N] X Y | bg down [color=..] [width=N] | bg up | bg lift
text1 [options] X,Y:TEXT
canvas create [ID] [title=..] | canvas select ID | canvas clear ID | canvas close ID
canvas_list
clear
inspect
review [X Y] [duration_ms=N]
confirm X Y DURATION_MS [label...]
confirm_cancel
stop
hangup
task.activate ID | task.dismiss ID | task.finish ID [TEXT]
ask TEXT
done [TEXT]
noop [TEXT]
```

Options are whitespace-separated `key=value` tokens; supported option names are the
canonical optional field names (`button`, `count`, `speed`, `color`, `fill`, `stroke`,
`tint`, `width`, `style`, `font`, `size`, `emphasized`, `radius`, `ttl_ms`, `id`,
`canvas_id`, `duration_ms`, `interval_ms`, `hold_ms`, `title`, `mode`). For `type`,
leading option tokens are parsed only before the text; text escapes `\` as `\\` and
newline as `\n`. For `label`/`ask`/`done`/`task.finish`, the text is the remainder of the
line after options. For `annotate`, `-1`/`none` marks an absent coordinate.

### 4.3 `action_tokens`

Fixed special-token vocabulary for VLA training and token-level MTP/MOPD scoring:

- **Coordinate tokens (2,002):** `<|x_000|>` … `<|x_1000|>` and `<|y_000|>` …
  `<|y_1000|>`. These encode the canonical `norm1000` space `0..1000` directly
  (1001 bins per axis). Unchanged from v1.
- **Action tokens (40):** `<|act_<type>|>` for every canonical action type in §2.1
  (for example `<|act_click|>`, `<|act_middle_click|>`, `<|act_key_down|>`,
  `<|act_ink|>`, `<|act_ink_move|>`, `<|act_ink_down|>`, `<|act_ink_up|>`,
  `<|act_stroke|>`, `<|act_hold|>`, `<|act_append|>`, `<|act_fill|>`,
  `<|act_canvas_list|>`, `<|act_review|>`, `<|act_confirm_cancel|>`,
  `<|act_task_finish|>`).
- **Structural/placeholder tokens (10):** `<|field_sep|>`, `<|text_end|>`,
  `<|empty|>`, `<|null|>`, `<|none|>`, `<|chunk_bos|>`, `<|act_sep|>`,
  `<|chunk_eos|>`, `<|conf|>`, `<|item_sep|>`.
- **Fixed inventory:** 2,002 + 40 + 10 = **2,052 special tokens**.

Each action uses a fixed canonical field order (reference implementation:
`FIELD_ORDER` in `openskydive/action_codec_v2.py`):

```text
open_app: text
click: x y label button click_count
double_click / right_click / middle_click: x y label
move: x y dx dy speed
drag: x y to_x to_y path label button speed
mouse_down: x y button
mouse_up: button
release: (none)
scroll: amount axis fingers dx dy x y
type: text mode interval_ms
key: keys hold_ms
key_down: keys
key_up: keys
wait: duration_ms until_monotonic
annotate: shape x y to_x to_y radius first_angle end_degrees points text style font size color fill stroke width emphasized tint id canvas_id ttl_ms
ink: tool op points x y text color width size speed id canvas_id
ink_move: x y speed
ink_down: x y tool color width speed id canvas_id
ink_up: x y speed
stroke: tool color width size speed id canvas_id
hold: x y duration_ms speed
append: points speed
fill: color id canvas_id
canvas: op id title
canvas_list / clear / inspect / confirm_cancel / stop / hangup: (none)
review: x y duration_ms
confirm: x y duration_ms label
task_activate / task_dismiss: task_id
task_finish: task_id text
ask / done / noop: text
```

- Coordinate fields use `<|x_NNN|>` for x/to_x/point x and `<|y_NNN|>` for
  y/to_y/point y; absent optional fields use `<|none|>`.
- Point lists (`path`, `points`) encode each point as an x/y coordinate-token pair,
  with `<|item_sep|>` between points and `<|none|>` for an absent list.
- Text-like fields (`text`, `label`, `keys`) use `<|empty|>` when absent/empty;
  required text fields decode `<|empty|>` as the empty string. Other string payloads
  use the model's normal tokenizer tokens; booleans are literal `true`/`false`;
  numeric values are literal tokens. For `ink.speed`, the value is an integer literal
  `1..10000`; other `speed` fields may be decimal.
- **Single-action grammar:** action token first, then its fields in the order above.
- **Multi-action (MTP / M action P) grammar:** a sequence is framed exactly as
  `<|chunk_bos|> <action_1> <|act_sep|> <action_2> <|act_sep|> <action_3> ... <|chunk_eos|>`.
  The first-party OpenSkydive target window is **3 actions**; models MUST support this
  chunk framing and declare `max_actions >= 3`. Chunks are flat and length must not
  exceed negotiated `max_actions`.
- **Confidence extension:** one scalar per inference/response, not one per action or
  token. It estimates the probability that the **complete response** (the single action
  or the whole MTP sequence) succeeds; for a chunk of `n` actions this is a joint success
  probability, not a per-step probability. Head-based models read one scalar at the end
  of the full response/chunk hidden state; standalone text serialization uses `<|conf|>`
  once at the very end, followed by numeric tokens in `0..100` and terminated by
  `<|text_end|>`. Confidence tokens never replace or alter action fields. Clients calibrate
  confidence **independently per output length** (`len(actions)`) and route on equivalent
  per-step quality (`target_joint(n) = target_per_step ** n`, e.g. 95% per-step is 0.95
  joint for 1 action and `0.95^3 = 0.857375` for 3 actions, both meeting a 0.90 per-step
  target); a single shared joint threshold across lengths is invalid.
  See [client-compat-v2 §4.4](client-compat-v2.md#44-confidence-calibration-by-output-length-client-policy).
- MTP/MOPD teacher-student scoring requires both sides to use the same tokenizer, same
  chunk framing, and same action boundary layout. The v1 2,025-token inventory is
  frozen for v1 models; v2 models must use the 2,052-token inventory.

The `first_angle` slot in `annotate` holds `rotation_degrees` for
`ellipse` and `start_degrees` for `arc`. Use `<|none|>` when absent.
This is a token position, never a JSON field. An ellipse has no radius
or end angle. All other shapes keep their previous positions. See the
[paired codec examples](drawing-v3.1.jsonl).

## 5. Model profile declaration

A compliant model service publishes a profile (out of band or in its capability
handshake):

```json
{
  "protocol": "openskydive.model_output.v2.1",
  "format": "json",
  "coord_space": "norm1000",
  "frame": {"width": 1280, "height": 720},
  "supported_action_types": [
    "open_app", "click", "double_click", "right_click", "middle_click",
    "move", "drag", "mouse_down", "mouse_up", "release", "scroll", "type",
    "key", "key_down", "key_up", "wait", "annotate", "ink",
    "ink_move", "ink_down", "ink_up", "stroke", "hold", "append", "fill", "canvas",
    "canvas_list", "clear", "inspect", "review", "confirm", "confirm_cancel",
    "stop", "hangup", "task_activate", "task_dismiss", "task_finish",
    "ask", "done", "noop"
  ],
  "confidence": true,
  "max_actions": 3,
  "strict": true
}
```

Rules:

- One profile has one `format` and one `coord_space`. Mixed spaces are non-conforming.
- `frame` is required for `coord_space: "pixel"` and ignored for normalised spaces.
- `supported_action_types` must be a non-empty subset of the 40 canonical types. A
  response containing an undeclared type is invalid. A client advertises its own
  supported subset; the negotiated set is the intersection.
- `max_actions` is an integer in `1..8`, default **3**. For first-party OpenSkydive
  models, MTP / M action P is mandatory with a 3-action prediction window: `max_actions = 3`
  (or `>= 3` for future larger windows), training MUST use 3-action chunk targets/losses,
  and evaluation MUST report 3-action chunk metrics. A profile with `max_actions < 3` is
  a compatibility profile for third-party legacy models only. Sequences of 1–2 actions
  are permitted when the remaining task is shorter or terminal.
- `confidence: true` declares that the model may emit the single response-level
  `confidence` scalar (with either `action` or `actions`). Models that omit it set
  `confidence: false` or omit it.
- `strict` defaults to `true`: out-of-range values are errors. Optional clamping is a
  client compatibility policy, not a model output right.

## 6. Dataset alignment rules

Canonical training/eval targets store coordinates in `norm1000` `0..1000`; raw pixel
coordinates remain in source metadata for audit and pixel-space metrics. v1 rules
(§6 of [Model Output Protocol v1](model-output-v1.md)) remain in force. Additional v2
mapping rules:

1. `SLEEP`/`WAIT` with absolute timestamps → `wait.until_monotonic`; relative delays →
   `wait.duration_ms`.
2. `PRESS`/`HOTKEY` → `key`; paired `KEYS_DOWN`/`KEYS_UP` events may map to
   `key_down`/`key_up` only when both edges belong to the same trajectory and the
   dataset declares hold semantics; otherwise collapse to `key` as in v1.
3. `MOUSE_DOWN`/`MOUSE_UP` sequences that are not part of a drag → `mouse_down` /
   `mouse_up`; drags remain `drag`.
4. Scroll pixel deltas → `scroll.dx`/`scroll.dy`; notch steps with gesture metadata →
   `scroll.amount` + `axis`/`fingers`. Never mix both modes in one action.
5. Typing traces with per-character timing → `type` with `mode: "keystrokes"` and
   `interval_ms` (clamped/validated to `0..1000`); bulk literal text → `type` literal.
6. Drawing/ink events → `annotate` (vector shapes/text/platter) or `ink` (freehand
   pen/eraser/selection/bg/text1); canvas/overlay events → `canvas`/`canvas_list`/
   `clear`. Overlay commands must never be treated as application content changes.
7. `confirm`/`review`/`inspect` datasets must preserve the fact that these are model
   requests; approval outcomes belong to client receipts/events, never to model output.
8. Task-queue events → `task_activate`/`task_dismiss`/`task_finish` with integer task
   IDs; do not conflate `task_finish` with the current-step `done` action.
9. Low-level ink event streams (`down`/`move`/`up`/`hold`/`append`/`stroke`/`fill` with
   pointer samples) map to `ink_down`/`ink_move`/`ink_up`/`hold`/`append`/`stroke`/`fill`
   with fixed/chunked point sampling, or collapse to one atomic `ink` action when the
   dataset only stores finished strokes. Preserve the low-level sequence when training
   streamed ink behavior; never mix stateful low-level sessions with atomic `ink`
   actions in a way that changes stroke semantics.

## 7. Versioning and change policy

- `openskydive.model_output.v2.1` is fixed. Any change to coordinate ranges, conversion
  formulas, canonical action names, field requirements/constraints, or token vocabulary
  requires a new protocol version identifier and a negotiation update in both protocols.
- Only the current profile is accepted. Reject previous identifiers without
  guessing a version or negotiating a downgrade.
- A model profile may advertise a subset of action types; adding new action types to the
  canonical set requires a protocol version bump and client capability update.
