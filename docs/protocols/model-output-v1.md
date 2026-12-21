# Model Output Protocol v1

- Protocol identifier: `openskydive.model_output.v1`
- Status: fixed, normative (frozen; superseded for new work by [Model Output Protocol v2](model-output-v2.md))
- Canonical action wire schema: `openskydive.actions.v2`
- Companion protocol: [Client Compatibility Protocol v1](client-compat-v1.md)

## 1. Scope

This protocol defines what a computer-use model emits. It separates the **semantic
action** from its **coordinate encoding**. A model declares one *output profile* (format +
coordinate space + supported action types) out of band; its responses use exactly that
profile and never mix coordinate spaces between samples. The client converts the model
output into the canonical wire action using the companion client compatibility protocol.

The model proposes actions only. It never authorises execution, changes permissions, or
bypasses client safety checks.

## 2. Canonical semantic action schema

Canonical action object: `openskydive.actions.v2`. Type names, fields, constraints and
range limits are fixed as follows.

### 2.1 Action types (14)

| Type | Required fields | Optional fields | Meaning / constraints |
|---|---|---|---|
| `open_app` | `text` | — | Open a named application, folder, or URL. Non-empty string, at most 500 characters. |
| `click` | `x`, `y` | `label` | Single left click at `(x, y)`. `label` is a short visible-target description, at most 200 chars. |
| `double_click` | `x`, `y` | `label` | Double left click. Same coordinate and label rules as `click`. |
| `right_click` | `x`, `y` | `label` | Right click. Same coordinate and label rules as `click`. |
| `move` | `x`, `y` | — | Move pointer without clicking. |
| `drag` | `x`, `y`, `to_x`, `to_y` | `label`, `path` | Press at `(x, y)`, drag to `(to_x, to_y)`, release. `path` is optional 2–64 `[x, y]` points, all in the same coordinate space. |
| `scroll` | `amount` | `axis`, `fingers`, `x`, `y` | Signed scroll steps/notches, integer in `[-50, 50]`, non-zero. `axis` is `"vertical"` (default) or `"horizontal"`. Vertical: **positive scrolls down, negative scrolls up**. Horizontal: **positive scrolls right, negative scrolls left**. `fingers` is an optional integer in `1..5`, default `2`: number of touch points for touch/touchpad gestures (`1` single-pointer scroll, `2` standard two-finger scroll, `3..5` multi-finger gesture). `x` and `y` are both present or both absent. |
| `type` | `text` | — | Type literal text (Unicode, newlines preserved). At most 16,384 characters. |
| `key` | `keys` | — | Canonical key chord: lowercase, no spaces, modifiers ordered `ctrl`, `alt`, `shift`, `meta`, followed by at most one non-modifier main key, joined by `+`. A single modifier alone is permitted. Aliases must be resolved before canonical output. |
| `wait` | `duration_ms` | — | Pause, integer milliseconds in `[0, 30000]`. |
| `annotate` | `shape` and per-shape fields | `text`, `ttl_ms` | Overlay annotation. `shape` is one of `circle`, `arrow`, `rect`, `highlight`, `text`. `circle`/`rect`/`highlight` require `x`, `y` and may include `to_x`/`to_y`; `arrow` requires `x`, `y`, `to_x`, `to_y`; `text` requires non-empty `text` and may include `x`, `y`. `text` max 500 chars; `ttl_ms` integer in `[500, 60000]`. |
| `ask` | `text` | — | Ask the user a non-empty question; terminates the current step. |
| `done` | — | `text` | Report task completion; optional summary text. |
| `noop` | — | `text` | No operation; optional reason text. |

### 2.2 Coordinate fields

Coordinates are integers in the canonical space:

- `norm1000`: closed interval `0..1000` for both axes (1001 bins per axis).
- Pointer fields: `x`, `y`, `to_x`, `to_y`; `scroll` x/y; `annotate` x/y/to_x/to_y;
  `drag.path[i]` points.
- Origin is the top-left of the declared model input frame; x increases right, y down.
- Out-of-range or non-integer canonical coordinates are rejected; the canonical wire
  contract never silently clamps.

### 2.3 Response envelope

A model response describes either **one action** or an ordered **action sequence**
(MTP / M action P: multiple consecutive actions proposed in one model inference):

```json
{
  "schema": "openskydive.model_output.v1",
  "thought": "Optional short reasoning, not executed.",
  "message": "Optional user-facing update.",
  "action": {"type": "click", "x": 322, "y": 634, "label": "Save"},
  "confidence": 87.3
}
```

Multi-action (MTP / M action P, 3-action window) form:

```json
{
  "schema": "openskydive.model_output.v1",
  "thought": "Optional short reasoning.",
  "actions": [
    {"type": "click", "x": 1259, "y": 45, "label": "Profile"},
    {"type": "click", "x": 1125, "y": 414, "label": "Dark"},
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
  array**; `confidences` is not part of v1 and is invalid. Confidence is **advisory
  extension metadata**: it is our protocol's own addition (other providers may omit it),
  must be validated when present, and MUST NOT be used to bypass validation or safety
  checks.
- `schema` and `coord_space` are optional echo fields. If present they MUST match the
  negotiated model profile; mismatch is a protocol error.
- A sequence is a **proposal, not permission**. The client validates every action in the
  sequence; dispatch policy (re-observe after each action, or accept a verified prefix)
  is defined by the client compatibility protocol. If any action in the sequence is
  malformed, the whole response is rejected.

Canonical type names and fields are exact. Legacy aliases (`left_click`, `hotkey`, etc.)
are not canonical model output; the client compatibility protocol may accept them only
under an explicitly negotiated legacy capability.

## 3. Coordinate spaces (model output profiles)

A model MUST declare exactly one coordinate space in its profile. The client converts it
to canonical `norm1000` (`0..1000`) according to the companion protocol. The following
spaces are defined:

| `coord_space` | Model emits | Valid range | Canonicalization to `norm1000` (per axis) | Notes |
|---|---|---|---|---|
| `norm1000` | JSON integers | `0..1000` closed (1001 values) | `n = v` | Preferred canonical space; matches Qwen/TLive-style 0-1000 outputs. |
| `unit_float` | JSON numbers (floats or ints) | `0.0..1.0` closed, finite | `n = round(v * 1000)` | Common VLM float/0-1 output. Reject NaN/inf and out-of-range by default. |
| `pixel` | JSON numbers | `x ∈ [0, frame.width-1]`, `y ∈ [0, frame.height-1]`, finite | `n = round(v * 1000 / (extent - 1))` | Relative to the exact input image frame sent to the model, not the native desktop unless they are equal. Requires `frame: {width, height}` in the profile. |
| `grid100` | JSON integers (cell index) | `0..99` per axis | `n = round((v + 0.5) * 1000 / 100)` | Coarse 100×100 cell classification; maps to cell center. Opt-in only; ~10-19 px quantisation at 1080p/1920px, unsuitable for precise UI targets. |

`pixel` accepts finite integers or floats; canonical spaces (`norm1000`, `grid100`)
accept integers only. Booleans are never numbers. `0..99` is not an alias for percent or
norm1000: if a model emits 0..99 grid cells it declares `grid100`; if it emits 0..99 of
something else it is non-conforming and must be wrapped by a model-specific adapter
outside this protocol. `norm0_1000` is not a separate space in v1; its 0..1000 integer
values are simply canonical `norm1000`.

### 3.1 Frame contract

- The frame is the exact image supplied to the model for this turn.
- The frame must preserve the logical screen aspect ratio within 1% (vision.v1 uniform
  scaling). No crop, rotation, or letterbox offsets are allowed unless the model profile
  explicitly declares a pre-processing transform that the adapter undoes before emitting
  canonical coordinates.
- `pixel` coordinates are relative to the frame dimensions. `norm1000` and other
  normalised spaces are resolution-independent; the client converts them to native screen
  pixels only at execution time using the logical screen dimensions.

### 3.2 Rounding

Conversions use nearest-integer rounding with ties to even (Python `round`), matching the
OpenSkydive reference implementation. Implementations must use the same formula for
training-data conversion, evaluation, and serving so that endpoints round-trip exactly:

- `pixel 0` ↔ `norm1000 0`; `pixel extent-1` ↔ `norm1000 1000`.
- At width 1920, one norm1000 bin is `1919 / 1000 ≈ 1.92 px`; worst-case rounding error is
  under one pixel.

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
`coord_space` (for example `norm1000` emits `click 322 634 Save`; `pixel` emits
`click 412 456 Save`). Grammar:

```text
think: <optional free text>
click X Y [label]
double_click X Y [label]
right_click X Y [label]
move X Y
drag X Y TO_X TO_Y
scroll AMOUNT [X Y] [axis=vertical|horizontal] [fingers=1..5]
type TEXT
key KEYS
wait MS
open_app TEXT
annotate SHAPE X Y TO_X TO_Y [TEXT]
ask TEXT
done [TEXT]
noop [TEXT]
```

- Commands and canonical type names are lowercase; aliases are not allowed in canonical
  output.
- `type` text escapes `\` as `\\` and newline as `\n`; `ask`/`done`/`noop` are single-line.
- `annotate` uses `-1` (or `none`) for absent `to_x`/`to_y`.
- `scroll` takes `AMOUNT`, optional cursor `X Y`, and optional named options `axis=vertical|horizontal` (default `vertical`) and `fingers=1..5` (default `2`). Named options may follow the amount in either order; e.g. `scroll 4 axis=horizontal fingers=3` or `scroll 4 100 200 axis=horizontal fingers=2`. Positive amount means down on the vertical axis and right on the horizontal axis.
- A response carries **at most one** response-level confidence scalar, written as a
  trailing `conf=NN.N` token on the final command line (for a multi-line sequence, only the
  last line may carry it). It is in `0..100` and represents the confidence for the whole
  inference/response, not each action. Multiple `conf=` suffixes are invalid. It is
  parsed only as a final whitespace token matching `^conf=([0-9]+(\.[0-9]+)?)$`; it is not
  part of a label/text field.
- A single-action response has one command line. A multi-action response has multiple
  command lines; every line is one canonical action in the same coordinate space, and the
  number of lines must not exceed the negotiated `max_actions`.

### 4.3 `action_tokens`

Fixed special-token vocabulary for VLA training and token-level MTP/MOPD scoring:

- **Coordinate tokens (2,002):** `<|x_000|>` … `<|x_1000|>` and `<|y_000|>` …
  `<|y_1000|>`. These encode the canonical `norm1000` space `0..1000` directly
  (1001 bins per axis).
- **Action tokens (14):** `<|act_open_app|>`, `<|act_click|>`, `<|act_double_click|>`,
  `<|act_right_click|>`, `<|act_move|>`, `<|act_drag|>`, `<|act_scroll|>`,
  `<|act_type|>`, `<|act_key|>`, `<|act_wait|>`, `<|act_annotate|>`, `<|act_ask|>`,
  `<|act_done|>`, `<|act_noop|>`.
- **Structural/placeholder tokens (9):** `<|field_sep|>`, `<|text_end|>`,
  `<|empty|>`, `<|null|>`, `<|none|>`, `<|chunk_bos|>`, `<|act_sep|>`, `<|chunk_eos|>`,
  `<|conf|>`.
- **Fixed inventory:** 2,002 + 14 + 9 = **2,025 special tokens**. The coordinate range
  is `0..1000` inclusive (1001 bins per axis), so there are 2,002 coordinate tokens.
- **Single-action grammar:** action token first, then fields in the canonical order of
  §2.1. Coordinate fields are single coordinate tokens. String payloads (`label`, `text`,
  `keys`) are encoded with the model's normal tokenizer tokens; absent optional payloads
  use `<|empty|>` / `<|none|>` as defined by the reference encoder.
  For `scroll`, the fixed payload order is `<amount> <axis> <fingers>` (for example
  `<|act_scroll|> -4 vertical 2` or `<|act_scroll|> 3 horizontal 3`), with axis literal
  `vertical`/`horizontal` and fingers digit `1..5`; omitted model fields use defaults
  `vertical` and `2` on serialization.
- **Multi-action (MTP / M action P) grammar:** a sequence is framed exactly as
  `<|chunk_bos|> <action_1> <|act_sep|> <action_2> <|act_sep|> <action_3> ... <|chunk_eos|>`,
  where each `<action_i>` uses the single-action grammar (action token + fields). The
  first-party OpenSkydive target window is **3 actions**:
  `<|chunk_bos|> <action_1> <|act_sep|> <action_2> <|act_sep|> <action_3> <|chunk_eos|>`.
  First-party models MUST support this chunk framing and declare `max_actions >= 3`;
  a single-action or shorter response is allowed as a terminal/short-task case, but MTP
  capability with 3-action training/eval is mandatory. Chunks are flat (no nested
  chunks) and length must not exceed the negotiated `max_actions`.
- **Confidence extension:** confidence is **one scalar per inference/response**, not one
  per action or token. For MTP/action-token models it is primarily read from a single
  regression/classification head at the end of the full response/chunk hidden state
  (after the last action in the sequence; one forward pass, no extra coordinate tokens)
  and returned in response metadata as `confidence`. For standalone text serialization,
  the reserved `<|conf|>` token appears once at the very end of the response, followed by
  normal numeric tokens representing a value in `0..100` and terminated by `<|text_end|>`;
  head-based models need not emit `<|conf|>`. Confidence tokens never replace or alter
  action fields.

The reference encoder in `openskydive/action_codec.py` registers the complete inventory.
See the [implementation status](README.md#openskydive-implementation-alignment-status-2026-12-21)
for the current scope of the encoder and dataset conversion.
MTP/MOPD teacher-student scoring requires both sides to use the same tokenizer, same
chunk framing, and same action boundary layout.

## 5. Model profile declaration

A compliant model service publishes a profile (out of band or in its capability
handshake):

```json
{
  "protocol": "openskydive.model_output.v1",
  "format": "json",
  "coord_space": "norm1000",
  "frame": {"width": 1280, "height": 720},
  "supported_action_types": [
    "click", "double_click", "right_click", "move", "drag", "scroll",
    "type", "key", "wait", "annotate", "open_app", "ask", "done", "noop"
  ],
  "confidence": true,
  "max_actions": 3,
  "strict": true
}
```

Rules:

- One profile has one `format` and one `coord_space`. A model that emits pixel
  coordinates on some samples and normalised coordinates on others is **non-conforming**;
  it cannot be represented by one profile and must be fixed at training/prompting time or
  wrapped by a model-specific adapter that exposes a single deterministic space.
- `frame` is required for `coord_space: "pixel"` and ignored for normalised spaces.
- `supported_action_types` must be a non-empty subset of the 14 canonical types. A
  response containing an undeclared type is invalid.
- `max_actions` is an integer in `1..8`, default **3**. **For first-party OpenSkydive
  models, MTP / M action P is mandatory with a 3-action prediction window: the default
  and required profile value is `max_actions = 3` (`>= 3` for future larger windows),
  training MUST use 3-action chunk targets/losses, and evaluation MUST report 3-action
  chunk metrics. A profile with `max_actions < 3` is a compatibility profile for
  third-party legacy models only and is not an acceptable OpenSkydive first-party
  release.** Models with `max_actions >= 3` may emit
  `actions` up to the negotiated limit; sequences of 1-2 actions are permitted when the
  remaining task is shorter or terminal.
- `confidence: true` declares that the model may emit the single response-level
  `confidence` scalar (with either `action` or `actions`). Confidence is our optional
  extension; models that do not emit it set `confidence: false` or omit it.
- `strict` defaults to `true`: out-of-range values are errors. Optional clamping is a
  client compatibility policy, not a model output right.
- Profiles must not silently fall back to another coordinate space.

## 6. Dataset alignment rules

Canonical training/eval targets store coordinates in `norm1000` `0..1000`; raw pixel
coordinates remain in source metadata for audit and pixel-space metrics. When converting
corpora:

1. Read the source pixel point relative to the stored `screen_size` (all current local
   screenshot corpora store pixel coordinates matching image dimensions).
2. Convert each axis with `round(px * 1000 / (extent - 1))`.
3. For grounding corpora that only provide boxes, derive the click point as the box
   center and keep `bbox` in an internal `xyxy` pixel format for metrics:
   - GroundCUA raw: float pixel `xyxy`; click = rounded box center, label = element text.
   - OSWorld-G: pixel bbox is `xywh`; polygon vertices are absolute pixels; convert bbox
     to internal `xyxy` and emit click/point target.
   - ScreenSpot-v2: pixel bbox is `xywh`; convert to `xyxy`; emit click point.
4. Raw VideoCUA `action_log.json` uses pixel actions with `MOVE_TO`, `CLICK`,
   `TYPING`, `PRESS`, `HOTKEY`, `MOUSE_DOWN`/`DRAG_TO`/`MOUSE_UP`, `SCROLL`,
   `KEY_DOWN`/`KEY_UP`. Map to canonical actions as:
   - `CLICK` with `numClicks == 1` → `click`; `numClicks == 2` → `double_click`;
     `numClicks > 2` (and 0/None) → quarantine as ambiguous or collapse only with an
     explicit rule and audit. Right-button clicks → `right_click`.
   - `MOUSE_DOWN` + `DRAG_TO` + `MOUSE_UP` → `drag` (start = pointer position at down;
     end = drag target).
   - `TYPING` → `type`; `PRESS` / `HOTKEY` → `key` after canonical chord normalization;
     `SCROLL` `scrollY` → vertical signed `amount` (positive = down); `scrollX` →
     `axis: "horizontal"` signed `amount` (positive = right); map finger/swipe count to
     `fingers` 1..5 when present;
     `MOVE_TO` is hover telemetry and is ignored; `AFTER_LAST_ACTION` is ignored;
     `KEY_DOWN`/`KEY_UP` are collapsed into `key` events.
   - Frame size in raw logs is native (typically 1920×1018); derived VideoCUA v3 images
     are uniformly resized (1280-wide) with matching `screen_size`, so pixel→norm1000 is
     invariant to the resize.
5. Existing `openskydive.action.v1` structured JSON is a **pixel** profile, not canonical
   v2. It may be used as a legacy model profile (`format=json`, `coord_space=pixel`) and
   must be regenerated to norm1000 for new canonical SFT/eval targets.
6. Canonical action names only: `click`, `double_click`, `right_click`, `drag`, etc.
   Do not use type aliases, and do not count `chunk` as an action type. OpenSkydive data
   statistics must not count `chunk` as an action type. Existing 2-action chunk rows
   (`target_kind: "chunk"`, 5,180 rows in `v6_real`) map to the canonical multi-action
   envelope `actions: [a1, a2]` with at most one optional response-level `confidence`
   scalar; single-action rows map to `action: {...}` with optional `confidence`. First-party 3-action MTP models extend deterministic
   2-action chunks with the next action from the same trajectory when valid, or retain
   short terminal chunks of 1–2 actions; only legacy profiles with `max_actions < 3`
   split chunk rows into sequential single-action samples.
7. Reject or quarantine rows whose coordinates exceed the stored frame:
   - Existing audit found 7 such rows in `v6_real/train.jsonl` and 4 in
     `desktop_game_v2/eval.jsonl` (2048 "Start game" clicks with y ≈ 900–1101 on
     900/1080-tall screens). Do not silently clamp training labels; fix the source or
     drop the row with an audit record.
8. Key chords in collected data include 86 invalid/alias strings (e.g. `down+arrow`,
   `ctrl+"+"`, `crtl+shift+l`). Convert with an explicit alias map to canonical chords;
   drop unresolved keys rather than training malformed key syntax.

## 7. Versioning and change policy

- `openskydive.model_output.v1` is fixed. Any change to coordinate ranges, conversion
  formulas, canonical action names, field requirements, or token vocabulary requires a new
  protocol version identifier and a negotiation update in both protocols.
- Additive optional envelope fields may be introduced in a minor revision and must be
  ignored by older clients unless required for safety.
- A model profile may advertise a subset of action types; adding new action types to the
  canonical set requires a protocol version bump and client capability update.
