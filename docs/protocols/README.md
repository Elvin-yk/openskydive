# OpenSkydive action protocols

OpenSkydive accepts one action schema, **`openskydive.actions.v3.1`**. The
WebSocket transport (`openskydive.gateway.v1`) and the two v2.1 profiles below
have independent version numbers. Require both peers to declare this schema
and `norm1000` on connection and resume. A route may narrow the set of
actions. There is no schema downgrade. [Upgrade or roll back both peers
together](../decisions/2026-12-27-add-native-ellipse.md).

1. **[Model Output Protocol v2.1](model-output-v2.md)** (`openskydive.model_output.v2.1`)
   defines the 40-type semantic action schema (`openskydive.actions.v3.1`), allowed
   coordinate spaces, serialization formats, and output profiles a model/VLA may emit.
2. **[Client Compatibility Protocol v2.1](client-compat-v2.md)** (`openskydive.client_compat.v2.1`)
   defines how a client/gateway negotiates a model profile, validates and converts model
   output into the canonical wire action (`openskydive.actions.v3.1`, norm1000 integers
   `0..1000`), and enforces fail-closed boundaries.
3. Frozen v1 references: **[Model Output Protocol v1](model-output-v1.md)** and
   **[Client Compatibility Protocol v1](client-compat-v1.md)** (14 action types,
   `openskydive.actions.v2`, 2,025 special tokens). These files document archived data only.

## Drawing integration

Use the [model output contract](model-output-v2.md) and [client contract](client-compat-v2.md)
with the [eight paired examples](drawing-v3.1.jsonl). The new shape belongs to
`annotate`. No new top-level action or special token is needed.

| Intent | Preferred model output | Client rendering |
| --- | --- | --- |
| One straight edge | `line` | Connect the endpoints |
| Sharp turns | `polyline` | Preserve every corner |
| Rectangle | `annotate rect` | Use two opposite corners |
| Round outline | `circle` | Use the center and a radius in horizontal units |
| Oval, leaf or petal | `ellipse` | Fit the box, then rotate clockwise in desktop pixels |
| Freehand curve | `pen` | Interpolate the supplied landmarks without moving them |
| Exact circular arc | `arc` | Use the center, radius and start/end angles |

The direct OpenAI-compatible drawing tool accepts one native `draw` call.
The [tool schema](../../openskydive/providers/action_schema.py) exposes
geometry, text, size, color, width, fill and stroke. Omit unused fields,
identifiers, notes and nulls. The adapter rejects the entire call on an
unexpected field. These constraints apply only to the direct tool.
For an ellipse, its arguments use the center and positive integer horizontal
and vertical radii in the actual screenshot. For a 1920 × 1080 image, use

```json
{"actions":[{"type":"annotate","shape":"ellipse","x":720,"y":405,"rx":240,"ry":135,"rotation_degrees":30,"color":"#3366ff","width":4}]}
```

The adapter converts the box before scaling or rotating. The resulting
pixel JSON action, also accepted directly by the pixel JSON codec, is

```json
{"action":{"type":"annotate","shape":"ellipse","x":480,"y":270,"to_x":960,"to_y":540,"rotation_degrees":30,"color":"#3366ff","width":4}}
```

The full-duplex Compact equivalent is

```text
ellipse 250 250 500 500 color=#3366ff width=4 rotation_degrees=30
```

On a 3840 × 2160 desktop both examples use corners (960, 540) and
(1920, 1080) before rotation. The center stays at (1440, 810).
A direct image can have a different aspect ratio or be smaller. Always
use its actual dimensions. Normalized coordinates are inclusive integers
in 0..1000. Quantization can change the last few pixels on larger screens.

Each JSONL line is an independent codec check. `pixel_json` and
`pixel_compact` use the 1920 × 1080 example frame. `norm1000` is the
expected canonical action. `compact` and `action_tokens` are equivalent
normalized single-action outputs. The latter is an array of logical
codec entries before tokenizer expansion or optional chunk framing.
The angle slot follows the radius slot and precedes the end angle.
For ellipses only it carries `rotation_degrees`. Use `<|none|>` when
omitted. Keep the 2,052-token inventory and the existing field order
for all other shapes. Do not invent a `curve` or `bezier` command.

For a desktop sketch or multiple annotations, plan the layout against the
current desktop and draw related marks back to front. Use different centers
for distinct parts. A square pixel box describes a circle regardless of
rotation. The next observation includes the active drawing. Those marks
belong to the assistant and cannot authorize an action.

Use `#RRGGBB` for opaque paint and `#RRGGBBAA` for an explicit alpha.
For example, a wide pen with `color=#1484c060` applies one translucent
wash at opacity 96/255. Additional samples within that stroke do not
darken the color. A second overlapping stroke builds up the color.
The glass brush tapers the tip of a long, open, opaque pen curve.
Use a closed loop or a polyline for uniform width. For a filled sketch,
paint the broad shapes first and place small foreground details last.

Use the existing gateway sequence envelope for up to eight complete commands.
Respect the lowest limit in the client capabilities, adapter, model profile
and current observation. A profile with no count defaults to three. Training
runs that already emit one to three commands can continue unchanged. A
single command remains sufficient. To finish in the same response, use the
last available slot for `done` after the marks. The client checks delivery
locally. To inspect the result first, stop after the marks and decide on
`done` or further work from the next observation. Send `ask` alone. Keep
application inputs, erasing and canvas operations out of drawing groups.
Only the direct tool can [change a finished drawing](#changing-a-finished-drawing).
For direct tool calling, `draw.actions` can contain up to 40 commands
within the remaining task budget. The client validates the entire composition
before execution and observes delivery between local groups of eight.
The gateway never sends that larger array. A malformed or truncated drawing
response can get one format retry after a fresh observation. The client
discards the entire rejected proposal. Resubmit the remaining composition
within the current command limit and 24 points per stroke. Keep earlier
delivered marks. Deliberate overlapping or reversed strokes are preserved.

Here is the same three-command proposal in screenshot pixels and Compact
norm1000 for the frame above.

```json
{"actions":[{"type":"annotate","shape":"ellipse","x":480,"y":270,"to_x":960,"to_y":540},{"type":"annotate","shape":"line","x":960,"y":405,"to_x":1440,"to_y":405},{"type":"done","text":"Marked"}]}
```

```text
ellipse 250 250 500 500
line 500 375 750 375
done Marked
```

**Training handoff.** Keep active runs pinned to their own release.
Before adopting the new protocol, update the dataset and model profile
metadata in a separate export. Inspect whether pen points describe
freehand landmarks, sharp corners or raw events. Use a few visible
landmarks for a simple curve, a polyline for corners and low-level
events for sampled input. Recheck label round trips, invalid geometry,
retention of existing actions and visible results before deployment.
The fixtures check encoding only and contain no training media or
model quality measurements. Run `python -m pytest tests/test_provider_ink.py`
from a matching checkout. The desktop, gateway and model profile must
agree on their exact identifiers before reconnecting.

### Changing a finished drawing

When the user asks for a change to a finished drawing, the prompt lists its
marks by number in paint order. The direct `draw` tool then accepts three
optional fields and needs at least one of them. These fields exist only
inside this tool. They are not part of the canonical actions.

```json
{"remove":[2],"change":[{"marks":[1],"fill":"#ff3300","scale":1.2,"dx":40}],"actions":[{"type":"ink","tool":"pen","points":[[560,430],[600,450],[640,430]],"color":"#663300","width":6}]}
```

`remove` erases marks. `change` accepts `color`, `fill`, `width`, `scale`,
`dx` and `dy` for the listed marks, with distances in screenshot pixels.
`actions` adds marks, which take the place of removed ones in paint order.
One call holds the whole change, so the client adds `done` itself. Send
`ask` alone when the request is unclear. An unknown number, field or value
rejects the call and leaves the drawing as it was.

### Reviewed drawing examples

Recording is off by default. With local trajectory recording enabled,
`drawing_turns.jsonl` stores the task, corrections, revision, shared drawing
guidance, recent normalized mark history, codec, first observation number,
validated proposal and outcome. The gateway entry describes the normalized
wire representation. A parse rejection has a reason and no executable
proposal. When the direct tool identifies a bad mark, its local
`rejection_details` contain the one-based `action_index` within that call
and up to four short field names when known. The local `model_format`
event includes the same details. Rejected values and raw replies stay out
of these records and the next prompt.
Compare `first_step` with `trajectory.jsonl` to see which actions
actually ran. A successful receipt establishes delivery only.

Review the task, screenshots, captions, corrections and resulting drawing
locally for relevance, privacy and accuracy. From the project root, select
only the approved `frame_seq` values in a completed session. For example,
to convert the proposal that started on frame 1, run

```sh
python -m training.export_drawing path/to/session path/to/new-output --approve-turn 1 --max-actions 3
```

Repeat `--approve-turn` for additional reviewed proposals. The
[exporter](../../training/export_drawing.py) accepts limits from 1 to 8
and defaults to 3. It requires matching successful receipts and rejects
revoked recordings, stale revisions, interrupted proposals and untranscribed
audio. It writes local PNGs and `examples.jsonl` with canonical normalized
actions, Compact targets and action tokens. Within an observation, a shorter
training group can require a replayed frame showing preceding marks.
`meta.replayed` identifies these reconstructions. The next recorded observation
resets replay, so existing marks are never painted twice.

For Compact targets the [v2 trainer](../../training/train_omni_v2.py) uses
the same [normalized drawing prompt](../../openskydive/drawing.py) as
Local Omni, with the task, current observation, history and corrections.
The exporter excludes provider tool syntax, reasoning, unrelated memories,
private system instructions and raw rejected replies from the training prompt.
It performs no upload or training. Treat exported screenshots and user text
as private. Keep samples from one session in the same data split.

## Current canonical summary (actions.v3.1)

- Canonical wire action: `openskydive.actions.v3.1` (strict superset of `actions.v2`).
- Canonical coordinate space: **`norm1000`, integers `0..1000` inclusive** (1001 bins per axis).
  - pixel → norm1000: `round(px * 1000 / (extent - 1))`
  - norm1000 → pixel: `round(n * (extent - 1) / 1000)`
  - relative deltas: `round(delta * 1000 / (extent - 1))` / `round(delta * (extent - 1) / 1000)`
- Origin top-left, x right, y down.
- Coordinate spaces: `norm1000`, `unit_float` 0..1, `pixel` relative to the actual model
  input frame, and opt-in `grid100` cell indices. A model profile MUST declare exactly one
  coordinate space; clients never guess from values.
- Canonical action type set (40):
  - **v1 core (14):** `open_app`, `click`, `double_click`, `right_click`, `move`, `drag`,
    `scroll`, `type`, `key`, `wait`, `annotate`, `ask`, `done`, `noop`.
  - **v2 additions (19):** `middle_click`, `mouse_down`, `mouse_up`, `release`,
    `key_down`, `key_up`, `ink`, `canvas`, `canvas_list`, `clear`, `inspect`, `review`,
    `confirm`, `confirm_cancel`, `stop`, `hangup`, `task_activate`, `task_dismiss`,
    `task_finish`.
  - **v2 low-level ink family (7):** `ink_move`, `ink_down`, `ink_up`, `stroke`, `hold`,
    `append`, `fill` — stateful streaming ink (move/down/up, style config, dwell,
    batched point append, selection/path fill) complementing atomic `ink`.
- Extended v1 types:
  - `click`: optional `button` (`left|right|middle`, default left) and `click_count` `1..3`.
  - `move`: absolute `x`,`y` **or** relative `dx`,`dy` (signed norm1000 deltas), optional
    `speed` (`1..100000` logical points/s).
  - `drag`: optional `button` and `speed`.
  - `scroll`: notch mode (`amount` `[-50,50]`, optional `axis`/`fingers`) **or** pixel mode
    (`dx`/`dy` integers `[-100000,100000]`, logical screen pixels).
  - `type`: optional `mode` (`literal` default / `keystrokes`) and `interval_ms` `0..1000`.
  - `key`: optional `hold_ms` `0..30000`.
  - `wait`: `duration_ms` `0..30000` **or** `until_monotonic` seconds `0..10^9`.
  - `annotate`: shapes `circle`, `ellipse`, `arrow`, `rect`, `highlight`, `text`, plus `line`, `arc`,
    `polyline`, `label`, `platter`; optional style fields (`text`, `style`, `font`, `size`,
    `color`, `fill`, `stroke`, `width`, `emphasized`, `tint`, `id`, `canvas_id`, `ttl_ms`).
  - `ink`: tools `pen`, `pen2`..`pen7`, `eraser`, `selection` (`select|copy|cut|paste`), `bg` (`on|off|move|down|up|lift`), `text1`; overlay-only.
  - **Low-level ink family:** `ink_move`, `ink_down`, `ink_up`, `stroke`, `hold`, `append`, `fill` for stateful streamed ink/selection/fill; atomic `ink` remains the canonical compact form. See model-output-v2 §2.1.3.
  - Safety/control actions (`confirm`, `confirm_cancel`, `review`, `inspect`, `stop`,
    `hangup`, `release`, `clear`, `canvas`, `canvas_list`, `task_*`) are model requests;
    clients own approval and execution.
- **MTP / M action P is mandatory for first-party OpenSkydive models, with a 3-action
  prediction window.** Model responses are either `action` (single) or `actions`
  (ordered MTP / M action P sequence; `max_actions` protocol range `1..8`, default **3**).
  First-party OpenSkydive policy profiles MUST declare `max_actions >= 3`, default `3`,
  train with 3-action chunk losses, and emit/report 3-action sequences; `max_actions`
  below 3 is only a compatibility profile for third-party legacy models. Sequences shorter
  than 3 actions are allowed for terminal/short tasks. Multi-action sequences are a
  **proposal, not permission**: clients validate every action and re-observe between
  actions by default.
- Confidence extension (our protocol's own optional metadata; other providers may omit):
  **one scalar `confidence` in `0..100` per model inference/response** — not per action
  or per token. Token models read one scalar from a head at the end of the response/chunk,
  or serialize one `<|conf|>` token at the end; there is no per-action `confidences` array.
- Model output is untrusted: safety checks, permissions, and execution scaling happen
  only after client-side canonicalization.

## Schemas and implementation

- v2 schemas: [model profile v2](schemas/model-output-profile-v2.schema.json),
  [client capabilities v2](schemas/client-capabilities-v2.schema.json)
- v1 schemas (frozen): [model profile v1](schemas/model-output-profile-v1.schema.json),
  [client capabilities v1](schemas/client-capabilities-v1.schema.json)
- Reference implementation in OpenSkydive:
  - `openskydive/protocol/actions_v3.py` — v2 canonical action validation/conversion
    (`validate_v3_action`, `action_pixel_to_v3`, `action_v3_to_pixel`)
  - `openskydive/action_codec_v2.py` — v2 action-token encoding (2,002 coordinate tokens
    + 40 action tokens + 10 structural tokens including `<|conf|>` and `<|item_sep|>` =
    **2,052 special tokens**; fixed per-type field order; single-action and
    `<|chunk_bos|>...<|chunk_eos|>` chunk framing)
  - `openskydive/compact_v2.py` — v2 compact line DSL parser/encoder
  - `openskydive/actions.py` — pixel-space `Action` model for v3 proposals and execution
  - `openskydive/providers/action_schema.py` — shared provider generation constraints for v3
- Repository: <https://github.com/wr-web/openskydive>

## OpenSkydive implementation alignment status (2026-12-27)

- **Protocol v2.1 is defined, reference-validated, and implemented in the client
  runtime.** `actions_v3.py`, `action_codec_v2.py`, `compact_v2.py`,
  `protocol/client_v2.py`, and `actions.py` round-trip and strictly validate all
  40 action types; `docs/protocols/model-output-v2.md` + `client-compat-v2.md` +
  schemas are normative.
- **Client/runtime execution covers all 40 action types.** `Runtime` subclasses
  advertise their realizable action subset via `SUPPORTED_ACTIONS` /
  `client_capabilities()`; `RealRuntime` and `VirtualRuntime` realize all 40
  (input holds/release, key holds, velocity and relative moves, pixel/notch
  scroll with axis/fingers, typed modes, monotonic waits, v2 annotate
  shapes/styles, atomic + low-level stateful ink, canvases, overlay clear,
  inspect/review/confirm handshakes, stop/hangup, task queue operations).
  `BrowserRuntime` advertises only the subset its Playwright backend can
  realize. Unsupported fields/gestures fail closed with `unsupported_action`.
- **Overlay/ink/canvas engine:** `openskydive/backends/overlay_engine.py` owns
  the renderer-agnostic scene and state machine (atomic and low-level ink,
  selection/fill/eraser/bg, 11 annotate shapes, canvases, TTL, dismiss);
  `ScreenOverlay` renders it in the Tk click-through window and `VirtualDesktop`
  composites it into captures. Runtime snapshots are emitted as transport-safe
  `overlay_snapshot` events (epoch expiry) and rendered by the Electron desktop
  overlay (`desktop/src/shared/overlayScene.ts`, `OverlayApp.tsx`); when the
  Electron shell owns the desktop (`OPENSKYDIVE_SHELL_PID`), the Tk window is
  suppressed to avoid a duplicate overlay while Python keeps the authoritative
  scene state. The default overlay material is `glass_brush` (deterministic
  frosted-glass diffusion + translucent body + dry-brush bristles + specular
  filament + grain around the exact semantic core geometry, with glass sheen
  panels). An item with `sketch` belongs to a free sketch and shows only the
  requested paint. `OPENSKYDIVE_OVERLAY_STYLE=classic` / `style: "classic"` in
  `renderSnapshot` restores the original flat rendering. Pointer actions emit
  `auto_overlay` visuals (`click`/`double_click`/`right_click`/`middle_click`/
  `drag`/`scroll`/`move`); `move` carries pre-dispatch `from_x/from_y` and
  animates a frosted-glass cursor along a rough-brush trail in the Electron
  overlay. `benchmarks/v2_client_demo.py` provides virtual/Tk/real-desktop
  self-checks for overlay line/circle/fill and a driven paint canvas.
- **Gateway/model-output path:** gateway welcome/session events advertise
  `openskydive.actions.v3.1`, gateway adapters canonicalize provider output to v3,
  and a negotiated `openskydive.model_output.v2.1` profile (`client_v2`) can be
  supplied via session metadata (`model_profile` + optional
  `client_capabilities`) to parse JSON/compact/action_tokens with strict v2
  envelope, coordinate-space, action-type and single-confidence validation.
- **Confidence calibration:** `openskydive/confidence.py` implements independent
  isotonic calibration and thresholds per output length (`len(actions)`); client
  policy is documented in client-compat-v2 §4.4. Wire format remains one scalar
  `confidence` per inference.
- **MTP training recipe:** TLive-Omni-9B contains no reusable pretrained MTP
  weights; the staged freeze → copy → fine-tune schedule and weight schedule are
  implemented in `training/mtp_stages.py` and documented in
  [OMNI_V2_TRAINING_PLAN.md](../OMNI_V2_TRAINING_PLAN.md).
- **Training data hygiene:** clean VideoCUA/v6 and MOPD splits plus OSWorld-G
  clean train pool were rebuilt with verified zero eval overlap (audits in the
  work tree). The step training harness uses the same pixel JSON prompt as the local adapter. Continuous checkpoints require norm1000 targets. Regenerate older targets from source before training.

## Change control

Protocol versions are immutable. Additive optional fields use a minor revision; any change
to coordinate ranges, conversion formulas, canonical action names, required fields, or
error semantics requires a new version identifier and a negotiation update in both model
and client implementations. See the two protocol documents for the full change policy.
