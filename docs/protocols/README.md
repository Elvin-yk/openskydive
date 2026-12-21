# OpenSkydive action protocols

This directory holds the normative action protocols for OpenSkydive and compatible
computer-use agents. The protocol is split into two parts:

1. **[Model Output Protocol v1](model-output-v1.md)** (`openskydive.model_output.v1`)
   defines the semantic action schema, allowed coordinate spaces, serialization formats,
   and output profiles a model/VLA may emit.
2. **[Client Compatibility Protocol v1](client-compat-v1.md)** (`openskydive.client_compat.v1`)
   defines how a client/gateway negotiates a model profile, validates and converts model
   output into the canonical wire action (`openskydive.actions.v2`, norm1000 integers
   `0..1000`), and enforces fail-closed boundaries.

## Fixed canonical summary

- Canonical wire action: `openskydive.actions.v2`.
- Canonical coordinate space: **`norm1000`, integers `0..1000` inclusive** (1001 bins per axis).
  - pixel → norm1000: `round(px * 1000 / (extent - 1))`
  - norm1000 → pixel: `round(n * (extent - 1) / 1000)`
- Origin top-left, x right, y down.
- Default model output profile: even coordinate spaces are allowed (`norm1000`,
  `unit_float` 0..1, `pixel` relative to the actual model input
  frame, and opt-in `grid100` cell indices) but a model profile MUST declare exactly one
  coordinate space. The client MUST NOT guess the coordinate space from numeric values.
- Canonical action type set (14):
  `open_app`, `click`, `double_click`, `right_click`, `move`, `drag`, `scroll`, `type`,
  `key`, `wait`, `annotate`, `ask`, `done`, `noop`.
- Model response is either `action` (single) or `actions` (ordered MTP / M action P
  sequence; `1..max_actions`, default `max_actions: 1`, supported up to 8). Multi-action
  sequences use chunk framing in the token format and are a **proposal**, not permission:
  clients validate every action and re-observe between actions by default.
- Confidence extension (our own optional metadata; other providers may omit):
  `confidence` (single action) or `confidences` (one 0..100 scalar per action in a
  sequence). It is advisory only; token models may read it from a scalar head at each
  action boundary or serialize with the reserved `<|conf|>` token.
- Model output is untrusted: safety checks, permissions, and execution scaling happen
  only after client-side canonicalization.

## Schemas and implementation

- [Model profile schema](schemas/model-output-profile-v1.schema.json)
- [Client capabilities schema](schemas/client-capabilities-v1.schema.json)
- Reference implementation in OpenSkydive:
  - `openskydive/protocol/actions_v2.py` — canonical action validation/conversion
  - `openskydive/action_codec.py` — action-token encoding (2,002 coordinate tokens +
    14 action tokens + 9 structural/placeholder tokens including `<|conf|>` = 2,025
    special tokens; single-action and `<|chunk_bos|>...<|chunk_eos|>` chunk framing)
  - `openskydive/compact.py` — compact line DSL (legacy pixel profile supported)
  - `openskydive/actions.py` — legacy action normalization
- Repository: <https://github.com/wr-web/openskydive>

## OpenSkydive implementation alignment status (2026-12-21)

The normative protocol above is fixed. The following repository items still need to be
updated to match it:

- `openskydive/action_codec.py`: add `open_app` action token; register `<|empty|>`,
  `<|null|>`, `<|none|>`, `<|conf|>` and field tokens in `special_tokens()`; keep
  coordinate tokens `0..1000` (2,002 tokens); formalize chunk framing/extra action tokens
  and confidence serialization per protocol.
- `openskydive/compact.py`: add `open_app` encode/parse/prompt command and optional
  `conf=` suffix handling; keep legacy compact coordinates pixel-relative and mark them
  as a legacy profile.
- `training/` SFT/eval data: convert pixel targets to canonical norm1000 (`0..1000`) at
  dataset build; map 2-action chunk rows to the multi-action envelope (or split them for
  `max_actions: 1`); fix 11 out-of-bounds 2048 rows and 86 non-canonical key chords
  identified in the dataset audit. Implement per-action confidence labels (0..100) for
  the confidence extension.
- `openskydive/protocol/actions_v2.py` currently uses `0..999` and needs the `0..1000` range update to match the canonical norm1000
  contract; audit gateway adapters so that pixel-space profiles use the model input frame
  dimensions, not native screen dimensions, when converting to norm1000.
- `training/omni_common.py` and `data/v6_real/output_schema.json` still describe the
  legacy pixel JSON profile (`openskydive.action.v1`); label it explicitly as a pixel
  compatibility profile and regenerate new canonical targets.

## Change control

Protocol versions are immutable. Additive optional fields use a minor revision; any change
to coordinate ranges, conversion formulas, canonical action names, required fields, or
error semantics requires a new version identifier and a negotiation update in both model
and client implementations. See the two protocol documents for the full change policy.
