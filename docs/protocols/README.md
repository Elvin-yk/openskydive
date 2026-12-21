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
  `scroll` carries signed `amount` (`[-50,50]`), optional `axis` (`vertical` default /
  `horizontal`) and optional `fingers` (`1..5`, default `2`); vertical positive = down,
  horizontal positive = right.
- **MTP / M action P is mandatory for first-party OpenSkydive models, with a 3-action
  prediction window.** Model responses are either `action` (single) or `actions`
  (ordered MTP / M action P sequence; `max_actions` protocol range `1..8`, default **3**).
  First-party OpenSkydive policy profiles MUST declare `max_actions >= 3`, default `3`,
  train with 3-action chunk losses, and emit/report 3-action sequences; `max_actions`
  below 3 is only a compatibility profile for third-party legacy models. Sequences shorter than 3
  actions are allowed for terminal/short tasks. Multi-action sequences use chunk
  framing in the token format and are a **proposal, not permission**: clients validate
  every action and re-observe between actions by default.
- Confidence extension (our protocol's own optional metadata; other providers may omit):
  **one scalar `confidence` in `0..100` per model inference/response** — not per action
  or per token. It represents the probability that the whole emitted `action`/`actions`
  response passes verification. Token models read one scalar from a head at the end of
  the response/chunk (after the last action), or serialize one `<|conf|>` token at the
  end; there is no per-action `confidences` array.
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

See [D076](../DECISIONS.md#d076--2026-12-22--apply-the-inclusive-grid-to-desktop-action-targets) for the coordinated rollout of the inclusive grid. The following items track implementation progress.

- `openskydive/protocol/actions_v2.py`: migrated to the `0..1000` inclusive canonical
  range (`NORM_MAX = 1000`); conversion formulas and strict validation match the protocol.
- `openskydive/action_codec.py`: added `open_app`, 14 action tokens, 2,002 coordinate
  tokens, 9 structural/placeholder tokens including `<|conf|>` (2,025 total), chunk
  framing, and confidence serialization helpers.
- `openskydive/compact.py`: added `open_app`, optional `conf=NN.N` suffixes, and
  `parse_compact_plans()`; legacy pixel compact output remains a pixel compatibility
  profile, while normalized serving uses the canonical 0..1000 space.
- Providers, gateway prompts/schemas, control hints, and Holo point validation use the
  canonical 0..1000 grid; model input frame dimensions are used for pixel-profile
  conversion in gateway adapters.
- `training/omni_common.py` and dataset-pipeline files still describe the legacy pixel
  JSON profile (`openskydive.action.v1`); treat it as an explicit pixel compatibility
  profile and regenerate new canonical targets during the next dataset build. Dataset
  hygiene items (out-of-bounds rows, key-chord aliases, chunk-to-actions mapping, and
  confidence labels) remain tracked for that data rebuild.

## Change control

Protocol versions are immutable. Additive optional fields use a minor revision; any change
to coordinate ranges, conversion formulas, canonical action names, required fields, or
error semantics requires a new version identifier and a negotiation update in both model
and client implementations. See the two protocol documents for the full change policy.
