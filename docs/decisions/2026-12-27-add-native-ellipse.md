# Add native ellipses and define whole-stroke drawing

- **Date** 2026-12-27
- **Status** Accepted

## Context and evidence

The v3 parsers rejected an ellipse. A drawing trial used 21 pen samples
for a circle. The structured provider schema omitted the explicit radius
form, and straight segments between sparse pen points produced corners.
Two opposite corners already describe a rectangle. The same input can
describe an ellipse without requiring a model to predict control handles.
The training pipeline can emit Compact or action tokens and an existing
training run must be able to stay on its pinned checkout.

## Decision and trade-offs

Require exactly `openskydive.actions.v3.1` and the matching
`openskydive.model_output.v2.1` and `openskydive.client_compat.v2.1`
profiles. Retain the gateway.v1 transport, all 40 action names, the
coordinate conversions and the special token vocabulary. The minor
revision adds an annotation shape and an optional rotation. No existing
action needs a new field. The shape determines the meaning of the first
angle slot in annotation tokens. Existing target sequences keep their
field order and length.

Keep the unrotated box and clockwise angle through execution. Construct
the curve in desktop pixels after scaling. A provider-only polyline
expansion would lose ellipse identity and introduce the wire point limit.
Interpolate whole pen strokes through their supplied landmarks. Preserve
sharp polyline vertices and low-level ink events. Raw captured traces
may need review before they are used as whole-stroke training targets.
There is no general Bézier command or shape recognition heuristic.

## Migration and rollback

Upgrade both peers together and reconnect. Refuse prior identifiers on
connect and resume. Keep active training runs, tokenizers and manifests
on their pinned revision. Before using new targets, compare the drawing
fixtures, update training metadata and verify the chosen output codec
and a held-out sample. Preserve prior run metadata. Do not relabel it in
place. Roll back both peers and their matching model profile together
to the preceding release. No permission or destination changes are needed.
