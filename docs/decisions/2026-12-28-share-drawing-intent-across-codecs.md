# Share drawing intent across model encodings

- **Date:** 2026-12-28
- **Status:** Accepted

## Context and evidence

The same desktop annotation must be possible from a direct vision model and
from a normalized Compact checkpoint. In a small isolated Flash trial across
four requests and three prompt variants, 12 of 12 tool replies parsed and
9 of 12 Compact replies parsed. These are format checks, with no claim of
visual accuracy. In the wider local trial, 18 of 36 parseable compositions
exceeded eight actions. Rejecting similar or overlapping marks also prevented
intentional tracing. Sending the original provider prompt and response to a
different model would mix coordinate systems and output conventions.

## Decision and trade-offs

Use the existing tool-calling setting in new DeepSeek presets. For an active
drawing task on a direct tool connection, offer one annotation-only `draw`
function. Accept a bounded composition in screenshot pixels and validate it
in full before local execution in small groups. An ellipse center and radii
are adapter syntax. All providers still produce the current corner-based
actions.v3.1 geometry. Preserve the negotiated limit and Compact syntax on
the normalized gateway. Share intent, geometric guidance and mark receipts.
Keep protocol, permission, interruption and resource checks. Do not score
artistic choices or retry an otherwise legal composition based on its shape.

The native function costs schema tokens and requires a tool-capable endpoint.
Retaining Compact everywhere would make raw prompts more uniform, at the
cost of the observed format failures. Enlarging the gateway sequence would
change the existing training and serving contract.

Use the existing opt-in local trajectory writer for additional drawing
context. Distinguish proposed marks, execution results and corrections.
An explicit offline review and conversion step can create normalized Compact
examples with matching observations. Do not capture provider secrets, raw
invalid responses or reasoning in the new records. No new network destination,
automatic training submission, recording permission or audio access is added.

## Migration and rollback

Keep saved encoding choices. Select Tools on existing Compact connections
to use the native function. Select Compact again to disable it. The existing
gateway and action protocol need no migration. Older local trajectories lack
the drawing context required for conversion and remain readable for review.
Disable recording to stop collection. Revert the preset, adapter and local
writer changes together to restore the former defaults and recording layout.
