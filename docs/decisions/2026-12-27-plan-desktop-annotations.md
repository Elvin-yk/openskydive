# Plan desktop annotations in small groups

- **Date** 2026-12-27
- **Status** Accepted

## Context and evidence

A mark around a control needs a desktop reference. A blank model image loses
that reference. A drawing trial placed eight equal-axis ellipses in the same
box with different angles. They covered an earlier center. The repeat guard
then blocked an attempt to restore it. Changing the background cannot correct
those coordinates. The existing actions.v3 response already supports a
sequence, but consumers restricted drawing to the first action.

## Decision and trade-offs

Use a protected desktop observation with only this task's live marks composited
locally. Resume still-visible marks only for an explicit continuation on the
same surface. Keep the HUD out of the image. Pause uncomposited background
uploads during annotation. Do not grant mouse or keyboard access. A typed
request or a final transcript can select the overlay. Native speech may narrow
scope after its first action but cannot authorize a group of desktop inputs.

Allow a bounded group of complete, additive overlay marks on one observation.
Validate the whole response before rendering it in order. Each mark still
passes client checks and produces a receipt. Stop the remainder on failure,
revision, takeover or cancellation. Reobserve before completion. The limit is
three marks, subject to lower negotiated limits. This uses the existing
sequence and event formats without a new action or negotiation field.

Waiting for a complete response trades first-mark latency for the ability to
reject a malformed or mixed tail. Executing arbitrary sequences could act on
stale targets. Replanning after every mark increases round trips and can lose
the layout. A fixed delay cannot tell whether a previous mark remains visible.
Use the active overlay to check overlaps and return actionable retry feedback.

## Migration and rollback

Restart client and gateway together. Existing single-action completions remain
valid. No saved settings, destinations or weights change. Roll back the
controller, adapters and prompts together to single-mark desktop observations.
