# Bound overlay proposals by the negotiated action count

- **Date** 2026-12-27
- **Status** Accepted
- **Supersedes** The fixed group size and separate completion round in
  [grouped desktop annotations](2026-12-27-plan-desktop-annotations.md)

## Context and evidence

During desktop sketch trials the first model response took several seconds.
Planning three marks at a time repeatedly sent the model an incomplete
composition. A repeated shape could then hide an earlier detail. The current
model and client profiles already accept a maximum count between one and
eight. Three is the default for a profile that omits its count.

## Decision

Keep actions.v3.1, the existing encodings, the two coordinate spaces and
the single desktop controller. Advertise the client's actual capacity.
Bound a drawing proposal by the smallest of the client, adapter, declared
model profile and remaining task limits. Advertise only the supported
capacity of each adapter. Retain the smaller default when an existing
profile or peer omits its count. Never use a larger annotation limit to
batch desktop operations or to infer more input permissions.

An eligible group consists of complete additive marks in paint order. An
optional final `done` consumes one slot. It requests a local completion check.
Require successful receipts, a current observation on the same surface and
an uninterrupted task. Treat completion as a statement about delivery.
Visual quality still needs user evaluation. A model can also inspect a new
observation before deciding what to do. An unclear target warrants a single
`ask`. Drawing in another application follows ordinary input rules.

Check the entire response for syntax, length and action types. Reject a
mixed, malformed or truncated group before committing any marks. Check
permissions, target, correction and takeover at each dispatch. A failure
after a successful dispatch cancels remaining work. Avoid unbounded streams
and silent truncation. Both can apply an unintended prefix.

## Alternatives and trade-offs

One request per stroke is simple but incurs repeated inference and capture
cost. A new vector scene action would require changes to training and wire
validation. Bounded groups preserve ordinary commands and allow shorter
responses on smaller models. A larger response can take longer to decode
and can hit token limits. Reserve enough generation space and use a short
retry on truncation. A local receipt cannot prove that the model chose the
correct shape or position.

## Migration and rollback

Existing training targets remain valid. Declare the actual maximum in the
model profile. A smaller negotiated value wins. Keep emitting normalized
coordinates for Omni and screenshot pixels for direct providers. No model
files or settings require migration. To roll back, return the advertised
and prompted drawing cap to three, require a separate completion proposal
and restart the gateway and desktop together.
