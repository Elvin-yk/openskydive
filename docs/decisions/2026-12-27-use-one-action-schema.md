# Require actions.v3 at every action boundary

- **Date** 2026-12-27
- **Status** Accepted

## Context and evidence

The gateway advertised `openskydive.actions.v3` but the desktop tool,
normalized JSON and Compact paths still restricted proposals to the previous
action vocabulary. A valid middle click failed in all four direct decoders.
The overlay engine already supported ink, yet the tool had no way to express
its tool or point list. The gateway also accepted peers without a matching
action schema declaration.

## Decision and trade-offs

Require `openskydive.actions.v3` and inclusive integer `norm1000` coordinates
on the gateway. Keep the existing gateway.v1 transport and model_output.v2
and client_compat.v2 profiles. A provider can use JSON, a function call,
Compact or action tokens and declare its own input frame. Convert at that
boundary and validate against the same action definitions. Advertise only
the capabilities of the selected route.

For direct third-party vision, use the tested DeepSeek screenshot transform
for every output format. The image is at most 1920 pixels wide, retains its
aspect ratio and is never enlarged. All points are pixels in that exact image.
For full-duplex inference use integer norm1000 proposals. The gateway wire is
always norm1000. The client converts to the target desktop once. An independent
coordinate selector per format would allow prompts, tools, and execution to
disagree. A fixed 1920 by 1080 grid would distort smaller or non-16:9 frames.
Using the larger direct image can increase image cost and prompt latency.
Step adapters can advertise 1920-pixel frames. Respect the negotiated media
limits and existing destinations. A drawing on the overlay is separate from
a drag in the foreground application. Existing client permissions,
single-target restrictions and observation checks still apply.

Keeping two validators or adding individual ink exceptions would leave other
actions and coordinate lists inconsistent. Changing every model to JSON would
discard working Compact training targets. A single schema costs compatibility
with peers that omit the schema or declare the previous version.

## Migration and rollback

Upgrade the desktop and gateway together. Reconnect after upgrading. Update
custom clients to declare the current schema and coordinate space and send
v3 actions. Regenerate old token targets from source before training. Retain
historical specifications for interpreting archived runs. There is no
downgrade negotiation. Saved endpoints and permission settings stay unchanged.
Migrate the old normalized and norm1000 output choices to JSON Object and JSON Schema
respectively. Those settings select syntax only. Reopen sessions and use
matching norm1000 checkpoints for continuous inference. Keep a copy of the
previous settings for rollback. To roll back, restore both components from
the same prior revision and use its matching checkpoints.
