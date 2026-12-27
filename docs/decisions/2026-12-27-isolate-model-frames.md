# Separate model observations from desktop sharing

- **Date** 2026-12-27
- **Status** Accepted

## Context and evidence

A four-turn desktop sketch recorded successful receipts for two marks but
neither appeared in the next observation. Both appeared one observation
later. In another trial, a solid gray mask over the client obscured the
center of a drawing. A window being eligible for capture says nothing about
which paint the desktop compositor supplied. Changing system capture
protection also affects other applications that rely on screen capture.

## Decision and trade-offs

Keep the user's desktop and the model observation separate. On each drawing
observation, project the current task's validated marks from the local scene.
Never use visibility of a window as evidence of a painted mark. A shared
capture may already contain some or all of the ink. Use a protected reference
from this task only under the ink footprint to avoid blending it twice.
Respect new client masks, use the new capture elsewhere and release the
reference on exit. Content beneath translucent ink can lag behind a changing
desktop. A fixed sleep or hiding windows before capture can still miss a
paint and can make the desktop flicker.

For the Windows desktop shell, keep model-side filtering independent of
the system-wide window sharing preference. Protect client controls before
any model, recorder or preview consumes a frame. Never infer underlying
pixels from hidden windows or use those positions to authorize input.
Do not transmit window identities to the model. A native per-window capture
can represent a particular app but cannot by itself provide an equivalent
full desktop with menus, other windows and the taskbar.

## Migration and rollback

The action schema, media recipients and task permissions stay unchanged.
Existing sessions need a client restart. Roll back the capture, overlay
projection and shell defaults together. On Windows use the tray to protect
the client windows from compatible system capture tools at any time.
