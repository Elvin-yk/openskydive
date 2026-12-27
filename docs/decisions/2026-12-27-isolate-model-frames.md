# Separate model observations from desktop sharing

- **Date** 2026-12-27
- **Status** Accepted
- **Supersedes** The Windows startup default in [Settings visibility](2026-12-27-include-settings-in-remote-visibility.md) for the bundled shell and daemon.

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

On Windows, when the real desktop shell launches its own daemon and no
sharing preferences are set, leave the orb, annotations and Settings visible
to ordinary recorders and remote viewers. This exposes visible task text,
approval prompts and configuration fields to those viewers. Keep the sharing
indicators and a native tray option to opt back into window-wide protection.
The setup guide stays protected unless explicitly shared. Keep the original
individual flag semantics when any flag is set. Do not assume the same
filter is available when attaching to another daemon or on other platforms.

The launching process ID is private to the local capture path. Sample its
visible top-level windows before and after capture. Mask both sets of
client regions, including background Settings and setup windows, and
reject captures with unverifiable geometry. A covered background window
can over-mask the desktop. A mask cannot reconstruct an occluded target.
Use a fresh frame after a move. Foreground restrictions still apply.
A filter in the model prompt alone could disclose images to recorders.
Toggling Windows display affinity during capture would also affect viewers.

## Migration and rollback

The action schema, media recipients and task permissions stay unchanged.
Existing sessions need a client restart. Set all three individual capture flags
to `0` for private startup, including in the local desktop preferences. Roll back the capture, overlay
projection and shell defaults together. On Windows use the tray to protect
the client windows from compatible system capture tools at any time.
