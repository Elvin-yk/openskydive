# Keep pointer targeting independent of window capture protection

- **Date** 2026-12-28
- **Status** Accepted
- **Related decision** [Separate model observations from desktop sharing](2026-12-27-isolate-model-frames.md)

## Context and evidence

Windows can omit the orb or Settings from a screenshot while the same
window still receives local mouse events. The old click path briefly
changed the orb's extended window style. A failed style change could
leave the orb in the input path. Other pointer operations had no such
workaround. Changing a tray preference must not change where a click lands.

## Decision and trade-offs

Keep the existing capture filter. For actual pointer input also check the
local window under the point against the launching shell, independent of
capture eligibility. Exclude the click-through annotation surface. The
client can move its own orb once and request a fresh observation. Refuse
an obscured target if it cannot be cleared. Recheck after moving the
pointer and before each click. Never edit a window style to deliver input.
These checks can interrupt a task or add one model round trip. They cannot
eliminate the race between the final check and submission to Windows.

## Alternatives, migration and rollback

Masking every protected window hides otherwise usable pixels, including
areas behind other applications. Toggling capture protection also affects
remote viewers. Neither alternative resolves the input target. No settings,
wire fields or permissions change. Restart the bundled client to apply.
For rollback, revert the pointer changes together and keep the orb and
Settings away from targets while testing a previous build.
