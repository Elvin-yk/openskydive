# Give models feedback on the current drawing

- **Date** 2026-12-27
- **Status** Accepted. The [grouped annotation decision](2026-12-27-plan-desktop-annotations.md) updates feedback, capture and proposal limits. [Keep finished drawings until the user clears them](2026-12-29-keep-finished-drawings-until-cleared.md) replaces the timeout after completion.

## Context and evidence

A direct Compact drawing trial repeated an identical path with six different
pens. Earlier marks expired while the model was still drawing. Four replies
ended at 512 output tokens, including a retry at the same limit. A separate
proposal launched a drawing application for a request that named no app.
These observations describe specific failures. They do not establish model
accuracy or a comparison between providers.

## Decision and trade-offs

Treat requests for on-screen drawings as read-only overlay work. A request to
edit a document or use a named drawing application follows normal permissions.
Keep single-target guidance separate. Use one validated proposal per observation.
Give both drivers the same planning instructions and let the model choose the
geometry. Split a complex drawing into short strokes. Reject truncated replies
and allow a bounded retry with a shorter stroke and a larger output budget.
For native speech the client cannot classify an untranscribed command in
advance. Reserve space for an initial pen stroke and restrict the task to
the overlay once the model proposes it. Guide policy remains available to
prohibit desktop input from the first action.

Hold new drawings for the task. Include only its visible marks on the active
canvas in the pinned real-desktop image sent to the selected model. A virtual
desktop already renders its overlay. Use the existing image transform, media
destination, protected-window checks and revision fence. Background capture,
the HUD, hidden canvases and unrelated annotations do not provide drawing
feedback. As with the rest of a model observation, a drawing may be seen by
the selected endpoint and can appear in an enabled trajectory recording.
Return the marks to timed expiry on completion, interruption or failure.

Keeping the system overlay in every capture would expose unrelated content.
Extending a fixed timeout can still lose work during slow turns. Comparing
geometry can reject intentional overpainting, so allow a correction to
invalidate the repeat check. The added image composition and generation
budget cost time and memory on drawing turns.

## Migration and rollback

No new action type, saved setting, permission grant or endpoint is required.
Upgrade the controller and inference adapters together. Restart active sessions.
To roll back, restore the previous actions.v3 revision on both peers and
reconnect. Existing recordings remain unchanged.
