# Let users move and close finished desktop overlays

- **Date** 2026-12-30
- **Status** Accepted

## Context and evidence

The desktop renders finished drawings from the service's snapshots. A single
sketch can contain many marks, and their public IDs may come from the model.
Moving or hiding them only in the renderer would lose the change on reconnect
and leave the next drawing request and undo history out of sync. A long reply
also outlasts the orb's short completion notice.

## Decision and trade-offs

Add an optional opaque `group_id` to kept marks and an `edit_drawing` message
on the local control socket. It names a group and either removes it or moves
it by a signed integer displacement in snapshot pixels. The service checks
the current group and idle state and applies a single undoable edit on
release. There is no application input or new model action. The desktop
previews the drag locally, then reconciles with the authoritative snapshot.
Standalone text marks have their own groups so the user can move or remove
them independently of the strokes in a sketch.

The service can flag final model text for display on the desktop and recognize
standalone requests to dismiss replies. Replies stay in the desktop overlay's
memory, separate from drawing observations and undo. This gives up restoring
replies after a restart. They follow the annotation window's capture settings
and can be visible to remote viewers. The overlay yields pointer input during
tasks and outside interactive content.

## Migration and rollback

No configuration, gateway or model format changes. Older clients ignore
additional fields and continue to show completion notices. Without group
IDs a new desktop keeps drawings passive. Without a reply flag it retains
the existing notice. Reverting the desktop and service together restores
the previous interaction and discards in-memory replies.
