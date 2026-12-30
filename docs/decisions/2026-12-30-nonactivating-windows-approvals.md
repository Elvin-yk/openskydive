# Keep the target focused during Windows approvals

- **Date** 2026-12-30
- **Status** Accepted

## Context and evidence

Clicking either confirmation button can activate the orb. Restoring the
previous window on approval leaves rejection uncovered and can fail when
Windows refuses the handoff. The renderer only receives Y and N when it
has keyboard focus. Registering single letters globally could approve an
action while the user types into another application.

## Decision and trade-offs

On a real Windows desktop, show ordinary confirmations in a non-activating
orb. Bind Ctrl+Shift+Y and Ctrl+Shift+N only for a visible, pending request.
These combinations can briefly override application shortcuts. Advertise
them only when both registrations succeed. Keep the buttons available if
registration fails. Wait for key release before allowing input and discard
late callbacks when the request or window changes.

Explicitly opening the input enables focus and the local keyboard controls.
Keep the [keyboard handoff](2026-12-30-windows-keyboard-approval-focus.md)
for that path. Dictation review requires editable text and replacement
requires a separate deliberate gesture. Neither uses global approval.
The controller still checks request identity, takeover and the target.
The desktop WebSocket includes an optional boolean `hud_hotkey` on global
approval. It preserves the physical mouse baseline so a concurrent click
cannot be mistaken for a click on Allow. Existing mouse and web console
confirmations keep their own handling.

## Migration and rollback

Ship the renderer, preload, shell, Windows helper and daemon together.
Older daemons ignore the marker and retain their prior keyboard approval
behavior. Older clients can omit the field. Existing
settings, model actions, permissions and media routes require no migration.
Revert the desktop changes and restart to restore focused confirmations.
