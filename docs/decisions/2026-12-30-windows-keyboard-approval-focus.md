# Return keyboard focus after Windows approvals

- **Date** 2026-12-30
- **Status** Accepted

## Context and evidence

A Windows voice task received approval for a shortcut. The final keyboard
check cancelled it two milliseconds later. The log reported a user stop
without a stop request. A mouse click on the approval window could take
focus without recording the previous window. The log cannot establish
which keyboard check failed.

## Decision and trade-offs

For a pending keyboard confirmation, remember the external window when
the user activates the orb. Reuse the shell's existing Windows helper
to check the window and process and return focus only from the orb.
Keep the confirmation pending if the handoff fails. The controller still
checks the original observed window, task ownership and physical input.
Record a failed guard as its own interruption. Preserve explicit stops.

The extra focus check costs time on approval. A fixed delay cannot establish
which window has focus. Retrying a shortcut automatically could close the
wrong application. New task submission keeps its existing behavior.

## Migration and rollback

The HUD and preload exchange a pending request ID with the local shell.
No window handles are accepted from the renderer. The model protocol,
permissions, saved settings and media routes are unchanged. Older clients
can ignore unfamiliar stop reasons. Ship the desktop components together.
Revert the focus and reporting changes and restart to roll back. The
Windows coordinate type fix is independent.
