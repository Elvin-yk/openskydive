# Keep finished drawings until the user clears them

- **Date:** 2026-12-29
- **Status:** Accepted
- **Supersedes:** the display timeout after completion and the limit to the current task's marks in [`2026-12-27-observe-task-drawings.md`](2026-12-27-observe-task-drawings.md)

## Context and evidence

A finished drawing used the annotation timeout, which defaults to four seconds. In a trial on macOS the model spent 12 seconds planning a sun of 17 marks, the marks appeared within one second, and the drawing was gone four seconds later. The timeout suits a marker that points at a control. It does not suit a picture the user asked for.

Removing the timeout alone is not enough. The desktop client also cleared the overlay whenever a task started, stopped or failed and whenever its connection dropped. A bare "clear" went to the model as a desktop task, because only phrases that name annotations were local commands.

## Decision and trade-offs

- A drawing whose task completes stays on the screen until the user clears it or the application quits. Later tasks, failures and Stop leave it alone.
- Marks of a stopped or failed drawing still leave with their task. Marks on one or more controls keep the timeout, because they go stale when the window changes. The client cannot tell the two apart in native speech without a transcript, so it keeps those drawings.
- The user clears with the command in the tray or orb menu, or with a short request such as "clear" or "清除". The short form is a local command only while a finished drawing is on the screen or a drawing is in progress. It is not one while a question is open, when it can be the answer.
- During a later drawing task the selected model also sees the finished drawings, so that it can place new marks beside them. They do not count as marks of the new task. The image still goes to the same endpoint, and ordinary tasks do not send the drawings unless the platform capture already includes the overlay.
- The service holds the drawings in memory and sends them again to a window that reconnects. Nothing is written to a new file.

Replacing the previous drawing on each request was rejected because it removes a picture the user did not ask to remove. A longer timeout was rejected because no value fits. A drawing covers other windows until it is cleared, although clicks pass through it. Every overlay update carries the whole scene, so many uncleared drawings make those updates larger.

## Migration and rollback

No setting, action type or permission changes. `annotate_ttl_ms` keeps its meaning for all other marks. An older client ignores the new `kept` field on overlay items and clears the drawing when the next task starts. To roll back, revert this change. No saved data needs conversion.
