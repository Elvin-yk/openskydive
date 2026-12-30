# Change a finished drawing by voice

- **Date:** 2026-12-29
- **Status:** Accepted
- **Extends:** [`2026-12-29-keep-finished-drawings-until-cleared.md`](2026-12-29-keep-finished-drawings-until-cleared.md) and [`2026-12-28-share-drawing-intent-across-codecs.md`](2026-12-28-share-drawing-intent-across-codecs.md)

## Context and evidence

A finished drawing stays on the screen, but the user could only clear it or draw again. "Bigger" or "undo" went to the model as a request for the application in front. Three other rules made drawing by voice stop and start:

- Speech stopped a running drawing, like any other task. A drawing can take more than ten seconds, almost all of it planning, so users often speak before it ends.
- On a real desktop, mouse movement paused a running drawing until the user pressed Resume.
- No format could erase or change a mark. A small correction needed a whole new drawing.

The goal is to open the microphone once and then only speak: "draw a sun", "bigger", "to the right", "erase the mouth", "undo", "clear".

## Decision and trade-offs

- **The client carries out simple changes.** It resizes, moves, removes, undoes, redoes and clears drawings from the user's own words, without a model, a capture or input. It keeps the last 20 steps in memory. A drawing stays on the screen and keeps a minimum size.
- **Short requests refer to the drawing for 60 seconds.** Each change restarts the time. In this period "undo" and "bigger" mean the drawing, and a request the client cannot work out can change only the drawing. A request that names an application, a window or another desktop object, or that starts another task, goes the normal way and ends the period. Later, a request must name what was drawn, as in "make the sun bigger". Homophones that a recognizer writes for these commands count only for speech in this period.
- **Speech does not stop a free drawing.** The desktop client holds up to five transcripts and sends them one at a time when the drawing is finished. "Stop" still stops at once and drops them. If the drawing fails, the words remain as a draft, because without the drawing they could mean the application. Marks on controls and all other tasks still stop when the user speaks.
- **The mouse does not pause a free drawing.** A drawing sends no input, so there is nothing to take over. Every task that can send input keeps the guard. So do marks on controls. If a correction turns the drawing into another task, the guard applies from that moment.
- **The direct `draw` tool can change marks.** For a change, the prompt numbers the marks with their place and paint, and the tool also accepts `remove` and `change`. The client validates the whole call before it applies anything. A failed, stopped or rejected change restores the drawing. One change is one step to undo. The canonical action protocol, the Compact format and the gateway contract do not change, so these connections can add marks but not change them. The client says so instead of drawing something else.

The 60-second period can catch a request that was meant for the application. The effect stays on the overlay and one "undo" reverses it. A confirmation for each change was rejected because it doubles the number of sentences. Sending every change to the model was rejected because each would take seconds and cost tokens. A new `erase` action in the canonical protocol was rejected for now, since it would change the training and serving contract for a feature that only the direct tool has used.

Native speech without a transcript cannot use these requests. No endpoint, recipient, permission or recording changes. The model already received the finished drawings as part of the image. It now also receives the numbered marks and the request that made the drawing, never the words in a caption.

## Migration and rollback

No setting or saved data changes. The service adds `sketch` and `drawing_focus_ms` to its state, which older clients ignore. An older client still stops a drawing when the user speaks. To roll back, revert this change. A connection that uses Compact or JSON instead of Tools never offers `remove` and `change`.
