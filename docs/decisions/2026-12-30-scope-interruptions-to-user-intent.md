# Bind interruptions to the current task and input owner

- **Date** 2026-12-30
- **Status** Accepted

## Context and evidence

Virtual desktop runs stopped after three successful page turns, counted
alternating mouse buttons as the same action and treated a controller-held
button as a takeover. The desktop classified “画一个停车场” as a stop.
An unplugged control connection could report a successful stop, and a
continuous session could resume an old goal in the gap between silence
and the final transcript.

## Decision and trade-offs

Keep immediate explicit stops and physical takeover. Distinguish the
controller's own input from user input. Compare like actions within the
current instruction. Bound any additional repeated navigation and keep
the normal permission checks and step budget. Screen changes alone cannot
authorize an action. Use positive evidence for drawing edits and spoken
withdrawals. Tie spoken corrections to their original task and wait for
the final text or stop on timeout. Only report a stop once confirmed.

Turning off the guards would allow real loops and missed takeovers.
Treating every short phrase as an interruption loses normal requests.
Waiting for transcription adds latency when speech recognition is slow.

## Migration and rollback

For continuous sessions with separate transcription, the desktop includes
the existing utterance ID and connection revision on spoken stop messages.
The service verifies the task that was active at speech onset. Legacy
stops without these fields retain their existing behavior. An older
service may reject the scoped message, so the desktop reports the
failure and keeps manual Stop available.

The desktop may POST to `/api/sessions/{session_id}/stop` when the
control socket cannot confirm a manual stop. This route requires the
same credentials and origin as the existing local stop route. It refuses
another session. Older services return an error and the client warns the
user. Older clients can still use the original stop routes. No user
settings, model action schema or data destinations change.
Deploy the client and controller together. Revert the change and restart
both to restore the previous behavior, including its false stops and
the risk of premature resumption. No data migration is needed.
