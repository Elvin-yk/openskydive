# Offer per-action tools for Direct Flash

- **Date:** 2026-12-30
- **Status:** Accepted

## Context and evidence

The [Realtime-Bench trials](../EVALUATION.md#rtb8-real-time-results)
recorded three passes in rtb8 and four in rtb9, including an invalid
trial in rtb9. Both used per-action functions with reasoning on workflow
turns. The earlier Compact job had no passes. Effort, history and
instructions also differed. Low effort delayed some actions substantially.
In a later Life comparison, rtb43 used one current image and retained
receipts, reasoning and local feedback. It passed four of five tasks
once. No completed replication or real desktop accuracy estimate exists.

## Decision and trade-offs

Keep Compact Auto as the new-preset default. Offer split tools explicitly
for the official DeepSeek Flash Direct connection. Each ordinary proposal
uses one named function, validated against its fields and the existing
pixel action decoder. The controller still checks every action. A tool
receipt can accompany only its own subsequent observation. Restricted
turns use the existing scoped desktop tool. Drawing and editing retain
the draw tool. Requests stay on the selected endpoint. Unsupported split
requests fail explicitly.

Normal Direct Flash action requests keep the latest screenshot with text
history. Explicit temporal input, close-ups and separate completion review
can still provide other images. Replaying older images by default increases
input size and leaves competing coordinate frames. Dropping them can make
earlier visual details harder to recover. Always using Low would also
increase response time for simple controls.

## Migration and rollback

The Advanced output choice saves `openai_tool_calling=true` and
`openai_json_format=split_tools`. No existing configuration is rewritten.
Older clients do not recognize this extra format. Before downgrading,
choose Compact or ordinary tool calls and save. Both choices continue
to use the same service. Revert the Direct changes and their tests to
restore the previous history policy. No change to client actions,
gateway negotiation, capture permissions or media recipients is required.
