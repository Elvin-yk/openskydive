# Restore Compact with automatic thinking for DeepSeek Flash

- **Date:** 2026-12-28
- **Status:** Accepted
- **Supersedes:** The new-preset choice in [Shared drawing intent](2026-12-28-share-drawing-intent-across-codecs.md)

## Context and evidence

The earlier drawing comparison favored native tools for multi-mark compositions.
For ordinary desktop control, the archived [Compact Auto](../../benchmarks/2026-12-28-realtime-bench-rtb2.json)
and [Tools Auto](../../benchmarks/2026-12-28-realtime-bench-rtb5.json)
jobs averaged about 6 and 56 output tokens per reported response, respectively.
The logs recorded seven format errors in 257 attempts and thirteen in 311.
Both scored zero passes. The builds, prompt histories and service timings
differed. The evidence supports testing a shorter output, with no claim
of better task accuracy.

## Decision and trade-offs

Use the existing Compact pixel codec and Direct automatic thinking for new
DeepSeek desktop presets and the next Realtime-Bench job. Keep the controller,
permissions, model, media recipients and action protocols unchanged. Automatic
thinking can select low effort for recovery turns. Retain native tools as an
explicit alternative for drawing. Always enabling low effort would spend
additional generation time even on straightforward actions.

## Migration and rollback

No configuration migration runs. Selecting Compact in Advanced saves
`openai_tool_calling=false` and `openai_json_format=compact`. An existing
explicit tool choice remains effective until changed. Select Tools and save
to restore the native function. For a code rollback, restore the DeepSeek
service preset and the matching benchmark adapter, tests and card together.
Keep earlier benchmark jobs separate.
