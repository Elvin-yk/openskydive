# Direct fast/slow modes, frozen prefix compaction, role-aware safety, and zoom inspect

- **Date:** 2026-12-25
- **Status:** Accepted

## Context and evidence

Live 4K and isolated multi-arm Pareto benchmarks (`benchmarks/direct_pareto_live.py`) against `deepseek-flash` showed:

- On Batch A, `normalized` reached 100.00% success / 0.00% abort / 5593 ms P50 / 11644 avg tokens, while `baseline_tools` hit 83.33% success / 16.67% abort / 13885 avg tokens.
- `baseline_tools` achieved **46.14%** prompt-cache hit rate versus **24.15%** for `normalized` because `build_system_prompt` embedded the per-turn `Current step: {ctx.step}` counter inside Message 0 and `_prune_old_images` stripped every prior image on every turn, breaking prefix reuse.
- Multi-step runs still face two recurring risks: false `done` claims on partially completed multi-clause tasks or unchanged screens, and false-positive confirmations on read-only navigation controls (while missing Enter confirmation in messaging/terminal windows).
- Pure-vision small-target inspection lacked an optional crop-and-zoom box on `inspect`.

## Decision and trade-offs

1. **Frozen Message 0 prefix and hysteresis context compaction (`openskydive/providers/context_window.py`)**
   - Move `Current step` out of Message 0 into the per-turn user text so system prompts remain byte-identical across turns.
   - Replace naive sliding-window head dropping with append-only hysteresis compaction (`max_messages=19` / `high_ratio=0.90` -> `low_ratio=0.50`) that folds oldest complete turns into `[Compacted earlier turns]`.
   - Prior images in `_conv_messages` continue to be pruned (`keep_recent_frames=0`) so each turn sends only the current frame (plus optional `temporal_context` `prev_screen`); `context_window.py` keeps `keep_recent_frames` configurable for callers that opt into multi-frame retention.
   - Trade-off: avoids blowing up token cost on long tool histories while preserving prompt-cache reuse and complete turn structure.

2. **Risk-triggered System 2 visual completion verifier (`system2_verify_done`, default `"off"`)**
   - Keep System 2 off by default (`"off"`) until live Pareto benchmarks validate net value over direct single-turn verification.
   - When opted into `"auto"` (or `"always"`), run at most once per task on direct providers: a bounded low-thinking visual check before accepting `done` when objective risk signals fire (last action failed or left screen unchanged, or multi-clause task completed in fewer than 3 mutating steps).
   - Exit criteria to enable `"auto"` by default: strictly higher verified success rate than `normalized` with <= 10% P50 latency overhead on `benchmarks/direct_pareto_live.py`.
   - Trade-off: adds one extra model turn only on risky completions; fails open (`completed=True`) on verifier errors so outages never strand completed tasks.

3. **Local-UIA role-aware safety de-noising (`control_role`)**
   - Forward the locally verified UIA control role (never model-reported labels) to `SafetyPolicy.assess` and `TwoTierSafety.assess`.
   - In `balanced` non-`vision_only` mode, exempt read-only navigation roles from `"external"` false positives (never `"destructive"`, `"financial"`, or `"system"`), while requiring confirmation for `Enter` in messaging/email/terminal windows and `Ctrl+W` in terminals.

4. **Additive `inspect(x, y, to_x, to_y)` crop box and default-off pointer marker**
   - Extend `actions.v3` `inspect` with optional all-or-none `norm1000` crop coordinates (`x < to_x`, `y < to_y`), capped at 2 consecutive zooms, keeping bare `inspect` valid.
   - Keep `show_last_pointer_marker=False` off by default; when enabled, draw a hollow-center red crosshair only on a copy sent to the main decision model.

## Migration and rollback

- Existing saved configurations stay readable; `system2_verify_done` defaults to `"off"` (opt in with `"auto"` or `"always"`) and `show_last_pointer_marker` defaults to `False`.
- Disable System 2 checks via `system2_verify_done="off"`.
- Bare `{"type": "inspect"}` remains valid for older clients and gateways.
- Roll back by reverting the commits introducing `context_window.py`, the verifier hook, `control_role` forwarding, and optional `inspect` coordinates.
