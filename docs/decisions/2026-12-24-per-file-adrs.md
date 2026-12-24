# Replace sequential DECISIONS.md with conflict-free per-file ADRs

- **Date:** 2026-12-24
- **Status:** Accepted
- **Supersedes:** Single-file sequential numbering workflow in [`../DECISIONS.md`](../DECISIONS.md)

## Context and evidence

`docs/DECISIONS.md` (introduced on 2026-12-16 in commit `1bb525c`) grew to 181 entries (`D001–D181`) across 121 commits in 6 active development days (including 60 entries on 2026-12-23 alone). Two structural problems emerged:

1. **Guaranteed merge conflicts.** Parallel branches and worktrees all appended `max + 1` to the tail of one file (for example, `featherL/test` and `origin/main` collided on `D174–D177`), forcing manual renumbering and cascading anchor edits in `docs/ARCHITECTURE.md` and `docs/ROUTES.md`.
2. **ADR-as-changelog bloat.** Routine fixes and parameter tweaks occupied full decision entries, burying genuinely hard-to-reverse architectural choices and inflating document context.

## Decision and trade-offs

- Freeze [`../DECISIONS.md`](../DECISIONS.md) at `D181` as a read-only historical archive so all existing markdown anchors keep resolving.
- Store new major decisions as standalone files under `docs/decisions/YYYY-MM-DD-<short-kebab-slug>.md` with no global sequential IDs.
- Narrow the ADR trigger threshold in [`../../AGENTS.md`](../../AGENTS.md) to protocol/action schema versions, default routes or data/media destinations, safety/permission models, training base models, and release acceptance criteria. Leave routine fixes, tuning, and refactors to commit/PR descriptions.
- Stop embedding new decision-ID footnotes in `docs/ARCHITECTURE.md` and `docs/ROUTES.md`.
- Enforce the archive freeze and filename convention in [`../../tests/test_maintenance_contract.py`](../../tests/test_maintenance_contract.py).

**Trade-off:** Per-file ADRs lack a single total ordering number across concurrent branches; the date prefix and git/PR history provide sufficient ordering without coordination conflicts.

## Migration and rollback

No runtime, config, or wire protocol changes are required. All legacy `D001–D181` anchors remain valid in `docs/DECISIONS.md`. To roll back, revert this commit and re-open `docs/DECISIONS.md`.
