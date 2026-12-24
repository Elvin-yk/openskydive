# Architecture decision records

New major decisions live as individual files in this directory named:

```text
YYYY-MM-DD-<short-kebab-slug>.md
```

Do **not** assign global sequential IDs (`Dxxx`) and do **not** append to the frozen historical archive [`../DECISIONS.md`](../DECISIONS.md) (`D001–D181`).

## When to write an ADR

Write an ADR **only** for major, hard-to-reverse changes:

- Wire protocol or canonical action schema versions
- Default route, data/media destination, or privacy boundaries
- Safety or permission model changes
- Training base model or release acceptance-criteria changes

Routine fixes, heuristics, parameter tuning, and incremental refactors belong in commit messages and pull-request descriptions, not in ADRs.

Keep [`../ARCHITECTURE.md`](../ARCHITECTURE.md) and [`../ROUTES.md`](../ROUTES.md) focused on current behavior; do not embed new decision-ID footnotes in prose.

## Template

```markdown
# <Short imperative title>

- **Date:** YYYY-MM-DD
- **Status:** Proposed | Accepted | Superseded by `<file>.md`
- **Supersedes:** `<file>.md` or legacy anchor in `../DECISIONS.md` (optional)

## Context and evidence

What concrete problem or measurement triggered this change?

## Decision and trade-offs

What did we choose, what alternatives were rejected, and what costs do we accept?

## Migration and rollback

How do existing configs/clients migrate, how can the change be disabled, and how do we roll back?
```
