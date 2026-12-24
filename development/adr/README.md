# Architecture Decision Records (ADRs)

One file per architecturally significant decision, named
`NNNN-kebab-title.md` (zero-padded to 4 digits, append-only).

## When to write one

Write an ADR only when **all three** are true:

1. **Hard to reverse** — the cost of changing your mind later is meaningful.
2. **Surprising without context** — a future reader will wonder "why did they
   do it this way?"
3. **The result of a real trade-off** — there were genuine alternatives and you
   picked one for specific reasons.

Most decisions fail at least one test and need no ADR: reversible, obvious, or
uncontested choices belong in the code, the commit message, or the plan — not
here. When in doubt, leave it out; you can add the ADR the day the trade-off
actually bites. A new datastore, wire protocol, or auth model usually clears all
three bars; a library swap you could undo in an afternoon usually does not. For
a one-line operational fact that clears none of the bars, a decision-register
row alone is enough (see "ADR or register row?" below).

## Format (Michael Nygard)

```markdown
# N. <Decision title>

## Status
<Proposed | Accepted | Deprecated | Superseded by ADR M>

## Context
<What is the issue we're seeing that is motivating this decision?>

## Decision
<What we're going to do.>

## Consequences
<What becomes easier, harder, or different as a result?>
```

Supersession adds a new ADR that references the old one; the only edit the
old file receives is flipping its Status line to `Superseded by ADR M` —
its body is never rewritten. The full historical record is the value.

Optional: install [`adr-tools`](https://github.com/npryce/adr-tools) (single
shell-script binary) and use `adr new "<title>"` to scaffold the next file
with the correct number.

## Decision register

One row per decision that an agent escalated (a `DECISION-PENDING:` line in a
feature's `report.md`) or that a human granted outside an ADR (a tolerance, a
pin, a one-line operational fact). Rows are appended and their Status flipped
in place (`pending` → `accepted` / `rejected`); nothing else is edited.

Contract: every escalation marker lands in the same PR as its register row.
After merge the report freezes, so the marker line stays as history and
**this register alone** records the outcome — to see what is still open, scan
the table for `pending` rows, not the reports. The reviewer checks the
contract per change: a marker added in the diff without a row here is a defect.

A marker is the colon form **on its own line inside a
`development/work/*/report.md`**, under that report's "Decisions escalated"
heading. Location is what makes it a marker, not the text: this file, the role
subagents, `AGENTS.md`, the PR template and the harness guide all quote the
colon form as documentation, and a form-only test would flag every one of them
while burying a real escalation among the quotes. Scan report files, not the
whole tree:

```sh
git diff --unified=0 origin/main...HEAD \
  -- 'development/work/*/report.md' | grep -E '^\+.*DECISION-PENDING:'
```

The revision range is load-bearing, in two ways. A bare `git diff` compares the
worktree to the index, so on a committed branch it inspects nothing and the
check passes whatever the diff contains. And the range must be written as the
three-dot form above rather than substituting `"$(git merge-base origin/main
HEAD)"`: three-dot already resolves the merge base, so the two agree whenever
both work, but they fail differently. A ref that does not resolve — a fresh
repo before its first push, a shallow CI clone, a fork whose integration branch
is not `origin/main` — makes the substitution expand to nothing, degenerating
the range to `HEAD...HEAD`; the scan then finds no markers and is
indistinguishable from a clean result, which is the one outcome this check must
never fake. The three-dot form exits 128 with `fatal: bad revision` instead. If
your integration branch is not `origin/main`, name yours.

The register row is added by the **caller servicing the hand-back** — `/build`
step 5, which puts the question to the user and appends the row in the same
change as the marker. The Developer writes the marker and stops; it does not
append the row itself. Rows whose Source is an ADR or a direct human grant have
no marker by construction, and are equally valid.

| ID | Date | Decision | Status | Source | Evidence |
|---|---|---|---|---|---|
| 2026-07-p12-conformance-docs-release.1 | 2026-07-17 | Waive the T2 (CUDA) and T3 (ROCm) hardware gates for the 0.1.0 release; CPU CI plus the fake-api suites stand in. Maintainer sign-off extended the p12 spec's T3-only clause to T2. | accepted | [ADR 0003](0003-gpu-suite-waiver-for-0.1.0.md) | `0900acf` |
| 2026-07-p12-conformance-docs-release.2 | 2026-07-17 | Coverage thresholds for the release gate: ≥ 90% overall, ≥ 95% on `devmm._core` + `devmm._dlpack`, enforced by the `gate-coverage` CI leg. | accepted | [`development/testing.md`](../testing.md#coverage-targets) | `97cc5c9` |
| release-0.1.1.1 | 2026-12-25 | Waive the T3 (ROCm) hardware gate for the 0.1.1 release; T2 (CUDA) is met by the recorded manual run. | accepted | [ADR 0004](0004-rocm-suite-waiver-for-0.1.1.md) | `d0998c9` |

(ID = `<feature-slug>.<k>`, e.g. `2026-07-user-auth.1`. Source = the report
or ADR that raised it. Evidence = the PR/commit that settled it.)

**ADR or register row?** If the decision shapes structure — of the code, the
repo, or the process — and someone will later ask *why*, write an ADR and add
a register row whose Source points at it. If it is a one-line operational
fact, a register row alone is enough.
