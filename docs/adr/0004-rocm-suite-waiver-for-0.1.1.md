# 4. ROCm suite waiver (T3) for the 0.1.1 release gate

## Status

Accepted — signed off by the grAItools maintainer on 2026-12-25.

## Context

[ADR 0003](0003-gpu-suite-waiver-for-0.1.0.md) waived the CUDA (T2) and ROCm
(T3) hardware suites for 0.1.0 only, so 0.1.1 needs its own answer for both.

- **T2 has run.** ADR 0003's manual-run record (2026-07-18) shows 41 passed and
  1 skipped on real hardware. The package source has changed since only in the
  comments of `integrations/numba.py` and in the version number.
- **T3 has never run.** No ROCm hardware is available to the project.

0.1.0 ships a Numba plugin that does not work with numba-cuda ≥ 0.30. The fix is
on `main`, and holding it for ROCm hardware would leave CUDA users with the
broken plugin. 0.1.1 changes no ROCm code.

## Decision

Release 0.1.1 with T2 satisfied by the recorded manual run and **T3 waived**, on
ADR 0003's terms: the waiver covers this release only, the ROCm suite stays
unmodified and skip-gated, and a T3 failure found later blocks the next tag.

## Consequences

- ROCm support in 0.1.1 is still validated only by the fake-api suites; the
  changelog says so.
- The next release needs a T3 run or another signed-off waiver.
