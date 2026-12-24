# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `tests/test_harness_deny_list.py` pins the verdict of the agent harness's
  destructive-command guard for 24 command shapes. The guard is template-owned,
  so `copier update` rewrites it wholesale and a regression would otherwise
  arrive as a clean, conflict-free update.

### Changed

- Repository layout: the agent-facing docs, ADRs and per-feature work units moved
  from `docs/` and `work/` into `development/`; `docs/` is now reserved for user
  documentation (`docs/api.md`).
- `README.md`: links to in-repo files are absolute, so they resolve on the PyPI
  project page as well as on GitHub.
- Agent harness updated to copier template `v0.7.0-5-gcd408a9` — the `v0.7.0`
  release plus the five fixes this adoption prompted upstream. Adds `report.md`
  per work unit, a decision register in
  [`development/adr/README.md`](development/adr/README.md), and a
  [glossary](development/glossary.md). The template's simplification wave drops
  eleven copier questions (`license`, `mode`, `pr_merge_strategy`, the
  `include_example_*` gates and others), folds the four role playbook skills into
  their subagent files leaving `design-principles` as the only skill, and
  replaces the per-type hand-back markers with one `HANDBACK(<kind>):`
  convention.
- The Claude Code Bash guard requires `python3` on `PATH` and denies every Bash
  call without it; `jq` is optional. See `development/tool-bootstrap.md`.

### Fixed

- Claude Code hooks no longer depend on `jq` alone: they read their payloads via
  `.agents/hooks/hook-input.sh` (`jq`, then `python3`) and branch on its exit
  code. Previously, on a host without `jq`, the destructive-command guard failed
  **open** — the pipeline's exit status was the matcher's, so every Bash call was
  allowed through unchecked — the `Stop` hook's `stop_hook_active` loop guard was
  silently defeated, and format-on-edit silently no-opped. The Bash guard now
  fails closed and names the remedy, and `SessionStart` warns when no parser is
  present.
- `PreToolUse` no longer blocks read-only commands that merely *mention* a
  deny-listed operation: `rm -rf`, `push --force` and `reset --hard` match only
  outside quotes, so `grep -rn 'rm -rf' .` passes while `cd x && rm -rf y` is
  still denied. The string a nested shell runs (`sh -c`, `ssh`, `eval`, `su`, or
  a pipe into a shell) is held to the same rules, and `push --force-with-lease`
  is allowed. `DROP TABLE` still matches
  anywhere — SQL has no unquoted form, so its mention and its use are
  indistinguishable.
- The `Stop` gate no longer skips when the hook payload reader fails: it runs
  `make verify` and reports a red result it cannot block, rather than ending the
  session with no gate having run. `hook-input.sh` now probes `jq` by running
  it, so a `jq` that resolves but is broken falls through to `python3` instead
  of failing the read.
- The decision-register scan in `development/adr/README.md` used
  `"$(git merge-base origin/main HEAD)"...HEAD`, which degenerates to
  `HEAD...HEAD` — reporting "no escalations" — whenever `origin/main` does not
  resolve. It now uses the three-dot form directly, which resolves the same
  merge base and exits 128 on a ref it cannot find.

## [0.1.1] - 2026-12-25

- The ROCm (T3) hardware suite is **waived for this release** per
  [ADR 0004](development/adr/0004-rocm-suite-waiver-for-0.1.1.md): ROCm code paths are
  still validated only through the fake-API suites. The CUDA (T2) suite has run
  on hardware.

### Added

- `gpu-test-cuda` extra and `make test-gpu-cuda` to run the CUDA (T2) hardware
  suite, with the setup recipe in [`development/testing.md`](development/testing.md#running-the-cuda-gpu-suite-on-hardware).
  First hardware run recorded in [ADR 0003](development/adr/0003-gpu-suite-waiver-for-0.1.0.md).

### Fixed

- `integrations.numba`: `DevmmEMMPlugin` passes the device pointer as a
  `ctypes.c_void_p`, the only type numba-cuda ≥ 0.30 converts to a driver
  pointer.

## [0.1.0] - 2026-07-17

- Repository layout: the package lives at `src/devmm/` (src-layout); imports
  and wheel contents are unaffected.

First release: a uniform, pure-Python, zero-dependency interface for
allocating and managing device memory across CPU, CUDA and ROCm, exporting
every allocation as a DLPack ≥ 1.0 producer.

- GPU hardware test suites (CUDA T2, ROCm T3) are **waived for this release**
  per [ADR 0003](development/adr/0003-gpu-suite-waiver-for-0.1.0.md): no GPU runner
  has executed them yet, so GPU code paths are validated only through the
  fake-API suites on CPU-only CI. The suites ship skip-gated behind the
  `gpu_cuda`/`gpu_rocm` markers (`DEVMM_GPU=cuda|rocm` opts in).

### Added

- `devmm.empty` / `devmm.empty_like` allocate a `Tensor` (a DLPack-exportable
  view over an owning, stream-ordered `DeviceBuffer`) with layout control at
  allocation time.
- `Device`/`DeviceType` (DLPack device codes verbatim), `DType` (DLPack
  `(code, bits, lanes)` with NumPy/Array-API constructors), and first-class
  `Stream`s with the `DEFAULT`/`LEGACY_DEFAULT`/`PER_THREAD_DEFAULT`
  sentinels.
- `Layout`/`LayoutPolicy` with the shipped policies `RowMajor`, `ColMajor`,
  `Permuted`, `Aligned` (stride padding + base alignment) and
  `DeviceOptimal`.
- `DeviceMemoryResource` ABC (rmm-isomorphic `allocate`/`deallocate`) with
  the `StatisticsAdaptor`, `LoggingAdaptor`, `LimitingAdaptor` stack and
  `CallbackMemoryResource`.
- Concrete memory resources: `mrs.cpu` (`BytearrayMemoryResource`,
  `MallocMemoryResource`, experimental `NumpyHandlerMemoryResource`),
  `mrs.cuda` (`CudaRuntimeMemoryResource`, `RmmMemoryResource`,
  `CupyAllocatorMemoryResource`), `mrs.rocm` (`HipRuntimeMemoryResource`,
  `HipmmMemoryResource`).
- Per-device current-MR registry: `get_current_memory_resource`,
  `set_current_memory_resource`, and the `contextvars`-scoped
  `using_memory_resource`.
- Device runtimes with lazy discovery (`available_runtimes`,
  `runtime_names`, `runtime_for`), the `DEVMM_RUNTIME` override, the
  `devmm.runtimes` entry-point group, and platform-keyed CUDA/ROCm probes
  with `rmm`-module disambiguation.
- DLPack 1.1 export: versioned + legacy capsules with version negotiation,
  read-only flag, `stream=` consumer handoff through runtime events, and
  `BufferError` refusals per the protocol.
- Integrations (explicit, restorable `install()` arrows):
  `integrations.numpy` (NEP-49 handler), `integrations.cupy`
  (`set_allocator` bridge), `integrations.numba` (`DevmmEMMPlugin`),
  `integrations.rmm` (per-device resource bridge).
- Public testing utilities: `devmm.testing.mr_conformance`,
  `devmm.testing.dlpack_conformance`, and `RecordingMemoryResource`.

[Unreleased]: https://github.com/grAItools/devmm/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/grAItools/devmm/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/grAItools/devmm/releases/tag/v0.1.0
