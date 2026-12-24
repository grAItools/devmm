# Glossary — the project's ubiquitous language

One entry per domain term, as the domain experts use it. Code, specs,
plans, and conversation all use these exact terms: when a term changes
here, the corresponding code identifiers are renamed in the same change,
and when the code needs a concept this file lacks, that's a missing
entry, not a private invention.

Entry format — term, domain meaning, code name only if it must differ:

```
- **Term** — what it means in the domain, one or two sentences.
  (code: `TermInCode`, only when it can't match the term itself)
```

This file is a **register**, like the decision register in
[`adr/README.md`](adr/README.md), and this is the one full statement
of its rule: new terms enter via a reviewed spec's **Glossary**
section, promoted here verbatim at `/spec` wrap-up (the Reviewer
checks each new entry against the spec that proposed it). Renaming or
redefining an existing term is its own PR, trunk-gated like the rest
of `development/` (see [`README.md`](README.md)).

The terms below are the **initial baseline**, transcribed from
[`devmm-design.md`](devmm-design.md) §3 when the glossary was
introduced. The promotion rule above governs everything after it: the
0.1.0 vocabulary predates the rule and none of the shipped work units
has a spec **Glossary** section to promote from, so a one-time
baseline is the only way the register can describe the code it is
supposed to govern. Later terms come through a reviewed spec.

## Terms

- **Device** — a specific piece of hardware that owns memory, identified by
  a device type plus an ordinal (`cuda:0`). Every buffer, stream and memory
  resource carries one explicitly; there is no ambient "current device" as a
  correctness mechanism. (code: `Device`, `DeviceType`)
- **Stream** — an opaque, ordered execution queue that allocations are
  sequenced against. Deliberately thin — a handle plus ordering primitives —
  because devmm never launches kernels. (code: `Stream`)
- **Memory resource** — the central abstraction: an allocator that hands out
  stream-ordered device memory, isomorphic to rmm's so the mental model
  transfers. devmm *wraps* these rather than implementing allocation
  strategies. (code: `DeviceMemoryResource`, concrete ones under `devmm.mrs`)
- **Adaptor** — a memory resource that wraps another to add behaviour
  (statistics, logging, limiting, callbacks) without changing the allocation
  contract. (code: `StatisticsAdaptor`, `LoggingAdaptor`, …)
- **Current memory resource** — the per-device default that `empty` and
  friends allocate from when no resource is passed explicitly.
  (code: `get_current_memory_resource` / `set_current_memory_resource`)
- **Device buffer** — an owning, untyped, stream-ordered allocation: bytes on
  a device plus the resource that allocated them, which it keeps a strong
  reference to so memory never outlives its allocator. (code: `DeviceBuffer`)
- **Layout** — a concrete, resolved arrangement of elements in a buffer:
  strides, alignment, and the padding implied by them. (code: `Layout`)
- **Layout policy** — a callable that, given shape, dtype and device,
  produces a `Layout`. The resulting layout keeps a reference to the policy
  that made it. (code: `LayoutPolicy`; shipped ones `RowMajor`, `ColMajor`,
  `Permuted`, `Aligned`, `DeviceOptimal`)
- **DType** — an element type mapping 1:1 onto DLPack's `(code, bits, lanes)`
  triple, duck-typed from NumPy dtypes and Array API strings without
  importing NumPy. (code: `DType`)
- **Tensor** — a minimal DLPack producer: dtype, shape, strides and offset
  over a device buffer, exposing the two protocol methods. This is devmm's
  export surface, not a compute type. (code: `Tensor`)
- **Device runtime** — the per-platform backend (CPU, CUDA, ROCm) that
  supplies the raw allocation, copy and stream primitives a memory resource
  builds on, discovered at runtime. (code: `DeviceRuntime`, `runtime_for`,
  `available_runtimes`)
