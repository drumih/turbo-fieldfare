# TT-145 campaign plan: numerics-transparent decode publication

**Status: owner-authorized 2026-11-28 (tracker `bbfbd90`); pre-implementation.**
This is the deliberate-numerics redesign the TT-145 row awaited. The 2026-11-28
rejection (`3afb0eba`, `docs/perf-baseline-2026-11-28.md`) proved every act value
shipped-equivalent (byid = full = subset, pinned by `MoEPhase1ProbeTests`) — the
deterministic divergence came from the schedule changing **when values are
published**, not what is computed. The campaign therefore changes GPU execution
order only, and makes every publication point order-independent.

## The mechanism (evidence map)

Shipped per-layer order: `tailCB` settle → router readback → `planRoutedExperts`
→ hit/miss partition → hit-pass commit → miss I/O → early miss fixup → `routedCB`
(phase-1 remainder + phase-2 + tail) → publication
(`finishPendingRoutedCommand` → `markStagedMetalPlanResident`).

The rejected byid-early schedule moved five things: the expert **address table**
replaced the token-ranked arg buffer; phase-1 **committed before the router
readback**; plan publication went **one step stale**; the **hit pass was dropped**
on all-hit layers; the fail-closed guard compared the classification kernel's miss
set against the stale plan. Divergence from decode step 2; the discriminator was
the hit pass's presence itself.

**Where the hit-pass outcome feeds VALUES (the sites the redesign must make
order-independent):**
- `moeActs` `[topK*F] fp16` — written by hit-subset / miss-fixup / full kernels,
  half-cast at `moe.metal:851,904`; read by the phase-2 reduce.
- `moeHitActiveSlots` / `moeMissActiveSlots` — which slots each subset kernel
  computes (`writeActiveSlots`, DecodeMoEFinalize.swift:93-96).
- The routed argument buffer — fresh per plan OR the runner-wide
  `reusableRoutedArgBuffer` re-encoded in place (hazard note MoE.swift:402-404);
  per-slot pointer values differ by residency and by whether the hit pass ran.
- `residencyTable` — CPU-published device buffer (`Residency.swift:351-367`) read
  by `moe_classify_expert_residency`; its publication timing moves with
  `finalizeRoutedExpertStagingTransfer` (DecodeMoEFinalize.swift:53).
- Slot bytes: staging→slot blit + eviction/refill decide which expert's bytes a
  slot holds (`shouldEvictSlot`, Residency.swift:174-192).

## The invariants the redesign must guarantee

(a) **Phase-1 inputs fixed at commit**: every slot a committed command buffer
reads is pinned (extend the pin/generation guard `Residency.swift:203-213` to
pre-readback commits — the lease must cover every reader), `routedX` settled
(tailCB wait before commit), and no in-flight rewrite of
`reusableRoutedArgBuffer`.
(b) **Readback-driven eviction/refill must not mutate a slot an in-flight
phase-1 reads.** Correction from the code (2026-11-28): eviction already honors
pins — the victim filter is `slotPinCount[$0] == 0`
(`PreadExpertStreamer+Plan.swift:65`) — so the missing pieces are: the lease is
taken post-readback today (`ModelExpertIO.swift:201`) and must move to
**before** the early commit against the stale plan's slots; and a stale pin
shrinks the `evictable` pool, so the plan-time guard
(`candidateMisses.count <= evictable.count`, Plan.swift:67) can fail a later
layer — the redesign needs an explicit starvation policy (hold the layer on the
shipped path rather than fail; the stale lease drops one step later). Residency
publication stays strictly after slot bytes finalize
(`markPlanMissesResident`, Residency.swift:294-315) for the shipped path; the
early kernel reads the classification from the table as published at
reservation time (invariant 3 below).
(c) **All promotion/rounding stays at the kernels' half casts** — already pinned
act-equal; the golden gate is the arbiter.

## The redesign (minimal)

1. Keep the shipped publication order **bit-for-bit**; change only GPU execution
   order. Phase-1 commits early only after slot reservation + pin for the stale
   plan's slots, with the residency table already reflecting them — residency is
   published at reservation-commit time, not at finalize.
2. Route early phase-1 through the **byid kernel** (`moe.metal:857-905`, kept on
   main) reading a per-layer **frozen address table** built from pinned slots —
   no arg-buffer rewrite in flight.
3. Publication (residencyTable, active-slot buffers, staging finalize) executes
   at the shipped relative order on the GPU regardless of when phase-1 commits.
4. Guards: the fail-closed classification check stays
   (`RealForwardRunner+DecodeMoEHelpers.swift:20-26`) plus golden text identity.

Files: `moe.metal`, `RealForwardRunner+DecodeMoE{,Phase1,Finalize}.swift`,
`PreadExpertStreamer+Residency.swift`, `MoE.swift` (and the Ornith35B4Bit
variant mirrors). Reusable on main: the byid kernel, `MetalMoEPhase1Probe.swift`
+ `MoEPhase1ProbeTests` (act pins), the four-control handoff
(`runnerRuntime(from:)`, `RuntimeConfigurationHandoffTests`).

**Riskiest invariant: (b)** — stale-planned eviction vs an in-flight
pre-readback phase-1 reading slot bytes; the demonstrated failure
("prefetch-ring hit the device table cannot see"). Pin-generation coverage of
every committed reader is the only defense.

## Acceptance bar

- The two golden baselines **byte-identical without re-baselining** — the
  redesign claims bit-identical tokens, so a mismatch is a defect, not a new
  baseline. (The owner authorized deliberate numerics; the first bar is still
  identity, and only a demonstrated, isolated, unavoidable divergence may be
  re-baselined with the owner's record.)
- The paired benchmark (position-balanced 256-token pairs, interleaved, the
  2026-11-28 method) against the shipped default — adopted only if not slower
  and byte-identical.
- The fail-closed guard fires closed on injected disagreement (test).
- `MoEPhase1ProbeTests` stay green (acts pinned).

## Steps

1. Pin-generation lease covering pre-readback readers (Residency.swift) +
   unit test for the stale-plan eviction race.
2. Per-layer frozen address table + byid phase-1 commit-after-pin
   (DecodeMoE/Phase1) behind the existing `TINYTITAN_DECODE_EXPERT_EXECUTION`
   control surface — default OFF.
3. GPU-ordered publication (residency at reservation, finalize order kept).
4. Golden identity + probe tests on the OFF path (must be untouched).
5. The ON-path golden + paired benchmark; adopt or close Won't Do with the
   record.
