# Decode baseline and stall map, 2026-11-28

Machine: base 8-core M3 MacBook Pro, 24 GB, macOS 27.2.1, Swift 6.4.2,
`swift build -c release` (portable arm64 baseline). Load average 2.6-3.2,
swap ~0.9 GB, no Chrome. Golden identity first:
`tools/golden-baseline.sh --check ornith-4` -> `ok — output identical to baseline`.

## Decode throughput

Greedy, chat-framed prompt, one process per run.

| install | new tokens | decode tok/s |
| --- | ---: | ---: |
| Ornith 1.5 35B-A3B 4-bit | 128 | 15.1-15.6 |
| Ornith 1.5 35B-A3B 4-bit | 256 | 15.4-16.5 |
| Ornith 1.5 35B-A3B 4-bit | 512 | 16.9 |
| Inkling 2 Mini UD-Q4_K_XL | 128 | 10.3 |
| Inkling 2 Mini NVFP4 | 128 | 3.1 |

The recorded reference for Ornith's 160-slot profile is 20.55/21.04 tok/s
(`ModelProfile` table comment, 2026-09-05). This host reads ~15.5-16.9.

## Where the time goes (Ornith, 128 tokens, `TINYTITAN_KERNEL_STATS=1`)

- GPU busy **43.8 ms/token**, decode occupancy **62%** — ~38% of decode is
  GPU idle in gaps between command buffers.
- Expert I/O: 96.9% hit at 512 tokens, **16.8 MiB/token** read, p99 load 4 ms,
  `io_hidden_pct=100`.
- Largest GPU idle transitions, per token:

| transition | ms/token |
| --- | ---: |
| `shared_expert -> moe_phase1_2_routed` | 11.16 |
| `moe_phase1_hit -> moe_phase1_miss_fixup` | 11.12 |
| `shared_expert -> moe_phase1_hit` | 4.13 |
| `moe_phase2_routed -> attn_norm_qkv` | 1.45 |

The second row is the on-demand miss wait: about ten misses per token at the
p50 1 ms load, after the phase-1 hit pass has finished. The first is host
encode/scheduling between the shared-expert and routed command buffers.

## Defaults and knobs measured (paired where it matters)

| knob | result |
| --- | --- |
| expert cache 160 slots (default) vs 192 vs 256 | 160 best (16.0 median); 192 15.3; 256 11.7 |
| predictive prefetch on vs off | wash (16.06 vs 16.03) |
| prefetch ring depth 1/2/3 | wash (16.3 / 16.2 / 16.1) |
| `--kv-bits 8` vs `4` | wash (15.4-15.6) |
| `--prefill-chunk` 512/1024/2048/4096 | wash on decode (15.4-15.6) |
| `--rdadvise` default/bounded/adaptive/off | wash (15.8-16.0) |
| pinning on vs `TINYTITAN_NO_PIN=1` | pinning +5% (16.5 vs 15.7) |
| native M3 build (`tools/build_m3.sh`) vs portable | identical (15.5) |

## Micro-benchmarks (`TinyTitanBench`, 300 iterations, quiet GPU)

| arm | GB/s |
| --- | ---: |
| `baseline` (QKV GEMV) | 62.7-74.7 |
| `gdn_inproj` | 66.7-74.8 |
| `head_affine8` | 74.7-76.5 (recorded 89.9) |
| `head_int4` | 75.8-77.0 (recorded 91.5) |
| `moe` | 28.3-39.6 — **not trustworthy**, see below |

**Defect found while measuring:** every routed-MoE bench arm writes an
all-zero `acts` buffer (`acts_fnv=bcc31dc5` is FNV-1a over 8,192 zero bytes),
including `moe_phase1_{r16,v2,subset}` and the specialized pipeline. Binding
the declared `io_status` buffer and `useResource` on the blobs did not change
it, so the harness or the kernel's shape binding is wrong; the `moe` GB/s and
the `gpu.routed_moe_gbps` row it feeds are therefore unverified.

## Fix 1 — the implicit context default (AUD-0121)

The host asks for 262,144 tokens unless `--max-context` is given. Both Inkling
plans capped that at 128K only when `--ram-budget` was also set, so the default
run allocated twice the KV window and took the memory the expert cache needs.

The cap now applies whenever the window was not explicit. Paired on the same
prompt and 128 new tokens:

| install | before | after |
| --- | ---: | ---: |
| Inkling 2 Mini NVFP4 (default flags) | 3.06 | **7.94, 7.95** |
| Inkling 2 Mini UD-Q4_K_XL (default flags) | 10.26 | **10.45, 10.51** |

`tools/golden-baseline.sh --check inkling2-nvfp4` and
`--check inkling2-gguf-q4` both report `ok — output identical to baseline`.
An explicit `--max-context 262144` is still honoured; two tests per plugin pin
the implicit cap and the explicit request.

## Fix 2 — the Q4 install's expert-slot default (AUD-0123)

The no-budget plan capped slots at 8 GiB (69 slots for the Q4 install). A paired
run on this 24 GB M3 measured 96 slots at **12.1-12.6 tok/s** against 69 at
10.5; 112 slots already pushed the process into swap (3.6). The default now
picks 96 when its planned footprint fits the GPU's working set, and keeps the
8 GiB fallback when it does not, so a smaller Mac does not page.

| install | before | after |
| --- | ---: | ---: |
| Inkling 2 Mini UD-Q4_K_XL (default flags) | 10.45-10.51 | **12.56, 12.61** |
| Inkling 2 Mini NVFP4 (unchanged) | 7.94 | 7.94 |

`tools/golden-baseline.sh --check inkling2-gguf-q4` reports
`ok — output identical to baseline`; two tests pin the 96-slot default and the
small-working-set fallback.

## Inkling: the KV precision is the biggest single lever

Both Inklings are read at the shipped default `--kv-bits 8`. The NVFP4 install
does not merely lose a few percent:

| install | kv-bits | new tokens | decode tok/s |
| --- | ---: | ---: | ---: |
| Inkling 2 Mini NVFP4 | 8 (default) | 32 | 3.6 |
| Inkling 2 Mini NVFP4 | 4 | 32 | 8.1 |
| Inkling 2 Mini NVFP4 | 16 | 32 | 0.8 |
| Inkling 2 Mini UD-Q4_K_XL | 8 | 64 | 10.7 |
| Inkling 2 Mini UD-Q4_K_XL | 4 | 64 | 11.2 |

The recorded README figure for NVFP4 is 8.1 tok/s, i.e. what the 4-bit cache
gives — so the 8-bit cache path (`kv_finish_q8` / `attention_*_q8`) is the
outlier, not the machine. Its output is coherent (`kv-bits 4` answers "Paris"),
but 4-bit KV is a precision change and cannot become the default without the
quality evidence the profile table asks for.

## Ornith: overlap attempts measured, none wins yet

Paired 256-token rounds, `TINYTITAN_KERNEL_STATS=1`, same prompt:

| configuration | busy share of decode | decode tok/s |
| --- | ---: | ---: |
| host sync, deferred submit (shipped) | 61.7-61.8% | 16.52-16.57 |
| event sync, immediate submit | 61.5-61.9% | 16.52-16.59 |

Moving the demand fetch **before** the phase-1 hit encode (always-immediate with
host sync) made it worse -- 59.9-60.1% busy and 16.12-16.18 tok/s -- so the
shipped deferred point is the better one and the change was reverted. Neither
`TINYTITAN_ROUTER_TOPK_SIMD=0`, `TINYTITAN_ATTN_SIMD_PARTIAL=0`, both off, nor a
4K window with 192/224/256 slots beat the default (15.4-16.5 tok/s; 256 slots
13.9).

The two gaps remain: the ~11 ms/token demand miss wait after phase-1 hit, and
the ~11 ms/token host encode between the shared-expert and routed buffers. The
next attempt has to pipeline host encoding across layers, not reorder the fetch.

## Why Ornith's remaining gap is not a fetch-order bug

The decode loop already pipelines across layers: at the top of layer L+1 it
encodes that layer's attention while layer L's routed buffer is still queued.
The unoverlapped window is *inside* a layer: after the tail buffer's router
readback, the host encodes the routed buffer, whose phase-1 expert pointers
cannot exist before that readback. Reordering the fetch (before or after the
hit pass) was measured both ways and lost. Raising occupancy from 62% therefore
needs the expert ids earlier than the router produces them (speculative
routing) or a different decode schedule, not another knob.

The routed-MoE benchmark's zero output was narrowed too: with the argument
encoder and the declared `io_status` bound, Metal validation is clean and the
kernel still writes zeros; a probe placed as the kernel's **first** statement
(`acts[9] = 123`) never appears, so the executed function is not the bundle's
`moe_phase1_gate_up_act_u16load` text despite the pipeline resolving that name.
The harness needs its own minimal kernel test before its GB/s can be trusted.

## The routed-MoE phase-1 arm works again

`logit.metal`-style probes showed the old arm's kernel ran but read a zero blob
through a non-null pointer. A new arm (`MetalMoEPhase1Probe.swift`) reuses the
sequence `MoEPhaseOneKernelTests` proves — one blob per slot, the function's own
argument encoder, `io_status` bound, production function constants — and reports
a real activation hash:

| kernel | GB/s at 1,000 iterations | acts FNV |
| --- | ---: | --- |
| `moe_phase1_gate_up_act_u16load` (16 rows) | 50.4 | a1f729c5 |
| `..._r16` | 72.3 | a1f729c5 |
| `..._r8` | 72.9 | a1f729c5 |
| `..._v2` | 71.6 | a1f729c5 |

The eight-row kernel therefore looked ~45% faster in isolation. Switching the
engine to it (and dispatching 8 rows × 256 threads) was paired for real, 256
tokens, three interleaved rounds:

| phase-1 kernel | decode tok/s | busy share |
| --- | ---: | ---: |
| 16-row (shipped) | 16.40, 16.47, 16.49 | 61.3–61.6% |
| 8-row | 16.44, 16.40, 16.43 | 60.6–60.8% |

A wash, so the engine was reverted. Phase 1 is ~2 ms of a 60 ms token; the
micro-benchmark difference is isolated-kernel occupancy, not token latency.

## The encode window is 30 us, not 11 ms (the hypothesis, falsified)

The routed command buffer is re-encoded per layer on the host, after the router
readback. The plan above assumed that window was the ~11 ms/token gap between
`shared_expert` and the routed phase-1. `TINYTITAN_LAYER_TRACE` says otherwise,
per layer:

```
body_us=3947 wait_us=624 io_us=2530 cb1_us=207 cb2_us=33
gpu_attn_us=322 gpu_tail_us=86 gpu_routed_us=227
```

`cb2_us` -- encoding phase 1 and phase 2, argument buffer included -- is 28-43
us, and the whole body's GPU work is ~0.6 ms. The layer's cost is `io_us`
(1.2-2.8 ms), the demand expert read, and `wait_us`, the previous command
buffer. So an encode-before-readback change would save ~1.2 ms/token, not 11,
and the direct-mapped slot table is not the lever it looked like.

The miss side is already close to its floor: over a 32-token trace the routed
misses were **989 of 9,920 slots (10.0%)**, ~25 experts/token. Raising the cache
re-measured as a loss, not a win (two interleaved rounds, 128 tokens, one quiet
machine):

| slots | cache | decode tok/s |
| ---: | ---: | ---: |
| 160 (default) | 10.55 G | 15.26, 15.37 |
| 192 | 12.66 G | 15.15, 15.29 |
| 224 | 14.77 G | fails to complete |

Fewer misses did not buy time, so the reads are largely hidden and the
remaining ~23 ms/token of idle is per-layer dependency and commit latency
distributed over 40 layers (~0.3-1 ms each) -- the `moe_phase1_hit ->
miss_fixup` item is the front range of a miss landing, ~1.06 ms per layer that
has one. Closing it means fewer command-buffer round trips per layer or a
GPU-decided all-resident fast path, not a knob.

## The expert-id addressed phase-1 kernel

The enabler for any encode-before-readback design is a routed pass whose blob
choice does not depend on the token: `moe_phase1_gate_up_act_u16load_byid`
takes a **device address table** (one `ulong` per expert id, 256 entries) plus
the router's id buffer, instead of `RoutedBlobs`, which is indexed by slot rank.
A 256-entry array of `device` pointers inside `RoutedBlobs` does not work here:
the runtime reflects that struct as 16 entries (128 bytes), so the table is a
plain `MTLBuffer` of addresses and the kernel casts one to a pointer.

Measured against the shipped kernel over the same synthetic experts, byte for
byte:

| kernel | GB/s at 1,500 iterations | acts FNV |
| --- | ---: | --- |
| `moe_phase1_gate_up_act_u16load` | 57.5-60.0 | a1f729c5 |
| `..._u16load_byid` | 59.4-59.7 | a1f729c5 |

Identical hash, identical bandwidth: the extra 8-byte table load per row is
free inside the kernel. `MoEPhase1ProbeTests` pins both properties.

## The resident pre-encode: built, measured, rejected

The plan's remaining lever was to commit routed phase 1 *before* the router
readback, so an all-resident layer never waits for the host. It was built and
measured (AUD-0126), and it loses. The three things worth keeping are the
measurements.

**1. A `bytesNoCopy` buffer's `gpuAddress` is not a usable device pointer.**
The expert streamer wraps each slot as
`device.makeBuffer(bytesNoCopy: posix_memalign(...), .storageModeShared)`.
A kernel that follows such an address read back zeros while the CPU saw real
bytes: a synthetic expert laid out exactly as production (`MoEPhaseOneKernelTests`
layout) produced `act = 0` at every resident position, and a probe of
`base[0] + gate + up` returned 0 with a base address that matched the plan's
own `buffer.gpuAddress + offset` **exactly**. A focused test repeating the read
through a table of `gpuAddress` values for wrapped buffers also read zero, while
the same kernel reading a `makeBuffer(length:)` blob produced the shipped
activation hash. So a resident-routed kernel has to be handed one *bound* buffer
plus slot offsets, not absolute addresses.

**2. That is buildable — the pool is one buffer away — and it still loses.**
Slots were pooled into one allocation and one buffer (`slotBufferOffsets[slot] =
slot * allocationSize`, base 2 MiB aligned, per-slot offsets page aligned), with
the kernel binding the pool and computing `pool + offsets[residency[e].slot]`.
Golden identity holds, and the pooled layout alone is neutral (16.39/16.41/16.37
against 16.18/16.42/16.49 before it). With phase 1 committed *after* the router
readback the pre-encode is a straight loss:

| arm | decode tok/s | busy share |
| --- | ---: | ---: |
| shipped (readback first) | 16.18 / 16.42 / 16.49 | 61.2-62.5% |
| resident pre-encode, late commit | 15.75 / 16.04 / 16.07 | 52.5-53.3% |

Committing it *before* the wait -- the whole point -- produces wrong text
intermittently, with `moe_acts` identical for the dumps that were compared, so
the fault is an ordering hazard in the routed pipeline rather than arithmetic.
Both were reverted; the tree is golden-identical at `27b42116`.

**3. Why the expected win was not there.** The 0.34 ms/layer `shared_expert ->
routed` gap is not the host encode (30 us). Committing the same dispatch at the
same point in the queue, just without a readback in front of it, changed wall
time by less than the cost of the extra command-buffer boundary -- so the gap is
the demand read and the previous command buffer, exactly as the falsified-hypothesis
section says. A per-layer hidden dependency, not a host round trip.

## The LFU use cap, re-run clean: no default change

At `86e93492`, portable release, seven fresh CLI processes ran `AB / BA / AB / A`
with the same 22-token chat prompt and 256 greedy tokens. `A` cleared
`TINYTITAN_EXPERT_USE_CAP`; `B` set it to 3. Both arms set
`TINYTITAN_EXPERT_PROFILE=0`, `TINYTITAN_PREFILL_ANE=off`,
`TINYTITAN_RUNNER_STATS=1` and `TINYTITAN_KERNEL_STATS=1`. Every command exited
0. Load average after the arms was 2.28-2.99, memory free 82-83%, and every
response had SHA-256 `0462122d968b87d21ce543361a6025ded18c35e5de454957119ea25957fdcb53`.

| pair | uncapped decode | cap 3 decode | cap - uncapped | busy share, uncapped / cap 3 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 16.97 s, 15.084 tok/s | 16.27 s, 15.733 tok/s | +0.649 (+4.3%) | 62.9 / 63.7% |
| 2 | 16.08 s, 15.916 tok/s | 16.61 s, 15.411 tok/s | -0.505 (-3.2%) | 64.7 / 63.6% |
| 3 | 16.43 s, 15.583 tok/s | 16.06 s, 15.944 tok/s | +0.361 (+2.3%) | 64.2 / 64.9% |

The final uncapped drift arm took 17.30 s (**14.794 tok/s**, 62.2% busy), so the
four identical controls spanned 14.794-15.916. The mean paired delta is +0.168
tok/s (+1.1%), with only two of three pairs positive; that is not larger than
the control spread. The mechanism counters do not rescue it: cap-minus-control
miss deltas were +52, -35 and +21, and read-MiB deltas +87.7, -59.0 and +35.5.
Cap 3 consistently changed eviction order (873 evictions / 427 reloads against
884 / 438), but not the work in a consistent direction. **Wash; keep uncapped.**

## Ornith's runner dropped the planned scheduling controls

`Ornith35B4BitPlugin.buildRunner` constructed a fresh default
`RuntimeConfiguration` instead of reading the plan's `engineConfiguration`.
Consequently `TINYTITAN_DECODE_EXPERT_EXECUTION`, `TINYTITAN_EXPERT_IO_SYNC`,
`TINYTITAN_EXPERT_IO_SUBMISSION` and `TINYTITAN_EXPERT_IO_TIMELINE` never reached
the runner. Earlier washes from those four controls were not measurements of
their named arms; the cap A/B above is unaffected because the streamer reads its
cap directly.

The fix forwards exactly those four fields and the planned K/V precision into
the original runner configuration, preserving the other defaults. Two focused
tests pin the handoff and the unchanged head, slot and prefill settings. Both
Inkling plugins and the template already consumed their plans.

## The corrected resident pre-encode: golden-identical, still a loss

An experimental working diff put the residency-gated pool pass in `tailCB`, so
the router wait completed it before planning could evict a slot. A plan that
adopted a completed prefetch used the old post-plan hit pass; other mixed plans
encoded only their misses. Both default and early goldens passed, and a live
probe proved the mode active (803 GPU-classified hits, 157 misses, 40 all-hit
layers over four tokens).

With that mode handoff fixed, three position-balanced 256-token pairs ran with
15-second cooldowns. Every response had SHA-256
`0462122d968b87d21ce543361a6025ded18c35e5de454957119ea25957fdcb53`.

| pair | default decode | early decode | early - default | busy share, default / early |
| --- | ---: | ---: | ---: | ---: |
| 1 | 26.83 s, 9.541 tok/s | 30.32 s, 8.444 tok/s | -1.097 (-11.5%) | 64.6 / 60.7% |
| 2 | 26.29 s, 9.737 tok/s | 30.85 s, 8.298 tok/s | -1.439 (-14.8%) | 65.6 / 59.8% |
| 3 | 26.74 s, 9.575 tok/s | 31.58 s, 8.107 tok/s | -1.468 (-15.3%) | 66.5 / 58.3% |

The extra default took 26.05 s (9.827 tok/s, 64.8% busy). The host was slow in
absolute terms, but every within-round contrast is a large loss and early's GPU
busy/token increased in every pair. Earlier default-versus-default and
contaminated batches were discarded rather than pooled. **Rejected; the pool,
kernel, scheduling and probe changes were removed.** Only the runtime-handoff
fix and its tests remain.

## The event pipeline re-measured with the handoff fix: still a loss

The `event + immediate` pairing was re-tested after the runtime-handoff fix,
because the earlier wash recorded above (`event sync, immediate submit`) came
from a runner that dropped all four controls and was default-versus-default.
The batch ran on the whole-plan handoff build, before the fix was narrowed to
the four scheduling fields, with the pooled pre-encode code fully removed and
on the original cache layout. Three position-balanced 256-token pairs with
cooldowns, every response hash identical within each pair:

| pair | event - default (tok/s) |
| --- | ---: |
| 1 | -1.193 |
| 2 | -1.151 |
| 3 | -1.286 |

The detached extra default arm reached 17.452 tok/s. All three pairs agree in
direction and every response is byte-identical, so the loss is neither machine
noise nor a text change. **Event pipelining stays non-default.**

## The NVFP4 8-bit KV premise: refuted on clean runs

The profile table above (kv8 3.6 / kv4 8.1 / kv16 0.8) was a working-set
cliff, not a kernel defect: the Q4 section records 3.6 tok/s as the measured
swap number at 112 slots, and kv16-worst / kv8-middle / kv4-best is exactly
the shape paging produces as the cache bytes double and halve. On `main`
after the merge, clean runs (no profiling env, no split) at the shipped
default profile (69 slots, native 131K context) measured kv8
6.621/6.620/6.567 against kv4 6.526/6.415/6.506 tok/s — kv8 marginally
faster in all three pairs. At 32K context the 14 GB rows measured kv8 9.138
against kv4 9.207. The q8 and q4 kernels share one template
(`depth_decode_kv_quant.metal`), so there is no q8-only defect to fix, and
the 15% delta in a first profile pair came from `TINYTITAN_KERNEL_SPLIT=1`,
a profiling mode with its own overhead — it is not a decode rate. Making
4-bit KV the default is therefore not a speed change either; it stays a
quality question, and the shipped default stays 8-bit.

## The Inkling Q4 slot default: 96 confirmed at the default context

The 32K-context grid (16 GB target, 116 derived slots) measured 14.1 tok/s
against the default profile's recorded 12.5, which looked like headroom
above the 96-slot default. At the default context the headroom is not
there: 112 slots swaps (3.462, 3.125, 1.875 tok/s across three rounds,
degrading as the system pages) and 128 slots fails allocation. The
96-slot default is the working-set-fitting pick at 131072 tokens, and the
derivation already adapts when the context is smaller — it derived 97-116
slots on its own at 32K. No change.

## The scheduling controls, measured validly at last: all a wash

The handoff fix (`f1465af5`) made the four decode scheduling controls reach
the variant runner for the first time, so the control surface got its first
valid measurement — six arms, three round-robin rounds, 256 greedy tokens,
fresh processes, output hash checked on every run: **all 18 responses share
one SHA-256** (`e6f0a097260f…`), confirming every arm is scheduling-only.

| arm | r1 / r2 / r3 tok/s | mean |
| --- | --- | ---: |
| default (hit-fixup, host sync, deferred, shared) | 14.05 / 18.32 / 13.99 | 15.45 |
| `DECODE_EXPERT_EXECUTION=gpu-residency` | 18.70 / 13.72 / 13.96 | 15.46 |
| `DECODE_EXPERT_EXECUTION=barrier` | 14.06 / 13.38 / 13.90 | 13.78 |
| `EXPERT_IO_SYNC=event` | 13.59 / 14.91 / 14.29 | 14.26 |
| `EXPERT_IO_SUBMISSION=immediate` | 13.75 / 14.39 / 14.53 | 14.22 |
| `EXPERT_IO_SYNC=event` + `IO_TIMELINE=per-layer` | 17.02 / 11.85 / 14.08 | 14.32 |

gpu-residency's mean equals the default's to two decimals; its residency
classification is free but buys nothing at this hit rate (94%, ~25 misses a
token). Barrier — the all-experts-after-I/O path — is the only arm that
looks worse, confirming hit-fixup as the right default. The round-to-round
spread is ±15% inside a single arm (load 2.27-4.24 on the shared host), so
this sweep cannot resolve effects below ~15%; the round-1 gpu-residency
spike (+33%) did not survive round 2. **The knob map is complete: nothing
beats the shipped default, and the default stands.** The remaining Ornith
headroom is exactly the two structural levers the stall map names — fewer
command-buffer round trips per layer, or a GPU-decided all-resident fast
path — which are TT-145's scope, not a knob.

## TT-145 step 1: the stall map re-confirmed on current main

A fresh `TINYTITAN_LAYER_TRACE` run (64 tokens, 160 sampled layer-instances,
default profile) reproduces the recorded shape exactly: mean layer body
1937 us = wait 945 + io 630 + cb1 183 + cb2 41 plus the readback/plan
remainder, against ~730 us of GPU work (attn 377, routed 226, tail 127).
All-hit layers show `io_us=1` — the ~10% miss rate concentrates the demand
read in the layers that have one, as recorded. The two structural levers
are unchanged: fewer command-buffer round trips per layer, or a GPU-decided
all-resident fast path; the sweep above adds that the residency
classification primitive itself is free, so a speculative all-hit schedule
has no instrumentation cost to overcome — only its stale-planning
correctness problem (eviction decisions consume the readback) to solve.

## TT-145 step 2: the all-hit fast path, implemented and rejected

The byid-early prototype was implemented end to end: a `byid-early` decode
mode that refreshes a per-layer expert-id → device-address table, commits
phase 1 through `moe_phase1_gate_up_act_u16load_byid` BEFORE the router
readback (same-queue FIFO after the tail settles the ids and the residency
classification), plans evictions one step stale, gates a fail-closed
residency check (the classification kernel's miss set must equal the
plan's), and fills the miss slots through the shipped early-fixup path.
The guard proved itself twice during bring-up — refusing a prefetch-ring
hit the device table could not see, and refusing a run with the
classification disabled — both named refusals, not corrupted output.

The result: **deterministic text divergence from the second decode step**,
with every configuration's output hash stable across runs. The bisection
chain, each step measured on the golden and the direct prompt:

- The early kernel's activations are not the cause: the probe test now
  **proves the byid kernel byte-identical to the shipped full kernel** and
  — new — **the subset kernel (device-x loads, what shipped mixed
  hit/miss layers run) byte-identical to the full kernel
  (threadgroup-staged x)**. Every act value the schedule produces is
  shipped-equivalent.
- With a bisect forcing the routed command buffer to recompute phase 1
  over ALL slots with the shipped full kernel (the early acts discarded),
  the divergence persists.
- With the shipped hit pass forced ON (making the whole layer exactly the
  shipped flow), the mode is byte-identical to default.
- The fixup's argument buffer (runner-wide reused vs fresh) is exonerated.

So the discriminator is the **hit pass's presence itself, with its acts
provably redundant** — the pre-readback schedule perturbs the run through
the load/first-stage/slot-publication machinery, not through any act
value. That is the stale-planning correctness problem the tracker
predicted, now demonstrated empirically: the early commit is entangled
with publication ordering in a way this session could not isolate, and a
pure-scheduling prototype cannot ship without solving it.

**Rejected; the prototype code is reverted and the tree is back to
golden-green.** Kept: the probe's subset arm and the variant-equality
test, which pin a shipped invariant the byid design had assumed
unproven. The mode's ledger: `TT-145` stays Open with this record as the
concrete blocker — the next design must make the pre-readback schedule
numerics-transparent against the publication machinery (or change the
publication machinery deliberately, with its own quality gate), before
the occupancy lever is reachable.

## Next targets

1. The `moe_phase1_hit -> miss_fixup` gap: start miss loads earlier or widen
   the overlap window, so the phase-1 hit pass covers their latency.
2. The `shared_expert -> routed` gap is ~0.34 ms per layer, and the host encode
   is only 30 us of it: the rest is the demand read and the previous command
   buffer. Fewer round trips per layer, or a GPU-decided all-resident fast path
   on the expert-id table, is what would move it.
