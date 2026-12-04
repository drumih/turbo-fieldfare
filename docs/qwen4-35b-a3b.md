# Qwen 4 35B-A3B — plugin, reasoning, and context record

Status: **qualified text route on this M3** (TT-149). The plugin, conversion,
install, golden baseline, API matrix and 12G measurements are done; vision and
video remain **not implemented** — see the last section.

Measured on the installed `models/qwen4-35b-a3b_4E8R` (61.2 GB, 49 hashed
files, receipt verified):

| Gate | Result |
| --- | --- |
| Golden | `benchmark/golden/qwen4-35b-a3b-4e8r.txt` (96 greedy tokens), re-check byte-identical |
| api-feature-check | **10/10** (plain, stream, tools, streamed tools, follow-up, stop, JSON schema, thinking, Anthropic tools, Responses tools) |
| 12G / 256K | **8.39 tok/s** decode, `ram target=12.00G cache=4.22G slots=64 kv=3.44G resident=3.30G estimate=10.96G` |
| 1M native | loads and generates; 4-bit KV floor **12.59G** (3.30 resident + 8.77 KV + 0.53 eight-slot cache); 7.4 tok/s; the 12G target is 0.59G below the floor, announced by the `ram warning` line |

## Checkpoint and geometry

| | |
| --- | --- |
| Source | `Qwen/Qwen4-35B-A3B`, pinned `c06f0c19d9411aba77f8d5948f69ae825c7161cb` |
| Size | 56.83 B parameters, 113.66 GB BF16, 33 shards |
| Text geometry | 40 layers, hidden 2048, 256 experts top-8, 10 full-attention / 30 GDN |
| Full attention | 16 Q / 2 KV heads, head 256, partial rotary 64, theta 10M |
| Indexer | 4 Q heads / 1 shared KV head, head 128, budget 2048, compress 4 |
| N-gram | 10 M base, 16 heads (bigram + trigram), 128-dim fp16 rows, ~41 GB |
| Native context | **1,048,576** (`max_position_embeddings`, `rope_type: default`) |
| Sampling | thinking 1.0 / 0.95 / 20 / presence 0; non-thinking 0.7 / 0.80 / 20 / presence 1.5 |

The repository is public and not gated. The pinned revision differs from
current `main` in its README only; every weight, config and index hash is
identical (checked 2026-12-04), so the pin still names the published bytes.

The checkpoint is a vision-language wrapper (`model_type: qwen4_moe`,
`language_model_only: false`) with a 27-layer ViT. The converter deliberately
repacks the text model only; the vision tower is not in the install.

## Quantization recipe

`tools/prepare_qwen38.py --model qwen4-35b --bits 4 --rest-8bit`:

- routed experts **4-bit**;
- attention, GDN, hyper-connections, PLE, indexer and shared experts **8-bit**;
- embedding, LM head and router 8-bit;
- norms and conv1d stay bf16, and the converter's measured promotion list
  (router, shared-expert gate, write gate, GDN a/b, PLE key, indexer q/k) stays
  bf16;
- the n-gram table is the checkpoint's own **fp16** data, never quantized.

The `--rest-8bit` exceptions are the policy, not drift: quantizing a ranking
tensor or a one-row gate at group 64 is a quality loss the 8-bit row does not
buy back.

## Reasoning control

| Control | Contract |
| --- | --- |
| `reasoning_effort` | `low`, `high`, `xhigh`; default **high** |
| `off` | thinking switch, not an effort (`enable_thinking: false`) |
| `preserve_thinking` | template default **true**; an assistant turn's `reasoning_content` is accepted on the wire and rendered into history |
| Sampling | mode-dependent, selected per request from `SamplingProfile.thinking` |

The engine declares the levels the checkpoint's template actually accepts. It
does **not** advertise `medium`: the 4.0 template raises on it, unlike the 3.8
preview's set. A model whose card declares thinking as its default gets it when
the operator has not chosen `--thinking`/`--reasoning`; an explicit `off` always
wins, and models with no declared default keep the historical off.

## Native 1M and the 12G target

The engine's native ceiling is 1,048,576 (per-target constant), and the repack
writes the checkpoint's `max_position_embeddings` into
`arch.variantGeometry.scalars.contextLength`, which is what the server's native
rung list reads. A YaRN rung at or below that window is refused by name.

`--ram-budget` now subtracts the KV cache and the QSA indexer as well as the
resident weights before deriving expert slots. At 1,048,576 tokens:

| Storage | Bytes |
| --- | ---: |
| KV, 4-bit affine (10 full layers, K+V) | ~6.4 GB |
| KV, 8-bit affine | ~11.5 GB |
| QSA indexer (raw + pooled + scores + selection) | ~3.2 GB |

So a 12 GiB process target cannot hold 1M context plus useful expert cache:
the cache is forced to its eight-slot floor and the warning line says the
target is below the floor. The practical 12G window is in the 256K range; 1M is
a capability for a larger budget, and the measurement belongs in the registry
qualification once the install exists. A future saving is the indexer's raw-key
ring (only the tail block is needed after pooling, ~2.5 GB at 1M), but it
changes the indexer's snapshot contract and is not part of this change.

## Neural Engine (prefill)

The Qwen 4 plugin carries the same ANE prefill bridge and sidecar contract as
Qwen 3.8, and `tools/export_ane_prefill.py` lists `qwen4flash` as a supported
family (the QSA selection is folded into the additive mask). Two facts bound
what it can buy:

- The bridge is disabled when host-KV streaming is on
  (`RealForwardRunner+PrefillLayer`), and a 1M window at 12G is exactly the case
  that wants host streaming.
- The sidecar's largest history is 12,288 tokens, so on a 1M prompt it covers
  the first ~12K only; the rest is GPU prefill.

The 3.8 preview, which has the same QSA graph, measured **0.72×** the GPU at
4-bit and **0.87×** at 8-bit on a ~4.3K prompt; Ornith's sidecar was rejected on
the identical-greedy quality bar. Qwen 4 is therefore an explicit measurement,
not an assumed win: export at 4K/8K history, compare paired prefill and decode,
and require golden identity (or zero top-1 divergence) before a sidecar ships.
The export command is:

```bash
tools/ane_sidecars.sh --try-unmeasured --max-history 4096 qwen4-35b-a3b_4E8R
```

**Measured 2026-12-04: no-go on quality, despite a speed win.** The exporter
produced a 4096-token sidecar for all ten full-attention layers
(`aneCompileVerified`, `selectionFolded` true); the NumPy verifier accepted it,
including the folded QSA mask. The bridge initially failed on the split tail —
it expected a fused `out` while the sidecar returns `attn`/`gate` — and the
split-tail path was ported from Ornith (`qDim`, `stagingGate`, GPU gate/wo).
With that, the ANE arm ran:

| Prompt | GPU prefill | ANE prefill | Ratio |
| --- | ---: | ---: | ---: |
| 6,010 tokens | 194.8 s | 151.8 s | **1.28×** |
| 13,806 tokens | 536.9 s | 468.8 s | **1.15×** |

The greedy output is not identical: at 13,806 tokens the GPU stops after two
tokens with `None`, while the ANE arm emits eight different tokens and runs to
the limit. The project's quality rule therefore rejects the sidecar even though
it is faster; it is kept as `ane_prefill-rejected` and the normal walk continues
to skip `qwen4flash`. A future attempt has to make the fp16 attention tail
token-identical, not just faster.

The normal walk skips `qwen4flash` while it is unmeasured so an unverified
sidecar cannot be installed by the onboarding step. The experiment must be
paired with the GPU arm and must pass the quality gate before the sidecar stays:
if it loses, rename the directory to `ane_prefill-rejected` (the runtime selects
`ane_prefill` when it exists) and record the measurement in the tracker.

## Vision and video — not implemented

The model supports image/video input upstream, but this runtime does not yet:

- the converter/repack excludes `model.visual.*` (`RepackPlanner` treats vision
  names as multimodal and drops them), so the install has no tower weights;
- the server's content model is text-only (`OpenAIMessageContent.textValue`
  refuses non-text parts);
- there is no image/video preprocessing, ViT graph, spatial merge, or
  embedding-injection path in the engine;
- `tools/export_ane_prefill.py` covers the text attention block only.

Enabling it is a separate engine program, not a manifest switch: retain the
vision tensors in the install, implement the 27-layer ViT (patch 16, temporal 2,
spatial merge 2, out 2048) and its position interpolation, add image/video decode
and preprocessing, expand the prompt's `<|image_pad|>` placeholders to the
merged token count, inject the projected embeddings at those positions, and test
image/video against the reference. `docs/plan-qwen4-vision.md` is the phased
plan; TT-148 tracks the capability and this route does not claim it.

## Verification

```bash
swift build -c release
swift test --no-parallel
tools/lint.sh
```

The Qwen 4 tests cover the card's levels/default, both sampling rows, the
manifest context ceiling, the 12G/1M cache arithmetic, the wire's
`reasoning_content`, and historical-reasoning rendering. Model-gated checks
(golden, `tools/api-feature-check.py` 10/10, paired performance, ANE) run after
the install completes; until then they are reported as not checked.
