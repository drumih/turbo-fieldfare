# Qwen 4 35B-A3B — plugin, reasoning, and context record

Status: **qualified on the 4E-16R recipe** (TT-149, TT-150): install, golden and
API matrix pass, and image input is live. Video is **not implemented** (video
parts are refused with a precise error).

Measured on `models/qwen4-35b-a3b_4E16R` (64.77 GB, 49 hashed files, receipt
verified; routed experts 4-bit, 351 dense tensors promoted to bf16, fp16
n-gram table):

| Gate | Result |
| --- | --- |
| Golden | `benchmark/golden/qwen4-35b-a3b-4e16r.txt` (96 greedy tokens, SHA-256 `d245d782…`), re-check byte-identical |
| api-feature-check | **11/11** including the live image row (`--media`: a red PNG answered "Red"); the other ten are plain, stream, tools, streamed tools, follow-up, stop, JSON schema, thinking, Anthropic tools, Responses tools |
| 12G / 256K | **6.21 tok/s** decode (256 tokens), `ram target=12.00G cache=2.64G slots=40 kv=3.44G resident=5.76G estimate=11.84G` |
| 1M native | loads and generates at 4-bit KV; floor **15.06G** (5.76 resident + 8.77 KV + 0.53 eight-slot cache), so the 12G target is 3.06G below the floor and the `ram warning` line says so |

The 4E-8R predecessor measured **8.39 tok/s** at 12G/256K with a 12.59G 1M
floor. The bf16 rest costs about **2.5 GB of resident weights** (2.8 → 5.3 GB
`model_weights.bin`) and shrinks the expert cache from 64 to 40 slots at the
same budget; that is the quality-for-speed trade the recipe change made, not a
regression in the engine.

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
`language_model_only: false`) with a 27-layer ViT. The converter repacks the
text model only; the vision tower's 333 tensors are extracted separately into
`vision/` by `tools/extract_qwen4_vision.py`. That directory is not covered by
the text receipt (the verifier warns it is unattested), which is deliberate:
adding it must not change a text install's attested manifest.

## Quantization recipe

`tools/prepare_qwen38.py --model qwen4-35b --bits 4 --rest-bf16`:

- routed experts **4-bit**;
- every other weight — attention, GDN, hyper-connections, PLE, indexer, shared
  experts, embedding, LM head and router — at the checkpoint's own **bf16**;
- the n-gram table is the checkpoint's own **fp16** data, never quantized,
  hardlinked from the predecessor install with `--reuse-ngram-table` so the
  41 GB table is not fetched or stored twice.

A bf16 tensor inside a quantized slot is recorded in the manifest's `promoted`
list rather than as a width: a width is a packing and bf16 has none. The plugin
probes that list, so the superseded 8-bit-rest install does not resolve as this
route. The cost is resident memory — the converter's own note puts it at about
+6 GB against the 8-bit build — so 12G/1M is re-measured rather than carried
over; the request that moved the recipe accepted that trade.


## Tokenizer: compat vs the reference tiktoken implementation

Measured 2026-12-04 on the same 6,000-token sample:

| | Reference (`Qwen4Tokenizer` + tiktoken) | Compat (`tokenizer.json`) |
| --- | ---: | ---: |
| Raw-text token IDs | 6,001 | 6,001 (identical sequence) |
| Encode time | 3.4 ms | 10.9 ms |

The 7.5 ms difference is below 0.01% of a 6,000-token prefill (151.8 s on the
ANE, 194.8 s on the GPU) and has no effect on decode, so the runtime keeps the
compat tokenizer. The reference's ID-level control-token distinction is already
covered on our side by the added special tokens and the ChatML marker handling;
the API tool matrix and golden are the evidence. A future tokenizer parity issue
should revisit this measurement rather than swap the tokenizer for speed.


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
| KV, 4-bit affine (10 full layers, K+V) | 8.77 GB |
| QSA indexer (raw + pooled + scores + selection) | included in the KV figure |

On 4E-16R the measured 1M plan is
`resident_floor=5.76G kv=8.77G cache=0.53G estimate=15.06G`: the process loads
and generates, but 12G is 3.06G below the floor, and the warning line says so.
The practical 12G window is in the 256K range (40 slots, 11.84G estimate); 1M
is a capability for a larger budget. A future saving is the indexer's raw-key
ring (only the tail block is needed after pooling), but it changes the
indexer's snapshot contract and is not part of this change.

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
tools/ane_sidecars.sh --try-unmeasured --max-history 4096 qwen4-35b-a3b_4E16R
```

**Measured 2026-12-04 on 4E-8R: no-go on quality, despite a speed win.** The sidecar belonged to the superseded 8-bit-rest install and was removed with it; it has not been re-exported for 4E-16R. The exporter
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

## Vision and video — image input live, video not implemented

The model supports image/video input upstream. The tower's 333 `model.visual.*`
tensors are extracted into `vision/` (0.89 GB) by
`tools/extract_qwen4_vision.py`, and the native Swift core in
`sources/TinyTitanCore/Vision/` is reference-exact:

| Piece | State |
| --- | --- |
| 27-block ViT (patch 16, temporal 2, merge 2, 4608→2048) | max \|diff\| 0.0046 / mean 0.00032 vs Transformers 5.26 |
| Patch layout `[merge_row, merge_col, merge_i, merge_j, channel, temporal, patch_h, patch_w]` | exact vs `Qwen2VLImageProcessor` float32 |
| Bilinear position-table taps and block-major (h, w) rotary positions | exact vs the exported reference |
| Image decode + `smart_resize` + PIL bicubic | max \|diff\| **0.0** vs the PIL processor on a 300×200 PNG |
| Plugin encoder (image → 70×2048 rows) | max \|diff\| 0.00462 / mean 0.00032 vs the reference pooler |

The serving path is wired:

- OpenAI chat `image_url`, Anthropic `image` blocks and Responses
  `input_image` are decoded (base64 `data:` URLs; remote URLs are not fetched)
  and the marker text tokenizes to the three control ids;
- each `<|image_pad|>` expands to the tower's merged token count, and
  `PrefillRuntimeConfig.mediaEmbeddings` carries **multiple** blocks; the runner
  blits their FP16 rows over the embedding rows per chunk;
- a media prompt neither resumes from nor publishes to the text-keyed prompt
  cache.

The live gate passed on 2026-12-04: `api-feature-check.py --media` answered the
red 64×64 PNG with "Red" (8.0 s including the tower). Not yet implemented:
video (parts are refused with a precise error) and a Metal/ANE tower (the
release build's CPU path is fast enough for a small image but not a serving
target for large ones).
`docs/plan-qwen4-vision.md` is the phased plan; TT-148 tracks the capability.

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
