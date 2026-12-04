# Qwen 4 35B-A3B vision and video — implementation plan

Status: **image input live on Qwen 4 and Ornith (both API 11/11); video
preprocessing and the tower's temporal path are reference-exact; the video wire
path is not implemented; Inkling's class-token tower and marker are verified
and its installs are downloading**. The 4E-16R text route is qualified. Phase 1 is done for all
three shipped vision models, and phases 2–5 are done for the Qwen/Ornith
geometry (2026-12-04):

| Model | Extracted sidecar | Tensors / size |
| --- | --- | --- |
| Qwen 4 35B-A3B | `models/qwen4-35b-a3b_4E16R/vision/` | 333 / 0.89 GB |
| Ornith 1.5 35B-A3B | `models/.vision/ornith-1.5-35b-a3b/` | 333 / 0.89 GB |
| Inkling 2 Mini | `models/.vision/inkling-2-mini/` | 422 / 0.64 GB |

Each directory has `vision_weights.safetensors` and `vision_manifest.json`
(name, shape, source shard). The text receipts do not attest these sidecars.

## Implementation record (2026-12-04)

The native tower lives in `sources/TinyTitanCore/Vision/`:

| File | Responsibility |
| --- | --- |
| `VisionTowerConfig.swift` | depth/width/heads/patch/merge/position geometry, shared by all three towers |
| `VisionWeightStore.swift` | read-only mmap over the sidecar safetensors; BF16/F16/F32 to Float32 |
| `VisionMath.swift` | Accelerate BLAS linear/GEMM, LayerNorm, tanh-GELU, axial-2D RoPE, softmax |
| `VisionTower.swift` | patch embed → interpolated position add → 27 blocks → 2×2 merger |
| `VisionPreprocessor.swift` | RGB bytes → `[merge_row, merge_col, merge_i, merge_j, channel, temporal, patch_h, patch_w]` patches |
| `VisionPositions.swift` | bilinear taps into the learned position table and block-major (h, w) rotary positions |

Verified against the Transformers 5.26 reference, weights loaded with zero
missing/unexpected tensors:

| Check | Result |
| --- | --- |
| Reference pooler vs native tower (256 patches → 64×2048) | max \|diff\| **0.00458**, mean \|diff\| **0.00032** (FP32 port against a BF16 reference) |
| Patch layout vs `Qwen2VLImageProcessor` float32 output | max \|diff\| **< 1e-5**; the 0.0019 difference from the exported `patches.f32` is the oracle's deliberate BF16 rounding |
| Position taps/weights and block-major position IDs | exact against the exported reference tensors |

The model-gated suite is `tests/TinyTitanCore/Vision/Qwen4VisionTowerOracleTests.swift`.
It runs only when `TINYTITAN_VISION_WEIGHTS` and `TINYTITAN_VISION_ORACLE` name
the sidecar and oracle directory, in the same way `LibraryContractTests` is
gated:

```bash
TINYTITAN_VISION_WEIGHTS=models/qwen4-35b-a3b_4E16R/vision/vision_weights.safetensors \
TINYTITAN_VISION_ORACLE=.build/qwen4-vision-oracle \
  swift test --no-parallel --filter Qwen4VisionTowerOracleTests
```

The CPU tower takes about 135 s for 256 patches on this M3. That is an oracle
implementation, not a serving path: it will be moved to Metal (or an ANE/Core ML
sidecar) only after the injection path is proven end-to-end, and only if the
greedy comparison still matches.

## Image path (implemented 2026-12-04)

| Piece | Where | Evidence |
| --- | --- | --- |
| Image decode, `smart_resize`, PIL bicubic | `TinyTitanCore/Vision/VisionImage.swift` | max \|diff\| **0.0** vs `Qwen2VLImageProcessorPil` on a 300×200 PNG |
| Plugin encoder (image → text-width rows) | `Engines/Qwen4_35B/Vision/Qwen4VisionEncoder.swift` | max \|diff\| **0.00462**, mean **0.00032** vs the reference pooler (70×2048) |
| The three vision markers tokenize as control ids | `GFTokenizer` + the bundled template | start/pad/end → 3 special ids |
| Placeholder expansion | `TinyTitanCore/Engine/MediaPromptExpansion.swift` | 24 unit tests across expansion and surface mapping |
| Runner injection | `PrefillRuntimeConfig.mediaEmbeddings` + `RealForwardRunner+MediaEmbedding.swift` | FP16 blit over the embedding rows, per chunk, multi-image blocks |
| OpenAI chat `image_url` | `OpenAIMessageContent` + validator | `data:` URLs decoded in order; remote URLs refused |
| Anthropic `image` block | `AnthropicMapper` | base64 → `data:` URL; URL sources reach the validator's refusal |
| Responses `input_image` | `ResponsesAPIMapper` | string or `{url:}` form |
| Prompt cache | `ServerModelSession` | a media prompt never resumes or publishes a text-keyed prefix |

The live check passed on 2026-12-04: `api-feature-check.py --media` sent a red
64×64 PNG to the Qwen 4 route and got "Red" (11/11 overall).

Still open: **Inkling installs** (the class-token tower, its marker block and
the pad expansion are verified; the Q4 and NVFP4 downloads are in progress),
**video frame sampling, timestamped markers and per-group injection** (the
preprocessing and per-frame attention are reference-exact), and a Metal/ANE
tower.

### Install defect found and fixed (2026-12-04)

`prepare_agentworld.py` fetched the tokenizer to **stdout**, so curl's retry
appended a second response to a partial one: the Ornith install received a
20.3 MB invalid `tokenizer.json` from the published 12.8 MB file (raw control
byte at 6.4 MB), and the server refused to load. The install's tokenizer was
replaced with the published file, the manifest entry re-hashed and the receipt
re-issued; the fetcher now writes to a file (truncated per retry) and parses
every JSON file before adopting it.

## What the checkpoint ships

The vision tower is Qwen2-VL-lineage, read from `config.json` and the pinned
index:

| | |
| --- | --- |
| Tensors | 333 `model.visual.*` entries |
| Blocks | 27, hidden 1152, 16 heads, head 72, MLP 4304, GELU (`gelu_pytorch_tanh`) |
| Patch input | Conv3d 3→1152, kernel/stride `(2, 16, 16)` |
| Position | learned `pos_embed[2304, 1152]` (48×48 grid, interpolated for other sizes) |
| Merge | 2×2 spatial merge, 4608 → 2048 merger (two layers, GELU) |
| Approx. bytes | ~890 MB BF16 |
| Image processor | `Qwen2VLImageProcessorFast`: resize longest edge to a multiple of 32, patch 16, temporal 2, merge 2, mean/std 0.5 |
| Tokens | `<\|vision_start\|>`, `<\|image_pad\|>`, `<\|video_pad\|>`, `<\|vision_end\|>` already in the compat tokenizer |

The text checkpoint and the tower are in the same 33 shards; the converter
currently drops the tower and deletes each shard as it converts.

## Why it is a separate program

1. **Install format.** `RepackPlanner` classifies `vision_tower.*`/`embed_vision.*`
   as multimodal and excludes it. A vision install needs a resident vision tensor
   file (or a sidecar) plus manifest entries, and a schema/version bump that the
   text loader ignores.
2. **Preprocessing.** Swift needs image decode/resize/normalise (ImageIO or
   CoreGraphics) and video frame sampling (AVFoundation) into the patch tensor.
   The processor's smart-resize rules must match the reference, or the tower sees
   a different grid.
3. **ViT graph.** 27 blocks of LayerNorm, QKV, attention, MLP and the merger.
   The text engine has bf16 GEMM/GEMV, norm and attention primitives, but no
   LayerNorm block, no 48×48 position interpolation, and no 2D grid bookkeeping.
   The existing ANE exporter covers the text attention block, not the ViT.
4. **Prompt and embeddings.** The template emits one `<|image_pad|>` for an
   image; the processor expands it to `grid_h/2 * grid_w/2` text positions. The
   runner's embedding stage must replace those rows with the tower's projected
   output, and the prompt cache must key on the image-content hash.
5. **API.** `OpenAIMessageContent` accepts text parts only and now returns 501
   `unsupported_operation` naming TT-148. Image/video parts, data URLs, and
   per-request media limits need a wire model, validation, and tests. The
   Responses/Anthropic surfaces need the same mapping.
6. **Video.** Additional frame sampling, temporal patching (2 frames per patch
   column), and token budgeting; the `preprocessor_config.json` `longest_edge`
   is conservative for text/image and must be overridden for hour-scale video.


## All three shipped vision models

The same phase-1 extractor works for each checkpoint. Their towers are close
enough for one configurable ViT/projector design, not three engines:

| Model | Tower | Hidden / heads | Patch / merge | Position | Projector |
| --- | --- | --- | --- | --- | --- |
| Ornith 1.5 35B-A3B | 27 blocks | 1152 / 16 | 16 / 2 (temporal 2) | learned 48×48 (2304) | 4608 → 2048 |
| Qwen 4 35B-A3B | 27 blocks | 1152 / 16 | 16 / 2 (temporal 2) | learned 48×48 (2304) | 4608 → 2048 |
| Inkling 2 Mini | 23 blocks | 1024 / 16 | 20 / 2 (temporal 2) | learned 32×32 (1024) | 4096 → 2304 |

Ornith and Qwen 4 differ in tensor names and the text family, not in the tower
geometry. Inkling differs in depth, width, patch and projector. A generic
`VisionTower` (LayerNorm → QKV → full attention → MLP → merger/projector) with a
per-install geometry record can therefore serve all three; the plugin supplies
the geometry and the text-hidden width, and the text runner injects the merged
embeddings. The extractor is:

```bash
python3 tools/extract_qwen4_vision.py --repo <org/repo> --revision <sha> \
    --output models/<install>/vision
```

The API/plugin capability is the second unblocking step: `OpenAIMessageContent`
must carry image/video parts, the plugin must declare the tower it owns, and the
host must route media only to a model whose vision encoder is installed. Until
that forward exists the server keeps its precise 501; it is no longer a blanket
policy refusal once the capability is declared.

## Phased work

1. **Weights and install.** Add a converter/repack mode that keeps `model.visual.*`
   in a resident `vision_weights.bin` with an index, a manifest flag, and a
   receipt that hashes it. Re-run the conversion (vision tensors are recoverable
   by ranged reads from the pinned shards). Do not make the text path load it.
2. **Vision tower.** Port the 27-block ViT to Metal using the existing bf16 GEMM
   and norm patterns; add LayerNorm, position interpolation and the 2×2 merger.
   Verify against a NumPy reference on one image before any text integration.
3. **Preprocessing and token layout.** Implement the image processor's resize
   and normalisation, expand `<|image_pad|>`, and add a model-free test that the
   grid and token count agree.
4. **Embedding injection.** Extend the runner/session plan with an optional
   image-embedding matrix and the positions it covers; make the prompt cache key
   include the image content hash. Text-only paths stay byte-identical.
5. **API.** Add image/video content parts to the three wire surfaces, with a
   bounded media size and a clear refusal for unsupported formats; keep the
   text-only refusal for a build without the vision install.
6. **Video.** AVFoundation frame sampling, temporal patch packing, frame/token
   limits, and the long-video `longest_edge` override.
7. **Qualification.** Image/video golden captures against the reference,
   `api-feature-check` media rows, paired prefill/decode, and an ANE/Core ML
   comparison if the ViT is exported there. The text golden must stay identical
   when no media is present.

## Quality bar

No image path ships until it reproduces the reference output on a fixed image
set within the project's noise floor; a vision arm that produces fluent but
wrong descriptions is the failure mode this ordering exists to prevent. The
text arms, including Qwen 4's 1M context and 12G budget, are gated separately by
TT-149 and are not blocked on this work.
