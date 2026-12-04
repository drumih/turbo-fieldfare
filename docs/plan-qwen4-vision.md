# Qwen 4 35B-A3B vision and video — implementation plan

Status: **weights retained, encoder not implemented**. The text route is
qualified (TT-149); this document is the engine program that adds the
checkpoint's multimodal input.
It is not a manifest switch: the server is still text-only and no
ViT/preprocessing/embedding-injection code exists. Phase 1 is done for all three
shipped vision models (2026-12-04):

| Model | Extracted sidecar | Tensors / size |
| --- | --- | --- |
| Qwen 4 35B-A3B | `models/qwen4-35b-a3b_4E8R/vision/` | 333 / 0.89 GB |
| Ornith 1.5 35B-A3B | `models/.vision/ornith-1.5-35b-a3b/` | 333 / 0.89 GB |
| Inkling 2 Mini | `models/.vision/inkling-2-mini/` | 422 / 0.64 GB |

Each directory has `vision_weights.safetensors` and `vision_manifest.json`
(name, shape, source shard). The text receipts do not attest these sidecars.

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
