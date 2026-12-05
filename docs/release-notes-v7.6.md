# TinyTitan v7.6 LTS

Released 2026-12-05. Long-Term Support release delivering live multimodal input
(image, video, and PDF) across the full 3-model / 4-install shipped matrix,
upgrading the plugin contract to TPP/1.2, and fixing 1M-context expert-cache
eviction on Inkling 2 Mini.

## Highlights

- **TPP/1.2 Plugin Media Contract (`TinyTitanPluginAPI`):** Added explicit
  `imageInput`, `videoInput`, and `pdfInput` capability declarations to
  `ParameterSupport`, bumped `ProtocolVersion.current` to `1.2`, and added
  `media-contract` conformance checks to `PluginConformance`.
- **Live Multimodal Across All 4 Shipped Installs:**
  - **Qwen 4 35B-A3B (`4E-16R`):** Text + tools + thinking (`10/10`), **image**
    (`'Red'`), **video** (`'Red'`), and **PDF** (`'Red'`).
  - **Ornith 1.5 35B-A3B (4-bit):** Text + tools + thinking (`10/10`), **image**
    (`'Red'`), **video** (`'Red.'`), and **PDF** (`'Red.'`).
  - **Inkling 2 Mini UD-Q4_K_XL:** Text + tools + thinking (`10/10`), **image**
    (`'red'`), and **PDF** (`'Red'`).
  - **Inkling 2 Mini NVFP4:** Text + tools + thinking (`10/10`), **image**
    (`'The image is red.'`), and **PDF** (`'Red'`).
- **Inkling 2 Mini Runtime Fixes:**
  - Bare `<|unused_200054|>` image marker expansion in
    `ServerModelSession+Media.swift` and `MediaEmbeddings` injection wired into
    both `Inkling2GGUFQ4` and `Inkling2NVFP4`.
  - Fixed `no free expert slot in layer N` at `expert_slots=8` (e.g. `14G / 1M`)
    by waiting for in-flight async prefetches to land before retrying eviction.
- **Tooling & OpenCode Integration:**
  - Added `--video` and `--pdf` rows (plus proxy-bypass localhost opener) to
    `tools/api-feature-check.py`.
  - Tuned `PDFPageRenderer.defaultMaxEdge` to `512` px so CPU Accelerate vision
    encoding completes reliably.
  - Fixed `tools/install_models.sh` `ROOT` resolution when sourced
    (`${BASH_SOURCE[0]:-$0}`) and added Qwen 4 native 1M context in
    `tools/server_launcher.sh`.
  - Updated `plugins/opencode-tinytitan/opencode.json` with multimodal
    modalities, max contexts, and reasoning variants for all 4 installs.

## Known Measured Limits

- **Qwen 4 35B-A3B (`4E-16R`) 1M floor:** `15.06G` at 4-bit KV (`5.76G` bf16
  resident floor); `--ram-budget 12G` caps at 256K (`6.21 tok/s` sustained,
  `9.07 tok/s` warm short decode).
- **ANE prefill sidecar on Qwen 4:** Rejected on quality (non-identical greedy
  output vs. golden).
