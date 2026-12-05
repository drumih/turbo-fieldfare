<p align="center">
  <img width="1254" height="1254" alt="TinyTitan" src="https://github.com/user-attachments/assets/2a990de5-af24-48cd-b673-e875755741cc" />
</p>

# TinyTitan

[![Stars](.github/badges/stars.svg)](https://github.com/Pummelchen/TinyTitan/stargazers)
[![Views (14d)](.github/badges/views.svg)](https://github.com/Pummelchen/TinyTitan)
[![Last Commit](.github/badges/last-commit.svg)](https://github.com/Pummelchen/TinyTitan/commits/main)

# TinyTitan — Project Update & Long-Term Support

> [!IMPORTANT]
> **v7.6 LTS is now available.** It ships full multimodal support across all 3 models / 4 installs:
>
> - **Qwen 4 35B-A3B (`4E-16R`)** — routed experts 4-bit, bf16 rest, fp16 n-gram table, native 1M context, live **image**, **video**, and **PDF** input.
> - **Ornith 1.5 35B-A3B (4-bit)** — live **image**, **video**, and **PDF** input.
> - **Inkling 2 Mini (UD-Q4_K_XL & NVFP4)** — live **image** and **PDF** input (bare `<|unused_200054|>` marker + `MediaEmbeddings` injection), plus the 8-slot/1M prefetch-eviction fix.
> - **TPP/1.2 plugin contract** — explicit `imageInput`, `videoInput`, and `pdfInput` capability declarations with `media-contract` conformance enforcement across all built-in plugins.
> - **Updated OpenCode config** — all 4 models with max context, reasoning modes, and multimodal modalities.

For several months, **TinyTitan** has consistently outperformed
established LLM inference engines such as `llama.cpp` by **20–25%**
on Apple Silicon.

Due to the significant resources required to maintain this performance
advantage, TinyTitan will narrow its focus to its current LLM
installations for long-term support:

- **Qwen 4 35B A3B** 
- **Inkling 2 Mini** — Original and Unsloth weights
- **Ornith 1.5 35B A3B**

Qwen 4 Flash will be fully supported by TinyTitan Datacenter (2-8 Mac cluster).

PayPal donations to help finance the project are welcome at
[andre.borchert@protonmail.com](mailto:andre.borchert@protonmail.com). Thanks to all Donators ! 🙏🏻

## Future Development

Future development resources will be redirected towards:

- **[TinyTitan Datacenter](https://github.com/Pummelchen/TinyTitan_Datacenter)**
- **[XAIOS](https://github.com/Pummelchen/XAIOS)** — Our flagship project

## Long-Term Support

> [!IMPORTANT]
> **TinyTitan v7.5** will be a **long-term support (LTS) release**. No new
> features or LLM models are planned. New models will be accepted only through
> a **fully working pull request** using the
> [LLM plugin specification](docs/plugin-api-v1.md).

## Benchmarks

### v7.5 (LTS) results

Measured on a base 8-core M3 MacBook Pro with 24 GB (`--ram-budget 14G`, 256 greedy tokens after warm-up, prompt `"difference swift vs c++ in detail"`):

| Model | Quantization | Configuration | GPU | Terminal-Bench 2.x | Terminal-Bench 4.0 |
| --- | --- | --- | ---: | ---: | ---: |
| Ornith 1.5 35B-A3B | 4-bit | `--ram-budget 14G --max-context 32768 --kv-bits 8` (160 slots) | **17.0 tok/s** | 68% (2.1) | NA |
| Inkling 2 Mini 26B-A5B | UD-Q4_K_XL (Unsloth) | `--ram-budget 14G --max-context 16384 --kv-bits 4` (100 slots) | **12.9 tok/s** | 72% (2.1) | 5.6% |
| Inkling 2 Mini 26B-A5B | Original (NVFP4/MXFP8) | `--ram-budget 14G --max-context 16384 --kv-bits 4` (84 slots) | **9.1 tok/s** | 72% (2.1) | 5.6% |

**Qwen 4 35B-A3B (post-7.5, TT-149/TT-150):** the shipped recipe is now
4-bit routed experts / **bf16 rest** / fp16 n-gram table. Image input is live
(native ViT, image decode/resize, embedding injection, OpenAI/Anthropic/
Responses image parts; `api-feature-check --media` 11/11). v7.6 LTS adds live
video and PDF input on Qwen 4 and Ornith, and live image and PDF input on both
Inkling 2 Mini installs. The 4E-16R build measures **6.21 tok/s** at
`--ram-budget 12G --max-context 262144 --kv-bits 8` (40 slots), with a
**15.06G** 1M floor at 4-bit KV; its golden is byte-identical on re-check and
`api-feature-check` is **11/11**, including image input. The ANE prefill sidecar is faster but produces a
different greedy continuation, so it is rejected on quality, not shipped.

### 6.x results

Peak decode on a base 8-core M3 MacBook Pro with 24 GB, after a warm-up pass.

| Model | Quantization | GPU | CPU | Terminal-Bench 2.x | Terminal-Bench 4.0 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next 125B-A6B | 4-bit | **5.5 tok/s** | NA | 86% (2.1) | 25% |
| Qwen3.8-Flash-Next 125B-A6B | 8-bit | **2.1 tok/s** | NA | 86% (2.1) | 25% |
| Ornith 1.5 122B | 4-bit | **2.9 tok/s** | NA | 81% (2.1) | NA |
| Ornith 1.5 122B | 8-bit | **1.2 tok/s** | NA | 81% (2.1) | NA |
| Inkling 2 Mini 26B-A5B | UD-Q4_K_XL (Unsloth) | **17.9 tok/s** | NA | 72% (2.1) | 5.6% |
| Inkling 2 Mini 26B-A5B | Original (NVFP4/MXFP8) | **8.1 tok/s** | NA | 72% (2.1) | 5.6% |
| Laguna-S-2.1 118B-A8B *(decode probe)* | 4-bit | **1.5 tok/s** | NA | 70% (2.1) | NA |
| Laguna-S-2.1 118B-A8B *(decode probe)* | 8-bit | **0.7 tok/s** | NA | 70% (2.1) | NA |
| Ornith 1.5 35B-A3B | 4-bit | **21.7 tok/s** | NA | 68% (2.1) | NA |
| Ornith 1.5 35B-A3B | 8-bit | **11.9 tok/s** | NA | 68% (2.1) | NA |
| K2-Horizon-MoVA-36B-A4B *(probe backend)* | 4-bit | **12.4 tok/s** | NA | 59% (2.1) | NA |
| K2-Horizon-MoVA-36B-A4B *(probe backend)* | 8-bit | **2.0 tok/s** | NA | 59% (2.1) | NA |
| Qwen 3.6 35B-A3B | 4-bit | **21.4 tok/s** | NA | 53% (2.1) | NA |
| Qwen 3.6 35B-A3B | 8-bit | **12.4 tok/s** | NA | 53% (2.1) | NA |
| NVIDIA Nemotron 3.5 Bolt 74B-A9B *(CLI only)* | 4-bit | **6.7 tok/s** | **3.6 tok/s** | 51% (2.1) | NA |
| NVIDIA Nemotron 3.5 Bolt 74B-A9B *(CLI only)* | 8-bit | **0.6 tok/s** | **0.9 tok/s** | 51% (2.1) | NA |
| Qwen-AgentWorld 35B-A3B | 4-bit | **21.7 tok/s** | NA | 40% (2.0) | NA |
| Qwen-AgentWorld 35B-A3B | 8-bit | **12.3 tok/s** | NA | 40% (2.0) | NA |
| KAT-Coder-V2.5-Dev 35B-A3B | 4-bit | **17.9 tok/s** | NA | 33% (2.1) | NA |
| KAT-Coder-V2.5-Dev 35B-A3B | 8-bit | **6.9 tok/s** | NA | 33% (2.1) | NA |
| Qwen 3.5 4B (dense) | 4-bit | **22.8 tok/s** | **7.5 tok/s** | 26% (2.1) | NA |
| Qwen 3.5 4B (dense) | 8-bit | **14.1 tok/s** | **7.9 tok/s** | 26% (2.1) | NA |
| Qwen 3.5 9B (dense) | 4-bit | **12.9 tok/s** | **4.4 tok/s** | 9% (2.0) | NA |
| Qwen 3.5 9B (dense) | 8-bit | **7.8 tok/s** | **4.4 tok/s** | 9% (2.0) | NA |
| Qwen 3.5 2B (dense) | 4-bit | **44.4 tok/s** | **17.4 tok/s** | 3% (2.1) | NA |
| Qwen 3.5 2B (dense) | 8-bit | **29.6 tok/s** | **18.1 tok/s** | 3% (2.1) | NA |


## Documentation & Credits

Everything is in the [Wiki](https://github.com/Pummelchen/TinyTitan/wiki).
TinyTitan is a focused fork of
[drumih/turbo-fieldfare](https://github.com/drumih/turbo-fieldfare); the full
acknowledgements are in [CREDITS.md](CREDITS.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright (c) 2026 André Borchert.
