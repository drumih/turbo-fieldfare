# TinyTitan 7.5 (LTS)

**TinyTitan v7.5** is the **long-term support (LTS)** release, focused on the
three shipped `.ssdai` model plugins on Apple Silicon:

- **Ornith 1.5 35B-A3B** (4-bit) — `Ornith35B4BitPlugin`
- **Inkling 2 Mini** (UD-Q4_K_XL Unsloth) — `Inkling2GGUFQ4Plugin`
- **Inkling 2 Mini** (Original NVFP4/MXFP8) — `Inkling2NVFP4Plugin`

New models will be accepted only through a fully working pull request using the
[TPP/1 LLM plugin specification](https://github.com/Pummelchen/TinyTitan/blob/main/docs/plugin-api-v1.md).

### Highlights

- **Standalone TPP/1.1 plugin architecture (`TT-142`):** Retired the 6.x
  serving paths, dense Qwen 3.5 engines, K2-Horizon, Nemotron 3.5 Bolt, and
  unshipped family adapters (`0` external `import TinyTitan` files remain).
  Every shipped install is served by its own isolated plugin with mandatory
  `--kv-bits 4|8|16` and `--max-concurrent-sequences` conformance.
- **Native 1M context for Inkling 2 Mini:** `TinyTitanServer`, `TinyTitanCLI`,
  and `tools/server_launcher.sh` now honour Inkling 2 Mini's native 1M
  (`1048576`) context window with `--rope-scaling none` instead of forcing YaRN.
- **Interactive launcher context & KV controls:** `tools/server_launcher.sh`
  prompts for Context window (`16K`–`2M`, Custom, or Model default) and
  KV-cache precision (`8` / `4` / `16`), and uses canonical OpenCode API IDs
  (`inkling-2-mini-gguf-q4`, `inkling-2-mini-nvfp4`).
- **2026-11-26 repository audit closed (`AUD-0001`–`AUD-0119`):** All 119 audit
  findings resolved with regression tests, including prompt-cache chaos tests,
  live plugin conformance tests, and padded-row logit masking (`AUD-0119`).
- **v7.5 LTS benchmarks (24 GB M3, `--ram-budget 14G`, 256 greedy tokens):**
  - Ornith 1.5 35B-A3B 4-bit: **17.0 tok/s** (160 slots, 32K context, 8-bit KV)
  - Inkling 2 Mini UD-Q4_K_XL (Unsloth): **12.9 tok/s** (100 slots, 16K context, 4-bit KV)
  - Inkling 2 Mini Original (NVFP4/MXFP8): **9.1 tok/s** (84 slots, 16K context, 4-bit KV)

### Checks run

All three shipped golden baselines (`ornith-4`, `inkling2-gguf-q4`,
`inkling2-nvfp4`) verified byte-identical on this M3 host, alongside the full
serial Swift test suite and lint gates.

### Checksum

`tinytitan-7.5-macos-arm64.tar.gz` sha256: `SHA256_PENDING`
`tinytitan-7.5-macos-arm64.tar.gz` size: `ARCHIVE_BYTES_PENDING` bytes
`tinytitan-lib-7.5-macos-arm64.tar.gz` sha256: `LIBRARY_SHA256_PENDING`
`tinytitan-lib-7.5-macos-arm64.tar.gz` size: `LIBRARY_BYTES_PENDING` bytes
`tinytitan-7.5-tools.tar.gz` sha256: `TOOLS_SHA256_PENDING`
`tinytitan-7.5-tools.tar.gz` size: `TOOLS_BYTES_PENDING` bytes
