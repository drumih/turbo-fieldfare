# TT golden capture

Golden capture is opt-in and model-independent. It does not change production
sampling, prefill, QSA, or output defaults. Without `TINYTITAN_ACT_DUMP`, the
activation and QSA writers perform no capture I/O. `--capture-manifest` writes
only after a successful completion.

## Future Qwen 3.8 command

The reference-only `Qwen38FlashNext` route is restored. `Model.load` admits exactly
`qwen38flash` and reaches normal integrity/payload validation; a model-free regression
test pins that path and confirms `qwen36` is still rejected at the family gate. Run this
only after the Qwen SSDAI install is complete and carries a valid
`verified-install.json` receipt. No model execution is part of the route restoration:

```sh
TINYTITAN_ACT_DUMP=/Users/node1/Downloads/TTDD/captures/qwen38-tt \
TINYTITAN_ACT_DUMP_POSITION_SET=0,3,9 \
TINYTITAN_ACT_DUMP_LAYER_LIMIT=47 \
TINYTITAN_ACT_DUMP_ALL_LAYERS=1 \
TINYTITAN_ACT_DUMP_MAX_BYTES=68719476736 \
TINYTITAN_SEQUENTIAL_HC_PREFILL=1 \
TINYTITAN_QSA_GPU_SELECT=0 \
swift run --package-path /Users/node1/Downloads/TTDD/reference-TT TinyTitanCLI \
  --model /Users/node1/Downloads/TTDD/models/qwen3.8-flash-next_125B_A6B_4E-8R-16N \
  --prompt-ids 151644,872,198,90 \
  --max-new 16 --max-context 32768 \
  --temperature 0 --top-k 0 --top-p 1 \
  --repetition-penalty 1 --presence-penalty 0 --seed 0 \
  --prefill-chunk 1 --kv-bits 16 \
  --capture-manifest /Users/node1/Downloads/TTDD/captures/qwen38-tt/manifest.json \
  --capture-source-revision "$(git -C /Users/node1/Downloads/TTDD/reference-TT rev-parse HEAD)"
```

`--prompt-ids` is comma-separated, ordered, and consumed verbatim: no BOS
insertion, chat template, sorting, or deduplication. The prompt IDs in the
manifest include repeated IDs in their original order. Every explicit ID is
validated against the loaded architecture's `vocabSize` before generation or
slot state is touched; negative IDs and IDs greater than or equal to that width
fail with `TinyTitanError.invalidPromptTokenID`. Generated IDs include
the terminal EOS/end-of-turn token, even though that token produces no visible
text. `stop_position` is zero-based absolute sequence position, or null when no
token was generated.

## Completion manifest schema (version 1)

JSON uses snake_case and sorted keys. Required top-level fields:

- `schema_version`: integer `1`.
- `prompt_token_ids`, `generated_token_ids`: arrays of signed 32-bit IDs in
  execution order; negative IDs are rejected at input.
- `generated_token_count`: exact generated array count, including stop tokens.
- `stop_reason`: `eos`, `endOfTurn`, `maxTokens`, `stopString`, `toolCalls`, or
  `external`; `stop_position`: prompt count plus generated count minus one.
- `activation_positions`: sorted, unique, non-negative requested positions.
- `configuration`: `max_new_tokens`, `temperature`, `top_k`, `top_p`,
  `repetition_penalty`, `presence_penalty`, `seed`, and `stop_strings`.
- `runtime`: `context_window`, resolved `prefill_chunk`, `kv_cache_bits`,
  `rope_scaling`, `thinking_mode`, `reasoning_effort`, `capture_layer_limit`,
  `capture_all_layers`, `qsa_budget`, `qsa_gpu_select`,
  `sequential_hc_prefill`, and `capture_byte_budget`.
- `provenance`: `engine` (`TinyTitan`), exact TT `source_revision`, `model_id`,
  absolute `model_path`, the checkpoint's `source_snapshot_hash`, and the
  installed `manifest.json` SHA-256 in `install_manifest_sha256`.
- `artifacts`: path-sorted `relative_path`, `byte_count`, and streaming SHA-256
  records for every capture file. Freezing refuses missing selected-position
  token, QSA, router, or PLE records and requires a run-matched `decisions.json`
  with exact architecture layer coverage at every executed position, including
  nonprobes. The manifest itself is excluded.

Writing validates these invariants and propagates directory, encoding, and write
errors. An interrupted or failed generation has no completion manifest.

## Activation and QSA layout

`TINYTITAN_ACT_DUMP_POSITION_SET=9,0,3,9` selects exactly positions 0, 3, and 9;
the manifest records `[0,3,9]`. Legacy `TINYTITAN_ACT_DUMP_FIRST_POSITION` and
`TINYTITAN_ACT_DUMP_POSITIONS` still describe a range when no set is supplied.
Activations remain `pos<N>/<stage>.f16`, with `token.txt` beside them. Every
selected chunked-prefill row writes its token, including positions at and across
chunk boundaries; scalar decode keeps the same layout.

Every selected QSA layer and row writes `pos<N>/qsa_layer<L>.json`, not a shared
root file. Fields are `layer`, `position`, `mask`, `compact_indices`,
`compact_count`, `scores`, `cut_margin`, and `tied_blocks`. Dense-window rows
serialize an all-ones mask, complete compact indices, and that query row's
captured FP32 block scores, with null margin. Sparse margins are the lowest
selected block score minus the
highest rejected block score; tied blocks contain ascending zero-based block
IDs with exactly equal scores. Capture-mode allocation and write failures are
thrown instead of producing a partial capture silently. Probe scores include the
dense-exact window. Selected cell IDs are validated as exactly the ascending
set indicated by the mask.

Each routed probe layer writes `pos<N>/router_layer<L>.u32` (expert IDs),
`.f16` (routing weights), and `.f32` (all raw router logits). Each PLE probe
writes `ple.json` with its exact `input_token_id` and ordered `row_ids`. Every
executed position, including nonprobes, writes `decisions.json` with its input
token, per-layer router IDs, QSA selected cell IDs, and PLE row/token IDs;
nonprobes write no router payloads, QSA score files, or activation tensors.
All writes share the positive `TINYTITAN_ACT_DUMP_MAX_BYTES` budget. Missing
buffers, inconsistent counts/IDs, and budget exhaustion fail the generation.
The capture root must be new or empty. Each run creates `capture-run.json` with
a fresh `run_id`, repeated by every decision record; stale or mixed-run roots
cannot satisfy freezing.
For the FP16 parity route, use `--kv-bits 16` and
`TINYTITAN_SEQUENTIAL_HC_PREFILL=1`; trace-only next-layer router probes are
suppressed during capture so they cannot overwrite authoritative logits.

## Raw persistent-Q4 gate/up records

`TINYTITAN_ACT_DUMP_MOE_GATE_UP=1` opts into scalar-decode phase-1 capture and
requires the normal capture store, Q4 routed weights, selected probe positions, and the
inclusive activation layer limit. Full and subset kernels write the existing FP32
`float2` result before SwiGLU; the activation computation is unchanged. Records drain
with the completed routed command.

For layer `L`, absolute position `N`, and zero-based route slot `S`, the files are
`pos<N>/moe_layer<L>_slot<S>_gate.f32` and
`pos<N>/moe_layer<L>_slot<S>_up.f32`. Each contains exactly `moeIntermediateSize`
contiguous native-endian FP32 values in intermediate-channel order. Slot identity is the
router rank, not the expert ID; `router_layer<L>.u32` supplies the corresponding IDs.
The store rejects inconsistent widths, unselected positions, missing buffers, and budget
overflow. Freezing with this option requires both files for every selected scalar-decode
position, enabled layer, and route slot. Prefill and wide-verify paths do not emit these
records, so enabling this option with positions that run only through those paths fails
freezing rather than silently accepting missing coverage.

## Remaining limits

Qwen 3.8 execution and model-derived parity evidence remain blocked on a complete,
receipt-verified install. At verification time the named directory had no
`verified-install.json`; all 56 payload files named by its manifest were absent,
including `model_weights.bin`, `ngram_table.bin`, 48 packed-expert layers,
`packed_experts/layout.json`, `ple_constants.json`, and four tokenizer files. A temporary
`.model_weights.bin.IYfWvmQ899` held 2,398,420,992 bytes against the manifest's
5,259,474,176-byte resident payload. The route itself is restored and factory/capture
tests are model-free. Scalar decode applies the detail-layer limit to the completed
layer whose routed command was drained: the boundary layer is included, and the final
layer writes `mlp_out` and `moe_acts` after its routed command completes. Chunked
prefill writes the canonical decode names for each selected row at its actual
position: `embed` and every layer's `entry` are independent of the detail limit;
attention, hidden, MLP, and PLE stages use the inclusive detail limit. Mutable stages
are copied into staging within their producing command buffer, and captures are read
only after that command or the MoE tail completes. Existing whole-chunk debug records
are unchanged. GGUF stage capture keeps its separate opt-in format and is not converted
to this manifest. No real model was run for this generic capture implementation.
