# Fitted next-layer guess

`--early-expert-read fitted` (the app's **Prediction: Fitted**) predicts layer
L+1's experts with a matrix fitted offline. The runtime ships it as
[`NextLayerGuess/gemma-4-26b-a4b-it-4bit.bin`](../../Sources/TurboFieldfare/NextLayerGuess/),
listed in `index.json` by the model's manifest `sourceSnapshotHash`. A model
without an entry falls back to `router`. These scripts rebuild the file, or
fit one for another model with the same layout.

## What is fitted

`router` scores layer L+1's experts as `x_L · W_{L+1}ᵀ`: layer L's router input
times layer L+1's own router. `fitted` uses `x_L · (W_{L+1} + B_{L+1})ᵀ`. `B` is a
per-layer ridge correction (λ = 1), fitted so the guess reproduces layer L+1's
router scores. `W` is the model's router, unchanged. The file holds `W + B`,
quantized to the router's 8-bit format, so the existing router kernel runs it.
That is 29 matrices of 128 × 2,816 bytes plus scales: 11.1 MB, mapped read-only.

The training data are the seven prompts the app shows
([`app-prompts.json`](../../Sources/TurboFieldfareApp/Core/Resources/app-prompts.json)),
400 new tokens each: 2,119 decode tokens on the M1 that fitted the shipped
file. The three [benchmark prompts](../../docs/benchmark-prompts/real-generation-v1/)
are held out and only scored.

## Rebuild it

Needs a release build, the installed model, about 2 GB of free disk for the
traces, and `python3` with numpy. Run one model process at a time.

```bash
swift build -c release
Scripts/next-layer-guess/collect_traces.sh scratch/gemma4.gturbo scratch/next-layer-traces
python3 Scripts/next-layer-guess/fit_guess.py scratch/next-layer-traces scratch/next-layer-guess.bin
```

`collect_traces.sh` runs the CLI with `TURBO_FIELDFARE_ROUTING_TRACE=<dir>`,
which makes the runner write each layer's router as a dense matrix and one
record per decode token per layer (`RoutingTraceWriter`). A traced run waits
for every layer, so its timings are not benchmark figures. Reruns skip
finished traces.

`fit_guess.py` fits on `train-*`, prints the held-out precision for `router`
and `fitted` (the share of single prefetches the next layer then missed, as
`[early-read …]` reports it), and writes the file with its SHA-256. To ship a
file, copy it into `Sources/TurboFieldfare/NextLayerGuess/` and add an
`index.json` entry with the model's `sourceSnapshotHash` and that SHA-256.

On the 8 GB M1 MacBook Air that fitted it, these commands at this revision
reproduce the shipped file byte for byte (SHA-256 `b1824244…dc3dcd`) in
about 27 minutes of collection and 20 seconds of fitting, with held-out
precision 0.705 for `router` and 0.848 for `fitted` at 16 slots. Another Mac
may generate slightly different text and so fit a slightly different file.
