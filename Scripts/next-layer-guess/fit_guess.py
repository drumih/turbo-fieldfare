"""Fit the next-layer guess for expert prefetch and write it in the router's
own 8-bit format. See README.md in this directory.

Usage: python3 fit_guess.py <traces-dir> <output.bin> [--slots 16]

<traces-dir> holds the train-* and test-* traces collect_traces.sh writes.
Only train-* traces are fitted; test-* traces are scored, never fitted.

The guess for target layer L+1 is x_L (W_{L+1} + B_{L+1})^T: x_L is layer L's
router input, W_{L+1} the next layer's own router (exported by the trace), and
B_{L+1} a ridge correction fitted so the guess reproduces layer L+1's router
scores. Lambda 1 was chosen on two held-back training prompts.

W + B is quantized the way the runtime stores routers: one byte per weight,
one BF16 scale and bias per 64-wide group, so `router_gemv_gemma4_r4` runs it
unchanged with an effective scale of 1. The output layout is documented on
`NextLayerGuessWeights`.

Needs numpy. Memory is bounded by one layer's inputs at a time.
"""
import argparse, glob, hashlib, json, os, struct
import numpy as np

LAMBDA = 1.0
GROUP = 64
MAGIC = b"TFNLG1\0\0"
# The replayed cache starts empty while the live one starts with prefill's
# experts, so the first decode tokens of every run are replayed, not scored.
WARMUP = 32


def load_trace(directory):
    """A trace written by RoutingTraceWriter, as [tokens, layers] records."""
    meta = json.load(open(os.path.join(directory, "meta.json")))
    D, E, K, nL = meta["hiddenSize"], meta["numExperts"], meta["topK"], meta["numLayers"]
    record = np.dtype([
        ("position", "<i4"), ("layer", "<i4"), ("miss_count", "<i4"),
        ("experts", "<i4", K), ("misses", "<i4", K),
        ("scores", "<f4", E),
        ("router_input", "<f2", D), ("layer_output", "<f2", D),
    ])
    assert record.itemsize == meta["recordBytes"], (record.itemsize, meta)
    data = np.memmap(os.path.join(directory, "trace.bin"), dtype=record, mode="r")
    tokens = len(data) // nL
    return meta, data[: tokens * nL].reshape(tokens, nL)


def load_router(directory, layer, meta):
    path = os.path.join(directory, "router_L%02d.f32" % layer)
    return np.fromfile(path, dtype="<f4").reshape(meta["numExperts"], meta["hiddenSize"])


def bf16(x):
    """Round float32 to the nearest BF16, ties to even; returns uint16 bits."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def quantize(W):
    """W [E, D] float32 -> (uint8 weights [E, D], BF16 scales, biases [E, D/64])."""
    E, D = W.shape
    g = W.reshape(E, D // GROUP, GROUP)
    lo, hi = g.min(axis=2), g.max(axis=2)
    b = bf16(lo)
    s = bf16(np.maximum(hi - from_bf16(b), 1e-12) / 255.0)
    q = np.rint((g - from_bf16(b)[..., None]) / from_bf16(s)[..., None])
    return np.clip(q, 0, 255).astype(np.uint8).reshape(E, D), s, b


def dequantize(q, s, b):
    E, D = q.shape
    g = q.reshape(E, D // GROUP, GROUP).astype(np.float32)
    return (g * from_bf16(s)[..., None] + from_bf16(b)[..., None]).reshape(E, D)


def replay(run, slots, nL, E):
    """Mirror of the runtime's per-layer LFU without count aging: evict the
    lowest use count, ties to the least recently used. Returns, per token and
    layer, the cache contents before the plan and the plan's misses."""
    tokens = run.shape[0]
    before = np.zeros((tokens, nL, E), dtype=bool)
    misses = np.zeros((tokens, nL, E), dtype=bool)
    count = np.zeros((nL, E), dtype=np.int64)
    last = np.zeros((nL, E), dtype=np.int64)
    cached = [set() for _ in range(nL)]
    for t in range(tokens):
        for L in range(nL):
            chosen = [int(e) for e in run[t, L]["experts"]]
            before[t, L, list(cached[L])] = True
            missed = [e for e in chosen if e not in cached[L]]
            count[L, chosen] += 1
            last[L, chosen] = t + 1
            for e in missed:
                if len(cached[L]) >= slots:
                    victim = min((c for c in cached[L] if c not in chosen),
                                 key=lambda c: (count[L, c], last[L, c]))
                    cached[L].remove(victim)
                cached[L].add(e)
            misses[t, L, missed] = True
    return before, misses


def precision(runs, replays, matrices, nL):
    """Share of single prefetches, one per layer transition, that the next
    layer then missed: the `precision` the [early-read ...] line reports."""
    used = issued = 0
    for run, (before, misses) in zip(runs, replays):
        run, before, misses = run[WARMUP:], before[WARMUP:], misses[WARMUP:]
        for L in range(nL - 1):
            x = run[:, L]["router_input"].astype(np.float32)
            scores = np.where(before[:, L + 1], -np.inf, x @ matrices[L].T)
            pick = scores.argmax(axis=1)
            used += int(misses[np.arange(len(pick)), L + 1, pick].sum())
            issued += len(pick)
    return used / issued


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("traces")
    parser.add_argument("output")
    parser.add_argument("--slots", type=int, default=16,
                        help="expert-cache slots the held-out score replays (default 16)")
    args = parser.parse_args()

    def finished(pattern):
        return sorted(d for d in glob.glob(os.path.join(args.traces, pattern))
                      if os.path.exists(os.path.join(d, "done")))
    train_dirs, test_dirs = finished("train-*"), finished("test-*")
    if not train_dirs:
        raise SystemExit("no finished train-* traces in %s" % args.traces)
    meta, _ = load_trace(train_dirs[0])
    nL, E, D = meta["numLayers"], meta["numExperts"], meta["hiddenSize"]
    W = [load_router(train_dirs[0], L, meta) for L in range(nL)]
    train = [load_trace(d)[1] for d in train_dirs]
    print("train: %d prompts, %d decode tokens" % (len(train), sum(len(r) for r in train)))

    fitted, quantized, worst = [], [], 0.0
    for L in range(nL - 1):
        x = np.concatenate([r[:, L]["router_input"] for r in train]).astype(np.float32)
        y = np.concatenate([r[:, L + 1]["scores"] for r in train]).astype(np.float32)
        residual = y - x @ W[L + 1].T
        A = x.T @ x + LAMBDA * len(x) * np.eye(D, dtype=np.float32)
        Wf = W[L + 1] + np.linalg.solve(A, x.T @ residual).T
        q, s, b = quantize(Wf)
        Wq = dequantize(q, s, b)
        worst = max(worst, float(np.abs(Wq - Wf).max() / np.abs(Wf).max()))
        fitted.append(Wf)
        quantized.append((q, s, b, Wq))
    print("quantization: worst |error| / max |weight| %.4f" % worst)

    if test_dirs:
        test = [load_trace(d)[1] for d in test_dirs]
        replays = [replay(r, args.slots, nL, E) for r in test]
        router = [W[L + 1] for L in range(nL - 1)]
        eight_bit = [m[3] for m in quantized]
        print("held-out precision at %d slots: router %.3f, fitted %.3f, fitted 8-bit %.3f" % (
            args.slots, precision(test, replays, router, nL),
            precision(test, replays, fitted, nL),
            precision(test, replays, eight_bit, nL)))
        for name, run, rep in zip(test_dirs, test, replays):
            print("  %s: router %.3f, fitted 8-bit %.3f" % (
                os.path.basename(name), precision([run], [rep], router, nL),
                precision([run], [rep], eight_bit, nL)))

    with open(args.output, "wb") as f:
        header = MAGIC + struct.pack("<6I", nL, E, D, GROUP, 1, nL - 1)
        f.write(header + b"\0" * (64 - len(header)))
        for q, s, b, _ in quantized:
            f.write(q.tobytes())
            f.write(s.tobytes())
            f.write(b.tobytes())
    digest = hashlib.sha256(open(args.output, "rb").read()).hexdigest()
    print("wrote %s: %d bytes, sha256 %s" % (args.output, os.path.getsize(args.output), digest))


if __name__ == "__main__":
    main()
