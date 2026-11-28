"""Probe: which weight format should Inkling-2's ANE prefill sidecar carry?

Open question 1 of `docs/inkling2-ane-prefill-probe-2026-11-22.md`: fp16 copies
of the 24 stored layers' dense projections cost ~1.29 GB on a 24 GB machine
already holding the model, and Core ML's block-wise int8 quantization is
claimed to represent Q8_0 (block 32, one fp16 scale per block) "without further
rounding at about half that". This probe verifies that claim instead of
trusting it, on three axes:

1. **Fidelity** — one full-attention layer's Q/K/V/gate/rel and attn_output
   weights, read as the real stored Q8_0 blocks (llama.cpp's own `gguf-py`
   dequantizes them — the same numerics authority the 2026-11-22 probe used),
   compared per tensor against the fp32 dequantized reference:
   fp16-cast error vs int8-block-quant error, at weight level and GEMM level.
   The int8 emulation is faithful to block-32 single-scale: per block of 32
   along the GGML fast axis, scale = max|x|/127 of the fp16 values, quantize
   round-to-nearest, clip to +/-127 — exactly `linear_symmetric` blockwise,
   which is what `ct.optimize.coreml` applies. The *real* path is measured too:
   the same dense-GEMM Core ML program as the 2026-11-22 probe, compressed with
   `ct.optimize.coreml.linear_quantize_weights` (blockwise int8), predicted on
   `CPU_AND_NE` and scored against the fp32 reference.
2. **Size** — measured bytes per tensor, per layer, and x24 stored layers:
   fp16 = 2 bytes/element, int8-block = 1 byte/element + one fp16 scale per
   32-block = 1.0625 bytes/element; plus the on-disk mlpackage sizes.
3. **Speed** — the same fp16 program vs its compressed twin, median of N
   predictions after warm-up on `CPU_AND_NE` and `CPU_AND_GPU` at T=256 and
   T=512, with the compute plan's ANE placement fraction.

Gates, hard-coded from the 2026-11-22 record: both formats' GEMM error must
stay in the 3.6e-4 fp16 class (ceiling 4.0e-4), int8 within 2x of fp16, and
the compressed model within 1.10x of the fp16 model's ANE latency. The decision
("fp16-copy" or "int8-block") and every margin go into the record json.

The raw GGUF left the tree when the install was converted to `.ssdai` (TT-121),
so by default the probe reads the identical Q8_0 blocks from the install's
resident payload (`model_weights.bin`), where the repacker copied the GGUF
tensor bytes verbatim and indexes them by the resident index. `--gguf` restores
the 2026-11-22 reading path through `GGUFReader` if a raw file exists. Either
way the dequantization is llama.cpp's. No TinyTitan model process runs; the
probe refuses to start while one does. Requires coremltools >= 9 (blockwise
weight compression, MLComputePlan), numpy and gguf-py; run with the Core ML
venv, e.g.::

    ~/.venvs/coreml-py311/bin/python benchmark/inkling2_weight_format_probe.py \\
        --install models/inkling-2-mini_GGUF-Q4 --layer 11 \\
        --output benchmark/ane-prefill/inkling2-weight-format-probe.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import time
from typing import NoReturn

import numpy as np

PROJECTIONS = ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_rel"]
OUTPUT_PROJECTION = "attn_output"
# The 2026-11-22 record measured ANE fp16 GEMM error at 3.6e-4 (attn_output
# 3.8e-4); 4.0e-4 is the ceiling of that class a result must stay under.
FP16_CLASS_CEILING = 4.0e-4
INT8_VS_FP16_FACTOR = 2.0
SPEED_TOLERANCE = 1.10
LAYERS_STORED = 24
BLOCK = 32
# SSDAI resident index v1 (sources/TinyTitanFormat/SSDAIResidentIndexV1.swift).
RESIDENT_HEADER_BYTES = 24
RESIDENT_ENTRY_BYTES = 72
DTYPE_GGUF_Q8_0 = 4
MODEL_PROCESS_PATTERN = (
    "TinyTitanServer|TinyTitanCLI|TinyTitanPackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm"
)


def fail(message: str) -> NoReturn:
    raise SystemExit(f"FAIL: {message}")


def load_gguf_py(llama_cpp: pathlib.Path):
    sys.path.insert(0, str(llama_cpp / "gguf-py"))
    import gguf  # noqa: PLC0415 - path is only known at run time

    return gguf


def refuse_busy_host() -> None:
    """A quiet host is a precondition, not a nicety: a model process in
    flight would land in the medians."""
    result = subprocess.run(
        ["pgrep", "-fl", MODEL_PROCESS_PATTERN], capture_output=True, check=False
    )
    if result.returncode == 0:
        fail(
            "a model process is running (pgrep -fl "
            f"'{MODEL_PROCESS_PATTERN}'); stop it or wait, the probe needs a "
            "quiet host:\n" + result.stdout.decode("utf-8", "replace").strip()
        )


def install_tensor_entries(
    payload: bytes, entry_count: int
) -> dict[str, tuple[int, int, int, tuple[int, ...]]]:
    """name -> (dtype code, file offset, size bytes, nonzero ggml shape)."""
    entries: dict[str, tuple[int, int, int, tuple[int, ...]]] = {}
    offset = RESIDENT_HEADER_BYTES
    for _ in range(entry_count):
        entry = payload[offset : offset + RESIDENT_ENTRY_BYTES]
        name_offset, name_length = struct.unpack_from("<IH", entry, 0)
        name = payload[name_offset : name_offset + name_length].decode("utf-8")
        dtype = entry[6]
        file_offset, size = struct.unpack_from("<QQ", entry, 8)
        shape = tuple(int(d) for d in struct.unpack_from("<III", entry, 24) if d)
        entries[name] = (dtype, file_offset, size, shape)
        offset += RESIDENT_ENTRY_BYTES
    return entries


def rows_columns(shape: tuple[int, ...]) -> tuple[int, int]:
    """The ggml dimensions, zero-padded and stored reversed-ne: the last
    nonzero entry is ne0 (the fast axis, `columns`), the rest multiply to
    `rows` — the same reading InklingQ4Weights.matrix does."""
    if not shape:
        fail("an entry has an empty shape")
    columns = shape[-1]
    rows = 1
    for dimension in shape[:-1]:
        rows *= dimension
    return rows, columns


def read_install(
    install: pathlib.Path, layer: int, names_needed: list[str]
) -> tuple[dict[str, np.ndarray], dict[str, bytes]]:
    """Read the layer's Q8_0 tensors from the `.ssdai` install's resident
    payload, dequantized with gguf-py. The bytes are the GGUF's own."""
    gguf = load_gguf_py(pathlib.Path.home() / ".unsloth/llama.cpp")
    resident_path = install / "model_weights.bin"
    manifest_path = install / "manifest.json"
    for path in (resident_path, manifest_path):
        if not path.is_file():
            fail(f"missing install file {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mask = manifest.get("arch", {}).get("fullAttentionLayerMask")
    if not isinstance(mask, list) or len(mask) <= layer or mask[layer] != 1:
        fail(f"layer {layer} is not a full-attention layer per the manifest")
    with resident_path.open("rb") as handle:
        index_size, _resident_size, entry_count = struct.unpack("<QQQ", handle.read(24))
    # The index spans file offset 0: its 24-byte header is part of it, and
    # the entry/name offsets below are relative to the file start.
    with resident_path.open("rb") as handle:
        payload = handle.read(index_size)
        if len(payload) != index_size:
            fail(f"{resident_path} truncated inside its resident index")
    entries = install_tensor_entries(payload, entry_count)
    missing = [n for n in names_needed if n not in entries]
    if missing:
        fail(f"resident index is missing tensors: {', '.join(missing)}")
    tensors: dict[str, np.ndarray] = {}
    raw_blocks: dict[str, bytes] = {}
    for name in names_needed:
        dtype, file_offset, size, shape = entries[name]
        if dtype != DTYPE_GGUF_Q8_0:
            fail(f"tensor {name} is dtype code {dtype}, expected Q8_0 ({DTYPE_GGUF_Q8_0})")
        rows, columns = rows_columns(shape)
        if size != rows * columns // BLOCK * (BLOCK + 2):
            fail(
                f"tensor {name} payload is {size} bytes, not the "
                f"{rows * columns // BLOCK * (BLOCK + 2)} bytes of "
                f"{rows}x{columns} Q8_0 blocks"
            )
        with resident_path.open("rb") as handle:
            handle.seek(file_offset)
            raw = handle.read(size)
        if len(raw) != size:
            fail(f"tensor {name} payload truncated")
        values = gguf.quants.dequantize(
            np.frombuffer(raw, dtype=np.uint8), gguf.GGMLQuantizationType.Q8_0
        )
        tensors[name] = np.asarray(values, dtype=np.float32).reshape(rows, columns)
        raw_blocks[name] = raw
    return tensors, raw_blocks


def read_gguf(gguf_path: pathlib.Path, names_needed: list[str]):
    """The 2026-11-22 reading path: llama.cpp's `GGUFReader` on a raw GGUF."""
    gguf = load_gguf_py(pathlib.Path.home() / ".unsloth/llama.cpp")
    reader = gguf.GGUFReader(str(gguf_path))
    tensors = {}
    raw_blocks = {}
    for name in names_needed:
        tensor = next((t for t in reader.tensors if t.name == name), None)
        if tensor is None:
            fail(f"{gguf_path} has no tensor {name}")
        if tensor.tensor_type != gguf.GGMLQuantizationType.Q8_0:
            fail(f"tensor {name} is {tensor.tensor_type.name}, expected Q8_0")
        values = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        rows = int(tensor.shape[1])
        columns = int(tensor.shape[0])
        tensors[name] = np.asarray(values, dtype=np.float32).reshape(rows, columns)
        raw_blocks[name] = tensor.data.tobytes()
    return tensors, raw_blocks


def block_scales(values_fp16: np.ndarray) -> np.ndarray:
    """Per-32-block scale = max|x|/127, the GGML Q8_0 and Core ML
    `linear_symmetric` blockwise scheme, along the fast axis."""
    rows, columns = values_fp16.shape
    if columns % BLOCK != 0:
        fail(f"columns {columns} are not a multiple of the {BLOCK}-element block")
    blocks = values_fp16.reshape(rows, columns // BLOCK, BLOCK).astype(np.float32)
    return np.abs(blocks).max(axis=2) / 127.0


def emulate_int8_block(values_fp16: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Round-to-nearest to int8, clip, times the scale — the weight values the
    blockwise scheme reconstructs."""
    rows, columns = values_fp16.shape
    blocks = values_fp16.reshape(rows, columns // BLOCK, BLOCK).astype(np.float32)
    codes = np.clip(np.rint(blocks / np.maximum(scale, np.float32(1e-30))[..., None]), -127, 127)
    return (codes * scale[..., None]).reshape(rows, columns)


def relative_error(candidate: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(candidate - reference) / np.linalg.norm(reference))


def build_model(ct, mb, weight: np.ndarray, tokens: int, path: pathlib.Path):
    """y[t, r] = sum_c x[t, c] * W[r, c], fp16 weights and compute — the same
    program the 2026-11-22 probe measured."""
    columns = weight.shape[1]

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(tokens, columns), dtype=ct.converters.mil.mil.types.fp16)]
    )
    def program(x):
        return mb.linear(x=x, weight=weight.astype(np.float16), name="y")

    model = ct.convert(
        program,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    model.save(str(path))
    return path


def compress_model(ct, model, path: pathlib.Path):
    """The real int8-block path: `ct.optimize.coreml` blockwise int8 weight
    compression (`linear_symmetric` — per-32-block max/127 scale) on the fp16
    program. Raises if coremltools cannot express it; the caller reports."""
    from coremltools.optimize.coreml import (  # noqa: PLC0415 - optional dep
        OpLinearQuantizerConfig,
        OptimizationConfig,
        linear_quantize_weights,
    )

    config = OptimizationConfig(
        global_config=OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype=np.int8, granularity="per_block", block_size=BLOCK
        )
    )
    compressed = linear_quantize_weights(model, config=config)
    compressed.save(str(path))
    return path


def directory_bytes(path: pathlib.Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def ane_fraction(ct, package: pathlib.Path) -> float | None:
    try:
        from coremltools.models.compute_plan import MLComputePlan  # noqa: PLC0415
    except ImportError:
        return None
    compiled = ct.models.utils.compile_model(str(package))
    plan = MLComputePlan.load_from_path(compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
    program = plan.model_structure.program
    total = 0
    on_ane = 0
    for function in program.functions.values():
        for op in function.block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None or op.operator_name in ("const",):
                continue
            total += 1
            on_ane += "NeuralEngine" in type(usage.preferred_compute_device).__name__
    return on_ane / total if total else None


def measure(ct, package: pathlib.Path, units, x: np.ndarray, repeats: int):
    model = ct.models.MLModel(str(package), compute_units=units)
    feed = {"x": x.astype(np.float16)}
    model.predict(feed)  # warm-up and compile
    for _ in range(2):
        model.predict(feed)
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        out = model.predict(feed)["y"]
        samples.append(time.perf_counter() - started)
    return statistics.median(samples), np.asarray(out, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--install",
        default="models/inkling-2-mini_GGUF-Q4",
        help="the `.ssdai` install whose resident payload carries the Q8_0 blocks",
    )
    parser.add_argument(
        "--gguf",
        default="",
        help="read from a raw GGUF instead of the install (the 2026-11-22 path)",
    )
    parser.add_argument("--layer", type=int, default=11)
    parser.add_argument("--tokens", default="256,512")
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--skip-speed", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    try:
        import coremltools as ct  # noqa: PLC0415 - optional dependency
        from coremltools.converters.mil import Builder as mb  # noqa: PLC0415
    except ImportError as error:
        fail(f"coremltools is unavailable ({error}); run with the Core ML venv")

    refuse_busy_host()
    rng = np.random.default_rng(0)
    tokens_list = [int(t) for t in args.tokens.split(",") if t]

    projection_names = [f"blk.{args.layer}.{p}.weight" for p in PROJECTIONS]
    output_name = f"blk.{args.layer}.{OUTPUT_PROJECTION}.weight"
    names_needed = projection_names + [output_name]
    install = pathlib.Path(args.install)
    if args.gguf:
        gguf_path = pathlib.Path(args.gguf)
        if not gguf_path.is_file():
            fail(f"no GGUF at {gguf_path}")
        tensors, raw_blocks = read_gguf(gguf_path, names_needed)
        weight_source = f"gguf:{gguf_path.name}"
        payload_digest = hashlib.sha256(gguf_path.read_bytes()).hexdigest()
    else:
        tensors, raw_blocks = read_install(install, args.layer, names_needed)
        weight_source = f"install:{install.name} resident payload (GGUF Q8_0 blocks)"
        payload_digest = hashlib.sha256(
            b"".join(raw_blocks[n] for n in sorted(raw_blocks))
        ).hexdigest()

    # Fidelity, per tensor, against the fp32 dequantized reference.
    fidelity = []
    for name, weight in tensors.items():
        weight_fp16 = weight.astype(np.float16)
        scale = block_scales(weight_fp16)
        weight_int8_emul = emulate_int8_block(weight_fp16, scale)
        scale_fp16 = scale.astype(np.float16)
        weight_int8_emul_fp16_scale = emulate_int8_block(weight_fp16, scale_fp16)
        rng_tensor = np.random.default_rng(1)
        x = rng_tensor.standard_normal((256, weight.shape[1])).astype(np.float32)
        reference_gemm = x @ weight.T
        codes_preserved = bool(
            np.array_equal(
                np.rint(
                    weight_fp16.reshape(weight.shape[0], -1, BLOCK).astype(np.float32)
                    / np.maximum(scale_fp16.astype(np.float32), 1e-30)[..., None]
                ),
                raw_blocks_to_codes(raw_blocks[name], weight.shape),
            )
        )
        fidelity.append(
            {
                "tensor": name,
                "rows": int(weight.shape[0]),
                "columns": int(weight.shape[1]),
                "gguf_type": "Q8_0",
                "fp16_cast": {
                    "weight_rel_error": relative_error(weight_fp16.astype(np.float32), weight),
                    "gemm_rel_error_T256": relative_error(
                        x @ weight_fp16.astype(np.float32).T, reference_gemm
                    ),
                },
                "int8_block_emulated": {
                    "weight_rel_error": relative_error(weight_int8_emul, weight),
                    "weight_rel_error_fp16_scales": relative_error(
                        weight_int8_emul_fp16_scale, weight
                    ),
                    "gemm_rel_error_T256": relative_error(x @ weight_int8_emul.T, reference_gemm),
                    "stored_codes_reproduced": codes_preserved,
                },
            }
        )

    # Size: measured bytes per format, per tensor, per layer, x24 stored layers.
    elements_total = sum(int(w.size) for w in tensors.values())
    fp16_bytes_layer = 2 * elements_total
    block_count_total = sum(int(w.size) // BLOCK for w in tensors.values())
    int8_bytes_layer = elements_total + 2 * block_count_total
    size_table = {
        "per_layer_elements": elements_total,
        "fp16_bytes_per_layer": fp16_bytes_layer,
        "int8_block_bytes_per_layer": int8_bytes_layer,
        "bytes_per_element": {
            "fp16": 2.0,
            "int8_block": int8_bytes_layer / elements_total,
        },
        "stored_layers": LAYERS_STORED,
        "fp16_mb_24_layers": fp16_bytes_layer * LAYERS_STORED / (1 << 20),
        "int8_block_mb_24_layers": int8_bytes_layer * LAYERS_STORED / (1 << 20),
        "size_ratio_int8_over_fp16": int8_bytes_layer / fp16_bytes_layer,
    }

    if args.skip_speed:
        speed = []
    else:
        stages = {
            "qkv_gate_rel": np.concatenate([tensors[n] for n in projection_names], axis=0),
            OUTPUT_PROJECTION: tensors[output_name],
        }
        units = {
            "ane": ct.ComputeUnit.CPU_AND_NE,
            "gpu": ct.ComputeUnit.CPU_AND_GPU,
        }
        speed = []
        scratch = pathlib.Path(args.output).parent / "weight-format-probe-scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        try:
            for stage, weight in stages.items():
                for tokens in tokens_list:
                    fp16_package = scratch / f"{stage}-{tokens}-fp16.mlpackage"
                    int8_package = scratch / f"{stage}-{tokens}-int8.mlpackage"
                    build_model(ct, mb, weight, tokens, fp16_package)
                    fp16_model = ct.models.MLModel(str(fp16_package))
                    compress_model(ct, fp16_model, int8_package)
                    row = {
                        "stage": stage,
                        "tokens": tokens,
                        "rows": int(weight.shape[0]),
                        "columns": int(weight.shape[1]),
                    }
                    flops = 2.0 * tokens * weight.shape[0] * weight.shape[1]
                    x = rng.standard_normal((tokens, weight.shape[1])).astype(np.float32)
                    reference = x @ weight.T
                    row["fp16"] = {
                        "ane_op_fraction": ane_fraction(ct, fp16_package),
                        "package_mb": directory_bytes(fp16_package) / (1 << 20),
                    }
                    row["int8_block"] = {
                        "ane_op_fraction": ane_fraction(ct, int8_package),
                        "package_mb": directory_bytes(int8_package) / (1 << 20),
                    }
                    for engine, unit in units.items():
                        seconds, got = measure(ct, fp16_package, unit, x, args.repeats)
                        row["fp16"][engine] = {
                            "ms": seconds * 1e3,
                            "tflops": flops / seconds / 1e12,
                            "rel_error": relative_error(got, reference),
                        }
                        seconds, got = measure(ct, int8_package, unit, x, args.repeats)
                        row["int8_block"][engine] = {
                            "ms": seconds * 1e3,
                            "tflops": flops / seconds / 1e12,
                            "rel_error": relative_error(got, reference),
                        }
                    speed.append(row)
                    print(
                        f"{stage:13s} T={tokens:4d}  "
                        f"fp16 ane {row['fp16']['ane']['ms']:6.2f} ms "
                        f"err {row['fp16']['ane']['rel_error']:.2e}  "
                        f"int8 ane {row['int8_block']['ane']['ms']:6.2f} ms "
                        f"err {row['int8_block']['ane']['rel_error']:.2e}  "
                        f"ane-ops {row['int8_block']['ane_op_fraction']}"
                    )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    # Decision: fidelity gates first, then speed; size is informational (it is
    # fixed by the formats), the fidelity gates are the ones that can reject.
    fp16_max = (
        max(max(row["fp16"]["ane"]["rel_error"], row["fp16"]["gpu"]["rel_error"]) for row in speed)
        if speed
        else max(f["fp16_cast"]["gemm_rel_error_T256"] for f in fidelity)
    )
    int8_max = (
        max(
            max(row["int8_block"]["ane"]["rel_error"], row["int8_block"]["gpu"]["rel_error"])
            for row in speed
        )
        if speed
        else max(f["int8_block_emulated"]["gemm_rel_error_T256"] for f in fidelity)
    )
    speed_ratios = {
        f"{row['stage']}-T{row['tokens']}": row["int8_block"]["ane"]["ms"]
        / row["fp16"]["ane"]["ms"]
        for row in speed
    }
    fp16_in_class = fp16_max <= FP16_CLASS_CEILING
    int8_within_factor = int8_max <= INT8_VS_FP16_FACTOR * fp16_max
    int8_in_class = int8_max <= FP16_CLASS_CEILING
    speed_ok = all(ratio <= SPEED_TOLERANCE for ratio in speed_ratios.values())
    codes_all_reproduced = all(
        f["int8_block_emulated"]["stored_codes_reproduced"] for f in fidelity
    )
    decision = (
        "int8-block"
        if (fp16_in_class and int8_within_factor and int8_in_class and speed_ok)
        else "fp16-copy"
    )
    payload = {
        "probe": "inkling2-weight-format",
        "question": "fp16-copy vs int8-block for the ANE prefill sidecar's dense projections",
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "machine": platform.platform(),
        "coremltools": ct.__version__,
        "numpy": np.__version__,
        "layer": args.layer,
        "weight_source": weight_source,
        "weight_payload_sha256": payload_digest,
        "int8_emulation": "faithful block-32 single-scale: per block of 32 along the GGML "
        "fast axis, scale = max|x|/127 of the fp16 values, round-to-nearest, clip "
        "to +/-127 (linear_symmetric blockwise); the real path — "
        "ct.optimize.coreml.linear_quantize_weights blockwise int8 — is measured "
        "end to end in the speed table",
        "repeats": args.repeats,
        "host": {
            "loadavg": os.getloadavg(),
            "model_process_pgrep_clean": True,
        },
        "fidelity_per_tensor": fidelity,
        "size": size_table,
        "speed": speed,
        "gates": {
            "fp16_class_ceiling": FP16_CLASS_CEILING,
            "int8_vs_fp16_factor": INT8_VS_FP16_FACTOR,
            "speed_tolerance": SPEED_TOLERANCE,
            "fp16_max_rel_error": fp16_max,
            "int8_max_rel_error": int8_max,
            "fp16_in_class": fp16_in_class,
            "int8_within_factor_of_fp16": int8_within_factor,
            "int8_in_class": int8_in_class,
            "int8_ane_speed_ratio_max": max(speed_ratios.values()) if speed_ratios else None,
            "int8_ane_speed_ok": speed_ok,
            "stored_codes_reproduced_by_requantization": codes_all_reproduced,
            "without_further_rounding": bool(codes_all_reproduced and int8_within_factor),
        },
        "decision": {
            "format": decision,
            "fidelity_margin_int8_over_fp16": int8_max / fp16_max if fp16_max else None,
            "size_ratio_int8_over_fp16": size_table["size_ratio_int8_over_fp16"],
            "speed_margin_int8_over_fp16_ane": max(speed_ratios.values()) if speed_ratios else None,
        },
    }
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"decision: {decision}  (record: {out})")


def raw_blocks_to_codes(raw: bytes, shape) -> np.ndarray:
    """The stored int8 codes of a Q8_0 payload, as (rows, cols//32, 32)."""
    rows, columns = shape
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    return blocks[:, 2:].copy().view(np.int8).reshape(rows, columns // BLOCK, BLOCK)


if __name__ == "__main__":
    main()
