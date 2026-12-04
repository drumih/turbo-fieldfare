#!/usr/bin/env python3.13
"""Convert a Qwen3.5-MoE 35B-A3B release -- the shipped Ornith 1.5 35B-A3B --
from its bf16 checkpoint into the affine 4-bit or 8-bit snapshot
TinyTitanRepack installs.

Its text model is the Qwen3.5-MoE 35B-A3B geometry this runtime
already runs as the `qwen36` family (2048 hidden, 40 layers, 256 experts at
top-8, gated-DeltaNet with full attention every fourth layer). What differs
is the source: Qwen ships it as bf16 under the vision wrapper's tensor names,
with the routed experts fused per layer. So this is a streaming converter's
job -- fetch one shard at a time, quantize, write MLX-shaped output, delete the
shard once its output has reached disk -- with this family's renames and slot
policy, and without an n-gram table, PLE constants or indexer.

Disk footprint while running: up to twenty source shards (~90 GB), a few
completed ones waiting to convert, plus the output (about 19.5 GB at 4-bit,
37.8 GB at 8-bit). A source shard is not deleted the moment it converts: it
stays until every tensor converted from it is in a finished output shard, so a
kill before the first 4 GiB flush resumes from the sources on disk instead of
re-fetching them. That adds the sources since the last flush -- about 4 GiB of
output expressed in source bytes, ~14 GB bf16 at this width -- to the peak. The
install TinyTitanRepack writes afterwards is a second copy of the output.

    python3.13 tools/prepare_agentworld.py --plan            # no download
    python3.13 tools/prepare_agentworld.py --bits 4 \\
        --output .build/ornith-affine-4bit --work .build/ornith-shards
    python3.13 tools/prepare_agentworld.py --bits 4 8 \\
        --output .build/ornith-affine --work .build/ornith-shards
        # one download, two snapshots: <output>-4bit and <output>-8bit

Kept at the checkpoint's own bf16 in both widths -- "low-cost data at
16-bit where it helps": the router and the scalar shared-expert gate (they
produce decisions, and a decision either matches the reference or it does
not), the GDN a/b projections (the smallest projections, where a 64-wide
group has the least to amortise over), and every norm, conv tap, A_log and
dt_bias. Together about 45 MB of resident memory. The runtime reads these
tensors' width from their own dtype, which is what the Qwen3.8 8-bit build
established.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from queue import Full, Queue

# The progress line lives beside the shell helpers, not in this file, because
# every converter in this tree draws the identical line: a whole install has to
# read as one story, and two renderers would drift.
sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from progress import Progress  # noqa: E402

try:
    import ml_dtypes
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file
except ImportError as exc:  # pragma: no cover - environment, not logic
    sys.exit(
        f"missing dependency: {exc}\n"
        f"  install them for the interpreter running this file: {sys.executable}\n"
        "    -m pip install safetensors numpy ml_dtypes\n"
        "  (or run this file with an interpreter that has them; TINYTITAN_PYTHON\n"
        "   selects the interpreter that tools/install_models.sh runs these\n"
        "   files with, and this file does not read it)"
    )
# The Qwen3.5-MoE 35B-A3B release this converter builds. Pinned commit: the
# install receipt records the source, and a moved `main` must not silently
# change what "Ornith 1.5 35B-A3B 4-bit" means. The AgentWorld, Qwen3.6,
# KAT-Coder and Ornith-122B entries this table used to carry left with TT-142
# (their installs are not shipped and the installer cannot dispatch them).
MODELS = {
    "ornith15": ("ornith-ai/Ornith-1.5-35B-A3B", "10fbf86fed7ecee4a061f8b499a618f46001cac1"),
}
REPO = MODELS["ornith15"][0]
COMMIT = MODELS["ornith15"][1]
BASE = f"https://huggingface.co/{REPO}/resolve/{COMMIT}"


def select_model(name: str) -> None:
    global REPO, COMMIT, BASE
    REPO, COMMIT = MODELS[name]
    BASE = f"https://huggingface.co/{REPO}/resolve/{COMMIT}"


GROUP_SIZE = 64
BITS_4, BITS_8 = 4, 8
OUTPUT_SHARD_BYTES = 4 << 30

TOKENIZER_FILES = (
    ("tokenizer.json", True),
    ("tokenizer_config.json", True),
    ("special_tokens_map.json", False),
    ("chat_template.jinja", False),
    ("chat_template.json", False),
    ("generation_config.json", False),
    ("vocab.json", False),
    ("merges.txt", False),
)


# --- checksum logging --------------------------------------------------------


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


class ChecksumLogger:
    """Thread-safe UTC-timestamped SHA-256 logger for inputs and outputs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log_record(self, stage: str, sha256: str, size: int, name: str) -> None:
        stamp = utc_timestamp()
        line = f"{stamp}\t{stage}\t{sha256}\t{size}\t{name}\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()

    def log_bytes(self, stage: str, data: bytes, name: str) -> str:
        digest = sha256_bytes(data)
        self.log_record(stage, digest, len(data), name)
        return digest

    def log_file(self, stage: str, path: Path, name: str | None = None) -> tuple[str, int]:
        digest, size = sha256_file(path)
        self.log_record(stage, digest, size, name or path.name)
        return digest, size


# --- quantization ------------------------------------------------------------


def quantize_affine(value: np.ndarray, bits: int) -> tuple[np.ndarray, ...]:
    """Group-64 affine quantization at the requested width.

    It was once duplicated in the Qwen3.8 converter so neither copy could drift
    silently; that converter left the tree with TT-142 (2026-11-27), so this is
    now the only copy.
    """
    value = value.astype(np.float32)
    if value.shape[-1] % GROUP_SIZE:
        raise ValueError(f"last dimension {value.shape[-1]} is not group-aligned")
    shape = (*value.shape[:-1], value.shape[-1] // GROUP_SIZE, GROUP_SIZE)
    grouped = value.reshape(shape)
    bias = grouped.min(axis=-1)
    high = grouped.max(axis=-1)
    levels = (1 << bits) - 1
    scale = np.where(high == bias, np.float32(1), (high - bias) / levels)
    scale = scale.astype(ml_dtypes.bfloat16)
    bias = bias.astype(ml_dtypes.bfloat16)
    quantized = (
        np.rint(
            (grouped - bias.astype(np.float32)[..., None]) / scale.astype(np.float32)[..., None]
        )
        .clip(0, levels)
        .astype(np.uint32)
        .reshape(value.shape)
    )
    lanes = 32 // bits
    words = quantized.reshape(*quantized.shape[:-1], quantized.shape[-1] // lanes, lanes)
    packed = np.zeros(words.shape[:-1], dtype=np.uint32)
    for lane in range(lanes):
        packed |= words[..., lane] << np.uint32(bits * lane)
    return packed, scale, bias


# --- naming ------------------------------------------------------------------


DRAFT_HEAD = False  # --draft-head: convert only the `mtp.*` namespace
HEAD_BITS = BITS_8  # --head-bits: the embedding and lm_head slot
# --dense-bits: attention, GDN and shared-expert width, independent of the
# routed experts. None keeps the old rule (both follow `--bits`). 16 means the
# checkpoint's own bf16 -- the tensors are copied through unquantized, which the
# runtime reads by dtype.
DENSE_BITS: int | None = None

# The projections `--dense-bits` governs. Routed experts are excluded on
# purpose: they are the payload whose width `--bits` names, and mixing the two
# in one option is how a "4-bit" build comes to mean two different things. The
# shared-expert scalar gate is not a projection and is already bf16 through
# `kept_bf16`, which `quant_bits` checks first.
DENSE_ROLES = (".self_attn.", ".linear_attn.", ".mlp.shared_expert.")


def is_draft_norm(name: str) -> bool:
    """Every norm in the draft head (the layer norms, q/k norms, `norm`, and
    `pre_fc_norm_embedding` / `pre_fc_norm_hidden`, whose names do not end
    in `norm`) is zero-centred and kept at bf16."""
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    return "norm" in stem.rsplit(".", 1)[-1]


def skipped(name: str) -> bool:
    """The vision tower and the MTP draft head ride in Qwen3.6's index; the
    text model is what this snapshot is -- unless the draft head is."""
    if DRAFT_HEAD:
        return not name.startswith("mtp.")
    return name.startswith("model.visual.") or name.startswith("mtp.")


def rename(name: str) -> str:
    """Checkpoint name -> the MLX spelling the qwen36 family is repacked from."""
    if DRAFT_HEAD:
        # The qwen36 MTP sidecar is its own one-layer model: `mtp.` stripped,
        # nothing else, matching prepare_ornith_mtp.py's output.
        if name.startswith("mtp."):
            return name[len("mtp.") :]
        raise ValueError(f"unexpected tensor outside the draft head: {name}")
    if name == "lm_head.weight":
        return "language_model.lm_head.weight"
    prefix = "model.language_model."
    if name.startswith(prefix):
        return "language_model.model." + name[len(prefix) :]
    raise ValueError(f"unexpected tensor outside the language model: {name}")


# Zero-centred RMSNorm: transformers' Qwen3_5MoeRMSNorm stores gamma - 1 and
# applies (1 + weight); the runtime, like the MLX checkpoints it was built
# against, applies the stored weight as is. Folded here. The gated
# linear-attention norm (Qwen3_5MoeRMSNormGated) is initialised at one and
# applied plainly, so it is not in this list -- its stored values centre on
# 0.9, where these centre on 0.
UNIT_OFFSET_NORM_SUFFIXES = (
    ".input_layernorm",
    ".post_attention_layernorm",
    ".self_attn.q_norm",
    ".self_attn.k_norm",
    "language_model.model.norm",
)


def fold_unit_offset(out_name: str, value: np.ndarray) -> np.ndarray:
    stem = out_name[: -len(".weight")] if out_name.endswith(".weight") else out_name
    # The draft head has no gated norm; every norm in it is zero-centred
    # (pre_fc_norm_embedding, pre_fc_norm_hidden, the layer norms, norm).
    if DRAFT_HEAD and is_draft_norm(out_name):
        return (value.astype(np.float32) + 1.0).astype(value.dtype)
    if stem.endswith(UNIT_OFFSET_NORM_SUFFIXES):
        return (value.astype(np.float32) + 1.0).astype(value.dtype)
    return value


# Kept at bf16 in both widths. Suffixes of the renamed stem (no `.weight`).
KEEP_BF16 = (
    ".mlp.gate",  # router
    ".mlp.shared_expert_gate",  # 1 row of D
    ".linear_attn.in_proj_a",
    ".linear_attn.in_proj_b",
)


def kept_bf16(name: str) -> bool:
    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    return stem.endswith(KEEP_BF16)


def quant_bits(name: str, width: int) -> int | None:
    """Bits for a renamed tensor, or None to copy it through at bf16.

    Mirrors the runtime's slot model for this family: embedding 8 (embed
    and head), router 8, attention / shared expert / routed expert at the
    build width. The bf16 keeps above override their slot; the runtime sizes
    those tensors from their own dtype.
    """
    if not name.endswith(".weight"):
        return None  # A_log, dt_bias
    if name.endswith("conv1d.weight") or name.endswith("norm.weight"):
        return None
    if DRAFT_HEAD and is_draft_norm(name):
        return None
    if DRAFT_HEAD:
        # Same policy as the Ornith draft: every weight at the build width,
        # norms bf16. The MTP loader sizes every slot from the base width.
        return width
    if kept_bf16(name):
        return None
    if name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight"):
        return HEAD_BITS
    if DENSE_BITS is not None and any(role in name for role in DENSE_ROLES):
        return None if DENSE_BITS == 16 else DENSE_BITS
    return width


def outputs_for(name: str, shape: list[int]) -> list[tuple[str, list[int]]]:
    new = rename(name)
    if new.endswith(".mlp.experts.gate_up_proj"):
        # [experts, 2F, hidden]: gate rows first, then up.
        stem = new[: -len("experts.gate_up_proj")] + "switch_mlp."
        experts, fused, hidden = shape
        return [
            (stem + "gate_proj.weight", [experts, fused // 2, hidden]),
            (stem + "up_proj.weight", [experts, fused // 2, hidden]),
        ]
    if new.endswith(".mlp.experts.down_proj"):
        stem = new[: -len("experts.down_proj")] + "switch_mlp."
        return [(stem + "down_proj.weight", list(shape))]
    return [(new, list(shape))]


# Checkpoints ship the routed experts in one of two shapes, and only the first
# was handled here:
#
#   fused     `...mlp.experts.gate_up_proj`  [experts, 2F, hidden]
#             `...mlp.experts.down_proj`     [experts, hidden, F]
#   per-expert `...mlp.experts.<E>.gate_proj`  [F, hidden]
#              `...mlp.experts.<E>.up_proj`
#              `...mlp.experts.<E>.down_proj`  [hidden, F]
#
# The repacker and the runtime only understand the fused spelling, so a
# per-expert checkpoint must be stacked into it. KAT-Coder-V2.5-Dev is the
# per-expert shape; Qwen 3.6 / AgentWorld / Ornith are the fused one.
PER_EXPERT_RE = re.compile(
    r"^(?P<stem>.*\.mlp\.experts)\.(?P<expert>\d+)\.(?P<role>gate_proj|up_proj|down_proj)\.weight$"
)


def per_expert_routed(out_name: str) -> tuple[str, int, str] | None:
    """(fused target name, expert index, role) for a per-expert routed weight."""
    m = PER_EXPERT_RE.match(out_name)
    if not m:
        return None
    return (
        f"{m.group('stem').replace('.mlp.experts', '.mlp.switch_mlp')}.{m.group('role')}.weight",
        int(m.group("expert")),
        m.group("role"),
    )


def routed_slices(name: str, value: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The routed-expert outputs this source tensor supplies.

    A fused source supplies all experts at once; a per-expert source supplies
    one expert, which the caller files into its slot. Both end up under the
    fused `switch_mlp` spelling, so the repacker sees exactly what it saw
    before.
    """
    routed = per_expert_routed(rename(name))
    if routed is not None:
        return [(routed[0], value)]
    return [(out_name, value) for out_name, _ in outputs_for(name, list(value.shape))]


class FusedExperts:
    """Stacks per-expert routed weights into the fused `switch_mlp` spelling.

    The repacker packs routed experts from *one tensor per layer per role*
    (`switch_mlp.{gate,up,down}_proj.weight`), which is how the fused
    checkpoints ship them. A per-expert checkpoint (KAT-Coder-V2.5-Dev) ships
    256 separate tensors per layer per role instead, so each is filed into its
    slot and the layer emitted once every expert has arrived.

    It has to happen here rather than in the repacker because the fused form is
    what the runtime's expert streaming reads. Without it the experts are
    treated as resident weights, the manifest declares `expertsPerLayer = 0`,
    and the model stops streaming from SSD -- the one thing this runtime is for.

    **Each expert is placed at its own index, never appended.** A fused source
    supplies the whole axis in one tensor, and for a per-expert source the
    tensors arrive in whatever order the shards happen to hold them -- KAT's
    layer-0 experts are spread across shards, so ascending arrival is not
    guaranteed. Appending would put expert *k*'s weights in expert *j*'s slot:
    every byte still matches the checkpoint, the shapes and the manifest are
    right, `validateRoleUniformity` passes, and the model then routes to one
    expert while reading another's weights -- fluent, partly-informed nonsense
    that no downstream check can see. The ordering is therefore asserted, not
    assumed.

    Only one layer's tensors are held: `release` drops an entry as soon as its
    last expert lands, so the peak is one layer's three projections (about
    1.5 GiB at 4-bit) plus the writer's open block.

    Each target also records the *source shards* that contributed to it, which
    is what `hold` answers: an expert in memory is converted bytes that are not
    on disk yet, so the checkpoint shard it came from may not be deleted until
    its layer is emitted and the writers flush (see `release_durable_sources`).
    """

    def __init__(self) -> None:
        self._layers: dict[tuple[int, str], dict] = {}
        # Keyed by width as well as name: `convert_shard` adds one source
        # tensor once per requested width, so a name-only key makes the second
        # width look like a duplicate. Every `--bits 4 8` conversion of a
        # per-expert checkpoint (KAT-Coder-V2.5-Dev) died on the first routed
        # expert of the first shard that carried one. The width has to be part
        # of the key because the two widths are separate output stacks, which
        # is what `_layers` is already keyed by.
        self._seen: set[tuple[int, str]] = set()

    def add(
        self,
        name: str,
        value: np.ndarray,
        width: int,
        writer: "OutputWriter",
        source: Path | None = None,
    ) -> None:
        if (width, name) in self._seen:
            raise ValueError(f"duplicate source tensor {name}")
        self._seen.add((width, name))
        # The expert index comes from the *source* name: `routed_slices`
        # retargets a per-expert tensor to its fused name, which no longer
        # carries one.
        routed = per_expert_routed(rename(name))
        for out_name, piece in routed_slices(name, value):
            target = self._layers.get((width, out_name))
            if target is None:
                target = {"stack": None, "experts": set(), "sources": set()}
                self._layers[(width, out_name)] = target
            if source is not None:
                target["sources"].add(source)
            piece = np.ascontiguousarray(piece)
            if routed is None:
                # Fused source: this one tensor is the whole expert axis.
                target["stack"] = piece
                continue
            expert = routed[1]
            if expert in target["experts"]:
                raise ValueError(f"duplicate expert {expert} for {out_name}")
            stack = target["stack"]
            if stack is None:
                # Preallocate the expert axis and file every expert at its own
                # index. Appending would order the axis by *arrival*, which a
                # per-expert checkpoint does not guarantee -- expert k's weights
                # would land in expert j's slot, so routing would select one
                # expert and read another's weights. Every byte would still
                # match the checkpoint and every shape check would pass.
                stack = np.empty((0, *piece.shape), dtype=piece.dtype)
            if expert >= stack.shape[0]:
                grown = np.empty((expert + 1, *piece.shape), dtype=piece.dtype)
                grown[: stack.shape[0]] = stack
                stack = grown
                target["stack"] = stack
            stack[expert] = piece
            target["experts"].add(expert)

    def release(self, experts_per_layer: int, writers: dict[int, "OutputWriter"]) -> None:
        """Emit every layer whose experts have all arrived, and forget it."""
        done = [
            key
            for key, target in self._layers.items()
            if len(target["experts"]) >= experts_per_layer
        ]
        for key in done:
            width, out_name = key
            emit_fused(out_name, self._layers.pop(key)["stack"], width, writers)
        if done:
            for writer in writers.values():
                writer.flush()

    def pending(self) -> list[str]:
        """Fused tensors still waiting for experts, as `width:name (n/m)`.

        Non-empty at the end means the checkpoint disagrees with its own
        `num_experts`, or a shard was missed. Either way the install would be
        wrong, so `main` refuses to write the index.
        """
        return [
            f"{width}-bit {out_name} ({len(target['experts'])} experts)"
            for (width, out_name), target in sorted(self._layers.items())
        ]

    def hold(self) -> set[Path]:
        """Source shards with at least one expert still buffered here.

        Their converted bytes are only in memory, so the checkpoint shards they
        came from are the only copy of the work: deleting one before the layer
        is emitted and the writers flush is what made a killed per-expert
        conversion re-fetch everything since the last output flush.
        """
        held: set[Path] = set()
        for target in self._layers.values():
            held |= target["sources"]
        return held


def emit_fused(
    out_name: str, stack: list[np.ndarray], width: int, writers: dict[int, "OutputWriter"]
) -> None:
    """Quantize one fused tensor exactly as a fused checkpoint's would be."""
    if len(stack) == 1 and stack[0].ndim == 3:
        # The fused source supplies the whole expert axis in one tensor.
        fused = stack[0]
    else:
        # Stacking supplies the leading expert axis the per-expert form lacks.
        # A short stack means an expert went missing, so the shape check below
        # is what catches an incomplete layer rather than shipping one silently.
        fused = np.stack(stack)
    writer = writers[width]
    bits = quant_bits(out_name, width)
    stem = out_name[: -len(".weight")]
    if bits is None:
        writer.add(out_name, fold_unit_offset(out_name, fused))
        return
    packed, scales, biases = quantize_affine(fused, bits)
    writer.add(stem + ".weight", packed)
    writer.add(stem + ".scales", scales)
    writer.add(stem + ".biases", biases)


def write_config(config: dict, out: Path, tensor_names, width: int) -> dict:
    """config.json with the `quantization` block TinyTitanRepack reads: a base
    width plus every tensor whose width differs, keyed by stem."""
    overrides = {}
    for name in tensor_names:
        if not name.endswith(".weight"):
            continue
        bits = quant_bits(name, width)
        if bits is None or bits == width:
            continue
        overrides[name[: -len(".weight")]] = {"bits": bits, "group_size": GROUP_SIZE}
    config = dict(config)
    if DRAFT_HEAD:
        config["model_type"] = "qwen3_5_mtp"
        config["architectures"] = ["Qwen3_5MoeMTP"]
    config["quantization"] = {
        "bits": width,
        "group_size": GROUP_SIZE,
        "mode": "affine",
        **overrides,
    }
    (out / "config.json").write_text(json.dumps(config, indent=1))
    return config


# --- transport ---------------------------------------------------------------


# Small fetches retry like the shard download does; a single TLS hiccup on
# the index fetch ended one 70 GB build before it started. `--http1.1` for the
# same reason the shard download forces it (see `download`).
RETRY = ["--retry", "5", "--retry-delay", "5", "--retry-all-errors", "--http1.1"]


def fetch_json(remote: str, logger: ChecksumLogger | None = None) -> dict:
    raw = subprocess.run(
        ["curl", "-sfL", "--max-time", "120", *RETRY, f"{BASE}/{remote}"],
        capture_output=True,
        check=True,
    ).stdout
    if logger is not None:
        logger.log_bytes("INPUT", raw, remote)
    return json.loads(raw)


def fetch_header(shard: str) -> dict:
    url = f"{BASE}/{shard}"
    raw = subprocess.run(
        ["curl", "-sfL", "--max-time", "60", *RETRY, "-r", "0-7", url],
        capture_output=True,
        check=True,
    ).stdout
    size = struct.unpack("<Q", raw[:8])[0]
    body = subprocess.run(
        ["curl", "-sfL", "--max-time", "180", *RETRY, "-r", f"8-{8 + size - 1}", url],
        capture_output=True,
        check=True,
    ).stdout
    return json.loads(body)


_in_flight: "set[subprocess.Popen]" = set()
_in_flight_lock = threading.Lock()

# One ranged request per chunk. The host truncates long transfers, so a chunk
# bounds what a failure costs; 32 MiB is small enough that a retry is cheap and
# large enough not to spend the run on request overhead. At 900 s a chunk only
# needs 37 KB/s to finish, below the slowest leg measured on this link; the old
# 64 MiB/300 s pair needed 224 KB/s, which some legs never reached, so a chunk
# could not complete at all. The speed limit still aborts a dead connection.
CHUNK_BYTES = 32 * 1024 * 1024
CHUNK_TIMEOUT = 900
CHUNK_ATTEMPTS = 100
# Chunks fetched concurrently within one shard. The CDN throttles a single
# connection to well under 1 MB/s here, while sixteen concurrent ranged
# requests measured ~5 MB/s aggregate; batching keeps the staging footprint to
# a few hundred MB per shard instead of another whole shard.
PARALLEL_CHUNKS = int(os.environ.get("TINYTITAN_PARALLEL_CHUNKS", "8"))
# One parallel transfer's ceiling. Curl's own --retry restarts a 32 MB range and
# can multiply this by five, so retries belong to this file, which resumes from
# the bytes already on disk instead of refetching the range.
PARALLEL_CHUNK_TIMEOUT = int(os.environ.get("TINYTITAN_PARALLEL_CHUNK_TIMEOUT", "180"))
# Abort a transfer that has effectively stopped. A dead connection does not
# always error: one was observed sitting in `S` with its chunk file static for
# minutes and no curl retry firing, because nothing had timed out. curl only
# checks `--speed-time` against the *average* rate, so this floor is set far
# below a healthy transfer (~300 KB/s observed) and only catches a real stall.
CHUNK_MIN_BYTES_PER_SEC = 12_800
CHUNK_STALL_SECONDS = 60


@lru_cache(maxsize=None)
def expected_size(shard: str) -> int:
    """The shard's exact size in bytes, derived from its own header.

    8 bytes of header length, the header itself, then the payload the header's
    last tensor ends at -- and the result is confirmed against the CDN's
    `Content-Length`. This is the number that makes a partly-written file
    detectable, so it is checked against the server rather than assumed.
    """
    url = f"{BASE}/{shard}"
    prefix = subprocess.run(
        ["curl", "-sfL", "--http1.1", *RETRY, "-r", "0-7", url], capture_output=True, check=True
    ).stdout
    header_len = struct.unpack("<Q", prefix[:8])[0]
    body = subprocess.run(
        ["curl", "-sfL", "--http1.1", *RETRY, "-r", f"8-{8 + header_len - 1}", url],
        capture_output=True,
        check=True,
    ).stdout
    if len(body) != header_len:
        raise RuntimeError(f"{shard}: header {len(body)} bytes, expected {header_len}")
    tensors = json.loads(body)
    tensors.pop("__metadata__", None)
    if not tensors:
        raise RuntimeError(f"{shard}: header carries no tensors")
    payload = max(t["data_offsets"][1] for t in tensors.values())
    derived = 8 + header_len + payload
    # The confirmation is useful, not load-bearing: `derived` comes from the
    # shard's own tensor offsets and is length-checked on every chunk. A HEAD
    # that fails or times out (rate limiting) must not abort a conversion whose
    # range requests are working, so a missing answer skips the confirmation.
    try:
        reported = subprocess.run(
            ["curl", "-sIL", "--http1.1", "--max-time", "30", *RETRY, url],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        ).stdout
    except subprocess.TimeoutExpired:
        reported = ""
    lengths = [
        int(line.split(":", 1)[1])
        for line in reported.splitlines()
        if line.lower().startswith("content-length")
    ]
    if lengths and lengths[-1] != derived:
        raise RuntimeError(
            f"{shard}: header derives {derived} bytes but the server reports {lengths[-1]}"
        )
    return derived


def resolve_url(shard: str) -> str:
    """The CDN URL for a shard, with a fresh token.

    The signed URL expires (about an hour), so a long download must resolve a
    new one rather than reuse the first.

    Retried like the shard fetch itself: this is a `curl -sIL` HEAD, and a
    single transient failure here used to escape as a `CalledProcessError` and
    end the whole run. That cost a 19 GB staging tree on 2026-10-17, after the
    chunked range fetches — which do retry — had survived two network drops.
    """
    # A bounded HEAD, and a fallback that is still correct: `curl -L` follows
    # the hub's redirect itself, so the unresolved URL works with `-r`. A HEAD
    # that hangs (HF rate-limits them during a concurrent conversion) must not
    # hold the whole run open — there is no `--max-time` in RETRY.
    try:
        proc = subprocess.run(
            ["curl", "-sIL", "--max-time", "30", *RETRY, f"{BASE}/{shard}"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"{BASE}/{shard}"
    if proc.returncode != 0:
        return f"{BASE}/{shard}"
    out = proc.stdout
    locations = [
        line.split(":", 1)[1].strip()
        for line in out.splitlines()
        if line.lower().startswith("location:")
    ]
    return locations[-1] if locations else f"{BASE}/{shard}"


def download(
    shard: str,
    work: Path,
    progress: Progress | None = None,
    expected: int | None = None,
    logger: ChecksumLogger | None = None,
) -> Path:
    """Fetch one shard in verified chunks, continuing a partial file.

    The host cannot deliver 5.3 GB in one connection: it truncates the response
    every few minutes (`curl: (18) end of response with N bytes missing`), and
    a single-shot download therefore never finishes -- each attempt restarts
    from zero, and the attempts never get longer than the interval between
    truncations. Ranged requests do work (the CDN answers 206), so the shard is
    fetched as a sequence of chunks and each one is length-checked before it is
    accepted.

    Resuming is safe here, and that is what the length check buys. The
    dangerous case -- appending a fresh copy to a truncated prefix -- produces a
    file whose size is not the header's, so it is rejected instead of being
    decoded into silently wrong weights.

    `progress` is the caller's line for the whole stage: this function reports
    the bytes it lands into it, and routes its own resume and retry messages
    through it so a message never lands in the middle of the bar. Without one it
    prints exactly what it always did, which is what `--plan` and the tests see.

    `expected` is the shard's size, which `main` has already derived for every
    shard to size the progress line. A file already that long is what a killed
    run leaves behind before its output flushes, and it is returned without a
    *body* fetch: the resume that matters on a 250 GB fetch must not move bytes
    it already has. The size is still re-derived from the shard's own header
    when it is not known here, because that header, not a server's word, is
    what makes a partly-written file detectable.
    """

    def tell(text: str) -> None:
        if progress is not None:
            progress.note(text)
        else:
            print(text, flush=True)

    if _stopping.is_set():
        # Do not start (or resume) a shard during a shutdown: the caller has
        # gone, and the bytes would be fetched for nobody.
        raise InterruptedError(f"{shard}: stopped before this shard started")
    dest = work / shard
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected is not None and dest.is_file() and dest.stat().st_size == expected:
        if logger is not None:
            logger.log_file("INPUT", dest, shard)
        if progress is not None:
            progress.add(expected)
        return dest
    expected = expected_size(shard)

    have = dest.stat().st_size if dest.exists() else 0
    if have > expected:
        # Longer than the shard can be: a previous run appended wrongly.
        tell(f"    {shard}: {have} bytes exceeds {expected}, discarding")
        dest.unlink()
        have = 0
    if have == expected:
        if logger is not None:
            logger.log_file("INPUT", dest, shard)
        if progress is not None:
            progress.add(expected)
        return dest
    if have:
        tell(f"    {shard}: resuming at {have / 1e9:.2f} GB of {expected / 1e9:.2f} GB")
    mode = "ab" if have else "wb"
    with open(dest, mode) as out:
        done = have
        while done < expected:
            tasks: list[tuple[int, int, Path]] = []
            cursor = done
            while cursor < expected and len(tasks) < PARALLEL_CHUNKS:
                want = min(CHUNK_BYTES, expected - cursor)
                tasks.append((cursor, want, work / f".{shard}.chunk.{cursor}"))
                cursor += want
            pending = list(tasks)
            for attempt in range(1, CHUNK_ATTEMPTS + 1):
                if _stopping.is_set():
                    raise InterruptedError(f"{shard}: stopped before an attempt")
                transfers: list[tuple[int, int, Path, Path, int]] = []
                for start, want, chunk in pending:
                    have_chunk = chunk.stat().st_size if chunk.exists() else 0
                    if have_chunk > want:
                        chunk.unlink()
                        have_chunk = 0
                    if have_chunk == want:
                        continue
                    part = work / f".{shard}.part.{start}"
                    part.unlink(missing_ok=True)
                    transfers.append((start, want, chunk, part, have_chunk))
                if transfers:
                    # One curl per range. `-r` is a global option in curl, so a
                    # single --parallel invocation applied the last range to
                    # every transfer -- four copies of one range appended at
                    # four offsets, which corrupts the shard's header. Separate
                    # processes give each range its own URL and output.
                    procs: list[subprocess.Popen] = []
                    for start, want, _chunk, part, have_chunk in transfers:
                        procs.append(
                            subprocess.Popen(
                                [
                                    "curl",
                                    "-fL",
                                    "--http1.1",
                                    "--max-time",
                                    str(PARALLEL_CHUNK_TIMEOUT),
                                    "--speed-limit",
                                    str(CHUNK_MIN_BYTES_PER_SEC),
                                    "--speed-time",
                                    str(CHUNK_STALL_SECONDS),
                                    "-r",
                                    f"{start + have_chunk}-{start + want - 1}",
                                    "--silent",
                                    "--show-error",
                                    "-o",
                                    str(part),
                                    resolve_url(shard),
                                ]
                            )
                        )
                    with _in_flight_lock:
                        _in_flight.update(procs)
                    try:
                        for proc in procs:
                            proc.wait()
                        code = next((p.returncode for p in procs if p.returncode != 0), 0)
                    finally:
                        with _in_flight_lock:
                            _in_flight.difference_update(procs)
                    # A transfer that closed early still wrote bytes. Keep them;
                    # the next attempt ranges from the new end instead of
                    # refetching the chunk.
                    for _start, _want, chunk, part, _have in transfers:
                        if part.exists():
                            data = part.read_bytes()
                            if data:
                                with open(chunk, "ab") as sink:
                                    sink.write(data)
                            part.unlink()
                # Append the contiguous completed prefix and stop at the first
                # chunk that is still short. Progress is never held hostage by
                # a single slow range.
                while tasks:
                    start, want, chunk = tasks[0]
                    have_chunk = chunk.stat().st_size if chunk.exists() else 0
                    if have_chunk != want:
                        break
                    out.write(chunk.read_bytes())
                    out.flush()
                    chunk.unlink()
                    if progress is not None:
                        progress.add(want)
                    tasks.pop(0)
                    done = start + want
                if not tasks:
                    break
                got = sum(
                    min(
                        task[2].stat().st_size if task[2].exists() else 0,
                        task[1],
                    )
                    for task in tasks
                )
                want_total = sum(task[1] for task in tasks)
                wait = min(15 * attempt, 120)
                tell(
                    f"    {shard}: {len(tasks)} chunks short "
                    f"({got}/{want_total} bytes, curl {code if transfers else '-'}, "
                    f"attempt {attempt}/{CHUNK_ATTEMPTS}), waiting {wait} s"
                )
                pending = list(tasks)
                if _sleep_unless_stopped(wait):
                    raise InterruptedError(f"{shard}: stopped while retrying")
            else:
                raise RuntimeError(
                    f"{shard}: {len(tasks)} chunks failed after {CHUNK_ATTEMPTS} attempts"
                )
    if dest.stat().st_size != expected:
        raise RuntimeError(f"{shard}: finished at {dest.stat().st_size}, expected {expected}")
    if logger is not None:
        logger.log_file("INPUT", dest, shard)
    return dest


def stop_download() -> None:
    """Terminate every live download. Several run at once in the worker pool."""
    with _in_flight_lock:
        procs = list(_in_flight)
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


# Set when the fetch pool must wind down: the caller left `prefetch_shards` by
# raising (SIGTERM's SystemExit, a keyboard interrupt, a failed shard), so
# nobody is draining the ready queue any more. Fetchers check it instead of
# blocking on a queue that will never move.
_stopping = threading.Event()


def _sleep_unless_stopped(seconds: float) -> bool:
    """Sleep in slices, waking early when the run is stopping.

    A chunk retry waits up to two minutes, and a shutdown that has to sit
    through one is a shutdown that has not happened: the interpreter would
    still be finalizing with fetcher threads alive, which is what aborts.
    Returns True when the run stopped instead of sleeping.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _stopping.is_set():
            return True
        time.sleep(min(0.5, deadline - time.monotonic()))
    return _stopping.is_set()


# How far ahead to download, and with how many connections. The host throttles
# per connection -- measured 70-365 KB/s each -- so this is the lever on how
# long a conversion takes: three connections gave ~1.7 MB/s, and ten alone gave
# the same ~1.7; ten more alongside those raised the combined rate to
# 2.46 MB/s while networkQuality still found ~11 Mbps spare, so the CDN cap is
# per connection and the link is not yet the limit. Twenty fetchers take that
# measured +47% and hold up to twenty source shards (~90 GB at 4.5 GB each).
# Depth only caps the completed shards waiting for the converter, whose pass
# over one is far shorter than its download.
#
# Both are overridable because the 122B width does not fit the 35B staging
# budget: twenty in-flight 5 GB shards plus a 130 GB 8-bit output needs about
# 230 GB, more than this class of Mac has. The defaults stay tuned for the
# 35B models; a 122B run lowers them (see the `ornith122` rows in
# tools/install_models.sh and docs/adding-a-model.md).
PREFETCH_DEPTH = int(os.environ.get("TINYTITAN_PREFETCH_DEPTH", "3"))
FETCHERS = int(os.environ.get("TINYTITAN_FETCHERS", "20"))


def prefetch_shards(
    shards: list[str], fetch, fetchers: int = FETCHERS, depth: int = PREFETCH_DEPTH
):
    """Yield downloaded shards as they arrive, fetching the next ones meanwhile.

    A generator so the caller converts on its own thread while the pool keeps
    the link busy. Each shard is claimed from a shared queue, so N fetchers
    split the list instead of each downloading all of it; an exception from any
    fetcher is re-raised in the caller, where `stop_download` can clean up.

    Shards are yielded in *completion* order, not list order. That is safe here
    because a source shard is independent of the others: the converter writes
    each output tensor once, and the snapshot's index is built from what was
    actually written. Order only changes which layer completes first.
    """
    _stopping.clear()  # one conversion per process; tests re-enter
    ready: Queue = Queue(maxsize=depth)
    pending: Queue = Queue()
    for shard in shards:
        pending.put(shard)

    def post(item) -> None:
        """Hand an item to the consumer, unless the run is stopping.

        Never waits forever. `ready` is deliberately small, so a fetcher that
        has run ahead waits here while the caller converts -- and that wait is
        exactly what a shutdown has to be able to reach.
        """
        while not _stopping.is_set():
            try:
                ready.put(item, timeout=0.5)
                return
            except Full:
                continue

    def fetcher() -> None:
        try:
            while not _stopping.is_set():
                try:
                    shard = pending.get_nowait()
                except Exception:  # noqa: BLE001
                    break
                post(fetch(shard))
        except Exception as exc:  # noqa: BLE001
            post(exc)
        finally:
            post(None)

    threads = [threading.Thread(target=fetcher, daemon=True) for _ in range(fetchers)]
    for thread in threads:
        thread.start()
    sentinels = 0
    try:
        while True:
            item = ready.get()
            if isinstance(item, Exception):
                # The generator closes here, so the remaining fetchers unwind
                # on their next queue operation.
                raise item
            if item is None:
                # Count the sentinels that actually arrived; do not read a shared
                # counter. A fetcher posts its sentinel from a `finally`, so a
                # sentinel can reach this loop before another fetcher's shards are
                # queued, and ending the run on the first one would drop them.
                sentinels += 1
                if sentinels == fetchers:
                    return
                continue
            yield item
    finally:
        # The caller can leave this generator by raising, and the fetchers are
        # daemon threads. A daemon thread still writing to stdout when the
        # interpreter finalizes is a fatal error in CPython 3.14 -- which
        # aborts the process and files a crash report -- so a SIGTERM during a
        # download must not leave one alive. Stop the pool, then join it.
        _stopping.set()
        stop_download()
        for thread in threads:
            thread.join(timeout=10)


def fetch_tokenizer(out: Path, logger: ChecksumLogger | None = None, name_prefix: str = "") -> None:
    for name, required in TOKENIZER_FILES:
        # Fetch to a file, not stdout: curl's own retry loop on stdout appends
        # the retried response to the partial one, which produced an invalid
        # 20.3 MB tokenizer.json from a 12.8 MB file (Ornith install,
        # 2026-12-04). A file target is truncated by each retry, and the JSON
        # files are parsed before they are adopted.
        target = out / name
        partial = out / (name + ".partial")
        data: bytes | None = None
        for _ in range(3):
            partial.unlink(missing_ok=True)
            result = subprocess.run(
                ["curl", "-sfL", "--max-time", "300", *RETRY, "-o", str(partial), f"{BASE}/{name}"],
                capture_output=True,
                check=False,
            )
            if result.returncode != 0 or not partial.exists():
                continue
            candidate = partial.read_bytes()
            if not candidate:
                continue
            if name.endswith(".json"):
                try:
                    json.loads(candidate)
                except json.JSONDecodeError:
                    continue
            data = candidate
            break
        partial.unlink(missing_ok=True)
        if data is None:
            if required:
                raise SystemExit(
                    f"cannot fetch a valid {name} from {REPO}; the snapshot would be "
                    "rejected at repack"
                )
            continue
        if logger is not None:
            logger.log_bytes("INPUT", data, f"{name_prefix}{name}" if name_prefix else name)
        target.write_bytes(data)
        print(f"  {name} ({len(data) / 1e6:.2f} MB)")


# --- conversion --------------------------------------------------------------


class OutputWriter:
    """Accumulates converted tensors and flushes them as safetensors shards."""

    def __init__(self, out: Path):
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.block: dict[str, np.ndarray] = {}
        self.bytes = 0
        self.index: dict[str, str] = {}
        self.total = 0
        self.shard_no = 0

    def add(self, name: str, value: np.ndarray) -> None:
        self.block[name] = value
        self.bytes += value.nbytes
        self.total += value.nbytes
        if self.bytes >= OUTPUT_SHARD_BYTES:
            self.flush()

    def offset(self) -> int:
        """The output position after the last tensor added, right now.

        `total` is every byte converted so far, adopted shards included, so this
        is where a source's last tensor ended in the output stream. Recorded per
        source, it is what `release_durable_sources` compares a flush against.
        """
        return self.total

    def written(self) -> int:
        """The bytes in *finished* output shards; the open block is not counted."""
        return self.total - self.bytes

    def flush(self) -> None:
        if not self.block:
            return
        self.shard_no += 1
        name = f"model-{self.shard_no:05d}.safetensors"
        save_file(self.block, str(self.out / name))
        for key in self.block:
            self.index[key] = name
        print(
            f"    wrote {name} ({self.bytes / 1e9:.2f} GB, {len(self.block)} tensors)", flush=True
        )
        self.block.clear()
        self.bytes = 0

    def finish(self) -> None:
        self.flush()
        final = {}
        for old_key, old_name in self.index.items():
            n = int(old_name.split("-")[1].split(".")[0])
            final[old_key] = f"model-{n:05d}-of-{self.shard_no:05d}.safetensors"
        for n in range(1, self.shard_no + 1):
            src = self.out / f"model-{n:05d}.safetensors"
            done = self.out / f"model-{n:05d}-of-{self.shard_no:05d}.safetensors"
            if src.exists():
                src.rename(done)
            elif not done.exists():
                # Neither name is there: the snapshot is not this run's to
                # finish, and saying so is better than renaming a shard that
                # does not exist (AUD-0102).
                raise FileNotFoundError(f"{src} is missing from the converted snapshot")
            # A kill between two renames leaves the earlier shards renamed;
            # this run renames the rest and leaves those alone.
        index = self.out / "model.safetensors.index.json"
        # The index is what makes the snapshot loadable, so it is written
        # beside and renamed: a kill mid-write must not leave a torn document
        # that the next run then refuses to adopt (AUD-0102; the qwen38
        # converter had the same defect, AUD-0077).
        temporary = self.out / ".model.safetensors.index.json.tmp"
        temporary.write_text(
            json.dumps({"metadata": {"total_size": self.total}, "weight_map": final}, indent=1)
        )
        os.replace(temporary, index)


def convert_shard(
    path: Path, writers: dict[int, OutputWriter], fused: FusedExperts, experts_per_layer: int
) -> None:
    """One source shard into every requested width; the tensor is read once."""
    with safe_open(path, framework="np") as src:
        for name in src.keys():
            if skipped(name):
                continue
            value = src.get_tensor(name)
            if per_expert_routed(rename(name)) is not None:
                # Emitted per completed layer rather than here: a per-expert
                # checkpoint supplies one expert per tensor, and the repacker
                # needs the whole layer's stack in one tensor.
                for width, writer in writers.items():
                    fused.add(name, value, width, writer, path)
                continue
            for out_name, _ in outputs_for(name, list(value.shape)):
                if out_name.endswith("switch_mlp.gate_proj.weight"):
                    piece = value[:, : value.shape[1] // 2, :]
                elif out_name.endswith("switch_mlp.up_proj.weight"):
                    piece = value[:, value.shape[1] // 2 :, :]
                else:
                    piece = value
                piece = np.ascontiguousarray(piece)
                for width, writer in writers.items():
                    bits = quant_bits(out_name, width)
                    if bits is None:
                        writer.add(out_name, fold_unit_offset(out_name, piece))
                        continue
                    stem = out_name[: -len(".weight")]
                    packed, scales, biases = quantize_affine(piece, bits)
                    writer.add(stem + ".weight", packed)
                    writer.add(stem + ".scales", scales)
                    writer.add(stem + ".biases", biases)
    fused.release(experts_per_layer, writers)


def release_durable_sources(
    pending: dict[Path, dict[int, int]],
    writers: dict[int, "OutputWriter"],
    fused: "FusedExperts",
) -> None:
    """Unlink every converted source whose output has reached disk.

    `pending` pairs a source shard with the output offset its last tensor ended
    at, per width (`writer.offset()` when it was converted). `written()` counts
    only finished shards, so `written >= offset` is exactly "every tensor
    converted from this source has been written". A source is dropped only when
    *every* width has written past it -- on a `--bits 4 8` pass the two writers
    hold different byte counts.

    A per-expert checkpoint's routed experts are held in `FusedExperts` until
    their whole layer has arrived, which can be many shards later; `fused.hold()`
    names those sources, and they stay even after the writers are past them.

    An empty-block test (`bytes == 0`) is the wrong instrument here and was the
    first shape tried: `add` flushes in the middle of a shard, so at a shard
    boundary the open block is almost never empty, and a rule that waits for it
    keeps the whole checkpoint on disk until `finish` -- measured on the test
    fixture, every source at every threshold but 1. The offset makes the release
    point the flush that passes the source, not a coincidence of where a shard
    happened to end.
    """
    held = fused.hold()
    for source, offsets in list(pending.items()):
        if source in held:
            continue
        if all(writers[width].written() >= offset for width, offset in offsets.items()):
            source.unlink(missing_ok=True)
            del pending[source]


def plan(index: dict, width: int) -> None:
    """Every tensor's fate, from the index alone. Checks group alignment."""
    wm = index["weight_map"]
    shards = sorted({s for n, s in wm.items() if not skipped(n)})
    headers = {s: fetch_header(s) for s in shards}
    counts: dict[str, int] = {}
    bf16_bytes = 0
    total_out = 0
    fused_sources = 0
    for _shard, header in headers.items():
        for name, meta in header.items():
            if name == "__metadata__" or skipped(name):
                continue
            if per_expert_routed(rename(name)) is not None:
                # Counted per source tensor here, but the snapshot carries one
                # fused tensor per layer per role; say so rather than let the
                # plan imply the repacker will see 30,720 separate experts.
                fused_sources += 1
            for out_name, out_shape in outputs_for(name, meta["shape"]):
                bits = quant_bits(out_name, width)
                n = int(np.prod(out_shape))
                if bits is None:
                    kind = "bf16"
                    bf16_bytes += n * 2
                    total_out += n * 2
                else:
                    if out_shape[-1] % GROUP_SIZE:
                        raise SystemExit(
                            f"{out_name}: last dim {out_shape[-1]} not a multiple of {GROUP_SIZE}"
                        )
                    kind = f"{bits}-bit"
                    total_out += n * bits // 8 + (n // GROUP_SIZE) * 4
                counts[kind] = counts.get(kind, 0) + 1
    if fused_sources:
        print(
            f"  routed experts: {fused_sources} per-expert sources are fused "
            f"into one tensor per layer and role by the converter"
        )
    print(f"{len(shards)} shards, {sum(len(h) - 1 for h in headers.values())} tensors")
    for kind, n in sorted(counts.items()):
        print(f"  {kind:>6}: {n} tensors")
    print(f"  bf16 kept: {bf16_bytes / 1e6:.0f} MB")
    print(f"  output: ~{total_out / 1e9:.1f} GB at {width}-bit")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        choices=sorted(MODELS),
        default="ornith15",
        help="which release to convert (pinned repo and commit)",
    )
    ap.add_argument(
        "--head-bits",
        type=int,
        choices=(4, 8),
        default=8,
        help="embedding and lm_head width (default 8; the head is ~0.5 GB "
        "at 8-bit and ~3.5 ms of every 35B token)",
    )
    ap.add_argument(
        "--dense-bits",
        type=int,
        choices=(4, 8, 16),
        default=None,
        help="width for attention, GDN and shared-expert projections, "
        "independent of --bits: 16 keeps the checkpoint's bf16 (copied "
        "through unquantized), 4 or 8 quantizes them there. Default: the "
        "build width, routed experts included",
    )
    ap.add_argument(
        "--draft-head",
        action="store_true",
        help="convert the mtp.* draft head only, as a qwen3_5_mtp sidecar snapshot",
    )
    ap.add_argument("--plan", action="store_true", help="classify from the index, download nothing")
    ap.add_argument(
        "--bits",
        type=int,
        choices=(4, 8),
        nargs="+",
        default=[4],
        help="one width, or both to write two snapshots from one download",
    )
    ap.add_argument(
        "--output",
        type=Path,
        help="snapshot directory; with two widths, a prefix that gets -4bit/-8bit",
    )
    ap.add_argument("--work", type=Path, help="scratch for in-flight shards")
    ap.add_argument(
        "--checksum-log",
        type=Path,
        help="path to write UTC-timestamped SHA-256 checksums for downloaded "
        "inputs and converted outputs (default: <output>.checksums.log)",
    )
    args = ap.parse_args()
    select_model(args.model)
    global DRAFT_HEAD, HEAD_BITS, DENSE_BITS
    DRAFT_HEAD = args.draft_head
    HEAD_BITS = args.head_bits
    DENSE_BITS = args.dense_bits
    if DENSE_BITS is not None and len(args.bits) > 1:
        ap.error(
            "--dense-bits names one configuration, so --bits takes one width; "
            "a two-width pass writes both snapshots with the same dense policy"
        )

    logger: ChecksumLogger | None = None
    if args.checksum_log is not None:
        logger = ChecksumLogger(args.checksum_log)
    elif args.output is not None and not args.plan:
        resolved_out = args.output.resolve()
        logger = ChecksumLogger(resolved_out.with_name(resolved_out.name + ".checksums.log"))

    config = fetch_json("config.json", logger=logger)
    if config.get("model_type") != "qwen3_5_moe":
        raise SystemExit(f"unexpected model_type {config.get('model_type')!r}")
    index = fetch_json("model.safetensors.index.json", logger=logger)
    widths = sorted(set(args.bits))
    if args.plan:
        for width in widths:
            plan(index, width)
        return 0
    if not args.output or not args.work:
        ap.error("--output and --work are required unless --plan")
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    # Shards that carry only skipped tensors (vision, MTP) are not fetched.
    shards = sorted({s for n, s in index["weight_map"].items() if not skipped(n)})
    # Say what the resume can reuse *before* the first shard request: a run that
    # was killed leaves its in-flight sources in `--work`, and a source is kept
    # there until every tensor converted from it is in a finished output shard
    # (see `release_durable_sources`). A complete one is re-read from disk
    # instead of fetched; a partial one continues from its last byte.
    resumable = [s for s in shards if (work / s).is_file()]
    if resumable:
        resumable_bytes = sum((work / s).stat().st_size for s in resumable)
        print(
            f"  resuming: {len(resumable)} checkpoint shard(s) already in {work} "
            f"({resumable_bytes / 1e9:.2f} GB); a complete one is not downloaded "
            "again, a partial one continues from its last byte",
            flush=True,
        )
    if len(widths) == 1:
        outputs = {widths[0]: args.output}
    else:
        outputs = {w: Path(f"{args.output}-{w}bit") for w in widths}
    writers = {w: OutputWriter(out) for w, out in outputs.items()}
    # Routed experts that ship per-expert rather than fused are stacked back
    # into the one-tensor-per-layer shape the repacker plans from. The expert
    # count is the checkpoint's own `num_experts`, and it is only used here to
    # decide when a layer is complete.
    fused = FusedExperts()
    experts_per_layer = int(config["text_config"]["num_experts"])
    if experts_per_layer <= 0:
        raise SystemExit(f"unusable num_experts {experts_per_layer} in the checkpoint")

    # Fetch ahead with a small pool; see `prefetch_shards` for why concurrency
    # is the lever and how deep it goes.
    #
    # SIGTERM (pkill, a parent script dying) is not an exception in Python:
    # without this the curl children outlive the converter and keep writing
    # shards the next run resumes. Turn it into one so the handler below stops
    # them.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

    # The whole stage on one line: bytes fetched and shards converted. The two
    # run at once (a small fetch pool feeds the converter), so a download bar
    # and a convert bar would fight over the terminal; one line carrying both
    # numbers says exactly where the run is.
    #
    # The sizes are derived once here and handed to `download`, so a source that
    # is already complete on disk is not asked for again -- and an unreadable
    # header stays non-fatal for the line, while the fetch reports it itself.
    sizes: dict[str, int] = {}
    for name in shards:
        try:
            sizes[name] = expected_size(name)
        except Exception:  # noqa: BLE001  # an unreadable header is not fatal here
            continue
    progress = Progress("converting", sum(sizes.values()) or None)
    # A source may leave `--work` only once the output it produced is in a
    # finished shard, recorded as the offset its last tensor ended at. The
    # writers buffer up to `OUTPUT_SHARD_BYTES` (4 GiB) and, for a per-expert
    # checkpoint, `FusedExperts` holds experts until their layer is whole, so a
    # kill before that flush resumes from these files instead of fetching them.
    pending: dict[Path, dict[int, int]] = {}
    done = 0
    try:
        for path in prefetch_shards(
            shards, lambda s: download(s, work, progress, sizes.get(s), logger=logger)
        ):
            done += 1
            progress.show(f"{done}/{len(shards)} shards  {progress.amount}")
            convert_shard(path, writers, fused, experts_per_layer)
            pending[path] = {width: writer.offset() for width, writer in writers.items()}
            release_durable_sources(pending, writers, fused)
    except BaseException:
        stop_download()
        progress.finish()
        raise
    progress.finish(f"  fetched and converted {done} of {len(shards)} shards")
    leftovers = fused.pending()
    if leftovers:
        # A layer whose experts did not all arrive would otherwise be dropped,
        # and the repacker would plan an install with an incomplete expert set
        # -- or silently treat the layer as resident. Fail before the index.
        raise SystemExit("incomplete routed-expert layers: " + "; ".join(leftovers))
    for width, writer in writers.items():
        out = outputs[width]
        writer.finish()
        write_config(config, out, writer.index.keys(), width)
        prefix = "" if len(outputs) == 1 else f"{out.name}/"
        if not DRAFT_HEAD:  # a draft is prompted through its target's tokenizer
            print(f"tokenizer ({width}-bit):")
            fetch_tokenizer(out, logger=logger, name_prefix=prefix)
        if logger is not None:
            for item in sorted(out.iterdir()):
                if item.is_file() and not item.name.startswith("."):
                    logger.log_file("OUTPUT", item, f"{prefix}{item.name}")
        print(f"\naffine snapshot written to {out}")
        print(f"  {writer.shard_no} shards, {writer.total / 1e9:.1f} GB")
    if logger is not None:
        print(f"  checksums written to {logger.path}")
    # The completion point, after every writer's `finish`: each block is empty
    # and every shard is named, so no source has a reader left. Not earlier, so
    # a failure between the last conversion and this line (a tokenizer fetch, a
    # config write) still leaves the sources a retry converts from disk.
    release_durable_sources(pending, writers, fused)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
