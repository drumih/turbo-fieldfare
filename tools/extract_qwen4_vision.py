#!/usr/bin/env python3
"""Extract the Qwen 4 35B-A3B vision tower into a sidecar.

The text converter deliberately drops `model.visual.*`; the vision engine needs
those 333 tensors, and the source shards are not kept after conversion. This
tool fetches only the byte ranges that hold them (the four shards that carry the
tower), writes a BF16 safetensors sidecar, and records the names/shapes in
`vision_manifest.json`.

It is phase 1 of `docs/plan-qwen4-vision.md`: preserving the weights, not
serving them. Nothing in the text runtime loads this file.

    python3 tools/extract_qwen4_vision.py \
        --output models/qwen4-35b-a3b_4E16R/vision
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import struct
import subprocess
import sys
import urllib.request

import ml_dtypes
import numpy as np
from safetensors.numpy import save_file

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
ENDPOINT = "https://huggingface.co"
# Consecutive tensor byte ranges closer than this are fetched as one request.
MERGE_GAP = 1 << 20


def fetch(url: str, start: int, end: int) -> bytes:
    result = subprocess.run(
        [
            "curl",
            "-sfL",
            "--retry",
            "3",
            "--retry-all-errors",
            "--max-time",
            "1800",
            "-r",
            f"{start}-{end}",
            url,
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{url}: range {start}-{end} failed (curl {result.returncode})")
    if len(result.stdout) != end - start + 1:
        raise RuntimeError(f"{url}: range {start}-{end} returned {len(result.stdout)} bytes")
    return result.stdout


def shard_header(shard: str) -> tuple[int, dict]:
    url = f"{ENDPOINT}/{REPO}/resolve/{REVISION}/{shard}"
    prefix = fetch(url, 0, 7)
    length = struct.unpack("<Q", prefix)[0]
    header = json.loads(fetch(url, 8, 8 + length - 1))
    return length, header


def main() -> int:
    global REPO, REVISION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument(
        "--repo", default=REPO, help="checkpoint repository (default: Qwen/Qwen4-35B-A3B)"
    )
    parser.add_argument(
        "--revision", default=REVISION, help="pinned revision (default: the Qwen 4 pin)"
    )
    args = parser.parse_args()
    REPO = args.repo
    REVISION = args.revision

    index_url = f"{ENDPOINT}/{REPO}/raw/{REVISION}/model.safetensors.index.json"
    with urllib.request.urlopen(index_url, timeout=60) as response:
        weight_map = json.load(response)["weight_map"]
    vision = {
        name: shard
        for name, shard in weight_map.items()
        if "model.visual." in name or "vision" in name.lower()
    }
    if not vision:
        raise SystemExit("the index has no model.visual.* tensors")

    args.output.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {}
    for shard in sorted(set(vision.values())):
        url = f"{ENDPOINT}/{REPO}/resolve/{REVISION}/{shard}"
        header_len, header = shard_header(shard)
        data_start = 8 + header_len
        names = sorted(
            (name for name, owner in vision.items() if owner == shard),
            key=lambda name: header[name]["data_offsets"][0],
        )
        # Merge nearby ranges; each shard's visual tensors are interleaved with
        # ordinary ones, so a gap cap keeps the request count small without
        # fetching whole shards.
        groups: list[list[tuple[str, int, int]]] = []
        for name in names:
            start, end = header[name]["data_offsets"]
            if groups and start - groups[-1][-1][2] <= MERGE_GAP:
                groups[-1].append((name, start, end))
            else:
                groups.append([(name, start, end)])
        print(f"{shard}: {len(names)} visual tensors in {len(groups)} range(s)")

        def get(
            group: list[tuple[str, int, int]], url: str = url, data_start: int = data_start
        ) -> tuple[list[tuple[str, int, int]], bytes]:
            first = group[0][1]
            last = group[-1][2]
            return group, fetch(url, data_start + first, data_start + last - 1)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for group, block in pool.map(get, groups):
                base = group[0][1]
                for name, start, end in group:
                    meta = header[name]
                    if meta["dtype"] != "BF16":
                        raise SystemExit(f"{name}: expected BF16, got {meta['dtype']}")
                    raw = block[start - base : end - base]
                    array = np.frombuffer(raw, dtype=ml_dtypes.bfloat16).reshape(meta["shape"])
                    tensors[name] = array
                    sources[name] = shard

    out = args.output / "vision_weights.safetensors"
    temporary = args.output / "vision_weights.safetensors.partial"
    save_file(tensors, str(temporary), metadata={"format": "pt", "source": REVISION})
    temporary.replace(out)
    manifest = {
        "version": 1,
        "source": {"repo": REPO, "revision": REVISION},
        "dtype": "BF16",
        "file": out.name,
        "tensors": {
            name: {"shape": list(array.shape), "shard": sources[name]}
            for name, array in sorted(tensors.items())
        },
    }
    (args.output / "vision_manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    total = sum(array.nbytes for array in tensors.values())
    print(f"wrote {out} ({len(tensors)} tensors, {total / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
