#!/usr/bin/env python3
"""Tests for the Qwen3.5-MoE converter, and the per-expert fusion at two widths.

`FusedExperts` stacks a per-expert checkpoint (KAT-Coder-V2.5-Dev: 30,720
`mlp.experts.<E>.{gate,up,down}_proj` tensors) into the fused `switch_mlp`
spelling the repacker and runtime read. Two things about it failed in the
field, and both are pinned here:

- **The duplicate guard was blind to the width.** `convert_shard` adds one
  source tensor once per requested width, and `tools/install_models.sh` always
  converts this family with `--bits 4 8`, so the guard's name-only key made
  the second width look like a repeated tensor. Every katcoder install died on
  the first routed expert of the first shard that carried one, with the
  message in issue #19. The regression test walks the real call site
  (`convert_shard` over a synthetic safetensors shard), not just `add`.
- **Expert placement is by index, never by arrival.** A per-expert checkpoint
  does not promise that expert k arrives before expert j, and appending would
  put one expert's bytes in another's slot: every shape and every byte check
  would still pass, and the model would route to one expert while reading
  another's weights. The ordering is asserted, so it is tested.

The guard still has to fire on a genuine repeat (the same tensor twice at the
same width), which is the reason it exists; that is tested too.

    cd benchmark && python3.13 -m unittest test_prepare_agentworld -v

It imports the converter, which imports numpy, ml_dtypes and safetensors, so it
skips where those are absent.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    import prepare_agentworld as prepare

    IMPORT_ERROR = ""
except SystemExit as exc:  # the module exits when a dependency is missing
    prepare = None
    IMPORT_ERROR = str(exc)


class Recorder:
    """The writer surface `FusedExperts.release` uses, without any IO."""

    def __init__(self) -> None:
        self.added: list[tuple[str, tuple]] = []
        self.flushes = 0

    def add(self, name: str, value) -> None:
        self.added.append((name, tuple(value.shape)))

    def flush(self) -> None:
        self.flushes += 1


EXPERT = "model.language_model.layers.6.mlp.experts.{}.down_proj.weight"
FUSED = "language_model.model.layers.6.mlp.switch_mlp.down_proj.weight"


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class PerExpertNamingTests(unittest.TestCase):
    def test_kats_failing_name_is_recognised_as_a_per_expert_routed_weight(self):
        target, expert, role = prepare.per_expert_routed(prepare.rename(EXPERT.format(0)))
        self.assertEqual(target, FUSED)
        self.assertEqual(expert, 0)
        self.assertEqual(role, "down_proj")

    def test_a_fused_name_is_not_taken_for_a_per_expert_one(self):
        self.assertIsNone(
            prepare.per_expert_routed(
                prepare.rename("model.language_model.layers.6.mlp.experts.down_proj.weight")
            )
        )


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class FusedExpertsBothWidthsTests(unittest.TestCase):
    def test_one_tensor_adds_at_every_width(self):
        """Issue #19: the second width is not a duplicate."""
        import numpy as np

        fused = prepare.FusedExperts()
        for width in (4, 8):
            fused.add(EXPERT.format(0), np.full((64, 64), 7, dtype=np.float32), width, None)
        self.assertEqual({width for width, _ in fused._layers}, {4, 8})

    def test_a_repeat_at_one_width_is_still_a_duplicate(self):
        import numpy as np

        fused = prepare.FusedExperts()
        value = np.full((64, 64), 7, dtype=np.float32)
        fused.add(EXPERT.format(0), value, 4, None)
        with self.assertRaisesRegex(ValueError, "duplicate source tensor"):
            fused.add(EXPERT.format(0), value, 4, None)

    def test_experts_land_at_their_own_index_not_arrival_order(self):
        import numpy as np

        fused = prepare.FusedExperts()
        for expert in (2, 0, 1):  # arrival order is not expert order
            fused.add(EXPERT.format(expert), np.full((64, 64), expert, dtype=np.float32), 4, None)
        stack = fused._layers[(4, FUSED)]["stack"]
        self.assertEqual(stack.shape[0], 3)
        for expert in range(3):
            self.assertEqual(float(stack[expert][0, 0]), float(expert))

    def test_release_emits_a_fused_tensor_per_width(self):
        import numpy as np

        fused = prepare.FusedExperts()
        for expert in (0, 1):
            for width in (4, 8):
                fused.add(
                    EXPERT.format(expert), np.full((64, 64), expert, dtype=np.float32), width, None
                )
        writers = {4: Recorder(), 8: Recorder()}
        fused.release(experts_per_layer=2, writers=writers)
        for writer in writers.values():
            names = [name for name, _ in writer.added]
            self.assertEqual(
                names,
                [FUSED, FUSED.replace(".weight", ".scales"), FUSED.replace(".weight", ".biases")],
            )
            self.assertEqual(writer.added[0][1][0], 2)  # the expert axis
        four, eight = (dict(writers[w].added) for w in (4, 8))
        self.assertNotEqual(four[FUSED], eight[FUSED])  # 4-bit packs narrower than 8-bit
        self.assertEqual(fused.pending(), [])

    def test_an_incomplete_layer_is_reported_rather_than_released(self):
        import numpy as np

        fused = prepare.FusedExperts()
        fused.add(EXPERT.format(0), np.full((64, 64), 0, dtype=np.float32), 4, None)
        writers = {4: Recorder()}
        fused.release(experts_per_layer=2, writers=writers)
        self.assertEqual(writers[4].added, [])
        self.assertEqual(len(fused.pending()), 1)


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class DurableSourceTests(unittest.TestCase):
    """A source shard is dropped only once its output is on disk.

    The converter buffers converted tensors twice -- in `OutputWriter` until
    `OUTPUT_SHARD_BYTES` and, for a per-expert checkpoint, in `FusedExperts`
    until the whole layer has arrived. Deleting a source while either holds its
    bytes is what made a kill before the first flush resume by re-downloading
    everything; these pin both halves of the rule and the two-width case.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)

    @staticmethod
    def writer(written: int):
        """The writer surface the release rule reads: finished shards only."""
        return SimpleNamespace(written=lambda: written)

    def source(self, name: str) -> pathlib.Path:
        path = self.dir / name
        path.write_bytes(b"a checkpoint shard")
        return path

    def test_a_source_waiting_on_one_writer_stays(self):
        # `--bits 4 8`: the 8-bit writer has written past the source, the 4-bit
        # one has not. Only one width is durable, so nothing may go.
        source = self.source("model-00001-of-00013.safetensors")
        pending = {source: {4: 2000, 8: 4000}}
        prepare.release_durable_sources(
            pending,
            {4: self.writer(1000), 8: self.writer(9000)},
            prepare.FusedExperts(),
        )
        self.assertTrue(source.exists())
        self.assertEqual(pending, {source: {4: 2000, 8: 4000}})

    def test_a_source_is_dropped_once_every_writer_wrote_past_it(self):
        source = self.source("model-00001-of-00013.safetensors")
        pending = {source: {4: 2000, 8: 4000}}
        prepare.release_durable_sources(
            pending, {4: self.writer(2000), 8: self.writer(9000)}, prepare.FusedExperts()
        )
        self.assertFalse(source.exists())
        self.assertEqual(pending, {})

    def test_an_empty_block_is_not_a_flush(self):
        # The rule this replaced: `bytes == 0` looks durable, but the writer has
        # written only 1000 bytes of finished shards while the source ended at
        # 5000. A block that happens to be empty at a shard boundary is not a
        # flush past this source -- keeping the whole checkpoint until `finish`.
        source = self.source("model-00001-of-00013.safetensors")
        pending = {source: {4: 5000}}
        prepare.release_durable_sources(pending, {4: self.writer(1000)}, prepare.FusedExperts())
        self.assertTrue(source.exists())
        self.assertEqual(pending, {source: {4: 5000}})

    def test_a_source_with_experts_still_buffered_stays_after_a_flush(self):
        # The writers are past the source, but it supplied an expert for a layer
        # that has not arrived yet: its bytes exist only in `FusedExperts`. A
        # writer-only rule deletes the only remaining copy.
        import numpy as np

        held = self.source("model-00001-of-00013.safetensors")
        released = self.source("model-00002-of-00013.safetensors")
        fused = prepare.FusedExperts()
        fused.add(EXPERT.format(0), np.full((64, 64), 1, dtype=np.float32), 4, None, held)
        pending = {held: {4: 100}, released: {4: 100}}
        prepare.release_durable_sources(pending, {4: self.writer(1000)}, fused)
        self.assertTrue(held.exists())
        self.assertFalse(released.exists())
        self.assertEqual(pending, {held: {4: 100}})

    def test_a_completed_layer_releases_its_sources_from_the_fused_buffer(self):
        import numpy as np

        source = self.source("model-00001-of-00013.safetensors")
        fused = prepare.FusedExperts()
        for expert in (0, 1):
            fused.add(
                EXPERT.format(expert), np.full((64, 64), expert, dtype=np.float32), 4, None, source
            )
        self.assertEqual(fused.hold(), {source})
        fused.release(experts_per_layer=2, writers={4: Recorder()})
        self.assertEqual(fused.hold(), set())


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class CompleteSourceDownloadTests(unittest.TestCase):
    def test_a_complete_source_is_returned_without_a_probe_or_a_fetch(self):
        # A killed run leaves complete sources in `--work`, and the resume must
        # not spend a request on them: `main` passes the size it already
        # derived, so neither the header probe nor a body range is issued.
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp)
            source = work / "model-00000-of-00013.safetensors"
            source.write_bytes(b"verified bytes")
            with mock.patch.object(
                prepare, "expected_size", side_effect=AssertionError("size was probed")
            ):
                self.assertEqual(
                    prepare.download(source.name, work, expected=len(source.read_bytes())),
                    source,
                )
            self.assertEqual(source.read_bytes(), b"verified bytes")

    def test_a_wrong_size_still_goes_through_the_normal_check(self):
        # The shortcut is a size check, not a name check: a shorter file takes
        # the resume path and asks for the rest.
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp)
            source = work / "model-00000-of-00013.safetensors"
            source.write_bytes(b"short")
            with mock.patch.object(
                prepare, "expected_size", side_effect=RuntimeError("probed")
            ) as probe:
                with self.assertRaisesRegex(RuntimeError, "probed"):
                    prepare.download(source.name, work, expected=1024)
            probe.assert_called_once_with(source.name)


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class ConvertShardBothWidthsTests(unittest.TestCase):
    """The regression, through the caller that failed: `convert_shard`."""

    def test_a_per_expert_shard_converts_at_both_widths(self):
        import numpy as np
        from safetensors.numpy import save_file

        with tempfile.TemporaryDirectory() as tmp:
            shard = pathlib.Path(tmp) / "model-00001-of-00013.safetensors"
            save_file({EXPERT.format(0): np.full((64, 64), 3, dtype=np.float32)}, str(shard))
            writers = {4: Recorder(), 8: Recorder()}
            prepare.convert_shard(shard, writers, prepare.FusedExperts(), experts_per_layer=1)
        for width, writer in writers.items():
            self.assertEqual(
                [name for name, _ in writer.added],
                [FUSED, FUSED.replace(".weight", ".scales"), FUSED.replace(".weight", ".biases")],
                f"{width}-bit",
            )


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class PrefetchShutdownTests(unittest.TestCase):
    """A SIGTERM during the download must not leave a daemon fetcher alive.

    Observed in the field as a macOS crash report: the fetchers were daemon
    threads left blocked on the ready queue (nobody drains it once the caller
    raises), and CPython 3.14 turns a daemon thread writing stdout at
    interpreter finalization into a fatal error that calls `abort()`.
    """

    def setUp(self):
        # Closing the generator runs `prefetch_shards`'s `finally`, which sets
        # the process-global stop flag on purpose -- that is how a shutdown
        # stops the fetchers. The product runs one conversion per process; this
        # suite does not, so restore it and never hand it to the next suite
        # (`download` refuses to start a shard while it is set).
        prepare._stopping.clear()

    def tearDown(self):
        prepare._stopping.clear()

    def test_closing_the_generator_leaves_no_fetcher_thread_running(self):
        import threading
        import time

        # The instrument is the set of threads alive before the pool starts,
        # not a process-global count. A count fails whenever a foreign thread
        # dies inside the window -- on CI the two suites that run before this
        # one in the same process leave one behind (run 38130598551 failed
        # `8 != 9`, actual BELOW baseline, which a leaked fetcher cannot
        # produce). Only this generator creates threads in the window, so a
        # thread outside `before` after close() is a fetcher that survived it.
        before = set(threading.enumerate())

        def fetch(shard):
            time.sleep(0.05)
            return shard

        generator = prepare.prefetch_shards(
            [f"shard-{n}" for n in range(6)], fetch, fetchers=3, depth=1
        )
        self.assertIsInstance(next(generator), str)  # one consumed, the rest queue up
        time.sleep(0.4)  # let the other fetchers fill the one-slot queue and wait
        generator.close()
        deadline = time.time() + 3
        while set(threading.enumerate()) - before and time.time() < deadline:
            time.sleep(0.05)
        leaked = sorted(t.name for t in set(threading.enumerate()) - before)
        self.assertEqual([], leaked)

    def test_the_pool_still_fetches_every_shard_in_the_normal_case(self):
        def fetch(shard):
            return shard

        self.assertEqual(
            sorted(prepare.prefetch_shards(["a", "b", "c", "d"], fetch, fetchers=2, depth=2)),
            ["a", "b", "c", "d"],
        )


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class DownloadStopTests(unittest.TestCase):
    """The download itself has to notice the stop, not just the queue.

    Joining the fetchers is worthless while one of them sits in a chunk retry
    that can wait two minutes: the join times out, the interpreter finalizes
    with the thread alive, and the abort comes back.
    """

    def setUp(self):
        prepare._stopping.clear()

    def tearDown(self):
        prepare._stopping.clear()

    def test_a_shard_is_not_started_when_the_run_is_stopping(self):
        prepare._stopping.set()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InterruptedError):
                prepare.download("model-00000-of-00013.safetensors", pathlib.Path(tmp))

    def test_a_stop_during_a_retry_wait_ends_the_download(self):
        from unittest import mock

        def fake_popen(*_args, **_kwargs):
            proc = mock.MagicMock()
            proc.wait.return_value = 1  # curl failed
            return proc

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(prepare, "expected_size", return_value=1024),
                mock.patch.object(prepare, "resolve_url", return_value="http://example.invalid/x"),
                mock.patch.object(prepare.subprocess, "Popen", side_effect=fake_popen),
                mock.patch.object(prepare, "_sleep_unless_stopped", return_value=True),
            ):
                with self.assertRaises(InterruptedError):
                    prepare.download("model-00000-of-00013.safetensors", pathlib.Path(tmp))


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class DenseBitsTests(unittest.TestCase):
    """`--dense-bits` splits the always-on blocks from the routed experts.

    The mixed build is what the 35B catalogue row ships: attention, GDN and the
    shared expert at the checkpoint's own bf16, routed experts at the build
    width. The split has to be exactly the dense roles -- a routed expert
    promoted to bf16 would triple the install, and a dense projection left at
    4-bit would make the row a lie about what it runs.
    """

    ATTN = "language_model.model.layers.6.self_attn.q_proj.weight"
    GDN = "language_model.model.layers.6.linear_attn.in_proj_qkv.weight"
    GDN_OUT = "language_model.model.layers.6.linear_attn.out_proj.weight"
    SHARED = "language_model.model.layers.6.mlp.shared_expert.down_proj.weight"
    ROUTED = "language_model.model.layers.6.mlp.switch_mlp.gate_proj.weight"
    ROUTER = "language_model.model.layers.6.mlp.gate.weight"
    HEAD = "language_model.lm_head.weight"
    NORM = "language_model.model.layers.6.input_layernorm.weight"

    def setUp(self):
        self.saved = prepare.DENSE_BITS

    def tearDown(self):
        prepare.DENSE_BITS = self.saved

    def test_16_copies_the_dense_blocks_through_at_bf16(self):
        prepare.DENSE_BITS = 16
        for name in (self.ATTN, self.GDN, self.GDN_OUT, self.SHARED):
            self.assertIsNone(prepare.quant_bits(name, 4), name)

    def test_16_leaves_the_experts_and_the_head_at_their_own_widths(self):
        prepare.DENSE_BITS = 16
        self.assertEqual(prepare.quant_bits(self.ROUTED, 4), 4)
        self.assertEqual(prepare.quant_bits(self.HEAD, 4), prepare.HEAD_BITS)
        # The router and every norm were already bf16, which is why `None` here
        # is the same answer as before rather than a new promotion.
        self.assertIsNone(prepare.quant_bits(self.ROUTER, 4))
        self.assertIsNone(prepare.quant_bits(self.NORM, 4))

    def test_8_quantizes_the_dense_blocks_but_not_the_experts(self):
        prepare.DENSE_BITS = 8
        for name in (self.ATTN, self.GDN, self.GDN_OUT, self.SHARED):
            self.assertEqual(prepare.quant_bits(name, 4), 8, name)
        self.assertEqual(prepare.quant_bits(self.ROUTED, 4), 4)

    def test_the_config_names_the_head_but_no_width_for_a_bf16_tensor(self):
        # The repacker classifies each tensor by its own dtype; the config's
        # `bits` is the slot width and every override is a tensor that really
        # is packed at that width. Writing an override for a bf16 tensor would
        # claim a packing that is not on disk, so 16 is expressed by absence.
        prepare.DENSE_BITS = 16
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            prepare.write_config(
                {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForCausalLM"]},
                out,
                [self.ATTN, self.SHARED, self.HEAD],
                4,
            )
            written = json.loads((out / "config.json").read_text())
        quant = written["quantization"]
        self.assertEqual(quant["bits"], 4)
        self.assertEqual(quant["language_model.lm_head"]["bits"], prepare.HEAD_BITS)
        self.assertNotIn(self.ATTN[: -len(".weight")], quant)
        self.assertNotIn(self.SHARED[: -len(".weight")], quant)

    def test_unset_keeps_the_single_width_rule(self):
        prepare.DENSE_BITS = None
        for name in (self.ATTN, self.GDN, self.SHARED, self.ROUTED):
            self.assertEqual(prepare.quant_bits(name, 4), 4, name)

    def test_two_widths_are_refused_before_anything_is_fetched(self):
        # One dense policy cannot describe two snapshots, and refusing after a
        # 70 GB fetch would waste the run. The parse is where it has to fail.
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "out"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/prepare_agentworld.py"),
                    "--model",
                    "ornith15",
                    "--bits",
                    "4",
                    "8",
                    "--dense-bits",
                    "16",
                    "--output",
                    str(out),
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("--dense-bits names one configuration", result.stderr)
            self.assertFalse(out.exists(), "the refused run wrote an output directory")


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class ChecksumLoggingTests(unittest.TestCase):
    """SHA-256 + UTC timestamp logging for downloaded inputs and converted outputs."""

    UTC_RE = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"
    SHA256_RE = r"^[0-9a-f]{64}$"

    def setUp(self) -> None:
        prepare._stopping.clear()

    def tearDown(self) -> None:
        prepare._stopping.clear()

    @staticmethod
    def _sha256_bytes(data: bytes) -> str:
        import hashlib

        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _parse_log(path: pathlib.Path) -> list[tuple[str, str, str, int, str]]:
        rows = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            stamp, stage, digest, size_s, name = raw.split("\t")
            rows.append((stamp, stage, digest, int(size_s), name))
        return rows

    def test_resumed_complete_shard_logs_input_sha256_and_utc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            work = root / "work"
            work.mkdir()
            source = work / "model-00000-of-00013.safetensors"
            payload = b"verified ornith bytes"
            source.write_bytes(payload)
            log_path = root / "agentworld.checksums.log"
            logger = prepare.ChecksumLogger(log_path)

            got = prepare.download(source.name, work, expected=len(payload), logger=logger)
            self.assertEqual(got, source)
            rows = self._parse_log(log_path)
            self.assertEqual(len(rows), 1)
            stamp, stage, digest, size, name = rows[0]
            self.assertRegex(stamp, self.UTC_RE)
            self.assertEqual(stage, "INPUT")
            self.assertEqual(digest, self._sha256_bytes(payload))
            self.assertEqual(size, len(payload))
            self.assertEqual(name, source.name)

    def test_end_to_end_main_logs_inputs_before_deletion_and_outputs(self):
        import http.server
        import threading
        import numpy as np
        from safetensors.numpy import save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fixture = root / "fixture"
            fixture.mkdir()
            rng = np.random.default_rng(7)

            def f32(shape):
                return (rng.random(shape, dtype=np.float32) * 0.5).astype(np.float32)

            s1 = fixture / "s1.safetensors"
            s2 = fixture / "s2.safetensors"
            t1 = {
                "model.language_model.layers.0.input_layernorm.weight": f32((64,)),
                "model.language_model.layers.0.mlp.experts.gate_up_proj": f32((2, 128, 64)),
            }
            t2 = {
                "model.language_model.layers.0.mlp.experts.down_proj": f32((2, 64, 64)),
                "lm_head.weight": f32((128, 64)),
            }
            save_file(t1, str(s1))
            save_file(t2, str(s2))
            s1_name = "model-00001-of-00002.safetensors"
            s2_name = "model-00002-of-00002.safetensors"
            s1_bytes = s1.read_bytes()
            s2_bytes = s2.read_bytes()
            weight_map = {k: s1_name for k in t1} | {k: s2_name for k in t2}
            cfg_bytes = json.dumps(
                {"model_type": "qwen3_5_moe", "text_config": {"num_experts": 2}}
            ).encode("utf-8")
            idx_bytes = json.dumps(
                {
                    "metadata": {"total_size": len(s1_bytes) + len(s2_bytes)},
                    "weight_map": weight_map,
                }
            ).encode("utf-8")
            tok_bytes = b'{"version": "1.0"}'
            tok_cfg_bytes = b'{"eos_token": "<eos>"}'

            repo_base = f"/{prepare.REPO}/resolve/{prepare.COMMIT}"
            served = {
                f"{repo_base}/config.json": cfg_bytes,
                f"{repo_base}/model.safetensors.index.json": idx_bytes,
                f"{repo_base}/{s1_name}": s1_bytes,
                f"{repo_base}/{s2_name}": s2_bytes,
                f"{repo_base}/tokenizer.json": tok_bytes,
                f"{repo_base}/tokenizer_config.json": tok_cfg_bytes,
            }

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

                def do_HEAD(self) -> None:  # noqa: N802
                    data = served.get(self.path)
                    if data is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()

                def do_GET(self) -> None:  # noqa: N802
                    data = served.get(self.path)
                    if data is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    rng_hdr = self.headers.get("Range")
                    if rng_hdr and rng_hdr.startswith("bytes="):
                        start_s, _, end_s = rng_hdr[len("bytes=") :].partition("-")
                        start = int(start_s) if start_s else 0
                        end = int(end_s) if end_s else len(data) - 1
                        end = min(end, len(data) - 1)
                        chunk = data[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

            snap = root / "snap"
            work = root / "work"
            log_path = root / "logs" / "ornith.checksums.log"
            base_url = f"http://127.0.0.1:{server.server_address[1]}/{prepare.REPO}/resolve/{prepare.COMMIT}"
            argv = [
                "prepare_agentworld.py",
                "--bits",
                "4",
                "--output",
                str(snap),
                "--work",
                str(work),
                "--checksum-log",
                str(log_path),
            ]
            with (
                mock.patch.object(prepare, "select_model", return_value=None),
                mock.patch.object(prepare, "BASE", base_url),
                mock.patch.object(prepare, "RETRY", ["--http1.1"]),
                mock.patch.object(prepare, "OUTPUT_SHARD_BYTES", 1),
                mock.patch.object(prepare, "FETCHERS", 1),
                mock.patch.object(sys, "argv", argv),
            ):
                rc = prepare.main()

            self.assertEqual(rc, 0)
            self.assertEqual(list(work.glob("*.safetensors")), [])
            self.assertFalse((snap / "ornith.checksums.log").exists())

            rows = self._parse_log(log_path)
            for stamp, stage, digest, size, name in rows:
                self.assertRegex(stamp, self.UTC_RE, name)
                self.assertIn(stage, ("INPUT", "OUTPUT"))
                self.assertRegex(digest, self.SHA256_RE, name)
                self.assertGreater(size, 0, name)

            inputs = {
                name: (idx, digest, size)
                for idx, (_, stage, digest, size, name) in enumerate(rows)
                if stage == "INPUT"
            }
            outputs = {
                name: (idx, digest, size)
                for idx, (_, stage, digest, size, name) in enumerate(rows)
                if stage == "OUTPUT"
            }
            expected_inputs = {
                "config.json": cfg_bytes,
                "model.safetensors.index.json": idx_bytes,
                s1_name: s1_bytes,
                s2_name: s2_bytes,
                "tokenizer.json": tok_bytes,
                "tokenizer_config.json": tok_cfg_bytes,
            }
            self.assertEqual(set(inputs.keys()), set(expected_inputs.keys()))
            for name, raw in expected_inputs.items():
                _, digest, size = inputs[name]
                self.assertEqual(digest, self._sha256_bytes(raw), name)
                self.assertEqual(size, len(raw), name)

            self.assertLess(
                max(idx for idx, _, _ in inputs.values()),
                min(idx for idx, _, _ in outputs.values()),
            )
            disk_outputs = {p.name: p.read_bytes() for p in snap.iterdir() if p.is_file()}
            self.assertEqual(set(outputs.keys()), set(disk_outputs.keys()))
            for name, raw in disk_outputs.items():
                _, digest, size = outputs[name]
                self.assertEqual(digest, self._sha256_bytes(raw), name)
                self.assertEqual(size, len(raw), name)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(prepare is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class FinishIsAtomicAndRepeatableTests(unittest.TestCase):
    """`OutputWriter.finish` is the snapshot's completion step.

    It renamed every shard and then wrote the index in place. A kill between two
    renames left the earlier shards renamed and the rest not, so a re-run's
    `finish` raised `FileNotFoundError` on the first missing name — the
    converter's own reconciliation never got a chance. A kill during the index
    write left a torn document that no reader could adopt. Both are AUD-0102.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = pathlib.Path(self.tmp.name) / "snapshot"

    def one_shard_writer(self):
        import numpy as np

        writer = prepare.OutputWriter(self.out)
        writer.add("model.language_model.layers.0.mlp.gate.weight", np.zeros((2, 2), np.float32))
        return writer

    def test_finishing_twice_is_safe_and_idempotent(self):
        writer = self.one_shard_writer()
        writer.finish()
        index = self.out / "model.safetensors.index.json"
        first = index.read_text()
        # The rename step sees the already-final name and leaves it alone; the
        # index is rewritten to the same bytes.
        writer.finish()
        self.assertEqual(index.read_text(), first)
        self.assertEqual(
            sorted(p.name for p in self.out.glob("*.safetensors")),
            ["model-00001-of-00001.safetensors"],
        )

    def test_a_partly_renamed_snapshot_is_finished(self):
        # What a kill between two renames leaves: shard 1 final, shard 2 not.
        import numpy as np

        writer = prepare.OutputWriter(self.out)
        writer.add("a", np.zeros((1, 1), np.float32))
        writer.flush()
        writer.add("b", np.zeros((1, 1), np.float32))
        writer.flush()
        (self.out / "model-00001.safetensors").rename(self.out / "model-00001-of-00002.safetensors")
        writer.finish()
        self.assertEqual(
            sorted(p.name for p in self.out.glob("*.safetensors")),
            ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
        )
        self.assertEqual(
            json.loads((self.out / "model.safetensors.index.json").read_text())["weight_map"],
            {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            },
        )

    def test_a_torn_index_is_replaced_not_appended(self):
        writer = self.one_shard_writer()
        index = self.out / "model.safetensors.index.json"
        index.write_text('{"metadata": {"total_size": 4}, "weight_map": {"a"')
        writer.finish()
        document = json.loads(index.read_text())
        self.assertIn("model.language_model.layers.0.mlp.gate.weight", document["weight_map"])
        # Written beside and renamed, so no temporary is left behind.
        self.assertEqual(list(self.out.glob(".*index*")), [])

    def test_a_missing_shard_is_named_not_renamed(self):
        import numpy as np

        writer = prepare.OutputWriter(self.out)
        writer.add("a", np.zeros((1, 1), np.float32))
        writer.flush()
        (self.out / "model-00001.safetensors").unlink()
        with self.assertRaises(FileNotFoundError):
            writer.finish()
