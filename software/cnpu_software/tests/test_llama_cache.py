import hashlib
import ctypes
import math
import os
import subprocess
from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from offline.backend.binder import RELOCATION, write_relocations
from offline.backend.contract import write_c_header
from offline.backend.kernels.attention import causal_grouped, function_table
from offline.backend.kernels.matmul import Tensor
from offline.backend.kernels.streamed_matmul import PackedWeight, emit
from offline.backend.program import DMA_COPY_1D, DMA_COPY_2D, INPUT, LD, OUTPUT, WEIGHTS, WORK, Program
from offline.backend.resources import Limits
from offline.backend.tiling import Tile
from offline.llama_sequence import Dialogue, drive_dialogue
from offline.models.llama_3_2_1b import CACHE_PITCH, CACHE_TOKENS, TOKENS, Window
from offline.sim.interpreter import Interpreter
from online.host.llama import NO_TOKEN, pack
from online.host.wire import WIRE, write_header

from cnpu_fixtures import decode, quad


class TestLlamaCache(unittest.TestCase):
    def test_rocket_attention_reads_only_live_rows(self):
        class Image(ctypes.Structure):
            _fields_ = [("data", ctypes.c_void_p), ("bytes", ctypes.c_uint32)]

        source = Path(__file__).resolve().parents[1] / "online/rocket/serve_llama_attention.c"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_c_header(root / "cnpu_contract.h")
            write_header(root / "cnpu_wire.h")
            (root / "assets.h").write_text("#define SERVE_HAS_LLAMA 1\n")
            library = root / "attention.so"
            subprocess.run([os.environ.get("HOST_CC", "cc"), "-shared", "-fPIC", "-O2", "-Wall", "-Wextra",
                            "-Werror", "-I", tmp, str(source), "-o", str(library)], check=True)
            lib = ctypes.CDLL(str(library))
            lib.llama_attention_prepare.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_size_t,
                                                   ctypes.POINTER(Image)]
            lib.llama_attention_bind.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
            lib.llama_attention_bind.restype = None
            self.assertNotEqual(lib.llama_attention_prepare(1024, 1, 0, (Image * 4)()), 0)
            for prefix, rows in ((0, 1), (10, 1), (125, 5), (1023, 1), (992, 32)):
                with self.subTest(prefix=prefix, rows=rows):
                    self.check_rocket_attention(lib, Image, prefix, rows)

    def check_rocket_attention(self, lib, Image, prefix, rows):
        target = Limits().effective_target(quad())
        rng = np.random.default_rng(43)
        keys, width = prefix + rows, 64
        q = rng.normal(0, .3, (rows, 32, width)).astype("<f2")
        k = rng.normal(0, .3, (keys, 8, width)).astype("<f2")
        v = rng.normal(0, .3, (keys, 8, width)).astype("<f2")
        work = bytearray(q.tobytes() + k.tobytes() + v.tobytes() + bytes(q.nbytes))
        lut = function_table(-256, -4, math.exp, above=0x3c00).ljust(1056, b"\0")
        machine = Interpreter(target, (lut, b"", work))
        offsets = (ctypes.c_uint32 * 4)(0, q.nbytes, q.nbytes + k.nbytes, q.nbytes + k.nbytes + v.nbytes)
        cores = (Image * 4)()
        self.assertEqual(lib.llama_attention_prepare(prefix, rows, machine.bases[WEIGHTS], cores), 0)
        lib.llama_attention_bind(machine.bases[WORK], offsets)
        programs = {}
        for role, core in enumerate(cores):
            image = ctypes.string_at(core.data, core.bytes)
            sites = {}
            for offset in range(16, 80, 16):
                _, _, start, size, _ = struct.unpack_from("<HHIII", image, offset)
                for word, in struct.iter_unpack("<Q", image[start:start + size]):
                    if word & 255 in (DMA_COPY_1D, DMA_COPY_2D):
                        site = word >> 8
                        address, = struct.unpack_from("<Q", image, site)
                        sites[site] = WEIGHTS if address == machine.bases[WEIGHTS] else WORK
            programs[role] = machine.decode(image, sites)
            reads = 0
            for (stream, _, _), (region, bus, _, size, count, _, pitch) in programs[role].copies.items():
                if stream == LD and region == WORK and offsets[1] <= bus < offsets[3]:
                    end = offsets[2] if bus < offsets[2] else offsets[3]
                    self.assertLessEqual(bus + (count - 1) * pitch + size, end)
                    reads += size * count
            self.assertEqual(reads, 512 * sum(prefix + min(row + 4, rows) for row in range(0, rows, 4)))
        # Audit all four images at the maximum shape, and execute one of them.
        if rows == 32:
            programs = {0: programs[0]}
        machine.execute_group(programs)
        q = q.astype(np.float32).reshape(rows, 8, 4, width)
        scores = np.einsum("rghd,kgd->rghk", q, k.astype(np.float32)) / np.sqrt(width)
        future = np.arange(keys) > (prefix + np.arange(rows))[:, None, None, None]
        scores = np.where(future, -np.inf, scores)
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        expected = np.einsum("rghk,kgd->rghd", probabilities, v.astype(np.float32))
        actual = np.frombuffer(work, "<f2", offset=offsets[3]).reshape(q.shape)
        if rows == 32:
            actual, expected = actual[:, :2], expected[:, :2]
        np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=0.02)

    def test_nonoverlapping_cache_windows(self):
        size = CACHE_TOKENS * CACHE_PITCH
        self.assertEqual(list(Window(0, 32).cache(16).values()), list(range(0, 32 * size, size)))
        self.assertEqual(Window(17, 1).cache(16), Window(0, 32).cache(16))
        with self.assertRaisesRegex(ValueError, "context"):
            Window(CACHE_TOKENS, 1)

    def test_attention_streams_old_keys_across_multiple_private_tiles(self):
        for keys, queries in ((32, 1), (444, 5), (445, 5), (513, 1), (513, 5), (CACHE_TOKENS, 4)):
            with self.subTest(keys=keys, queries=queries):
                self.check_attention(keys, queries)

    def check_attention(self, keys, queries):
        physical = quad()
        target = Limits().effective_target(physical)
        width = 64
        generator = np.random.default_rng(33)
        heads = 4
        q = generator.normal(0, .3, (queries, heads, width)).astype("<f2")
        k = generator.normal(0, .3, (keys, width)).astype("<f2")
        v = generator.normal(0, .3, (keys, width)).astype("<f2")
        weights = bytearray()

        def add(data):
            offset = len(weights)
            weights.extend(data)
            return offset

        program = Program(target)
        prefix = keys - queries
        causal_grouped(program, add, Tensor(queries, heads * width, INPUT), Tensor(keys, width, WORK),
                       Tensor(keys, width, WORK, k.nbytes), Tensor(queries, heads * width, OUTPUT),
                       Tile(0, queries, 0, heads * width), head_dim=width, group_size=heads, prefix=prefix)
        output = bytearray(q.nbytes)
        machine = Interpreter(target, (weights, q.tobytes(), k.tobytes() + v.tobytes(), output))
        decoded = decode(machine, program)
        read_rows = keys if keys <= 444 else sum(prefix + min(i + 4, queries) for i in range(0, queries, 4))
        actual_bytes = sum(size * rows for (stream, _, _), (region, _, _, size, rows, _, _)
                           in decoded.copies.items() if stream == LD and region == WORK)
        self.assertEqual(actual_bytes, 2 * read_rows * width * 2)
        machine.execute_group({0: decoded})
        scores = (q.astype(np.float32) @ k.astype(np.float32).T) / np.sqrt(width)
        future = np.arange(keys) > (prefix + np.arange(queries))[:, None, None]
        scores = np.where(future, -np.inf, scores)
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        expected = probabilities @ v.astype(np.float32) / probabilities.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(np.frombuffer(output, "<f2").reshape(q.shape), expected, atol=1e-4, rtol=0.01)

    def test_multiwindow_prompt_samples_only_after_final_window(self):
        class Tokenizer:
            bos_token_id = 0

            def encode(self, text, **kwargs):
                return [1] * (2 * TOKENS)

            def decode(self, tokens, **kwargs):
                return str(tokens)

        calls = []

        def append(tokens, *, emit_logits):
            calls.append((len(tokens), emit_logits))
            return 7 if emit_logits else None

        turns = [{"user": "Prompt", "max_new_tokens": 1}] * 2
        transcript = drive_dialogue(Tokenizer(), turns, append, eos=99)
        self.assertEqual(calls, [(32, False), (32, False), (1, True), (1, True),
                                 (32, False), (32, True), (1, True)])
        self.assertEqual([turn["token_ids"] for turn in transcript], [[7], [7]])

    def test_incremental_turn_commits_the_emitted_token_and_resets_bos(self):
        encoded = []
        traced = []

        class Tokenizer:
            bos_token_id = 128000

            def encode(self, text, **kwargs):
                encoded.append((text, kwargs))
                return [17, 19]

            def decode(self, tokens, **kwargs):
                return str(tokens)

        candidates = iter([707, 99, 99, 707, 99])
        windows = []

        def append(tokens, *, emit_logits):
            windows.append(tokens)
            self.assertTrue(emit_logits)
            return next(candidates)

        dialogue = Dialogue(Tokenizer(), append, eos=99,
                            trace_input=lambda text, tokens, prefix: traced.append((text, tokens, prefix)))
        first = dialogue.turn(" prompt! ", 1)
        second = dialogue.turn("next", 2)
        self.assertEqual(first["token_ids"], [707])
        self.assertEqual(first["input_token_ids"], [128000, 17, 19])
        self.assertEqual(second["input_token_ids"], [17, 19])
        self.assertEqual(second["token_ids"], [])
        self.assertEqual((second["cache_before"], second["cache_after"]), (4, 6))
        reset = []
        dialogue.reset(lambda: reset.append(True))
        self.assertEqual(dialogue.turn(" prompt! ", 1), first)
        self.assertEqual(reset, [True])
        self.assertEqual(encoded, [(text, {"add_special_tokens": False})
                                   for text in (" prompt! ", "next", " prompt! ")])
        self.assertEqual(traced, [(" prompt! ", [128000, 17, 19], 0),
                                  ("next", [17, 19], 4), (" prompt! ", [128000, 17, 19], 0)])
        self.assertEqual(windows, [[128000, 17, 19], [707], [17, 19], [128000, 17, 19], [707]])

    def test_streamed_projection_reads_each_weight_once(self):
        generator = np.random.default_rng(109)
        target = Limits().effective_target(quad())
        depth, cols = 8192, 320
        weight = generator.normal(0, .02, (cols, depth)).astype("<f2")
        for rows in (1, 32):
            with self.subTest(rows=rows):
                source = generator.normal(0, .1, (rows, depth)).astype("<f2")
                payload = bytearray()

                def add(data, *, packed=False):
                    self.assertTrue(packed)
                    self.assertFalse(payload)
                    payload.extend(data)
                    return 0

                program = Program(target)
                emit(program, add, Tensor(rows, depth, INPUT), Tensor(rows, cols, OUTPUT),
                     Tile(0, rows, 0, cols), PackedWeight(weight))
                output = bytearray(rows * cols * 2)
                machine = Interpreter(target, (payload, source.tobytes(), bytearray(), output))
                decoded = decode(machine, program)
                self.assertEqual(sum(size * count for (stream, _, _), (region, _, _, size, count, _, _)
                                     in decoded.copies.items() if stream == LD and region == WEIGHTS), weight.nbytes)
                machine.execute_group({0: decoded}, seed=17)
                expected = source.astype(np.float32) @ weight.astype(np.float32).T
                np.testing.assert_allclose(np.frombuffer(output, "<f2").reshape(expected.shape),
                                           expected, atol=2e-4, rtol=7e-4)

    def test_scripted_packer_preserves_image_size_and_strided_weights(self):
        physical, limits = quad(), Limits()
        target = limits.effective_target(physical)
        program = Program(target)
        program.dma(LD, WEIGHTS, 96, 0, 32, rows=2, local_pitch=32, bus_pitch=64)
        program.dma(LD, WEIGHTS, 0, 64, 32)
        image, relocations = program.seal()
        table = BytesIO()
        relocations = write_relocations(table, relocations)
        block, auxiliary = bytes(range(192)), bytes([255]) * 32
        payloads = {"programs.bin": image, "relocations.bin": table.getvalue(),
                    "weights.bin": auxiliary + bytes(32) + block}
        capacity = limits.shared_spm_pool_bytes
        variant = {"core_count": 4, "shared_spm_lease_bytes": [capacity], "dma_required": 0,
                   "event_count": 0, "roles": [{"binding": 0}] * 4}
        bundle = {
            "kv_cache": {"capacity": CACHE_TOKENS, "offsets": {}, "pitch": CACHE_PITCH,
                         "prefix": 0, "append": 1},
            "work_bytes": 0,
            "input": "input",
            "tensors": {"input": {"rows": 1, "cols": 16, "pitch": 32}},
            "segments": [{"variants": [variant]}],
            "images": [{"offset": 0, "bytes": len(image)}],
            "bindings": [{"image": 0, "private_spad_end": 96, "relocations": relocations}],
            "weight_blocks": [{"offset": 64, "bytes": len(block), "sha256": hashlib.sha256(block).hexdigest()}],
        }
        with TemporaryDirectory() as directory:
            source = Path(directory)
            embedding = bytes(32)
            (source / "embedding.bin").write_bytes(embedding)
            manifest = {"input_preprocessing": {"embedding_weight": {
                "file": "embedding.bin", "shape": [1, 16], "sha256": hashlib.sha256(embedding).hexdigest(),
            }}}
            build = source / "app"
            with (patch("online.host.llama.llama.read_manifest", return_value=manifest),
                  patch("online.host.llama.load_bundle", return_value=(bundle, payloads, physical, limits, None))):
                pack(build, source, physical, [{"bundle": "fixture", "token_ids": [0], "next_token": 0}])
            self.assertEqual((build / "weights.bin").read_bytes(), block + auxiliary)
            self.assertEqual(WIRE["binding"].unpack((build / "bindings.bin").read_bytes())[:2], (0, len(image)))
            addends = [addend for _, _, _, addend in RELOCATION.iter_unpack(
                (build / "relocations.bin").read_bytes())]
            self.assertEqual(addends, [32, 192])
            bundle["kv_cache"]["emit_logits"] = False
            with (patch("online.host.llama.llama.read_manifest", return_value=manifest),
                  patch("online.host.llama.load_bundle", return_value=(bundle, payloads, physical, limits, None))):
                pack(build, source, physical, [{"bundle": "fixture", "token_ids": [0], "next_token": None}])
                with self.assertRaisesRegex(ValueError, "cache-only"):
                    pack(source / "invalid", source, physical,
                         [{"bundle": "fixture", "token_ids": [0], "next_token": 0}])
            self.assertEqual(struct.unpack("<6I", (build / "windows.bin").read_bytes())[3], NO_TOKEN)
