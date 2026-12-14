"""popcount() and dot4() (opcodes 49 and 50, program format v7) give the same words everywhere."""
import os
import struct
import unittest
from unittest import mock
import zlib

import numpy as np

from synbit import cpu_ref, ispc_cpu, progfile, rust_core
from synbit.backends import Runner
from synbit.compiler import compile_source
from synbit.cuda import Gpu
from tests.machine import BACKENDS, MODES

SOURCE = """
def bits(i: index, a: u32s, b: u32s, ones: i32s, dots: i32s):
    ones[i] = popcount(a[i])
    dots[i] = dot4(a[i], b[i])
"""


def words(seed):
    """Random words plus the byte extremes, where a sign mistake would show."""
    edges = [0, 0xFFFFFFFF, 0x80808080, 0x7F7F7F7F, 0x807F0180, 1, 0x80000000]
    random = np.random.default_rng(seed).integers(0, 2**32, 1000, dtype=np.uint64)
    return np.concatenate([np.array(edges, dtype=np.uint64), random]).astype(np.uint32)


class PopcDp4a(unittest.TestCase):
    def setUp(self):
        self.program = compile_source(SOURCE)
        self.a, self.b = words(1), words(2)[::-1].copy()
        signed = self.a.view(np.int8).reshape(-1, 4).astype(np.int32)
        other = self.b.view(np.int8).reshape(-1, 4).astype(np.int32)
        self.ones = np.array([bin(int(x)).count("1") for x in self.a], dtype=np.int32)
        self.dots = (signed * other).sum(axis=1, dtype=np.int32)

    def arrays(self):
        n = len(self.a)
        return [self.a.copy(), self.b.copy(), np.zeros(n, np.int32), np.zeros(n, np.int32)]

    def test_format_is_v7_and_round_trips(self):
        words_ = progfile.to_words(self.program)
        self.assertEqual(words_[1], progfile.BITS_VERSION)
        self.assertEqual(progfile.decode(progfile.encode(self.program)).code, self.program.code)
        older = words_[:-1]
        older[1] = progfile.REGS_VERSION  # same header as v7, so only the opcodes are wrong
        older.append(zlib.crc32(struct.pack(f"<{len(older)}I", *older)))
        forged = struct.pack(f"<{len(older)}I", *older)
        for decode in (progfile.decode, rust_core.decode):
            with self.assertRaisesRegex(ValueError, "v7"):
                decode(forged)

    def test_reference(self):
        arrays = [x.view(np.uint32) for x in self.arrays()]
        cpu_ref.run(self.program, len(self.a), arrays=arrays)
        np.testing.assert_array_equal(arrays[2].view(np.int32), self.ones)
        np.testing.assert_array_equal(arrays[3].view(np.int32), self.dots)

    def test_rust_compiler_and_format_agree(self):
        self.assertEqual(rust_core.compile_source(SOURCE).code, self.program.code)
        self.assertEqual(rust_core.encode(self.program), progfile.encode(self.program))

    def test_every_backend_matches(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                arrays = self.arrays()
                self.execute(mode, arrays)
                np.testing.assert_array_equal(arrays[2], self.ones)
                np.testing.assert_array_equal(arrays[3], self.dots)

    def execute(self, mode, arrays):
        n = len(self.a)
        raw = [x.view(np.uint32) for x in arrays]
        if mode in BACKENDS:
            rust_core.run(self.program, n, arrays=raw, backend=mode)
        elif mode == "python":
            cpu_ref.run(self.program, n, arrays=raw)
        else:
            Runner(Gpu(), self.program, mode).run(n, arrays=raw)

    @unittest.skipIf("gpu" not in BACKENDS, "no NVIDIA card")
    def test_cards_without_dp4a_add_byte_by_byte(self):
        """compute capability below 6.1 has no dp4a instruction; its PTX also runs on newer cards."""
        gpu = Gpu()
        gpu.arch = "compute_50"
        arrays = [x.view(np.uint32) for x in self.arrays()]
        Runner(gpu, self.program, "rust").run(len(self.a), arrays=arrays)
        np.testing.assert_array_equal(arrays[2].view(np.int32), self.ones)
        np.testing.assert_array_equal(arrays[3].view(np.int32), self.dots)

    def test_ispc_matches(self):
        why = ispc_cpu._setup()[2]
        if why:
            self.skipTest(why)
        arrays = self.arrays()
        before = sum(ispc_cpu.stats.values())
        with mock.patch.object(ispc_cpu, "MIN_THREADS", 1):
            rust_core.run(self.program, len(self.a), arrays=[x.view(np.uint32) for x in arrays], backend="cpu")
        self.assertEqual(sum(ispc_cpu.stats.values()) - before, 1, "the ISPC kernel did not run")
        np.testing.assert_array_equal(arrays[2], self.ones)
        np.testing.assert_array_equal(arrays[3], self.dots)

    def test_float_is_rejected(self):
        for call in ("popcount(a[i])", "dot4(a[i], a[i])"):
            for compile_ in (compile_source, rust_core.compile_source):
                with self.assertRaises(ValueError):
                    compile_(f"def f(i: index, a: f32s, out: i32s):\n    out[i] = {call}\n")


if __name__ == "__main__":
    unittest.main()
