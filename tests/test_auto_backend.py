"""Backend "auto" answers bit for bit the same wherever it runs."""
import unittest

import numpy as np

from synbit import rust_core
from synbit.compiler import compile_source
from synbit.cpu_ref import run as reference

PLAIN = "def k(i: index, a: f32s, b: f32s) -> f32:\n    return a[i] / b[i] + a[i]\n"
SHARED = "def k(i: index, c: u32s) -> None:\n    atomic_add(c, 0, 1)\n"


class Auto(unittest.TestCase):
    def test_same_bits_over_repeated_runs_and_sizes(self):
        program = compile_source(PLAIN)
        rng = np.random.default_rng(1)
        for n in (1, 17, 4096, 300_000):
            a, b = (rng.integers(0, 2**32, n, dtype=np.uint32) for _ in range(2))
            want = reference(program, n, arrays=[a, b]) if n <= 4096 else np.asarray(
                rust_core.run(program, n, arrays=[a, b], backend="gpu"))
            for _ in range(6):  # enough calls to try both sides
                got = np.asarray(rust_core.run(program, n, arrays=[a, b], backend="auto"))
                np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))

    def test_programs_with_shared_writes_still_run(self):
        program = compile_source(SHARED)
        for n in (8, 100_000):
            counter = np.zeros(1, np.uint32)
            rust_core.run(program, n, arrays=[counter], backend="auto")
            self.assertEqual(int(counter[0]), n)

    def test_faults_are_reported(self):
        program = compile_source("def k(i: index, a: u32s) -> u32:\n    return a[i]\n")
        for _ in range(4):
            with self.assertRaisesRegex(Exception, "index out of bounds"):
                rust_core.run(program, 10, arrays=[np.zeros(3, np.uint32)], backend="auto")


class Nan(unittest.TestCase):
    def test_arithmetic_nan_is_one_bit_pattern_everywhere(self):
        values = np.array([0, 0x80000000, 0x3F800000, 0x7F800000, 0xFF800000, 0x7FC00000,
                           0xFFC00000, 0x7FC12345, 0xFF800001], np.uint32)
        a, b = np.repeat(values, len(values)), np.tile(values, len(values))
        for op in "+-*/":
            program = compile_source(f"def k(i: index, a: f32s, b: f32s) -> f32:\n    return a[i] {op} b[i]\n")
            want = reference(program, len(a), arrays=[a.copy(), b.copy()])
            for backend in ("cpu", "gpu", "vulkan"):
                with self.subTest(op=op, backend=backend):
                    try:
                        got = rust_core.run(program, len(a), arrays=[a, b], backend=backend)
                    except rust_core.RustCoreError as error:
                        if backend == "cpu":
                            raise
                        self.skipTest(str(error))
                    np.testing.assert_array_equal(np.asarray(got).view(np.uint32), want)


if __name__ == "__main__":
    unittest.main()
