"""Core upgrades: arrays passed by pointer, the kept CUDA context, and constants
loaded where used when a kernel would otherwise need too many registers.
Every result is checked against the independent Python reference (cpu_ref)."""
import threading
import time
import unittest

import numpy as np

from synbit import compiler, cpu_ref, rust_core
from synbit.isa import LEGACY_REGS
from machine import BACKENDS, needs
from test_atomic import bytes_from_words

SCALE = """
def f(i: index, k: u32, a: u32s, b: f32s) -> u32:
    a[i] = a[i] * k + u32(1)
    b[i] = sqrt(b[i]) + 0.5
    return a[i] ^ u32(i)
"""


def many_constants(count):
    """A chain using `count` distinct constants, all alive until the end when
    loaded up front (more than LEGACY_REGS registers)."""
    lines = ["def f(i: index, a: u32s) -> u32:", "    x = a[i]"]
    lines += [f"    x = x * u32({7 + 2 * j}) + u32({1000 + j})" for j in range(count)]
    lines += ["    a[i] = x", "    return x"]
    return "\n".join(lines)


def reference(program, n, scalars, arrays):
    arrays = [a.copy() for a in arrays]
    out = cpu_ref.run(program, n, scalars, arrays)
    return np.asarray(out, np.uint32), arrays


class PointerPath(unittest.TestCase):
    def setUp(self):
        self.p = rust_core.compile_source(SCALE)
        self.a = np.arange(5000, dtype=np.uint32) * np.uint32(2654435761)
        self.b = np.linspace(0, 1e6, 5000, dtype=np.float32).view(np.uint32)

    def test_all_backends_match_reference(self):
        want_out, want = reference(self.p, 5000, [3], [self.a, self.b])
        for backend in BACKENDS:
            a, b = self.a.copy(), self.b.copy()
            out = rust_core.run(self.p, 5000, [3], [a, b], backend=backend)
            np.testing.assert_array_equal(out, want_out, err_msg=backend)
            np.testing.assert_array_equal(a, want[0], err_msg=backend)
            np.testing.assert_array_equal(b, want[1], err_msg=backend)

    def test_strided_and_shared_arrays_are_copied(self):
        p = rust_core.compile_source("""
def f(i: index, a: u32s, b: u32s) -> None:
    a[i] = a[i] + u32(1)
    b[i] = b[i] + u32(10)
""")
        for backend in BACKENDS:
            base = np.arange(20, dtype=np.uint32)
            view = base[::2]                      # not contiguous
            rust_core.run(p, 10, [], [view, view], backend=backend)
            # Arguments are separate copies written back in order: the last wins.
            np.testing.assert_array_equal(base[::2], np.arange(0, 20, 2) + 10, err_msg=backend)
            np.testing.assert_array_equal(base[1::2], np.arange(1, 20, 2), err_msg=backend)

    def test_faults_and_empty_runs(self):
        p = rust_core.compile_source("def f(i: index, a: u32s) -> u32:\n    return a[i + 5]\n")
        for backend in BACKENDS:
            with self.assertRaisesRegex(rust_core.RustError, "out of bounds"):
                rust_core.run(p, 8, [], [np.zeros(8, np.uint32)], backend=backend)
            # The device is still usable after a program fault.
            out = rust_core.run(p, 3, [], [np.arange(8, dtype=np.uint32)], backend=backend)
            np.testing.assert_array_equal(out, [5, 6, 7], err_msg=backend)
            self.assertEqual(rust_core.run(p, 0, [], [np.zeros(8, np.uint32)], backend=backend).size, 0)

    def test_wrong_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            rust_core.run(self.p, 4, [3], [self.a.astype(np.int64), self.b])
        with self.assertRaises(ValueError):
            rust_core.run(self.p, 4, [], [self.a, self.b])


class SquareRoot(unittest.TestCase):
    def test_special_values_match_reference(self):
        p = rust_core.compile_source("def f(i: index, a: f32s) -> f32:\n    return sqrt(a[i])\n")
        values = np.array([0.0, -0.0, 1.0, 2.0, -1.0, np.inf, -np.inf, np.nan, 1e-45, 1e-40,
                           3.4e38, 0.25, 1e-30], np.float32)
        rng = np.random.default_rng(7)
        bits = np.concatenate([values.view(np.uint32), rng.integers(0, 1 << 32, 4000, dtype=np.uint64)
                               .astype(np.uint32)])
        want, _ = reference(p, bits.size, [], [bits])
        for backend in BACKENDS:
            got = rust_core.run(p, bits.size, [], [bits.copy()], backend=backend)
            np.testing.assert_array_equal(got, want, err_msg=backend)

    def test_bitmap_version_four(self):
        from synbit import progfile
        p = rust_core.compile_source("def f(i: index, a: f32s) -> f32:\n    return sqrt(a[i])\n")
        words = progfile.to_words(p)
        self.assertEqual(words[1], progfile.SQRT_VERSION)
        for decode in (progfile.decode, rust_core.decode):
            self.assertEqual(decode(progfile.encode(p)).code, p.code)
            for version in (progfile.VERSION, progfile.ATOMIC_VERSION):   # too old for SQRT
                forged = words.copy()
                forged[1] = version
                with self.assertRaisesRegex(ValueError, "v4"):
                    decode(bytes_from_words(forged))


@needs("gpu")
class KeptCudaContext(unittest.TestCase):
    def test_repeated_calls_reuse_context_and_kernel(self):
        p = rust_core.compile_source(SCALE)
        a = np.arange(1000, dtype=np.uint32)
        b = np.ones(1000, np.float32).view(np.uint32)
        rust_core.run(p, 1000, [3], [a.copy(), b.copy()])      # warm-up: context + compile
        start = time.perf_counter()
        for _ in range(20):
            rust_core.run(p, 1000, [3], [a.copy(), b.copy()])
        each = (time.perf_counter() - start) / 20
        # A fresh context plus PTX compilation costs tens of milliseconds.
        self.assertLess(each, 0.02)

    def test_threads_share_the_context_safely(self):
        p = rust_core.compile_source(SCALE)
        want_out, _ = reference(p, 2000, [5], [np.arange(2000, dtype=np.uint32),
                                               np.ones(2000, np.float32).view(np.uint32)])
        errors = []

        def work():
            try:
                for _ in range(5):
                    a = np.arange(2000, dtype=np.uint32)
                    b = np.ones(2000, np.float32).view(np.uint32)
                    np.testing.assert_array_equal(rust_core.run(p, 2000, [5], [a, b]), want_out)
            except Exception as e:  # noqa: BLE001 - reported below
                errors.append(e)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


class ConstantsWhereUsed(unittest.TestCase):
    def test_many_constants_compile_and_match(self):
        source = many_constants(LEGACY_REGS + 20)
        rust, python = rust_core.compile_source(source), compiler.compile_source(source)
        self.assertEqual(rust, python)            # both compilers give the same program
        self.assertLessEqual(rust.n_regs, LEGACY_REGS)
        a = np.arange(300, dtype=np.uint32) * np.uint32(40503)
        want_out, want = reference(rust, 300, [], [a])
        for backend in BACKENDS:
            b = a.copy()
            np.testing.assert_array_equal(rust_core.run(rust, 300, [], [b], backend=backend), want_out)
            np.testing.assert_array_equal(b, want[0], err_msg=backend)

    def test_constants_in_loops_and_branches(self):
        body = "\n".join(f"            x = x * u32({3 + 2 * j}) + u32({500 + j})" for j in range(LEGACY_REGS))
        source = f"""
def f(i: index, n: i32, a: u32s) -> u32:
    x = a[i]
    k = 0
    while k < n:
        if (x & u32(1)) == u32(0):
{body}
        else:
            x = x + u32(77777)
        k += 1
    a[i] = x
    return x
"""
        rust, python = rust_core.compile_source(source), compiler.compile_source(source)
        self.assertEqual(rust, python)
        a = np.arange(200, dtype=np.uint32)
        want_out, want = reference(rust, 200, [9], [a])
        for backend in BACKENDS:
            b = a.copy()
            np.testing.assert_array_equal(rust_core.run(rust, 200, [9], [b], backend=backend), want_out)
            np.testing.assert_array_equal(b, want[0], err_msg=backend)

    def test_small_kernels_unchanged(self):
        # Kernels that already fit keep loading constants up front.
        p = rust_core.compile_source(SCALE)
        self.assertEqual([w & 255 for w in p.code[:len(p.consts)]], [1] * len(p.consts))


if __name__ == "__main__":
    unittest.main()
