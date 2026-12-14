"""Opt-in fast f32 arithmetic (results/fast_mode.md): off by default, CUDA only."""
import os
import threading
import unittest
from unittest import mock

import numpy as np

from synbit import agent, rust_core

# a*b+c with no memory access between: the card can fuse it.
FUSE = """def fuse(t: index, a: f32, b: f32, c: f32) -> f32:
    return a * b + c
"""
DIVIDE = """def divide(t: index, a: f32s, b: f32s) -> f32:
    return a[t] / b[t]
"""
INTEGER = """def mix(t: index, a: i32s) -> i32:
    return a[t] * 31 + (a[t] >> 3) - a[t] // 7
"""
OUTSIDE = """def outside(t: index, a: f32s) -> f32:
    return a[t + 1] * 2.0 + 1.0
"""
SPIN = """def spin(t: index, a: f32) -> f32:
    x = a
    while x * 1.0 + 0.0 > 0.0:
        x = x + 0.0
    return x
"""
# (1 + 2^-12)^2 - 1: rounding the product first drops the 2^-24 term.
STEP = 1.0 + 2.0 ** -12
ROUNDED, FUSED = 2.0 ** -11, 2.0 ** -11 + 2.0 ** -24


def _gpu_missing():
    with agent.Session() as session:
        reply = session.run("def one(t: index) -> i32:\n    return 1\n", 1, backend="gpu", verify=False)
    return None if reply["ok"] else reply["err"]


class TranslationTests(unittest.TestCase):
    """Needs only the Rust core."""

    def test_default_text_is_unchanged_by_the_flag_and_fast_drops_rounding_modes(self):
        for source in (FUSE, DIVIDE):
            program = rust_core.compile_source(source)
            exact = rust_core.translate(program, 80)
            self.assertEqual(exact, rust_core.translate(program, 80, fast=False))
            fast = rust_core.translate(program, 80, fast=True)
            for op in ("add", "sub", "mul", "div"):
                self.assertNotIn(f"{op}.rn.f32", fast)
            expected = exact.replace("add.rn.f32", "add.f32").replace("sub.rn.f32", "sub.f32")
            expected = expected.replace("mul.rn.f32", "mul.f32").replace("div.rn.f32", "div.full.f32")
            self.assertEqual(fast, expected)

    def test_integer_program_translates_the_same(self):
        program = rust_core.compile_source(INTEGER)
        self.assertEqual(rust_core.translate(program, 80), rust_core.translate(program, 80, fast=True))

    def test_bad_flag_is_refused(self):
        program = rust_core.compile_source(FUSE)
        for bad in (1, 0, "yes", None):
            with self.subTest(bad=bad), self.assertRaises(rust_core.RustError):
                rust_core.translate(program, 80, fast=bad)


class RequestTests(unittest.TestCase):
    """Refusals happen before any device is touched."""

    def setUp(self):
        self.session = agent.Session()
        self.addCleanup(self.session.close)

    def refused(self, **options):
        reply = self.session.run(FUSE, 1, [1.0, 1.0, 1.0], **options)
        self.assertEqual((reply["ok"], reply["stage"]), (False, "request"), reply)
        return reply["err"]

    def test_flag_must_be_a_bool(self):
        for bad in (1, 0, "yes", None):
            with self.subTest(bad=bad):
                self.assertIn("true or false", self.refused(backend="gpu", verify=False, fast=bad))

    def test_only_cuda(self):
        for backend in ("cpu", "vulkan"):
            with self.subTest(backend=backend):
                self.assertIn("CUDA", self.refused(backend=backend, verify=False, fast=True))

    def test_cpu_comparison_must_be_off(self):
        for verify in (True, "full"):
            with self.subTest(verify=verify):
                self.assertIn("verify=False", self.refused(backend="gpu", verify=verify, fast=True))

    def test_json_protocol_passes_the_flag(self):
        reply = self.session.handle({"op": "run", "src": FUSE, "n": 1, "args": [1.0, 1.0, 1.0], "fast": True})
        self.assertEqual((reply["ok"], reply["stage"]), (False, "request"), reply)


class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        error = _gpu_missing()
        if error:
            raise unittest.SkipTest(error)

    def setUp(self):
        self.session = agent.Session()
        self.addCleanup(self.session.close)

    def run_gpu(self, source, n, args, fast, **options):
        reply = self.session.run(source, n, args, "gpu", False, fast=fast, **options)
        self.assertTrue(reply["ok"], reply)
        return reply

    def out(self, source, n, args, fast, **options):
        return self.session.read(self.run_gpu(source, n, args, fast, **options)["out"])

    def test_exact_and_fast_calls_do_not_share_cached_results_or_kernels(self):
        args = [STEP, STEP, -1.0]
        for first in (False, True):
            for stats in (True, False):   # False leaves the result on the card under a call-derived name
                with self.subTest(first=first, stats=stats), agent.Session() as self.session:
                    order = (first, not first)
                    replies = [self.run_gpu(FUSE, 4, args, fast, stats=stats) for fast in order]
                    self.assertEqual([r["cached"] for r in replies], [False, False])
                    got = {fast: self.session.read(r["out"])[0] for fast, r in zip(order, replies)}
                    self.assertEqual(got[False], np.float32(ROUNDED))
                    self.assertIn(got[True], (np.float32(ROUNDED), np.float32(FUSED)))
                    again = self.run_gpu(FUSE, 4, args, False, stats=stats)
                    self.assertTrue(again["cached"])
                    self.assertEqual(self.session.read(again["out"])[0], np.float32(ROUNDED))

    def test_checked_run_still_matches_the_cpu_after_a_fast_one(self):
        self.run_gpu(FUSE, 4, [STEP, STEP, -1.0], True)
        reply = self.session.run(FUSE, 4, [STEP, STEP, -1.0], "gpu", "full")
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(self.session.read(reply["out"])[0], np.float32(ROUNDED))

    def test_concurrent_mixed_calls(self):
        args, got, errors = [STEP, STEP, -1.0], [], []

        def work(number):
            try:
                fast = bool(number % 2)
                for n in range(1, 9):
                    got.append((fast, self.out(FUSE, n + 8 * number, args, fast)))
            except Exception as e:   # reported by the main thread
                errors.append(e)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(got), 32)
        for fast, values in got:
            allowed = [np.float32(ROUNDED)] + ([np.float32(FUSED)] if fast else [])
            self.assertTrue(np.isin(values, allowed).all(), (fast, values[:4]))

    def test_special_values_of_division(self):
        specials = np.array([0.0, -0.0, 1.0, -1.0, 3.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45,
                             1.1754944e-38, 8.6e37, 3.4028235e38, -3.4028235e38], np.float32)
        a, b = np.repeat(specials, len(specials)), np.tile(specials, len(specials))
        args = [self.session.put(a, "f32")["h"], self.session.put(b, "f32")["h"]]
        exact, fast = (self.out(DIVIDE, a.size, args, flag) for flag in (False, True))
        nan = np.isnan(exact)
        np.testing.assert_array_equal(np.isnan(fast), nan)
        np.testing.assert_array_equal(np.signbit(fast[~nan]), np.signbit(exact[~nan]))
        finite = np.isfinite(exact)
        np.testing.assert_array_equal(np.isfinite(fast), finite)
        np.testing.assert_array_equal(fast[~finite & ~nan], exact[~finite & ~nan])
        self.assertLessEqual(_ulps(exact[finite], fast[finite]), 2)

    def test_division_over_random_bit_patterns(self):
        rng = np.random.default_rng(2026)
        a, b = (rng.integers(0, 2 ** 32, 1 << 20, dtype=np.uint32).view(np.float32) for _ in range(2))
        args = [self.session.put(a, "f32")["h"], self.session.put(b, "f32")["h"]]
        exact, fast = (self.out(DIVIDE, a.size, args, flag) for flag in (False, True))
        finite = np.isfinite(exact)
        np.testing.assert_array_equal(np.isfinite(fast), finite)
        np.testing.assert_array_equal(np.isnan(fast), np.isnan(exact))
        self.assertLessEqual(_ulps(exact[finite], fast[finite]), 2)

    def test_integer_results_are_identical(self):
        data = np.random.default_rng(2026).integers(-2 ** 31, 2 ** 31, 4096, dtype=np.int32)
        args = [self.session.put(data, "i32")["h"]]
        np.testing.assert_array_equal(self.out(INTEGER, data.size, args, True),
                                      self.out(INTEGER, data.size, args, False))

    def test_empty_run(self):
        self.assertEqual(self.out(FUSE, 0, [1.0, 1.0, 1.0], True).size, 0)

    def test_faults_are_still_reported(self):
        data = self.session.put([1.0, 2.0], "f32")["h"]
        reply = self.session.run(OUTSIDE, 2, [data], "gpu", False, fast=True)
        self.assertEqual((reply["ok"], reply["stage"]), (False, "run"), reply)
        self.assertIn("out of bounds", reply["err"])
        # Finding the looping thread replays 16 million rounds in Python: not needed here.
        with mock.patch.dict(os.environ, SYNBIT_DEBUG_LOCATE_THREADS="0"):
            reply = self.session.run(SPIN, 1, [1.0], "gpu", False, fast=True)
        self.assertEqual((reply["ok"], reply["stage"]), (False, "run"), reply)
        self.assertIn("budget", reply["err"])


def _ulps(want, got):
    """Largest distance, counted in adjacent f32 values, between two finite arrays."""
    def key(values):
        bits = values.view(np.uint32).astype(np.int64)
        return np.where(bits < 2 ** 31, bits, 2 ** 31 - bits)

    return int(np.abs(key(want) - key(got)).max(initial=0))


if __name__ == "__main__":
    unittest.main()
