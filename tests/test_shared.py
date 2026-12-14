"""Shared memory and barriers (bitmap v5): the same results on every backend, faults, damaged bytes."""
from dataclasses import asdict, replace
import shutil
import subprocess
import unittest
import zlib

import numpy as np

from machine import CARDS, MODES, needs
from synbit import checker, compiler, cpu_ref, progfile, races, rust_core
from synbit.backends import Runner
from synbit.batch import BatchRunner, Job
from synbit.cuda import Gpu
from synbit.isa import CODE, GROUP, MAX_SHARED_WORDS, Program, VerifyError, pack, verify

REVERSE = """
def reverse(t: index, a: u32s) -> u32:
    tile: u32s = shared(256)
    tile[t % 256] = a[t]
    barrier()
    return tile[255 - t % 256]
"""
# Tree sum of every group; the barrier sits outside the `if`, so all threads reach it.
REDUCE = """
def reduce(t: index, a: u32s) -> u32:
    tile: u32s = shared(256)
    lane = t % 256
    tile[lane] = a[t]
    barrier()
    s = 128
    while s > 0:
        if lane < s:
            tile[lane] = tile[lane] + tile[lane + s]
        barrier()
        s = s // 2
    return tile[0]
"""
# Threads that return early do not hold up the barrier of the others.
EARLY = """
def early(t: index, a: u32s) -> u32:
    tile: u32s = shared(256)
    if t % 256 >= 100:
        return 7
    tile[t % 256] = a[t]
    barrier()
    return tile[(t % 256 + 1) % 100]
"""
# 16x16 tiles of a matrix product: one group of 256 threads per tile, two shared arrays.
MATMUL = """
def matmul(t: index, a: f32s, b: f32s, c: f32s, n: i32) -> None:
    left: f32s = shared(256)
    right: f32s = shared(256)
    tiles = n // 16
    group = t // 256
    lane = t % 256
    tx = lane % 16
    ty = lane // 16
    row = group // tiles * 16 + ty
    col = group % tiles * 16 + tx
    acc = 0.0
    k0 = 0
    while k0 < n:
        left[lane] = a[row * n + k0 + tx]
        right[lane] = b[(k0 + ty) * n + col]
        barrier()
        for k in range(16):
            acc = acc + left[ty * 16 + k] * right[k * 16 + tx]
        barrier()
        k0 += 16
    c[row * n + col] = acc
"""
SIZES = """
def sizes(t: index, a: u32s) -> u32:
    first: i32s = shared(5)
    second: f32s = shared(300)
    if t % 256 < 5:
        first[t % 256] = i32(t)
    second[t % 300] = f32(t) * 0.5
    barrier()
    return u32(len(first) * 1000 + len(second)) + u32(second[(t + 1) % 300] > 1.0)
"""


def bytes_from_words(words):
    # Rebuild the checksum so a forged header reaches the verifier.
    body = np.array(words[:-1], dtype="<u4").tobytes()
    return body + zlib.crc32(body).to_bytes(4, "little")


class SharedPrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu() if "gpu" in CARDS else None
        cls.validator = shutil.which("spirv-val")

    def compile(self, src, budget=1 << 24):
        p = compiler.compile_source(src, budget)
        self.assertEqual(p, rust_core.compile_source(src, budget))
        return p

    def execute(self, mode, p, n, scalars, data):
        if mode == "python":
            return cpu_ref.run(p, n, scalars, data)
        if mode in ("cpu", "gpu", "vulkan"):
            return rust_core.run(p, n, scalars, data, backend=mode)
        runner = Runner(self.gpu, p, mode)
        try:
            return runner.run(n, scalars, data)
        finally:
            runner.close()

    def compare(self, p, n, arrays, scalars=(), error=None):
        """Run on every backend; the Python reference is the answer all others must equal."""
        if self.validator:
            words = rust_core.request("spirv", program=asdict(p))
            subprocess.run([self.validator, "--target-env", "vulkan1.2", "-"],
                           input=np.asarray(words, dtype="<u4").tobytes(), check=True)
        expected = None
        for mode in MODES:
            data = [a.copy() for a in arrays]
            if error:
                with self.assertRaisesRegex((cpu_ref.Fault, rust_core.RustError), error, msg=mode):
                    self.execute(mode, p, n, scalars, data)
                continue
            got = [self.execute(mode, p, n, scalars, data)] + data
            if expected is None:
                expected = got
            for want, have in zip(expected, got):
                np.testing.assert_array_equal(want, have, err_msg=mode)
        return expected

    def test_reverse_in_groups(self):
        self.assertFalse(checker.check_source(REVERSE).issues)
        p = self.compile(REVERSE)
        self.assertEqual(p.shared, [256])
        a = np.arange(1000, dtype=np.uint32) * 7 + 1
        for n in (1, 255, 256, 257, 1000):
            out, = self.compare(p, n, [a[:n]])[:1]
            for t in range(n):
                group = t // GROUP * GROUP
                want = a[group + 255 - t % 256] if group + 255 - t % 256 < n else 0
                self.assertEqual(out[t], want, (n, t))

    def test_tree_reduction_with_loop_barriers(self):
        p = self.compile(REDUCE)
        rng = np.random.default_rng(5)
        a = rng.integers(0, 1 << 30, 1000, dtype=np.uint32)
        out = self.compare(p, 1000, [a])[0]
        for start in range(0, 1000, 256):
            self.assertEqual(int(out[start]), int(a[start:start + 256].sum(dtype=np.uint64)) & 0xFFFFFFFF)
        self.assertFalse(races.check(p, 1000, arrays=[a]))

    def test_threads_that_returned_do_not_hold_up_a_barrier(self):
        p = self.compile(EARLY)
        a = np.arange(700, dtype=np.uint32) + 100
        out = self.compare(p, 700, [a])[0]
        self.assertEqual(out[0], a[1])
        self.assertEqual(out[99], a[0])
        self.assertEqual(out[100], 7)
        self.assertEqual(out[256], a[257])

    def test_two_arrays_of_different_types_and_sizes(self):
        p = self.compile(SIZES)
        self.assertEqual(p.shared, [5, 300])
        out = self.compare(p, 700, [np.zeros(1, np.uint32)])[0]
        self.assertTrue(np.all(out >= 5300))

    def test_tiled_matrix_product(self):
        p = self.compile(MATMUL)
        n = 32
        rng = np.random.default_rng(1)
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        c = np.zeros(n * n, np.uint32)
        _, _, _, c_out = self.compare(p, n * n, [a.ravel().view(np.uint32), b.ravel().view(np.uint32), c], (n,))
        np.testing.assert_allclose(c_out.view(np.float32).reshape(n, n), a @ b, rtol=1e-4, atol=1e-4)

    def test_bounds_and_budget_faults(self):
        too_far = REVERSE.replace("tile[255 - t % 256]", "tile[256 - t % 256]")
        self.compare(self.compile(too_far), 300, [np.zeros(300, np.uint32)], error="bounds")
        negative = REVERSE.replace("tile[255 - t % 256]", "tile[t % 256 - 1]")
        self.compare(self.compile(negative), 300, [np.zeros(300, np.uint32)], error="bounds")
        stuck = REDUCE.replace("s = s // 2", "s = s + 0")
        self.compare(self.compile(stuck, 64), 256, [np.zeros(256, np.uint32)], error="budget")

    def test_races_see_barriers(self):
        racy = REVERSE.replace("    barrier()\n", "")
        a = np.arange(300, dtype=np.uint32)
        found = races.check(self.compile(racy), 300, arrays=[a])
        self.assertTrue(found)
        self.assertEqual(found[0].slot[0], "shared")
        self.assertFalse(races.check(self.compile(REVERSE), 300, arrays=[a]))

    def test_shared_memory_starts_at_zero_in_every_group(self):
        p = self.compile("""
def zero(t: index, a: u32s) -> u32:
    tile: u32s = shared(4096)
    seen = tile[t % 4096] + tile[4095 - t % 256]
    barrier()
    tile[t % 4096] = 9
    return seen
""")
        out = self.compare(p, 2048, [np.zeros(1, np.uint32)])[0]
        self.assertFalse(out.any())

    def test_rejected_source(self):
        for decl in ("tile: f32s = shared(0)", "tile: f32s = shared(4097)", "tile: f32 = shared(4)",
                     "tile: f32s = shared(1.5)", "tile: f32s = shared(i)", "tile: f32s = shared(4, 4)",
                     "tile = 2\n tile: u32s = shared(4)", "tile: u32s = shared(True)",
                     "tile: f32s = shared()", "tile: f32s = shared(4)\n tile: f32s = shared(4)",
                     "a: f32s = shared(4)", "i: u32s = shared(4)",
                     "t: u32s = shared(3000)\n u: u32s = shared(1100)",
                     "\n ".join(f"s{k}: u32s = shared(1)" for k in range(9))):
            src = f"def f1(i: index, a: u32s) -> None:\n {decl}"
            for compile_fn in (compiler.compile_source, rust_core.compile_source):
                with self.assertRaises(ValueError, msg=decl):
                    compile_fn(src)
        for stmt in ("atomic_add(tile, 0, 1)", "barrier(1)", "x = tile", "tile = 3",
                     "tile[0.0] = 1", "x = tile[0.0]",
                     "tile[0] = 1.0", "return tile[0]", "other[0] = 1", "x = barrier()"):
            src = f"def f1(i: index, a: u32s) -> None:\n tile: u32s = shared(4)\n {stmt}"
            for compile_fn in (compiler.compile_source, rust_core.compile_source):
                with self.assertRaises(ValueError, msg=stmt):
                    compile_fn(src)

    def test_verifier(self):
        base = self.compile(REVERSE)
        for bad in (replace(base, shared=[]), replace(base, shared=[0]), replace(base, shared=[MAX_SHARED_WORDS + 1]),
                    replace(base, shared=[MAX_SHARED_WORDS, 1]), replace(base, shared=[1] * 9),
                    replace(base, code=[pack("SLOAD", 0, 1, 0)] + base.code),
                    replace(base, code=[pack("SSTORE", 0, 0, base.n_regs)] + base.code)):
            with self.assertRaises(VerifyError):
                verify(bad)
            with self.assertRaises(ValueError):
                rust_core.encode(bad)

    @needs("gpu")
    def test_launch_in_chunks_stays_aligned_to_groups(self):
        p = self.compile(REVERSE)
        a = np.arange(1000, dtype=np.uint32) + 5
        want = cpu_ref.run(p, 1000, (), [a.copy()])
        runner = Runner(self.gpu, p, "rust")
        buf = self.gpu.alloc(a.nbytes).upload(a)
        out = self.gpu.alloc(4 * 1000).zero()
        try:
            runner.reset_status()
            runner.launch(1000, out, (), [(buf, 1000)], chunk=100)
            runner.check()
            np.testing.assert_array_equal(out.download(1000), want)
        finally:
            buf.free()
            out.free()
            runner.close()

    @needs("gpu")
    def test_mixed_batch_and_compiled_cache_keep_shared_sizes(self):
        p = self.compile(REVERSE)
        a = np.arange(301, dtype=np.uint32) + 1
        jobs = [Job(p, a.size, arrays=(a,)), Job(replace(p, shared=[255]), a.size, arrays=(a,)),
                Job(self.compile("def f(i: index) -> i32:\n return i + 1"), a.size)]
        with BatchRunner(self.gpu, workers=1, min_work=1) as runner:
            for _ in range(2):
                ok, bad, plain = runner.run(jobs)
                np.testing.assert_array_equal(ok.output, cpu_ref.run(p, a.size, arrays=[a]))
                self.assertIn("bounds", str(bad.fault))
                np.testing.assert_array_equal(plain.output, a)
                for result in (ok, bad, plain):
                    self.assertIsNone(result.compile_error)
                runner.wait_for_compilation()


class SharedProgramBytes(unittest.TestCase):
    def test_version_and_round_trip(self):
        for src in (REVERSE, MATMUL, SIZES):
            p = compiler.compile_source(src)
            self.assertEqual(progfile.to_words(p)[1], 5)
            saved = progfile.encode(p)
            self.assertEqual(rust_core.encode(p), saved)
            for decode in (progfile.decode, rust_core.decode):
                q = decode(saved)
                self.assertEqual(replace(q, scalar_names=p.scalar_names, array_names=p.array_names), p)
        self.assertEqual(CODE["SLOAD"], 46)
        self.assertEqual((CODE["SSTORE"], CODE["BARRIER"]), (47, 48))

    def test_programs_without_shared_memory_keep_their_version(self):
        for src, version in (("def f(i: index, a: u32s) -> u32:\n return a[i]", 2),
                             ("def f(i: index, a: u32s) -> None:\n atomic_add(a, 0, 1)", 3)):
            p = compiler.compile_source(src)
            self.assertEqual(progfile.to_words(p)[1], version)
            self.assertEqual(p.shared, [])

    def test_damage_and_forgery(self):
        p = compiler.compile_source(REVERSE)
        words = progfile.to_words(p)
        column = 12 + len(p.shared) - 1 + len(p.consts) + next(
            i for i, w in enumerate(p.code) if w & 255 == CODE["BARRIER"])
        damaged = bytearray(progfile.encode(p))
        damaged[4 * column] ^= 1
        for decode in (progfile.decode, rust_core.decode):
            with self.assertRaisesRegex(ValueError, "checksum"):
                decode(damaged)
            # Header: sizes of the shared arrays and the number of them.
            for offset, value in ((11, 0), (11, 9), (11, 2), (12, 0), (12, MAX_SHARED_WORDS + 1), (1, 4), (1, max(progfile.VERSIONS) + 1),
                                  (column, pack("SLOAD", 0, 1, 0)),
                                  (column, pack("SSTORE", 0, 0, p.n_regs))):
                forged = list(words)
                forged[offset] = value
                with self.assertRaises(ValueError, msg=(offset, value)):
                    decode(bytes_from_words(forged))


if __name__ == "__main__":
    unittest.main()
