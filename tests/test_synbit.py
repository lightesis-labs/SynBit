"""Run: .venv\\Scripts\\python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kernels  # noqa: E402
from synbit import cpu_ref, progfile  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.compiler import compile_kernel, compile_source  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402
from synbit.isa import Program, VerifyError, pack, verify  # noqa: E402
from machine import CARDS  # noqa: E402

INT_OPS = """
def f(i: index, a: i32s, b: i32s, out: i32s) -> None:
    x = a[i]
    y = b[i]
    out[i * 12 + 0] = x + y
    out[i * 12 + 1] = x - y
    out[i * 12 + 2] = x * y
    out[i * 12 + 3] = x // y
    out[i * 12 + 4] = x % y
    out[i * 12 + 5] = i32(u32(x) // u32(y))
    out[i * 12 + 6] = i32(u32(x) % u32(y))
    out[i * 12 + 7] = (x & y) ^ (x | y)
    out[i * 12 + 8] = (x << (y & 7)) + (x >> 3) + i32(u32(x) >> 3)
    out[i * 12 + 9] = (x < y) + (x <= y) * 2 + (x == y) * 4 + (x != y) * 8 + (x > y) * 16
    out[i * 12 + 10] = (u32(x) < u32(y)) + (u32(x) <= u32(y)) * 2 + (not x) * 4 + -x
    k = 0
    total = 0
    while k < 10:
        k += 1
        if k == 3:
            continue
        if k > 7 or (x > 0 and k > 5):
            break
        total += k
    out[i * 12 + 11] = total
"""

FLOAT_OPS = """
def f(i: index, a: f32s, b: f32s, out: i32s, c: f32s) -> None:
    x = a[i]
    y = b[i]
    c[i * 4 + 0] = x + y
    c[i * 4 + 1] = x - y
    c[i * 4 + 2] = x * y
    c[i * 4 + 3] = x / y
    out[i * 4 + 0] = (x < y) + (x <= y) * 2 + (x == y) * 4 + (x != y) * 8
    out[i * 4 + 1] = i32(x)
    out[i * 4 + 2] = i32(u32(y))
    c[i * 4 + 0] += f32(i) + f32(u32(i)) + -x
    out[i * 4 + 3] = 7
"""


def as_u32(a):
    return np.asarray(a).view(np.uint32).copy()


class Programs(unittest.TestCase):
    # Both are CUDA; without it only the CPU sides of these programs are checked.
    MODES = ("interp", "native") if "gpu" in CARDS else ()
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu() if "gpu" in CARDS else None

    def all_backends(self, program, n, scalars, arrays):
        """Run on CPU reference, GPU interpreter, GPU native; return the CPU result."""
        # go through the stored bytes so that what runs is what was stored
        program = progfile.decode(progfile.encode(program))
        results = []
        for backend in ("cpu",) + self.MODES:
            data = [a.copy() for a in arrays]
            if backend == "cpu":
                out = cpu_ref.run(program, n, scalars, data)
            else:
                out = Runner(self.gpu, program, backend).run(n, scalars, data)
            results.append([out] + data)
        for backend, got in zip(self.MODES, results[1:]):
            for want, have in zip(results[0], got):
                np.testing.assert_array_equal(want, have, err_msg=backend)
        return results[0]

    def test_integer_operations(self):
        rng = np.random.default_rng(1)
        a = rng.integers(-2**31, 2**31, 200, dtype=np.int64).astype(np.int32)
        b = rng.integers(-9, 9, 200).astype(np.int32)
        a[:4], b[:4] = [-2**31, -2**31, 7, -7], [-1, 0, -2, 2]
        r = self.all_backends(compile_source(INT_OPS), 200, (), [as_u32(a), as_u32(b), np.zeros(2400, np.uint32)])
        out = r[3].view(np.int32).reshape(200, 12)
        self.assertEqual(list(out[2, 3:5]), [7 // -2, 7 % -2])  # Python meaning of // and %

    def test_float_operations(self):
        rng = np.random.default_rng(2)
        a = (rng.random(200, np.float32) - 0.5) * 100
        b = (rng.random(200, np.float32) - 0.5) * 100
        self.all_backends(compile_source(FLOAT_OPS), 200, (),
                          [as_u32(a), as_u32(b), np.zeros(800, np.uint32), np.zeros(800, np.uint32)])

    def test_mandelbrot(self):
        p = compile_kernel(kernels.mandelbrot)
        out = self.all_backends(p, 32 * 32, (32, -2.0, -1.5, 3 / 32, 3 / 32, 100), [])[0]
        self.assertEqual(out[16 * 32 + 21], 100)  # c close to 0 never escapes

    def test_search(self):
        rng = np.random.default_rng(3)
        data = np.sort(rng.integers(-1000, 1000, 500)).astype(np.int32)
        queries = rng.integers(-1100, 1100, 300).astype(np.int32)
        out = self.all_backends(compile_kernel(kernels.lookup), 300, (), [as_u32(data), as_u32(queries)])[0]
        np.testing.assert_array_equal(out.view(np.int32), np.searchsorted(data, queries))
        target = int(data[123])
        out = self.all_backends(compile_kernel(kernels.scan), 64, (target, 64), [as_u32(data)])[0].view(np.int32)
        self.assertEqual(out[out >= 0].min(), np.nonzero(data == target)[0][0])

    def test_sort(self):
        rng = np.random.default_rng(4)
        programs = {k.__name__: compile_kernel(k) for k in kernels.ALL if k.__name__ in kernels.SORT_KERNELS}
        for n in (1, 127, 129, 5000):
            keys = rng.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32)
            for mode in ("cpu",) + self.MODES:
                if mode == "cpu":
                    store = [keys.copy(), np.zeros(n, np.uint32), np.zeros(16 * n, np.uint32), np.zeros(n + 16, np.uint32)]

                    def launch(name, threads, scalars, arrays):
                        cpu_ref.run(programs[name], threads, scalars, [store[b][:c] for b, c in arrays])

                    kernels.radix_sort(launch, 0, 1, 2, 3, n)
                    got = store[0]
                else:
                    bufs = [self.gpu.alloc(4 * s).zero() for s in (n, n, 16 * n, n + 16)]
                    bufs[0].upload(keys)
                    runners = {k: Runner(self.gpu, p, mode) for k, p in programs.items()}
                    out = self.gpu.alloc(4 * (n + 16))
                    for r in runners.values():
                        r.reset_status()

                    def launch(name, threads, scalars, arrays):
                        runners[name].launch(threads, out, scalars, arrays)

                    kernels.radix_sort(launch, *bufs, n)
                    for r in runners.values():
                        r.check()
                    got = bufs[0].download(n)
                np.testing.assert_array_equal(got, np.sort(keys), err_msg=f"{mode} n={n}")

    def test_faults_are_reported(self):
        oob = compile_source("def f(i: index, a: i32s) -> i32:\n    return a[i + 5]")
        forever = compile_source("def f(i: index) -> i32:\n    while 1:\n        pass\n    return 0", budget=1000)
        for mode in self.MODES:
            with self.assertRaisesRegex(cpu_ref.Fault, "bounds"):
                Runner(self.gpu, oob, mode).run(8, (), [np.zeros(8, np.uint32)])
            with self.assertRaisesRegex(cpu_ref.Fault, "budget"):
                Runner(self.gpu, forever, mode).run(8)


class Damage(unittest.TestCase):
    def test_random_noise_never_runs_a_wrong_program(self):
        saved = progfile.encode(compile_kernel(kernels.mandelbrot))
        rng = np.random.default_rng(6)
        for _ in range(10000):
            bad = bytearray(saved)
            for i in rng.choice(8 * len(bad), int(rng.integers(1, 60)), replace=False):
                bad[i // 8] ^= 1 << (int(i) % 8)
            with self.assertRaises((progfile.CorruptError, VerifyError)):
                progfile.decode(bad)

    def test_verifier_rejects_bad_programs(self):
        for code in ([pack("RET") | 200], [pack("ADD", 9, 0, 0), pack("RET")],
                     [pack("JMP", 0, 9, 0)], [pack("MOV", 0, 0)]):
            with self.assertRaises(VerifyError):
                verify(Program(code, [], 2, [], [], "none"))


if __name__ == "__main__":
    unittest.main()
