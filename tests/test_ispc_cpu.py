"""CPU runs compiled by ISPC (synbit/ispc_cpu.py) against the Rust interpreter, bit for bit."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np

from synbit import ispc_cpu
from synbit.isa import CODE, Program, pack
from synbit.rust_core import compile_source, run

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments" / "cpu_native"))
import check  # noqa: E402  the random program generators of the prototype

SAXPY = """
def k(t: index, a: f32, x: f32s, y: f32s) -> i32:
    y[t] = a * x[t] + y[t]
    return t // 7
"""
# Writes before it reads out of bounds, and thread 9000 runs out of the loop budget.
FAULTS = """
def k(t: index, limit: i32, a: i32s, b: i32s) -> i32:
    b[t] = t + 1
    n = 0
    while t == limit:
        n += 1
    return a[t] + n
"""


def random_kernel(rng, together=False):
    """Source with nested ifs and loops left in every way: break, continue, return, fault.
    Conditions depend on the thread number, on a value all threads share, or on both;
    `together`: only on shared ones, so that the threads never part."""
    shared = ("n", "u", "1", "3", "u % 3", "a[n]")
    own = ("t", "s", "t % 3", "t % 8", "s % 5", "a[t]")

    def value(u_only=together):
        return rng.choice(shared if u_only else shared + own)

    def test():
        return f"{value()} {rng.choice(('<', '<=', '==', '!=', '>'))} {value()}"

    def block(pad, depth, loop):
        lines = []
        for _ in range(rng.randrange(1, 4)):
            kind = rng.choice(("add", "add", "store", "if", "loop", "leave", "leave"))
            if kind == "if" and depth:
                lines += [f"{pad}if {test()}:", *block(pad + "    ", depth - 1, loop)]
                if rng.random() < 0.4:
                    lines += [f"{pad}else:", *block(pad + "    ", depth - 1, loop)]
            elif kind == "loop" and depth:
                if rng.random() < 0.5:
                    head = f"{pad}for i{depth} in range({rng.choice(('n', '3') if together else ('n', 't % 4', '3'))}):"
                else:
                    lines.append(f"{pad}w{depth} = 0")
                    head = f"{pad}while w{depth} < {rng.choice(('n', '2') if together else ('n', 't % 5', '2'))}:\n{pad}    w{depth} += 1"
                lines += [head, *block(pad + "    ", depth - 1, True)]
            elif kind == "leave":
                lines.append(pad + rng.choice(("break", "continue", "return s", "u += 1") if loop else ("return s", "u += 1")))
                if not lines[-1].endswith("1"):
                    break  # nothing can follow
            elif kind == "store":
                lines.append(f"{pad}b[t] = b[t] + s")
            else:
                name = rng.choice(("s", "u"))
                lines.append(f"{pad}{name} += {value(together and name == 'u')}")
        return lines or [f"{pad}s += 1"]

    body = block("    ", 3, False)
    return "\n".join(["def k(t: index, n: i32, a: i32s, b: i32s) -> i32:", "    s = 0", "    u = 0", *body, "    return s + u"])


def outcome(program, n, scalars, data, interpreted=False):
    """(fault message or None, return values and arrays) of one CPU run."""
    arrays = [a.copy() for a in data]
    with mock.patch.dict(os.environ, {"SYNBIT_CPU_ISPC": "0"} if interpreted else {}):
        try:
            out = run(program, n, scalars, arrays, backend="cpu")
        except ValueError as fault:
            return str(fault), arrays
    return None, [out, *arrays]


class IspcCpuTest(unittest.TestCase):
    def setUp(self):
        why = ispc_cpu._setup()[2]
        if why:
            self.skipTest(why)
        self.cache = self.directory()
        self.patch(mock.patch.dict(os.environ, {"SYNBIT_CACHE_DIR": self.cache}))
        self.patch(mock.patch.dict(ispc_cpu._kernels, clear=True))

    def patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def directory(self):
        # A loaded library cannot be deleted on Windows.
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        return temp.name

    def check(self, program, n, scalars, data, compiled=True):
        """Same outcome as the interpreter; `compiled`: the ISPC kernel is what produced it."""
        expected = outcome(program, n, scalars, data, interpreted=True)
        before = dict(ispc_cpu.stats)
        got = outcome(program, n, scalars, data)
        self.assertEqual(got[0], expected[0])
        for x, y in zip(got[1], expected[1], strict=True):
            np.testing.assert_array_equal(x, y)
        used = sum(ispc_cpu.stats.values()) - sum(before.values())
        self.assertEqual(used, int(compiled))
        return got

    def saxpy(self, n=50_000):
        x = np.arange(n, dtype=np.float32).view(np.uint32)
        return compile_source(SAXPY), n, [1.5], [x, np.ones(n, np.float32).view(np.uint32)]

    def test_large_run_is_compiled(self):
        self.check(*self.saxpy())
        self.assertEqual(len(list(Path(self.cache).iterdir())), 1)

    def test_thread_counts_and_worker_counts(self):
        program, _, scalars, data = self.saxpy(3000)
        for workers in ("1", "3", "64"):
            with mock.patch.dict(os.environ, {"SYNBIT_CPU_THREADS": workers}):
                for n in (1024, 1025, 1031, 2999):
                    self.check(program, n, scalars, data)

    def test_small_runs_and_the_off_switch_are_interpreted(self):
        program, _, scalars, data = self.saxpy(2000)
        for n in (0, 1, ispc_cpu.MIN_THREADS - 1):
            self.check(program, n, scalars, data, compiled=False)
        with mock.patch.dict(os.environ, {"SYNBIT_CPU_ISPC": "0"}):
            self.check(program, 2000, scalars, data, compiled=False)

    def test_faults_match_the_interpreter(self):
        program = compile_source(FAULTS, budget=100)
        n = 20_000
        for size, limit in ((15_000, -1), (n, 9000), (0, -1)):
            data = [np.arange(size, dtype=np.uint32), np.zeros(n, np.uint32)]
            fault, _ = self.check(program, n, [limit], data)
            self.assertIsNotNone(fault)

    def test_shared_reads_are_interpreted(self):
        program = compile_source("def k(t: index, a: i32s):\n    a[t] = a[0] + t\n    return\n")
        self.check(program, 5000, [], [np.arange(5000, dtype=np.uint32)], compiled=False)

    def test_overlapping_and_strided_arrays(self):
        program, n, scalars, _ = self.saxpy(4000)
        for interpreted in (True, False):
            whole = np.arange(2 * n, dtype=np.float32).view(np.uint32).copy()
            with mock.patch.dict(os.environ, {"SYNBIT_CPU_ISPC": "0"} if interpreted else {}):
                out = run(program, n, scalars, [whole[::2], whole[:n]], backend="cpu")
            if interpreted:
                expected = out, whole
        np.testing.assert_array_equal(out, expected[0])
        np.testing.assert_array_equal(whole, expected[1])

    def test_random_programs(self):
        self.patch(mock.patch.object(ispc_cpu, "MIN_THREADS", 1))
        rng = random.Random(20261214)
        compiled = 0
        for number in range(80):
            program = (check.nested_program if number % 4 else check.program)(rng)
            n = rng.choice((1, 8, 13, 64, 1029))
            data = [np.array([rng.choice(check.SPECIAL) if rng.random() < 0.5 else rng.getrandbits(32)
                              for _ in range(rng.choice((64, 1029)))], np.uint32) for _ in range(3)]
            scalar = rng.randrange(-5, 100)
            expected = outcome(program, n, [scalar], data, interpreted=True)
            before = sum(ispc_cpu.stats.values())
            got = outcome(program, n, [scalar], data)
            compiled += sum(ispc_cpu.stats.values()) - before
            self.assertEqual(got[0], expected[0], f"program {number}")
            for x, y in zip(got[1], expected[1], strict=True):
                np.testing.assert_array_equal(x, y, f"program {number}")
        self.assertGreater(compiled, 20)

    def test_pieces_cover_every_thread_once(self):
        # Helpers at once or never, and pieces as small or as big as they get.
        for alone, piece in ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0002)):
            with mock.patch.object(ispc_cpu, "ALONE_SECONDS", alone), \
                    mock.patch.object(ispc_cpu, "PIECE_SECONDS", piece):
                for n, workers in ((1, 16), (1029, 1), (1029, 3), (100_003, 16)):
                    seen = np.zeros(n, np.int64)

                    def span(first, end):
                        seen[first:end] += 1

                    ispc_cpu._each(n, span, workers)
                    np.testing.assert_array_equal(seen, 1, f"n={n} workers={workers} {alone} {piece}")

    def test_a_small_cheap_run_is_taken_in_few_pieces(self):
        # A piece costs microseconds of Python: hundreds of tiny ones outweighed the work itself.
        calls = []
        with mock.patch.object(ispc_cpu, "ALONE_SECONDS", 1.0):
            ispc_cpu._each(10_000, lambda first, end: calls.append(end - first), 20)
        self.assertEqual(sum(calls), 10_000)
        self.assertLess(len(calls), 20)

    def test_native_pieces_cover_every_thread_once_and_faults_stop_them(self):
        # Helpers start at once (ALONE_SECONDS 0), so the shared counter in the compiled code is what
        # hands out the pieces. saxpy adds to y, so a thread run twice or never would show.
        program, _, scalars, _ = self.saxpy()
        faults = compile_source(FAULTS, budget=100)
        for native in (True, False):
            for per_worker in (1, 7, 64, 100_000):
                with mock.patch.object(ispc_cpu, "ALONE_SECONDS", 0.0), \
                        mock.patch.object(ispc_cpu, "NATIVE_DRAIN", native), \
                        mock.patch.object(ispc_cpu, "DRAIN_CHUNKS_PER_WORKER", per_worker):
                    for workers in ("1", "3", "16"):
                        with mock.patch.dict(os.environ, {"SYNBIT_CPU_THREADS": workers}):
                            for n in (1025, 100_003):
                                x = np.arange(n, dtype=np.float32).view(np.uint32)
                                self.check(program, n, scalars, [x, np.ones(n, np.float32).view(np.uint32)])
                            n = 100_000
                            for size, limit in ((n - 5000, -1), (n, 60_000)):
                                data = [np.arange(size, dtype=np.uint32), np.zeros(n, np.uint32)]
                                fault, _ = self.check(faults, n, [limit], data)
                                self.assertIsNotNone(fault)

    def test_random_float_programs(self):
        # x86's own NaN (0xFFC00000 from inf - inf) must not be seen however the value gets out.
        self.patch(mock.patch.object(ispc_cpu, "MIN_THREADS", 1))
        self.patch(mock.patch.object(check, "BINARY", ["FADD", "FSUB", "FMUL", "FDIV"] * 4 +
                                     ["FEQ", "FNE", "FLT", "FLE", "ADD", "XOR", "ULT"]))
        self.patch(mock.patch.object(check, "UNARY", ["MOV"] * 4 + ["FNEG", "F2I", "F2U", "SQRT", "NOT", "I2F"]))
        special = (0x7F800000, 0xFF800000, 0, 0x80000000, 0x3F800000, 0x7FC00000, 0xFFC00001, 0x7F800001)
        rng = random.Random(14)
        compiled = 0
        for number in range(120):
            program = (check.nested_program if number % 4 else check.program)(rng)
            n = rng.choice((1, 13, 64, 1029))
            data = [np.array([rng.choice(special) for _ in range(1029)], np.uint32) for _ in range(3)]
            expected = outcome(program, n, [5], data, interpreted=True)
            before = sum(ispc_cpu.stats.values())
            got = outcome(program, n, [5], data)
            compiled += sum(ispc_cpu.stats.values()) - before
            self.assertEqual(got[0], expected[0], f"program {number}")
            for x, y in zip(got[1], expected[1], strict=True):
                np.testing.assert_array_equal(x, y, f"program {number}")
        self.assertGreater(compiled, 40)

    def test_nan_from_arithmetic_leaving_by_every_way(self):
        source = """
def k(t: index, x: f32s, y: f32s, a: f32s, b: f32s, c: f32s, d: f32s, e: f32s) -> f32:
    s = x[t] - y[t]
    copied = s
    negated = -(s + 1.0)
    mixed = x[t]
    if t % 3 == 0:
        mixed = x[t] * y[t]
    total = 0.0
    for i in range(3):
        total = total + s
        if total != total:
            a[t] = total
    b[t] = copied
    c[t] = negated
    d[t] = mixed
    if s != s:
        e[t] = s * 2.0
    else:
        e[t] = s
    return total
"""
        self.patch(mock.patch.object(ispc_cpu, "MIN_THREADS", 1))
        special = np.array([0x7F800000, 0xFF800000, 0, 0x3F800000, 0xFFC00001, 0x7F800001, 0x7F800000],
                           np.uint32)
        n = 1029
        x, y = np.resize(special, n), np.resize(special[::-1], n)
        self.check(compile_source(source), n, [], [x, y] + [np.zeros(n, np.uint32) for _ in range(5)])

    def test_loop_left_after_some_threads_restarted_it(self):
        # ISPC 1.32 ended the loop for thread 0 too: a `break` under a condition equal in all
        # threads dropped the threads that had jumped back.
        self.patch(mock.patch.object(ispc_cpu, "MIN_THREADS", 1))
        low, bits = 2, 3
        p = Program(code=[pack("CONST", bits, 0), pack("AND", low, 0, bits),
                          # top: a[t] += 1; if (t & 7) == 0: jump back
                          pack("LOAD", 4, 0, 0), pack("ADD", 4, 4, 5), pack("STORE", 4, 0, 0),
                          CODE["JZ"] | low << 8 | 2 << 16, pack("RET", low)],
                    consts=[7], n_regs=6, scalars=[], arrays=["u32"], returns="u32", budget=20)
        self.check(p, 100, [], [np.zeros(100, np.uint32)])

    def test_missing_tools(self):
        for name in ("SYNBIT_ISPC", "SYNBIT_LINKER"):
            with mock.patch.dict(os.environ, {name: str(Path(self.cache) / "missing")}):
                self.assertIn("found", ispc_cpu.status())
                self.check(*self.saxpy(), compiled=False)

    def test_failed_compilation_warns_and_interprets(self):
        with mock.patch.dict(os.environ, {"SYNBIT_LINKER": sys.executable}):
            with self.assertWarnsRegex(RuntimeWarning, "could not compile"):
                self.check(*self.saxpy(), compiled=False)
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # once per program
                self.check(*self.saxpy(), compiled=False)

    def test_cached_kernel_is_loaded_without_translating(self):
        self.check(*self.saxpy())
        ispc_cpu._kernels.clear()
        with mock.patch.object(ispc_cpu.ispc_translate, "translate", side_effect=AssertionError("translated")):
            self.check(*self.saxpy())

    def test_changed_translator_does_not_reuse_the_cache(self):
        self.check(*self.saxpy())
        ispc_cpu._kernels.clear()
        with mock.patch.object(ispc_cpu, "_translator_digest", return_value="changed"):
            self.check(*self.saxpy())
        self.assertEqual(len(list(Path(self.cache).iterdir())), 2)

    def test_damaged_cache_is_rebuilt(self):
        self.check(*self.saxpy())
        name = next(Path(self.cache).iterdir()).name
        other = Path(self.directory())
        (other / name).write_bytes(b"not a library")
        ispc_cpu._kernels.clear()
        with mock.patch.dict(os.environ, {"SYNBIT_CACHE_DIR": str(other)}):
            self.check(*self.saxpy())
        self.assertGreater((other / name).stat().st_size, 100)

    def test_concurrent_callers(self):
        program, n, scalars, data = self.saxpy()
        expected = outcome(program, n, scalars, data, interpreted=True)[1]
        with ThreadPoolExecutor(8) as pool:
            for got in pool.map(lambda _: outcome(program, n, scalars, data), range(24)):
                self.assertIsNone(got[0])
                for x, y in zip(got[1], expected, strict=True):
                    np.testing.assert_array_equal(x, y)

    def test_nan_results_where_some_threads_of_a_gang_are_off(self):
        # ISPC 1.32 dropped `s != s` there and left x86's NaN: the last, partial gang.
        source = """
def k(t: index, x: f32s, y: f32s, a: f32s, b: f32s):
    a[t] = sqrt(x[t])
    b[t] = x[t] * y[t]
    if t % 2 == 1:
        a[t] = sqrt(y[t])
        b[t] = x[t] - y[t]
    return
"""
        program = compile_source(source)
        # negative subnormals and numbers, both infinities, quiet and signalling NaN
        special = np.array([0x8068A51B, 0x80000001, 0, 0xBF800000, 0x7F800000, 0xFF800000, 0xFFC00001,
                            0x7F800001, 0x3F800000], np.uint32)
        x, y = np.resize(special, 2063), np.resize(special[::-1], 2063)
        self.check(program, 2063, [], [x, y, np.zeros_like(x), np.zeros_like(x)])

    def test_index_of_a_thread_that_skips_the_access(self):
        # Thread 0 skips a[t - 1]; its index 0xFFFFFFFF still starts the gang's vector load.
        program = compile_source("def k(t: index, a: i32s) -> i32:\n    s = 0\n"
                                 "    if t > 0:\n        s = a[t - 1]\n    return s\n")
        self.check(program, 3000, [], [np.arange(3000, dtype=np.uint32)])

    def test_budget_runs_out_while_other_threads_stay_in_the_loop(self):
        # The budget went below zero after the last thread to see it empty had left; the
        # others then had billions of rounds, and the call did not come back.
        self.patch(mock.patch.object(ispc_cpu, "MIN_THREADS", 1))
        source = ("def k(t: index, n: i32) -> i32:\n    s = 0\n    while s < n:\n"
                  "        if t % 2 == 0:\n            continue\n    return s\n")
        # An even budget: it is found empty at the `continue`, with the odd threads still to run.
        fault, _ = self.check(compile_source(source, budget=2), 8, [5], [])
        self.assertIsNotNone(fault)

    def test_loop_every_thread_has_returned_from(self):
        # ISPC went round such a loop for ever; the call did not come back.
        self.patch(mock.patch.object(ispc_cpu, "MIN_THREADS", 1))
        for loop, result in (("for i in range(n):", "return u32(s)"), ("while s <= n:", "return u32(s)"),
                             ("for i in range(n):", "if t > 99999:\n                continue\n            return u32(s)")):
            source = (f"def k(t: index, n: i32) -> u32:\n    s = 0\n    if t % 2 == 0:\n        {loop}\n"
                      f"            s = s + 1\n            {result}\n    return u32(0)\n")
            self.check(compile_source(source), 17, [3], [])

    def test_random_sources(self):
        self.patch(mock.patch.object(ispc_cpu, "MIN_THREADS", 1))
        rng = random.Random(4)
        compiled = 0
        for number in range(60):
            source = random_kernel(rng, together=number % 3 == 0)
            program = compile_source(source, budget=rng.choice((5, 200, 1 << 16)))
            n = rng.choice((1, 9, 64, 259))
            data = [np.array([rng.randrange(9) for _ in range(rng.choice((8, 259)))], np.uint32),
                    np.zeros(259, np.uint32)]
            scalar = rng.randrange(0, 6)
            expected = outcome(program, n, [scalar], data, interpreted=True)
            before = sum(ispc_cpu.stats.values())
            got = outcome(program, n, [scalar], data)
            compiled += sum(ispc_cpu.stats.values()) - before
            self.assertEqual(got[0], expected[0], source)
            for x, y in zip(got[1], expected[1], strict=True):
                np.testing.assert_array_equal(x, y, source)
        self.assertGreater(compiled, 40)


if __name__ == "__main__":
    unittest.main()
