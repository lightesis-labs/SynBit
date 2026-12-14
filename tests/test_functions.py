"""Helper functions and the math library: same program from both compilers, same answers on every
backend, the documented accuracy, and a clear error for every rule that is refused."""
import unittest

import numpy as np

from machine import BACKENDS
from synbit import compiler, rust_core
from synbit.compiler import CompileError


def bits(values):
    return np.ascontiguousarray(values).view(np.uint32)


def ulp_distance(got, want):
    def ordered(v):
        i = np.asarray(v, np.float32).view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)
    return np.abs(ordered(got) - ordered(want))


def compile_both(source):
    program = rust_core.compile_source(source)
    assert program == compiler.compile_source(source), "the two compilers disagree"
    return program


def unary(name):
    return compile_both(f"def k(t: index, x: f32s) -> f32:\n    return {name}(x[t])\n")


def run_f32(program, arrays, backend="cpu"):
    return rust_core.run(program, len(arrays[0]), arrays=[bits(a) for a in arrays], backend=backend).view(np.float32)


def run_everywhere(program, n, arrays=()):
    """The output on every backend of this machine, which must be the same words."""
    first, *others = [rust_core.run(program, n, arrays=[a.copy() for a in arrays], backend=b) for b in BACKENDS]
    for backend, got in zip(BACKENDS[1:], others):
        np.testing.assert_array_equal(got, first, err_msg=backend)
    return first


def same_up_to_nan(a, b):
    return bool(np.all((a.view(np.uint32) == b.view(np.uint32)) | (np.isnan(a) & np.isnan(b))))


class HelperFunctions(unittest.TestCase):
    def test_scalar_and_array_helpers(self):
        source = """
def square(v: f32) -> f32:
    return v * v

def first_above(a: i32s, limit: i32) -> i32:
    for j in range(len(a)):
        if a[j] > limit:
            return j
    return -1

def k(t: index, a: i32s, x: f32s) -> f32:
    return square(x[t]) + f32(first_above(a, t))
"""
        program = compile_both(source)
        a = np.array([3, 5, 9], np.int32)
        x = np.arange(12, dtype=np.float32)
        got = run_everywhere(program, 12, [bits(a), bits(x)]).view(np.float32)
        want = x * x + np.array([next((j for j, v in enumerate(a) if v > t), -1) for t in range(12)], np.float32)
        np.testing.assert_array_equal(got, want)

    def test_helper_called_twice_and_nested_keeps_locals_apart(self):
        source = """
def bump(v: i32) -> i32:
    w = v + 1
    return w * 2

def twice(v: i32) -> i32:
    return bump(bump(v))

def k(t: index) -> i32:
    w = 100
    return twice(t) + bump(w) + w
"""
        got = run_everywhere(compile_both(source), 6).view(np.int32)
        np.testing.assert_array_equal(got, [((t + 1) * 2 + 1) * 2 + 202 + 100 for t in range(6)])

    def test_helper_in_loop_condition_is_reevaluated(self):
        source = """
def below(v: i32) -> i32:
    return v < 5

def k(t: index) -> i32:
    n = t
    while below(n):
        n += 2
    return n
"""
        got = run_everywhere(compile_both(source), 8).view(np.int32)
        np.testing.assert_array_equal(got, [5 if t % 2 else 6 for t in range(5)] + [5, 6, 7])

    def test_helper_without_result_writes_arrays(self):
        source = """
def tally(h: u32s, v: i32) -> None:
    atomic_add(h, v % 4, 1)

def k(t: index, h: u32s) -> None:
    tally(h, t)
"""
        program = compile_both(source)
        got = rust_core.run(program, 10, arrays=[np.zeros(4, np.uint32)], backend="cpu")
        self.assertEqual(len(got), 10)

    def test_return_inside_nested_loops(self):
        source = """
def find(n: i32) -> i32:
    for i in range(1, 20):
        for j in range(1, 20):
            if i * j == n and i <= j:
                return i * 100 + j
    return 0

def k(t: index) -> i32:
    return find(t)
"""
        got = run_everywhere(compile_both(source), 60).view(np.int32)
        for t in range(60):
            want = next((i * 100 + j for i in range(1, 20) for j in range(1, 20) if i * j == t and i <= j), 0)
            self.assertEqual(got[t], want)

    def test_user_helper_replaces_library_name(self):
        source = "def sqrt(v: f32) -> f32:\n    return v + 1.0\n\ndef k(t: index, x: f32s) -> f32:\n    return sqrt(x[t])\n"
        got = run_f32(compile_both(source), [np.array([4.0], np.float32)])
        self.assertEqual(got[0], 5.0)


class Refused(unittest.TestCase):
    def assertRefused(self, source, message):
        with self.assertRaisesRegex(CompileError, message):
            compiler.compile_source(source)
        with self.assertRaisesRegex(rust_core.RustError, message):
            rust_core.compile_source(source)

    def test_rules(self):
        k = "\ndef k(t: index) -> i32:\n    return {}\n"
        self.assertRefused("def f(v: i32) -> i32:\n    return f(v)\n" + k.format("f(t)"), "calls itself")
        self.assertRefused("def f(v: i32) -> i32:\n    return v + t\n" + k.format("f(t)"), "unknown name t")
        self.assertRefused("def f(v: i32) -> i32:\n    return v\n" + k.format("f(t, t)"), "takes 1 positional")
        self.assertRefused("def f(v: i32) -> i32:\n    if v > 0:\n        return 1\n" + k.format("f(t)"), "every path")
        self.assertRefused("def f(v: i32) -> None:\n    pass\n" + k.format("f(t)"), "returns nothing")
        self.assertRefused("def f(v: i32) -> i32:\n    break\n    return v\n" + k.format("f(t)"), "inside a loop")
        self.assertRefused("def f(h: i32s) -> i32:\n    h[0] = 1\n    return 1\n"
                           "def k(t: index, a: i32s) -> i32:\n    return f(a)\n", "may not write arrays")
        self.assertRefused("def f(h: i32s) -> i32:\n    return 1\n" + k.format("f(t + 1)"), "must be an array name")
        self.assertRefused("def f(v) -> i32:\n    return v\n" + k.format("f(t)"), "must be annotated")
        self.assertRefused("def f(v: i32) -> i32:\n    return v\n", "exactly one kernel")
        self.assertRefused("def k(t: index) -> i32:\n    return 1\ndef k2(t: index) -> i32:\n    return 2\n", "exactly one kernel")

    def test_guarded_call_that_could_fault(self):
        source = """
def get(a: i32s, i: i32) -> i32:
    return a[i]

def k(t: index, a: i32s) -> i32:
    if t < len(a) and get(a, t) > 0:
        return 1
    return 0
"""
        self.assertRefused(source, "could fault")


class MathLibrary(unittest.TestCase):
    rng = np.random.default_rng(11)

    def check(self, name, x, want, max_ulp):
        program = unary(name)
        got = run_f32(program, [x])
        self.assertLessEqual(int(ulp_distance(got, want.astype(np.float32)).max()), max_ulp, name)
        return program, got

    def test_sqrt(self):
        x = np.concatenate([self.rng.random(5000, dtype=np.float32) * 1e3,
                            np.float32(10.0) ** self.rng.uniform(-44, 38, 5000).astype(np.float32),
                            np.array([0, 1, 2, 4, 1e-45, 3.4028235e38], np.float32)])
        self.check("sqrt", x, np.sqrt(x), 0)

    def test_sqrt_instruction_is_bit_exact_everywhere(self):
        # SQRT is opcode 45 (program format v4): correctly rounded, one quiet NaN, everywhere.
        from synbit import cpu_ref, progfile
        program = unary("sqrt")
        self.assertIn(45, [w & 255 for w in program.code])
        self.assertEqual(progfile.decode(progfile.encode(program)).code, program.code)
        self.assertEqual(progfile.to_words(program)[1], progfile.SQRT_VERSION)
        self.assertEqual(progfile.to_words(unary("ceil"))[1], progfile.VERSION)  # no SQRT: still v2
        raw = np.random.default_rng(3).integers(0, 2**32, 1 << 20, dtype=np.uint64).astype(np.uint32)
        special = np.array([0, 0x80000000, 1, 0x7FFFFF, 0x800000, 0x7F7FFFFF, 0x7F800000, 0xFF800000,
                            0x7FC00000, 0xFFC00001, 0xBF800000, 0x3F800000, 0x80000001], np.uint32)
        x = np.concatenate([special, raw, raw & 0x807FFFFF]).view(np.float32)
        with np.errstate(invalid="ignore"):
            root = np.sqrt(x)
        want = np.where(np.isnan(root), np.uint32(0x7FC00000), root.view(np.uint32))
        small = x[:4000]
        py = np.array(cpu_ref.run(program, len(small), arrays=[bits(small)]), np.uint32)
        self.assertTrue(np.array_equal(py, want[:4000]), "python reference")
        for backend in BACKENDS:
            got = run_f32(program, [x], backend).view(np.uint32)
            bad = np.flatnonzero(got != want)
            self.assertEqual(len(bad), 0, f"{backend}: {[hex(v) for v in x.view(np.uint32)[bad[:5]]]}")

    def test_exp(self):
        x = self.rng.uniform(-103, 88.7, 8000).astype(np.float32)
        self.check("exp", x, np.exp(x.astype(np.float64)), 2)

    def test_log(self):
        x = np.concatenate([np.float32(10.0) ** self.rng.uniform(-44, 38, 8000).astype(np.float32),
                            np.linspace(0.5, 2, 500, dtype=np.float32)])
        self.check("log", x, np.log(x.astype(np.float64)), 2)

    def test_sin_cos_absolute_error(self):
        x = self.rng.uniform(-8000, 8000, 8000).astype(np.float32)
        for name, reference in (("sin", np.sin), ("cos", np.cos)):
            got = run_f32(unary(name), [x])
            self.assertLess(np.abs(got - reference(x.astype(np.float64))).max(), 2e-7, name)

    def test_pow(self):
        source = "def k(t: index, x: f32s, y: f32s) -> f32:\n    return pow(x[t], y[t])\n"
        x = np.concatenate([self.rng.uniform(0.01, 50, 3000), -self.rng.uniform(0.5, 5, 40), [0, 0, 2, -2, -2, 1, np.nan]])
        y = np.concatenate([self.rng.uniform(-3, 3, 3000), np.round(self.rng.uniform(-4, 4, 40)), [2, -1, 0, 3, 0.5, np.nan, 1]])
        x, y = x.astype(np.float32), y.astype(np.float32)
        got = run_f32(compile_both(source), [x, y])
        with np.errstate(all="ignore"):
            want = np.power(x.astype(np.float64), y.astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        finite = np.isfinite(want) & (want != 0)
        self.assertLess(np.abs(got[finite] / want[finite] - 1).max(), 2e-6)

    def test_floor_and_abs(self):
        x = np.array([-2.5, -0.0, 0.3, 7.0, 1e9, -1e9, np.nan, np.inf, -0.5, -8388608.5], np.float32)
        got = run_f32(unary("floor"), [x])
        self.assertTrue(same_up_to_nan(got, np.floor(x)))
        self.assertTrue(same_up_to_nan(run_f32(unary("abs"), [x]), np.abs(x)))
        ints = np.array([-5, 0, 7, -2**31], np.int32)
        program = compile_both("def k(t: index, a: i32s) -> i32:\n    return abs(a[t])\n")
        np.testing.assert_array_equal(run_everywhere(program, 4, [bits(ints)]).view(np.int32), np.abs(ints))

    def test_ceil_is_exact_including_signed_zero(self):
        x = np.array([-2.5, -0.0, 0.0, 0.3, 7.0, 1e9, -1e9, np.nan, np.inf, -np.inf, -0.5, 8388608.5, -8388607.5], np.float32)
        self.assertTrue(same_up_to_nan(run_f32(unary("ceil"), [x]), np.ceil(x)))

    def test_tan_away_from_poles(self):
        x = self.rng.uniform(-8000, 8000, 8000).astype(np.float32)
        x64 = x.astype(np.float64)
        near_pole = np.abs(np.cos(x64)) < 0.01
        got = run_f32(unary("tan"), [x])[~near_pole]
        self.assertLess(np.abs(got / np.tan(x64[~near_pole]) - 1).max(), 1e-5)
        self.assertTrue(np.isnan(run_f32(unary("tan"), [np.array([9000, np.nan], np.float32)])).all())

    def test_special_values_follow_ieee(self):
        nan, inf = np.nan, np.inf
        cases = {"sqrt": ([-1, inf, nan, -0.0, 0], [nan, inf, nan, -0.0, 0]),
                 "log": ([-1, 0, inf, nan, 1], [nan, -inf, inf, nan, 0]),
                 "exp": ([100, -200, nan, 0, -inf], [inf, 0, nan, 1, 0]),
                 "sin": ([9000, nan, 0], [nan, nan, 0])}
        for name, (given, want) in cases.items():
            got = run_f32(unary(name), [np.array(given, np.float32)])
            self.assertTrue(same_up_to_nan(got, np.array(want, np.float32)), f"{name}: {got}")

    def test_every_backend_gives_the_same_bits(self):
        x = np.concatenate([self.rng.uniform(-8000, 8000, 300), self.rng.uniform(0.001, 1000, 300)]).astype(np.float32)
        for name in ("sqrt", "exp", "log", "sin", "cos", "tan", "ceil"):
            program = unary(name)
            reference = run_f32(program, [np.abs(x) if name in ("sqrt", "log") else np.clip(x, -80, 80) if name == "exp" else x])
            for backend in BACKENDS[1:]:
                got = run_f32(program, [np.abs(x) if name in ("sqrt", "log") else np.clip(x, -80, 80) if name == "exp" else x], backend)
                self.assertTrue(same_up_to_nan(got, reference), f"{name} on {backend}")


if __name__ == "__main__":
    unittest.main()
