"""Python habits that AI-written kernels rely on: mixed-type shift counts, `x: u32 = v`, `a if c else b`,
`~x`, a thread number passed on to a helper, and clear refusals. Both compilers give the same program
and every backend the same answers."""
import unittest

import numpy as np

from synbit import compiler, rust_core
from synbit.checker import check_source
from synbit.compiler import CompileError

BACKENDS = ("cpu", "gpu", "vulkan")
N = 257
MASK = (1 << 32) - 1
A = np.random.default_rng(5).integers(0, 1 << 32, N, dtype=np.uint32)
A[:4] = [0, 1, MASK, 1 << 31]


def signed(v):
    return v - (1 << 32) if v >> 31 else v


def compile_both(source):
    program = rust_core.compile_source(source)
    assert program == compiler.compile_source(source), "the two compilers disagree"
    return program


class Habits(unittest.TestCase):
    def check(self, source, expected):
        """Run `source` over A on every backend and compare with `expected(t, x)` computed in Python."""
        program = compile_both(source)
        want = np.array([expected(t, int(x)) & MASK for t, x in enumerate(A)], np.uint32)
        for backend in BACKENDS:
            got = rust_core.run(program, N, arrays=[A], backend=backend)
            np.testing.assert_array_equal(got.view(np.uint32), want, backend)

    def test_shift_count_of_another_integer_type(self):
        self.check("""
def k(t: index, a: u32s) -> u32:
    r = u32(0)
    for i in range(8):
        r = r ^ (a[t] >> (4 * i)) ^ (a[t] << (31 - i)) ^ (1 << i)
    r ^= a[t] >> t
    r <<= t % 3
    return r
""", lambda t, x: self._shifted(t, x))
        self.check("""
def k(t: index, a: u32s) -> i32:
    v = i32(a[t])
    s = u32(t)
    return (v >> s) + (v << s) + (1 << s)
""", lambda t, x: (signed(x) >> (t & 31)) + (x << (t & 31)) + (1 << (t & 31)))

    @staticmethod
    def _shifted(t, x):
        r = 0
        for i in range(8):
            r ^= (x >> (4 * i)) ^ (x << (31 - i)) ^ (1 << i)
        r = (r ^ (x >> (t & 31))) & MASK
        return r << (t % 3)

    def test_annotated_variables(self):
        source = """
def twice(v: u32) -> u32:
    w: u32 = 2
    return v * w

def k(t: index, a: u32s) -> u32:
    total: u32 = 0
    top: u32 = 0xFFFFFFFF
    x: f32 = 3
    n: i32 = -1
    total = total + twice(a[t]) + u32(x) + u32(n)
    return total ^ top
"""
        self.check(source, lambda t, x: (2 * x + 3 - 1) ^ MASK)

    def test_conditional_expression(self):
        self.check("""
def k(t: index, a: u32s) -> u32:
    x = a[t]
    y = x ^ (0xEDB88320 if x & 1 else 0)
    z = 7 if t % 2 == 0 else x
    w = x if t % 3 == 0 else 5
    sign = -1 if t % 5 == 0 else (1 if t % 5 == 1 else 0)
    ahead = a[t + 1] if t + 1 < len(a) else 0
    return y + z + w + ahead + u32(sign)
""", lambda t, x: ((x ^ (0xEDB88320 if x & 1 else 0)) + (7 if t % 2 == 0 else x) + (x if t % 3 == 0 else 5)
                   + (int(A[t + 1]) if t + 1 < N else 0) + (-1 if t % 5 == 0 else (1 if t % 5 == 1 else 0))))
        self.check("""
def k(t: index, a: u32s) -> i32:
    half = 0.5 if t % 2 == 0 else 2
    count = 0
    while count < (3 if t % 2 else 6):
        count += 1
    return i32(half * 4.0) + max(count, 1 if t < 4 else 2)
""", lambda t, x: (2 if t % 2 == 0 else 8) + max(3 if t % 2 else 6, 1 if t < 4 else 2))

    def test_invert(self):
        self.check("""
def k(t: index, a: u32s) -> u32:
    low = a[t] & (~a[t] + 1)
    return low + u32(~t)
""", lambda t, x: (x & -x) + (~t & MASK))

    def test_thread_number_passed_to_a_helper(self):
        source = """
def pick(t: index, a: u32s) -> u32:
    return a[t] + u32(t)

def k(t: index, a: u32s) -> u32:
    return pick(t, a)
"""
        self.check(source, lambda t, x: x + t)
        self.assertTrue(check_source(source).ok)
        self.assertEqual(check_source(source).issues, [])

    def test_assigning_several_names_in_one_line(self):
        self.check("""
def k(t: index, a: u32s) -> u32:
    x = a[t]
    y: u32 = u32(t + 1)
    while y != 0:
        x, y = y, x % y
    return x
""", lambda t, x: self._gcd(x, t + 1))
        self.check("""
def k(t: index, a: u32s) -> u32:
    lo, hi = u32(0), u32(1)
    first, second, third = a[t], a[t] ^ 7, u32(t)
    for i in range(10):
        lo, hi = hi, lo + hi
        first, second, third = second, third, first
    return lo + first * 3 + second * 5 + third * 7
""", lambda t, x: self._rotated(t, x))
        self.check("""
def k(t: index, a: u32s) -> u32:
    total: u32 = 0
    count: u32 = 0
    total, count = 5, 6
    return total + count + a[t]
""", lambda t, x: 11 + x)

    @staticmethod
    def _gcd(x, y):
        while y:
            x, y = y, x % y
        return x

    @staticmethod
    def _rotated(t, x):
        lo, hi, first, second, third = 0, 1, x, x ^ 7, t
        for _ in range(10):
            lo, hi = hi, (lo + hi) & MASK
            first, second, third = second, third, first
        return (lo + first * 3 + second * 5 + third * 7) & MASK

    def test_swapping_array_elements_is_the_same_as_writing_it_out(self):
        by_hand = rust_core.compile_source("""
def k(t: index, a: u32s, b: u32s) -> u32:
    spare = a[t]
    a[t] = b[t]
    b[t] = spare
    return 0
""")
        swapped = compile_both("""
def k(t: index, a: u32s, b: u32s) -> u32:
    a[t], b[t] = b[t], a[t]
    return 0
""")
        self.assertEqual(swapped, by_hand)

    def refused(self, body, message):
        source = "def k(t: index, a: u32s, x: f32s) -> u32:\n" + body
        for compile_ in (compiler.compile_source, rust_core.compile_source):
            with self.assertRaisesRegex((CompileError, rust_core.RustError), message):
                compile_(source)

    def test_refusals_say_what_to_do(self):
        self.refused("    y = 0\n    return y ^ a[t]\n", r"start it with `x: u32 = 0`")
        self.refused("    y: u32 = t\n    return y\n", "annotated u32 but the value is i32")
        self.refused("    y: u32\n    return 0\n", "needs a name and a value")
        self.refused("    y: u32s = 0\n    return 0\n", "can only be annotated i32, u32 or f32")
        self.refused("    y = 0\n    y: u32 = 1\n    return 0\n", "y changes type")
        self.refused("    y = a[t] if t else x[t]\n    return 0\n", "type mismatch u32 / f32")
        self.refused("    return a[t] >> x[t]\n", "type mismatch u32 / f32")
        self.refused("    return u32(x[t] >> 1.0)\n", "operator RShift not supported for f32")
        self.refused("    y = [0] * 9\n    return 0\n", "no lists or arrays of its own")
        self.refused("    y = [i for i in range(3)]\n    return 0\n", "no lists or arrays of its own")
        self.refused("    return max(a[t + 1], 0) if t < 3 else 0\n", "inside a conditional expression")
        self.refused("    p, q = a[t]\n    return p\n", "as many values")
        self.refused("    p, q = 1, 2, 3\n    return p\n", "as many values")
        self.refused("    p, *q = 1, 2, 3\n    return 0\n", "as many values")


if __name__ == "__main__":
    unittest.main()
