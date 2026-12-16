"""Loops jumped over by matrix squaring must leave every value exactly as the plain loop does."""
import ast
import random
import textwrap
import unittest

import numpy as np

from synbit import compiler, cpu_ref, ispc_translate, rust_core
from synbit.desugar import prepare

THREADS = 64
MASK = 0xFFFFFFFF

# (name, body of a kernel with parameters x (start values) and m (i32), values to report)
CASES = {
    "fibonacci": ("""
        prev = u32(x[t])
        cur = u32(t)
        for k in range(m):
            step = prev + cur
            prev = cur
            cur = step
        """, ("prev", "cur", "step", "k")),
    "affine": ("""
        v = x[t]
        k = 0
        while k < m:
            v = v * 1664525 + 1013904223
            k += 1
        """, ("v", "k")),
    "uses_counter": ("""
        s = x[t]
        q = 0
        for k in range(t, m, 3):
            s += k * 7 - (t & 3)
            q = q + s
        """, ("s", "q", "k")),
    "down": ("""
        a = x[t]
        b = 1
        n = m
        while n >= t:
            a, b = b - a, a << 2
            n -= 5
        """, ("a", "b", "n")),
    "four_values": ("""
        a = x[t]
        b = 2
        c = 3
        d = 4
        k = 0
        while k <= m:
            a, b, c, d = b + c * 3, c - d, d + a, a * 5 + 1
            k = k + 2
        """, ("a", "b", "c", "d", "k")),
    "temporaries_only": ("""
        last = x[t]
        for k in range(m):
            last = k * ((t + 1) // 3) - t
        """, ("last", "k")),
}

# Not linear, or not the accepted shape: must compile to the plain loop.
PLAIN = {
    "square": "v = v * v + 1\n",
    "shift_right": "v = v >> 1\n",
    "branch": "if v & 1:\n    v = v + 1\n",
    "float_state": "w = w * 0.5 + 1.0\n",
    "memory": "v += x[k]\n",
    "divided_counter": "v = k // 3\n",
}


def source(body, value):
    return (f"def f(t: index, x: i32s, m: i32) -> i32:\n"
            f"{textwrap.indent(textwrap.dedent(body).strip(), '    ')}\n"
            f"    return i32({value})\n")


def in_python(body, value, x, m):
    """The same kernel run by Python itself, with i32 / u32 wrapping applied to the result."""
    def signed(v):
        return (v + 2 ** 31 & MASK) - 2 ** 31

    scope = {"u32": lambda v: v & MASK, "i32": signed}
    exec(source(body, value).replace(": index", "").replace(": i32s", "").replace(": i32", "")
         .replace(" -> i32", ""), scope)
    return [signed(scope["f"](t, x, m)) & MASK for t in range(len(x))]


def has_jump(kernel):
    """Whether the compiler added a jump over the loop of this kernel."""
    fn = prepare(ast.parse(kernel))
    plain = compiler._Compiler(fn).build(fn, 1 << 24, jump_linear_loops=False)
    return compiler.compile_source(kernel).code != plain.code


class LinearLoopTest(unittest.TestCase):
    def test_every_value_matches_python(self):
        rng = random.Random(2026)
        x = [rng.randrange(-2 ** 31, 2 ** 31) for _ in range(THREADS)]
        data = np.array(x, np.int64).astype(np.uint32)
        for name, (body, values) in CASES.items():
            for value in values:
                kernel = source(body, value)
                program = compiler.compile_source(kernel)
                self.assertEqual(program.code, rust_core.compile_source(kernel).code, name)
                # around the threshold, and long enough to square many times
                for m in (65, 97, 300, 1000, 4099):
                    with self.subTest(name=name, value=value, m=m):
                        out = cpu_ref.run(program, THREADS, (m,), [data.copy()])
                        self.assertEqual([int(v) for v in out], in_python(body, value, x, m))

    def test_jumped_kernels_keep_nested_control_flow(self):
        # unnested jumps would force the interpreter on ISPC and no optimization on CUDA
        for name, (body, values) in CASES.items():
            with self.subTest(name=name):
                kernel = source(body, values[0])
                self.assertTrue(has_jump(kernel))
                ispc_translate.tree(compiler.compile_source(kernel))

    def test_names_that_are_not_linear_keep_the_plain_loop(self):
        for name, body in PLAIN.items():
            with self.subTest(name=name):
                kernel = ("def f(t: index, x: i32s, m: i32) -> i32:\n    v = t\n    w = 1.0\n"
                          "    for k in range(m):\n" + textwrap.indent(body, " " * 8) + "    return v\n")
                program = compiler.compile_source(kernel)
                self.assertFalse(has_jump(kernel))
                self.assertEqual(program.code, rust_core.compile_source(kernel).code)

    def test_two_loops_keep_the_plain_loops(self):
        kernel = ("def f(t: index, m: i32) -> i32:\n    v = t\n    for k in range(m):\n        v += 1\n"
                  "    for k in range(m):\n        v += 1\n    return v\n")
        program = compiler.compile_source(kernel)
        self.assertEqual(sum(1 for pc, w in enumerate(program.code)
                             if w & 255 in (39, 40) and w >> 16 <= pc), 2)

    def test_loop_budget_still_faults(self):
        kernel = "def f(t: index, m: i32) -> i32:\n    v = t\n    for k in range(m):\n        v += k\n    return v\n"
        program = compiler.compile_source(kernel, budget=1000)
        out = cpu_ref.run(program, 4, (1000,), [])
        self.assertEqual([int(v) for v in out], [t + 999 * 1000 // 2 for t in range(4)])
        with self.assertRaisesRegex(Exception, "budget"):
            cpu_ref.run(program, 4, (1001,), [])

    def test_counter_at_the_end_of_its_range(self):
        # i += 3 would overflow past the bound: the guard must leave this to the plain loop
        kernel = ("def f(t: index, lo: i32, hi: i32) -> i32:\n    i = lo\n    v = 0\n    while i < hi:\n"
                  "        v += 1\n        i += 3\n    return v\n")
        program = compiler.compile_source(kernel, budget=5000)
        top = 2 ** 31 - 1
        with self.assertRaisesRegex(Exception, "budget"):
            cpu_ref.run(program, 1, (top - 601, top), [])
        out = cpu_ref.run(program, 1, (top - 902, top - 2), [])
        self.assertEqual(int(out[0]), 300)

    def test_all_backends_agree(self):
        x = np.arange(THREADS, dtype=np.uint32) * np.uint32(2654435761)
        for name, (body, values) in CASES.items():
            program = rust_core.compile_source(source(body, values[0]))
            expected = cpu_ref.run(program, THREADS, (777,), [x.copy()])
            for backend in ("cpu", "gpu", "vulkan"):
                with self.subTest(name=name, backend=backend):
                    try:
                        out = rust_core.run(program, THREADS, (777,), [x.copy()], backend=backend)
                    except rust_core.RustError as error:
                        if backend == "cpu":
                            raise
                        self.skipTest(f"{backend} unavailable: {error}")
                    np.testing.assert_array_equal(out, expected)


if __name__ == "__main__":
    unittest.main()
