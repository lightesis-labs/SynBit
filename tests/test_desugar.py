import unittest
from dataclasses import asdict

import numpy as np

from machine import BACKENDS
from synbit import rust_core
from synbit.compiler import CompileError, compile_source

SUM_RANGE = """def f(t: index, a: i32s, k: i32) -> i32:
    s = 0
    for j in range(t, t + k):
        if j >= len(a):
            break
        s += a[j]
    return s
"""
KERNELS = {
    "range_forms": ("def f(t: index) -> i32:\n    s = 0\n    for a in range(5):\n        s += a\n"
                    "    for b in range(2, 9, 3):\n        s = s * 2 + b\n    for c in range(10, 0, -4):\n        s += c\n    return s + t\n"),
    "continue_and_break": ("def f(t: index) -> i32:\n    s = 0\n    for j in range(20):\n        if j % 3 == 0:\n            continue\n"
                           "        if j > t % 15 + 3:\n            break\n        s += j\n    return s\n"),
    "nested": ("def f(t: index) -> i32:\n    s = 0\n    for i in range(t % 5 + 1):\n        for j in range(i):\n            s += i * j + 1\n    return s\n"),
    "stop_evaluated_once": ("def f(t: index) -> i32:\n    n = 4\n    c = 0\n    for j in range(n):\n        n = n + 1\n        c += 1\n    return c * 100 + n\n"),
    "loop_var_reassigned": ("def f(t: index) -> i32:\n    c = 0\n    for j in range(6):\n        j = j * 10\n        c += j\n    return c\n"),
    "min_max": ("def f(t: index, a: i32s) -> i32:\n    x = a[t]\n    y = min(x, 100)\n    z = max(y, -50) + min(max(x, 3), t)\n"
                "    return z - max(0, x - 500)\n"),
    "min_in_while_test": ("def f(t: index) -> i32:\n    n = 0\n    while n < min(t % 7 + 2, 6):\n        n += 1\n    return n\n"),
    "min_in_elif_and_index": ("def f(t: index, a: i32s) -> i32:\n    if t < 0:\n        return 0\n    elif a[min(t, len(a) - 1)] > max(t, 3):\n"
                              "        return 1\n    return 2\n"),
    "guarded_without_array": ("def f(t: index, k: i32) -> i32:\n    if k > 0 and min(t, k) > 2:\n        return 1\n    return 0\n"),
    "floats": ("def f(t: index, a: f32s) -> f32:\n    return min(a[t], 0.5) + max(a[t], 0.25)\n"),
}


def python_result(source, n, arrays, scalars, kind=int):
    scope = {"i32": int, "u32": int, "f32": float}
    exec("from __future__ import annotations\n" + source, scope)
    fn = next(v for v in scope.values() if callable(v) and getattr(v, "__name__", "") == "f")
    return [fn(t, *arrays, *scalars) for t in range(n)]


class Desugar(unittest.TestCase):
    def test_both_compilers_emit_identical_programs(self):
        for name, source in KERNELS.items():
            self.assertEqual(asdict(rust_core.compile_source(source)), asdict(compile_source(source)), name)

    def test_results_equal_plain_python_on_every_backend(self):
        data = np.random.default_rng(4).integers(-700, 900, 64, dtype=np.int32)
        floats = np.random.default_rng(5).random(64, dtype=np.float32)
        cases = {name: (64, [data], []) for name in KERNELS}
        cases["floats"] = (64, [floats], [])
        cases["range_forms"] = (64, [], [])
        for name in ("continue_and_break", "nested", "stop_evaluated_once", "loop_var_reassigned", "min_in_while_test"):
            cases[name] = (64, [], [])
        cases["guarded_without_array"] = (64, [], [3])
        for name, (n, arrays, scalars) in cases.items():
            program = rust_core.compile_source(KERNELS[name])
            py_arrays = [a.tolist() for a in arrays]
            want = python_result(KERNELS[name], n, py_arrays, scalars)
            for backend in BACKENDS:
                got = rust_core.run(program, n, scalars, [a.view(np.uint32).copy() for a in arrays], backend=backend)
                got = got.view(np.float32) if name == "floats" else got.view(np.int32)
                np.testing.assert_array_equal(got, np.array(want, got.dtype), err_msg=f"{name} {backend}")

    def test_range_with_array_data(self):
        a = np.arange(30, dtype=np.int32)
        program = rust_core.compile_source(SUM_RANGE)
        got = rust_core.run(program, 30, [4], [a.view(np.uint32).copy()], backend="cpu").view(np.int32)
        want = [sum(a[t:t + 4]) for t in range(30)]
        np.testing.assert_array_equal(got, want)

    def test_unsupported_forms_are_rejected_by_both_compilers(self):
        for source in (
            "def f(t: index) -> i32:\n    for x in [1, 2]:\n        pass\n    return 0\n",
            "def f(t: index) -> i32:\n    for x in range(3):\n        pass\n    else:\n        pass\n    return 0\n",
            "def f(t: index, k: i32) -> i32:\n    for x in range(0, 9, k):\n        pass\n    return 0\n",
            "def f(t: index) -> i32:\n    for x in range(0, 9, 0):\n        pass\n    return 0\n",
            "def f(t: index) -> i32:\n    for x in range(1, 2, 3, 4):\n        pass\n    return 0\n",
            "def f(t: index) -> i32:\n    for x, y in range(3):\n        pass\n    return 0\n",
            "def f(t: index) -> i32:\n    return min(t)\n",
            "def f(t: index) -> i32:\n    return max(t, 1, 2)\n",
            "def f(t: index, a: i32s) -> i32:\n    if t < len(a) and min(a[t], 1) > 0:\n        return 1\n    return 0\n",
        ):
            with self.assertRaises(rust_core.RustError, msg=source):
                rust_core.compile_source(source)
            with self.assertRaises(CompileError, msg=source):
                compile_source(source)

    def test_loop_budget_still_applies_to_desugared_loops(self):
        program = rust_core.compile_source("def f(t: index) -> i32:\n    s = 0\n    for j in range(1000):\n        s += 1\n    return s\n", budget=10)
        with self.assertRaisesRegex(rust_core.RustError, "budget"):
            rust_core.run(program, 1, backend="cpu")


if __name__ == "__main__":
    unittest.main()
