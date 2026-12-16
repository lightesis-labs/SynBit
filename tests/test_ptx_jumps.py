"""The CUDA translation reshapes jumps (chained tests, loop back edges); results and
loop-budget faults must stay exactly those of the Python reference."""
import unittest

import numpy as np

from synbit import cpu_ref, rust_core

CHAINS = """
def chains(t: index, a: i32s, b: i32s, c: i32s) -> i32:
    s = 0
    k = 0
    while k < a[t] and s < b[t] and k < c[t]:
        k += 1
        if k == 3:
            continue
        if s > 40 and k > a[t] - 2 and b[t] > 5:
            break
        if (k & 1 == 0 and k > 2) or (s > 7 and s < 11 and k != 5):
            s += 3
        s += k
    if a[t] > 2 and b[t] > 2 and c[t] > 2 and s > 2:
        s = s * 2
    return s * 100 + k
"""
# thread t takes exactly n[t] backward jumps; `continue` adds jumps of its own
SPINS = """
def spins(t: index, n: i32s) -> i32:
    k = 0
    while k < n[t]:
        k += 1
    return k
"""
CONTINUES = """
def continues(t: index, n: i32s) -> i32:
    k = 0
    s = 0
    while k < n[t]:
        k += 1
        if k & 1:
            continue
        s += k
    return s
"""


def words(values):
    return np.asarray(values, np.int32).view(np.uint32).copy()


def has_gpu():
    try:
        rust_core.run(rust_core.compile_source(SPINS), 1, [], [words([1])], backend="gpu")
        return True
    except Exception:
        return False


@unittest.skipUnless(has_gpu(), "no CUDA card")
class PtxJumps(unittest.TestCase):
    def test_chained_conditions_match_the_reference(self):
        program = rust_core.compile_source(CHAINS)
        rng = np.random.default_rng(11)
        arrays = [words(rng.integers(0, 30, 3000)), words(rng.integers(0, 90, 3000)),
                  words(rng.integers(0, 30, 3000))]
        want = cpu_ref.run(program, 3000, [], [x.copy() for x in arrays])
        got = rust_core.run(program, 3000, [], arrays, backend="gpu")
        np.testing.assert_array_equal(got, want)

    def test_loop_budget_boundary(self):
        counts = words([0, 1, 7, 49])
        for source in (SPINS, CONTINUES):
            enough = rust_core.compile_source(source, budget=49)
            want = cpu_ref.run(enough, 4, [], [counts.copy()])
            np.testing.assert_array_equal(rust_core.run(enough, 4, [], [counts], backend="gpu"), want)
            short = rust_core.compile_source(source, budget=48)
            with self.assertRaisesRegex(Exception, "budget"):
                cpu_ref.run(short, 4, [], [counts.copy()])
            with self.assertRaisesRegex(Exception, "loop budget exhausted"):
                rust_core.run(short, 4, [], [counts], backend="gpu")


if __name__ == "__main__":
    unittest.main()
