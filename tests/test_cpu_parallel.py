"""The CPU backend on many cores must not change anything: same results, same
faults and same partial data as running the threads one after another."""
import ctypes
from dataclasses import asdict
import json
import os
import threading
import unittest
from unittest.mock import patch

import numpy as np

from synbit import cpu_ref, rust_core

# Long enough per thread that a run of a few thousand threads goes to the workers.
HEAVY = """
def f(i: index, a: i32s, b: i32s) -> i32:
    total = i32(0)
    k = i32(0)
    while k < 200:
        total += b[(i + k) % len(b)] + k
        k += 1
    a[i] += total
    return total
"""

GROUPED = """
def f(i: index, a: i32s) -> i32:
    tile: i32s = shared(256)
    j = i % 256
    k = i32(0)
    total = i32(i)
    while k < 100:
        total += k
        k += 1
    tile[j] = total
    barrier()
    a[i] = tile[255 - j]
    return tile[0]
"""

HISTOGRAM = """
def f(i: index, bins: i32s):
    k = i32(0)
    while k < 100:
        k += 1
    atomic_add(bins, i % len(bins), k)
"""

SPINS = """
def f(i: index, a: i32s, stuck: i32):
    k = i32(0)
    while k < 200 or i == stuck:
        k += 1
    a[i] = k
"""


def both(program, n, scalars, arrays):
    """(one worker, every core): each (error, out, arrays)."""
    results = []
    for threads in ("1", "8"):
        copies = [a.copy() for a in arrays]
        with patch.dict(os.environ, {"SYNBIT_CPU_THREADS": threads}):
            try:
                out, error = rust_core.run(program, n, scalars, copies, backend="cpu"), None
            except rust_core.RustError as e:
                out, error = None, str(e)
        results.append((error, out, copies))
    return results


def _run_without_copies(program, arrays, n):
    """Call the C entry as a foreign language does: `rust_core.run` copies
    arrays that share memory, the core has to refuse them itself."""
    lib = rust_core._load()
    text = json.dumps({"backend": "cpu", "program": asdict(program), "scalars": []}).encode()
    pointers = (ctypes.c_void_p * len(arrays))(*[a.ctypes.data for a in arrays])
    lengths = (ctypes.c_size_t * len(arrays))(*[a.size for a in arrays])
    out = np.zeros(n, np.uint32)
    rust_core._reply(lib, lib.synbit_run(text, pointers, lengths, len(arrays), out.ctypes.data, n))


class OverlappingBuffers(unittest.TestCase):
    def test_the_c_entry_refuses_shared_memory(self):
        p = rust_core.compile_source("def f(i: index, a: i32s, b: i32s):\n    a[i] = b[i] + 1")
        words = np.arange(16, dtype=np.uint32)
        for a, b in ((words, words), (words[:8], words[4:12])):
            with self.assertRaisesRegex(rust_core.RustError, "overlap"):
                _run_without_copies(p, [a, b], 8)
        _run_without_copies(p, [words[:8], words[8:]], 8)  # touching is not overlapping
        np.testing.assert_array_equal(words[:8], np.arange(9, 17, dtype=np.uint32))


class CpuWorkers(unittest.TestCase):
    def same(self, program, n, scalars, arrays):
        one, many = both(program, n, scalars, arrays)
        self.assertEqual(one[0], many[0])
        if one[0] is None:
            np.testing.assert_array_equal(one[1], many[1])
        for left, right in zip(one[2], many[2]):
            np.testing.assert_array_equal(left, right)
        return one

    def data(self, n, seed=1):
        return np.random.default_rng(seed).integers(0, 2 ** 32, n, dtype=np.uint32)

    def test_independent_threads(self):
        p = rust_core.compile_source(HEAVY)
        error, out, arrays = self.same(p, 30000, [], [self.data(30000), self.data(777, 2)])
        self.assertIsNone(error)
        # The Python interpreter is the independent reference.
        a, b = self.data(30000), self.data(777, 2)
        want = cpu_ref.run(p, 300, [], [a, b])
        np.testing.assert_array_equal(out[:300], want)
        np.testing.assert_array_equal(arrays[0][:300], a[:300])

    def test_groups_keep_their_shared_memory(self):
        p = rust_core.compile_source(GROUPED)
        n = 256 * 200 + 77
        a = np.zeros(n + 256, np.uint32)
        error, _, _ = self.same(p, 256 * 200, [], [a])
        self.assertIsNone(error)
        # A short last group reads shared slots no thread wrote.
        self.same(p, n, [], [a])

    def test_atomics_at_shared_indices_stay_ordered(self):
        p = rust_core.compile_source(HISTOGRAM)
        error, _, arrays = self.same(p, 50000, [], [np.zeros(7, np.uint32)])
        self.assertIsNone(error)
        np.testing.assert_array_equal(arrays[0], np.bincount(np.arange(50000) % 7) * 100)

    def test_out_of_bounds_leaves_the_same_partial_data(self):
        p = rust_core.compile_source(HEAVY)
        error, _, arrays = self.same(p, 30000, [], [self.data(20000), self.data(50)])
        self.assertIn("index out of bounds", error)
        self.assertEqual(len(arrays[0]), 20000)

    def test_loop_budget_in_the_middle(self):
        p = rust_core.compile_source(SPINS, budget=1000)
        a = np.zeros(30000, np.uint32)
        error, _, arrays = self.same(p, 30000, [25000], [a])
        self.assertIn("loop budget exhausted", error)
        self.assertEqual(int(arrays[0][24999]), 200)
        self.assertEqual(int(arrays[0][25000:].max()), 0)

    def test_concurrent_callers(self):
        p = rust_core.compile_source(HEAVY)
        b = self.data(100)
        want = rust_core.run(p, 20000, [], [np.zeros(20000, np.uint32), b.copy()], backend="cpu")
        got = [None] * 4

        def call(slot):
            got[slot] = rust_core.run(p, 20000, [], [np.zeros(20000, np.uint32), b.copy()], backend="cpu")

        callers = [threading.Thread(target=call, args=(slot,)) for slot in range(len(got))]
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join()
        for out in got:
            np.testing.assert_array_equal(out, want)

    def test_nothing_to_do(self):
        p = rust_core.compile_source(HEAVY)
        empty = np.zeros(0, np.uint32)
        out = rust_core.run(p, 0, [], [empty.copy(), empty.copy()], backend="cpu")
        self.assertEqual(out.size, 0)

    def test_bad_worker_limit_is_reported(self):
        p = rust_core.compile_source(HISTOGRAM)
        sliced = rust_core.compile_source("def f(i: index, a: i32s):\n    a[i] = 1")
        for text in ("0", "many", "-2"):
            with patch.dict(os.environ, {"SYNBIT_CPU_THREADS": text}):
                with self.assertRaisesRegex(rust_core.RustError, "SYNBIT_CPU_THREADS"):
                    rust_core.run(sliced, 4, [], [np.zeros(4, np.uint32)], backend="cpu")
                # Programs that never use workers do not read the setting.
                rust_core.run(p, 4, [], [np.zeros(4, np.uint32)], backend="cpu")


if __name__ == "__main__":
    unittest.main()
