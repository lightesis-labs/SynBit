"""Large GPU results reuse memory nobody refers to any more, and only that."""
import gc
import threading
import unittest

import numpy as np

from synbit import rust_core

ADD = """
def add(i: index, a: u32) -> u32:
    return u32(i) + a
"""
GATHER = """
def gather(i: index, at: i32s) -> i32:
    return at[at[i]]
"""
N = 1 << 20  # 4 MB of results


def has_gpu():
    try:
        rust_core.run(rust_core.compile_source(ADD), 1, [0], backend="gpu")
        return True
    except Exception:
        return False


@unittest.skipUnless(has_gpu(), "no CUDA card")
class ResultPool(unittest.TestCase):
    def setUp(self):
        gc.collect()
        self.program = rust_core.compile_source(ADD)

    def run_add(self, a, n=N, backend="gpu"):
        return rust_core.run(self.program, n, [a], backend=backend)

    def check(self, result, a, n=N):
        np.testing.assert_array_equal(result, np.arange(n, dtype=np.uint32) + np.uint32(a))

    def test_released_memory_is_used_again(self):
        first = self.run_add(1)
        address = first.ctypes.data
        del first
        second = self.run_add(2)
        self.assertEqual(second.ctypes.data, address)
        self.assertGreater(rust_core._results.reused, 0)
        self.check(second, 2)

    def test_the_pool_says_whether_memory_was_used_before(self):
        pool = rust_core._ResultMemory(16 << 20)
        first, used_before = pool.take(N)
        self.assertFalse(used_before)
        del first
        self.assertTrue(pool.take(N)[1])
        self.assertFalse(pool.take(1000)[1])  # too small to be pooled

    def test_held_results_and_views_stay_untouched(self):
        kept = self.run_add(10)
        part = self.run_add(20)[100:200]
        view = memoryview(self.run_add(30))
        others = [self.run_add(40 + k) for k in range(3)]
        self.check(kept, 10)
        np.testing.assert_array_equal(part, np.arange(100, 200, dtype=np.uint32) + 20)
        np.testing.assert_array_equal(np.asarray(view), np.arange(N, dtype=np.uint32) + 30)
        for k, other in enumerate(others):
            self.check(other, 40 + k)

    def test_a_fault_raises_and_later_results_are_right(self):
        gather = rust_core.compile_source(GATHER)
        bad = np.full(N, N, np.uint32)
        with self.assertRaisesRegex(rust_core.RustError, "index out of bounds"):
            rust_core.run(gather, N, arrays=[bad])
        self.check(self.run_add(5), 5)

    def test_idle_memory_is_capped(self):
        results = rust_core._results
        held = [self.run_add(k) for k in range(6)]
        sizes = [N // 2 + 3, N // 2 + 5]
        held += [self.run_add(1, n) for n in sizes]
        old, results.keep = results.keep, 3 * 4 * N
        try:
            del held
            gc.collect()
            self.assertLessEqual(results.idle_bytes(), 3 * 4 * N)
        finally:
            results.keep = old

    def test_small_and_cpu_results_are_not_pooled(self):
        before = rust_core._results.idle_bytes()
        small, cpu = self.run_add(1, 1000), self.run_add(1, N, backend="cpu")
        del small, cpu
        gc.collect()
        self.assertEqual(rust_core._results.idle_bytes(), before)

    def test_threads(self):
        wrong = []

        def work(k):
            try:
                for round_ in range(10):
                    a = k * 1000 + round_
                    result = self.run_add(a)
                    if result[0] != a or result[-1] != a + N - 1 or int(result[::4097].sum()) != int(
                            (np.arange(0, N, 4097, dtype=np.int64) + a).sum()):
                        wrong.append((k, round_))
            except Exception as error:  # a failure in a thread must fail the test
                wrong.append((k, error))

        threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(wrong, [])


if __name__ == "__main__":
    unittest.main()
