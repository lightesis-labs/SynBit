"""ColumnCache: answers equal the streamed ones, the budget holds, a changed file is read again."""
import os
import tempfile
import threading
import unittest

import numpy as np

from machine import CARDS
from synbit import columns, streaming
from synbit.blocks import BlockError, Flow
from synbit.column_cache import ColumnCache

ROWS = 10_007


class ColumnCacheCases:
    """Every test below, run once for each card on this machine (see the end of the file)."""
    backend = None
    rng = np.random.default_rng(2026)
    ints = rng.integers(-1000, 1000, ROWS).astype(np.int32)
    floats = rng.normal(size=ROWS).astype(np.float32)
    flow = Flow("i32").filter("x > -500").map("x * 3")

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.path = self.write("a.sbcl", {"x": self.ints, "f": self.floats})

    def write(self, name, content):
        path = os.path.join(self.folder, name)
        columns.write(path, content)
        return path

    def cache(self, rows=ROWS, count=1):
        return ColumnCache(rows * 4 * count, self.backend)

    def test_answers_equal_the_streamed_ones_for_every_call(self):
        ref, cache = columns.ColumnRef(self.path, "x"), self.cache()
        for op in ("add", "min", "max"):
            self.assertEqual(streaming.reduce(self.flow, ref, op, backend=self.backend, cache=cache),
                             streaming.reduce(self.flow, ref, op, rows=1500, backend=self.backend), op)
        self.assertEqual(streaming.count(self.flow, ref, backend=self.backend, cache=cache),
                         streaming.count(self.flow, ref, rows=1500, backend=self.backend))
        np.testing.assert_array_equal(streaming.collect(self.flow, ref, backend=self.backend, cache=cache),
                                      streaming.collect(self.flow, ref, rows=1500, backend=self.backend))
        self.assertEqual((cache.misses, len(cache)), (1, 1))
        self.assertEqual(cache.hits, 4)

    def test_float_add_is_streamed_so_its_bits_do_not_change(self):
        ref, cache = columns.ColumnRef(self.path, "f"), self.cache()
        flow = Flow("f32").map("x * x")
        cached = streaming.reduce(flow, ref, rows=1500, backend=self.backend, cache=cache)
        plain = streaming.reduce(flow, ref, rows=1500, backend=self.backend)
        self.assertEqual(np.float32(cached).view(np.uint32), np.float32(plain).view(np.uint32))
        self.assertEqual(len(cache), 0)
        self.assertEqual(streaming.reduce(flow, ref, "max", backend=self.backend, cache=cache),
                         streaming.reduce(flow, ref, "max", rows=1500, backend=self.backend))
        self.assertEqual(len(cache), 1)

    def test_npy_path_is_cached_too(self):
        path = os.path.join(self.folder, "v.npy")
        np.save(path, self.ints)
        cache = self.cache()
        for _ in range(2):
            self.assertEqual(streaming.count(self.flow, path, backend=self.backend, cache=cache),
                             self.flow.count(self.ints, "cpu"))
        self.assertEqual((cache.misses, cache.hits), (1, 1))

    def test_budget_holds_and_least_recently_used_leaves_first(self):
        other = self.write("b.sbcl", {"x": self.ints})
        third = self.write("c.sbcl", {"x": self.ints})
        cache = self.cache(count=2)
        refs = [columns.ColumnRef(path, "x") for path in (self.path, other, third)]
        for ref in refs[:2]:
            streaming.count(self.flow, ref, backend=self.backend, cache=cache)
        streaming.count(self.flow, refs[0], backend=self.backend, cache=cache)   # a is now the newest
        streaming.count(self.flow, refs[2], backend=self.backend, cache=cache)   # b leaves
        self.assertLessEqual(cache.used_bytes, cache.max_bytes)
        self.assertEqual(len(cache), 2)
        hits = cache.hits
        streaming.count(self.flow, refs[0], backend=self.backend, cache=cache)
        self.assertEqual(cache.hits, hits + 1)
        streaming.count(self.flow, refs[1], backend=self.backend, cache=cache)
        self.assertEqual(cache.hits, hits + 1)

    def test_column_over_the_budget_is_streamed_with_the_same_result(self):
        ref, cache = columns.ColumnRef(self.path, "x"), ColumnCache(ROWS * 4 - 1, self.backend)
        self.assertEqual(streaming.reduce(self.flow, ref, backend=self.backend, cache=cache),
                         streaming.reduce(self.flow, ref, rows=1500, backend=self.backend))
        self.assertEqual(len(cache), 0)

    def test_zero_budget_caches_nothing(self):
        ref, cache = columns.ColumnRef(self.path, "x"), ColumnCache(0, self.backend)
        self.assertEqual(streaming.count(self.flow, ref, backend=self.backend, cache=cache),
                         self.flow.count(self.ints, "cpu"))
        self.assertEqual(len(cache), 0)

    def test_a_rewritten_file_is_read_again(self):
        ref, cache = columns.ColumnRef(self.path, "x"), self.cache(count=2)
        before = streaming.reduce(self.flow, ref, backend=self.backend, cache=cache)
        changed = (self.ints + 7).astype(np.int32)
        columns.write(self.path, {"x": changed})
        os.utime(self.path, ns=(0, os.stat(self.path).st_mtime_ns + 1_000_000))
        after = streaming.reduce(self.flow, ref, backend=self.backend, cache=cache)
        self.assertEqual(after, self.flow.reduce(changed, "add", "cpu"))
        self.assertNotEqual(before, after)
        self.assertEqual(len(cache), 1)       # the old version left

    def test_a_column_in_use_is_not_evicted(self):
        other = self.write("b.sbcl", {"x": self.ints})
        cache = self.cache()
        first, second = columns.ColumnRef(self.path, "x"), columns.ColumnRef(other, "x")
        data = streaming._open(first)
        with cache.hold(first, data) as held:
            self.assertIsNotNone(held)
            # no room for the second while the first is leased: it streams, the first stays valid
            self.assertEqual(streaming.count(self.flow, second, backend=self.backend, cache=cache),
                             self.flow.count(self.ints, "cpu"))
            self.assertEqual(len(cache), 1)
            np.testing.assert_array_equal(held.get(), self.ints)

    def test_threads_share_one_upload(self):
        ref, cache = columns.ColumnRef(self.path, "x"), self.cache()
        expected = self.flow.count(self.ints, "cpu")
        results, errors = [], []

        def ask():
            try:
                results.append(streaming.count(self.flow, ref, backend=self.backend, cache=cache))
            except Exception as error:  # reported below, not swallowed
                errors.append(error)

        threads = [threading.Thread(target=ask) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(results, [expected] * 6)
        self.assertEqual(cache.misses, 1)

    def test_empty_column_and_bad_arguments(self):
        empty = self.write("e.sbcl", {"x": np.empty(0, np.int32)})
        cache = self.cache()
        self.assertEqual(streaming.count(self.flow, columns.ColumnRef(empty, "x"), backend=self.backend,
                                         cache=cache), 0)
        self.assertEqual(len(cache), 0)
        for bad in (-1, 1.5, None):
            with self.assertRaises(BlockError):
                ColumnCache(bad, self.backend)
        with self.assertRaises(BlockError):
            ColumnCache(10, "cpu")
        other = "vulkan" if self.backend == "gpu" else "gpu"
        with self.assertRaises(BlockError):
            streaming.count(self.flow, columns.ColumnRef(self.path, "x"), backend=other, cache=cache)

    def test_clear_drops_unused_columns(self):
        cache = self.cache()
        streaming.count(self.flow, columns.ColumnRef(self.path, "x"), backend=self.backend, cache=cache)
        cache.clear()
        self.assertEqual((len(cache), cache.used_bytes), (0, 0))


for _card in CARDS:   # one test class per card: CUDA and Vulkan must both pass
    _name = f"ColumnCache{_card.title()}Test"
    globals()[_name] = type(_name, (ColumnCacheCases, unittest.TestCase), {"backend": _card})


if __name__ == "__main__":
    unittest.main()
