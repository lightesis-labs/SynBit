from __future__ import annotations  # `index` and `i32s` in the kernel are not Python names

import os
import sys
import unittest

import numpy as np
from machine import needs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synbit.serve import BatchServer  # noqa: E402


def lookup(q: index, data: i32s, queries: i32s) -> i32:  # noqa: F821
    target = queries[q]
    lo = 0
    hi = len(data)
    while lo < hi:
        mid = (lo + hi) >> 1
        if data[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@needs("gpu")
class BatchServerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.table = np.sort(rng.integers(-10**6, 10**6, 50000, dtype=np.int32))
        self.server = BatchServer(lookup, self.table, max_batch=4096)

    def tearDown(self):
        self.server.close()

    def expected(self, values):
        return np.searchsorted(self.table, np.asarray(values, np.int32), side="left")

    def test_single_requests_match_numpy(self):
        values = np.random.default_rng(1).integers(-10**6, 10**6, 3000, dtype=np.int32)
        futures = self.server.submit_many(values)
        got = [f.result(timeout=30) for f in futures]
        self.assertEqual(got, self.expected(values).tolist())
        self.assertLess(self.server.stats["batches"], 3000)  # requests were grouped

    def test_whole_batch_and_edges(self):
        values = np.array([-2**31, -10**6 - 1, 0, 10**6, 2**31 - 1], np.int32)
        got = self.server.submit_array(values).result(timeout=30)
        self.assertEqual(got.tolist(), self.expected(values).tolist())

    def test_bad_batch_size_is_rejected(self):
        with self.assertRaises(ValueError):
            self.server.submit_array(np.zeros(0, np.int32))
        with self.assertRaises(ValueError):
            self.server.submit_array(np.zeros(5000, np.int32))

    def test_requests_over_max_batch_all_answered(self):
        values = np.arange(10000, dtype=np.int32) - 5000
        got = [f.result(timeout=30) for f in self.server.submit_many(values)]
        self.assertEqual(got, self.expected(values).tolist())
        self.assertLessEqual(self.server.stats["largest"], 4096)

    def test_cancelled_requests_do_not_stop_the_server(self):
        self.server.max_wait = 0.2      # the first batch is still waiting when we cancel
        for futures in ([self.server.submit(1)], self.server.submit_many([2, 3])):
            self.assertTrue(all(f.cancel() for f in futures))
        self.assertEqual(self.server.submit(4).result(timeout=30), self.expected([4])[0])
        batch = self.server.submit_array(np.array([5], np.int32))
        self.assertEqual(batch.result(timeout=30).tolist(), self.expected([5]).tolist())

    def test_close_answers_what_was_queued_and_refuses_the_rest(self):
        self.server.max_wait = 0.2
        single = self.server.submit(1)
        whole = self.server.submit_array(np.array([2], np.int32))   # held back behind the single
        self.server.close()
        self.assertEqual(single.result(timeout=30), self.expected([1])[0])
        self.assertEqual(whole.result(timeout=30).tolist(), self.expected([2]).tolist())
        for submit, value in ((self.server.submit, 1), (self.server.submit_many, [1]),
                              (self.server.submit_array, np.array([1], np.int32))):
            with self.assertRaises(RuntimeError):
                submit(value)


if __name__ == "__main__":
    unittest.main()
