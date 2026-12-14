import unittest
from unittest import mock

import numpy as np

from machine import BACKENDS
from synbit import tables
from synbit.blocks import put
from synbit.selection import top_k, top_k_indices, top_k_indices_rows


def _reference(values, k):
    """Độc lập với _sort_key: sắp xếp Python theo (NaN trước, giá trị giảm dần, vị trí tăng dần)."""
    items = [(0 if np.isnan(v) else 1, 0.0 if np.isnan(v) else -float(v), i) for i, v in enumerate(values.tolist())]
    return np.array([i for _, _, i in sorted(items)[:k]], dtype=np.int64)


class TestTopKIndices(unittest.TestCase):
    def test_host_matches_reference_and_top_k(self):
        rng = np.random.default_rng(11)
        for dtype in (np.uint32, np.int32, np.float32):
            a = rng.integers(0, 30, 500).astype(dtype)
            if dtype == np.float32:
                a = a - 15
                a[::37] = np.nan
                a[[3, 4, 5]] = [-0.0, 0.0, np.inf]
            for k in (0, 1, 9, 100, 499, 500):
                with self.subTest(dtype=dtype, k=k):
                    got = top_k_indices(a, k)
                    np.testing.assert_array_equal(got, _reference(a, k))
                    np.testing.assert_array_equal(a[got], top_k(a, k))

    def test_card_matches_host_with_ties(self):
        rng = np.random.default_rng(5)
        with mock.patch.dict(tables.HOST_ROWS, dict.fromkeys(tables.HOST_ROWS, 0)):
            for backend in ("ref",) + tuple(name for name in BACKENDS if name != "vulkan"):
                for dtype in (np.uint32, np.int32, np.float32):
                    a = rng.integers(0, 6, 3000).astype(dtype)   # nhiều giá trị trùng ngưỡng
                    if dtype == np.float32:
                        a[::101] = np.nan
                    for k in (1, 50, 2999):
                        with self.subTest(backend=backend, dtype=dtype, k=k):
                            np.testing.assert_array_equal(top_k_indices(a, k, backend=backend),
                                                          top_k_indices(a, k))

    def test_invalid_and_does_not_modify(self):
        a = np.arange(10, dtype=np.int32)
        before = a.copy()
        self.assertEqual(top_k_indices(a, 0).size, 0)
        self.assertEqual(top_k_indices(np.empty(0, np.int32), 0).size, 0)
        for values, k in ((a, -1), (a, 11), (a.reshape(2, 5), 1), (np.array(["a"]), 1)):
            with self.assertRaises(ValueError):
                top_k_indices(values, k)
        np.testing.assert_array_equal(a, before)
        np.testing.assert_array_equal(top_k_indices(a, 3), [9, 8, 7])


class TestTopKIndicesRows(unittest.TestCase):
    def test_rows_match_single_row_on_every_backend(self):
        rng = np.random.default_rng(3)
        with mock.patch.dict(tables.HOST_ROWS, dict.fromkeys(tables.HOST_ROWS, 0)):
            for backend in ("ref",) + tuple(name for name in BACKENDS if name != "vulkan"):
                for dtype in (np.uint32, np.int32, np.float32):
                    a = rng.integers(0, 8, (5, 1500)).astype(dtype)   # nhiều giá trị trùng ngưỡng
                    if dtype == np.float32:
                        a[:, ::89] = np.nan
                    for k in (1, 10, 1499):
                        with self.subTest(backend=backend, dtype=dtype, k=k):
                            got = top_k_indices_rows(a, k, backend=backend)
                            self.assertEqual(got.shape, (5, k))
                            np.testing.assert_array_equal(got, np.stack([top_k_indices(r, k) for r in a]))

    @unittest.skipIf("gpu" not in BACKENDS, "no NVIDIA card")
    def test_scores_already_on_the_card(self):
        a = np.random.default_rng(7).integers(0, 8, (4, 1500)).astype(np.float32)
        a[:, ::89] = np.nan
        expected = np.stack([top_k_indices(row, 10) for row in a])
        flat = put(a.reshape(-1), "gpu")
        for host_rows in (0, a.size):   # card path, then the small-input path
            with mock.patch.dict(tables.HOST_ROWS, dict.fromkeys(tables.HOST_ROWS, host_rows)):
                np.testing.assert_array_equal(top_k_indices_rows(flat, 10, rows=4), expected)
        np.testing.assert_array_equal(top_k_indices(put(a[0], "gpu"), 10), expected[0])
        for rows in (None, 0, 7):
            with self.assertRaises(ValueError):
                top_k_indices_rows(flat, 10, rows=rows)
        with self.assertRaises(ValueError):
            top_k_indices_rows(a, 10, rows=4)

    def test_edges(self):
        a = np.arange(20, dtype=np.int32).reshape(4, 5)
        self.assertEqual(top_k_indices_rows(a, 0).shape, (4, 0))
        self.assertEqual(top_k_indices_rows(np.empty((0, 5), np.int32), 2).shape, (0, 2))
        np.testing.assert_array_equal(top_k_indices_rows(a, 2), [[4, 3]] * 4)
        for values, k in ((a, 6), (a, -1), (a[0], 1), (np.array([["a"]]), 1)):
            with self.assertRaises(ValueError):
                top_k_indices_rows(values, k)


if __name__ == "__main__":
    unittest.main()
