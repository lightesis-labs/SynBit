import unittest

import numpy as np

from unittest import mock

from machine import BACKENDS
from synbit import tables
from synbit.selection import top_k


class TestTopKCard(unittest.TestCase):
    """Đường card (radix select) khớp từng bit với đường CPU, kể cả NaN và giá trị trùng."""

    def test_backends_match_numpy(self):
        rng = np.random.default_rng(7)
        with mock.patch.dict(tables.HOST_ROWS, dict.fromkeys(tables.HOST_ROWS, 0)):
            for backend in ("ref",) + tuple(name for name in BACKENDS if name != "vulkan"):
                for dtype in (np.uint32, np.int32, np.float32):
                    a = (rng.integers(0, 40, 2000) - 20).astype(dtype) if dtype != np.uint32 \
                        else rng.integers(0, 40, 2000).astype(dtype)
                    if dtype == np.float32:
                        a[::97] = np.nan
                        a[[5, 7, 8]] = [-0.0, np.inf, -np.inf]
                    for k in (1, 7, 100, 1999):
                        with self.subTest(backend=backend, dtype=dtype, k=k):
                            np.testing.assert_array_equal(top_k(a, k, backend=backend), top_k(a, k))

    def test_all_equal_and_invalid(self):
        with mock.patch.dict(tables.HOST_ROWS, dict.fromkeys(tables.HOST_ROWS, 0)):
            a = np.full(1000, 5, np.int32)
            np.testing.assert_array_equal(top_k(a, 3, backend="cpu"), [5, 5, 5])
            with self.assertRaises(ValueError):
                top_k(a, 1001, backend="cpu")


class TestTopK(unittest.TestCase):
    def test_matches_python_sorted(self):
        rng = np.random.default_rng(2026)
        for dtype in (np.int32, np.uint32, np.float32):
            values = rng.integers(0, 50, 600).astype(dtype)[::-2]
            if dtype != np.uint32:
                values -= 25
            before = values.copy()
            expected = sorted(values.tolist(), reverse=True)
            for k in (0, 1, 17, len(values) - 1, len(values)):
                with self.subTest(dtype=dtype, k=k):
                    result = top_k(values, k)
                    self.assertEqual(result.dtype, values.dtype)
                    np.testing.assert_array_equal(result, expected[:k])
            np.testing.assert_array_equal(values, before)

    def test_float_special_values(self):
        values = np.array([0.0, np.nan, -np.inf, 7.0, np.inf, np.nan])
        np.testing.assert_array_equal(top_k(values, 4), [np.nan, np.nan, np.inf, 7.0])
        np.testing.assert_array_equal(top_k(values, 1), [np.nan])

    def test_invalid_inputs(self):
        self.assertEqual(top_k([], 0).size, 0)
        for values, k in (([1], -1), ([1], 2), ([[1]], 1), (["1"], 1)):
            with self.subTest(values=values, k=k), self.assertRaises(ValueError):
                top_k(values, k)
        with self.assertRaises(TypeError):
            top_k([1], 1.5)
