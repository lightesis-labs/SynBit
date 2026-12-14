import unittest
from unittest import mock

import numpy as np

from machine import needs
from synbit.cuda import Gpu
from synbit.embedding import EmbeddingIndex, reference_scores, top_k_reference

NOW, DECAY, WEIGHT = np.float32(100), np.float32(0.05), np.float32(0.5)


def make(n, dim, groups, seed=3, clustered=False):
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal((n, dim), dtype=np.float32)
    ts = rng.uniform(0, 100, n).astype(np.float32)
    grp = rng.integers(0, groups, n).astype(np.int32)
    if clustered:
        grp.sort()
    return vec, ts, grp


@needs("gpu")
class TestEmbeddingIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu()

    def check(self, n, dim, groups, nq, k, visible, clustered=False):
        vec, ts, grp = make(n, dim, groups, clustered=clustered)
        ok = np.zeros(groups, np.int32)
        ok[:visible] = 1
        queries = np.random.default_rng(9).standard_normal((nq, dim), dtype=np.float32)
        index = EmbeddingIndex(self.gpu, vec, ts, grp, group_count=groups)
        try:
            want = reference_scores(index.col, queries, ts, grp, ok, NOW, DECAY, WEIGHT)
            np.testing.assert_array_equal(index.scores(queries, ok, NOW, DECAY, WEIGHT), want)
            found = index.search(queries, ok, NOW, DECAY, WEIGHT, k)
        finally:
            index.close()
        for j, (ids, vals) in enumerate(found):
            ref_ids, ref_vals = top_k_reference(want[j], k)
            np.testing.assert_array_equal(ids, ref_ids)
            np.testing.assert_array_equal(vals, ref_vals)

    def test_matches_reference(self):
        for n in (1, 63, 64, 65, 1000):                    # n không chia hết cho nhóm 64
            for nq in (1, 3):
                with self.subTest(n=n, nq=nq):
                    self.check(n, 8, 5, nq, k=min(10, n), visible=3)

    def test_filter_and_clustered_groups(self):
        self.check(4000, 16, 40, 4, k=10, visible=2, clustered=True)

    def test_everything_blocked_returns_empty(self):
        self.check(500, 8, 4, 2, k=5, visible=0)

    def test_k_larger_than_visible_and_than_blocks(self):
        self.check(200, 8, 4, 1, k=50, visible=1)
        self.check(100, 8, 2, 1, k=150, visible=2)

    def test_many_ties_use_full_fallback(self):
        n = 64 * 300
        vec = np.zeros((n, 4), np.float32)
        index = EmbeddingIndex(self.gpu, vec, np.zeros(n, np.float32), np.zeros(n, np.int32))
        try:
            (ids, vals), = index.search(np.ones(4, np.float32), np.ones(1, np.int32), 0, 0, 0, 5)
        finally:
            index.close()
        np.testing.assert_array_equal(ids, np.arange(5))

    def test_narrow_filter_does_not_download_every_score(self):
        n = 64 * 300                       # nhiều hơn MAX_CANDIDATE_GROUPS nhóm
        vec, ts, _ = make(n, 8, 2)
        grp = np.zeros(n, np.int32)
        grp[:100] = 1                      # chỉ 2 khối có vector được xem, ít hơn k
        ok = np.array([0, 1], np.int32)
        query = np.ones((1, 8), np.float32)
        index = EmbeddingIndex(self.gpu, vec, ts, grp)
        try:
            with mock.patch.object(index, "_pick_all", side_effect=AssertionError("chép hết")):
                (ids, vals), = index.search(query, ok, NOW, DECAY, WEIGHT, 10)
            want = reference_scores(index.col, query, ts, grp, ok, NOW, DECAY, WEIGHT)
        finally:
            index.close()
        ref_ids, ref_vals = top_k_reference(want[0], 10)
        np.testing.assert_array_equal(ids, ref_ids)
        np.testing.assert_array_equal(vals, ref_vals)

    def test_invalid_input(self):
        vec, ts, grp = make(100, 8, 3)
        index = EmbeddingIndex(self.gpu, vec, ts, grp, max_queries=2, group_count=3)
        try:
            ok = np.ones(3, np.int32)
            with self.assertRaises(ValueError):
                index.search(np.zeros((3, 8), np.float32), ok, NOW, DECAY, WEIGHT, 1)
            with self.assertRaises(ValueError):
                index.search(np.zeros((1, 7), np.float32), ok, NOW, DECAY, WEIGHT, 1)
            with self.assertRaises(ValueError):
                index.search(np.zeros((1, 8), np.float32), np.ones(2, np.int32), NOW, DECAY, WEIGHT, 1)
            with self.assertRaises(ValueError):
                index.search(np.zeros((1, 8), np.float32), ok, NOW, DECAY, WEIGHT, 0)
        finally:
            index.close()


if __name__ == "__main__":
    unittest.main()
