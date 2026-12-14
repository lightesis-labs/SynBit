import itertools
import unittest
from unittest import mock

import numpy as np

import synbit.array as sa
import synbit.ndarray as nd
from tests.test_array import backends

RNG = np.random.default_rng(7)


def ordered_matmul(a, b):
    """Reference with the same summation order as the kernel: index 0, 1, 2 ... one at a time."""
    acc = a[..., :, 0, None] * b[..., None, 0, :]
    for i in range(1, a.shape[-1]):
        acc = acc + a[..., :, i, None] * b[..., None, i, :]
    return acc


class OnEveryBackend(unittest.TestCase):
    def run_all(self, check):
        for name in backends():
            with self.subTest(backend=name):
                sa.use(name)        # closes the previous default; the new one stays open for later tests
                check()


class Shapes(OnEveryBackend):
    def test_reshape_transpose_and_views_match_numpy(self):
        def check():
            x = RNG.integers(-50, 50, (2, 3, 4)).astype(np.int32)
            a = nd.array(x)
            self.assertEqual(a.shape, (2, 3, 4))
            for axes in itertools.permutations(range(3)):
                np.testing.assert_array_equal(np.asarray(a.transpose(axes)), x.transpose(axes))
            np.testing.assert_array_equal(np.asarray(a.reshape(6, -1)), x.reshape(6, -1))
            np.testing.assert_array_equal(np.asarray(a.T), x.T)
            np.testing.assert_array_equal(np.asarray(a.swapaxes(0, 2)), x.swapaxes(0, 2))
            np.testing.assert_array_equal(np.asarray(a.expand_dims(1)), np.expand_dims(x, 1))
            np.testing.assert_array_equal(np.asarray(a.expand_dims(1).squeeze(1)), x)
            np.testing.assert_array_equal(np.asarray(nd.moveaxis(a, 0, -1)), np.moveaxis(x, 0, -1))
        self.run_all(check)

    def test_indexing(self):
        def check():
            x = np.arange(60, dtype=np.int32).reshape(3, 4, 5)
            a = nd.array(x)
            for key in [0, -1, (1, 2), (1, 2, 3), (slice(None), 1), (slice(None, None, -1),), (Ellipsis, 2),
                        (slice(1, 3), slice(None, None, 2), slice(4, 0, -2)), (None, 0), (0, None, slice(1, 3)),
                        (slice(2, 2),), (Ellipsis,)]:
                got, want = a[key], x[key]
                np.testing.assert_array_equal(np.asarray(got), want, err_msg=str(key))
        self.run_all(check)

    def test_broadcast_to(self):
        def check():
            a = nd.array(np.array([[1], [2], [3]], np.float32))
            np.testing.assert_array_equal(np.asarray(a.broadcast_to((2, 3, 4))),
                                          np.broadcast_to(np.array([[1], [2], [3]], np.float32), (2, 3, 4)))
        self.run_all(check)

    def test_errors(self):
        a = nd.zeros((2, 3))
        for bad in [lambda: a.reshape(4, 2), lambda: a.reshape(-1, -1), lambda: a.reshape(-1, 4),
                    lambda: a.transpose(0, 0), lambda: a.transpose(0, 5), lambda: a[5], lambda: a[0, 0, 0],
                    lambda: a[1.5], lambda: a.expand_dims(4), lambda: a.squeeze(0), lambda: a.broadcast_to((3,)),
                    lambda: a.broadcast_to((2, 4)), lambda: nd.zeros(()), lambda: nd.array(5),
                    lambda: nd.array([[1, 2], [3]]), lambda: nd.zeros((-1, 2)), lambda: nd.zeros(2 ** 31),
                    lambda: a.sum(axis=2), lambda: a.sum(axis=1.0), lambda: a + nd.zeros((4,))]:
            with self.assertRaises((ValueError, TypeError, IndexError, OverflowError)):
                bad()

    def test_immutable(self):
        with self.assertRaises(TypeError):
            nd.zeros((2, 2))[0, 0] = 1

    def test_empty_dimensions(self):
        def check():
            e = nd.array(np.zeros((0, 3), np.float32))
            self.assertEqual(e.T.shape, (3, 0))
            self.assertEqual(np.asarray(e + 1).shape, (0, 3))
            np.testing.assert_array_equal(np.asarray(e.sum(axis=0)), np.zeros(3, np.float32))
            self.assertEqual(np.asarray(e.sum(axis=1)).shape, (0,))
            self.assertEqual(float(e.sum()), 0.0)
            with self.assertRaises(ValueError):
                e.max(axis=0)
            np.testing.assert_array_equal(np.asarray(e.any(axis=0)), np.zeros(3, bool))
            np.testing.assert_array_equal(np.asarray(e.all(axis=0)), np.ones(3, bool))
            np.testing.assert_array_equal(np.asarray(nd.zeros((0, 3)) @ nd.zeros((3, 2))), np.zeros((0, 2), np.float32))
            np.testing.assert_array_equal(np.asarray(nd.zeros((2, 0)) @ nd.zeros((0, 3))), np.zeros((2, 3), np.float32))
        self.run_all(check)


class ElementWise(OnEveryBackend):
    def test_broadcast_arithmetic_comparison_and_scalars(self):
        def check():
            x = RNG.integers(-9, 9, (4, 1, 3)).astype(np.int32)
            y = RNG.integers(-9, 9, (5, 1)).astype(np.int32)
            a, b = nd.array(x), nd.array(y)
            for fn in (lambda p, q: p + q, lambda p, q: p - q, lambda p, q: p * q, lambda p, q: p < q,
                       lambda p, q: p == q, lambda p, q: p >= q, lambda p, q: p & q, lambda p, q: p ^ q):
                np.testing.assert_array_equal(np.asarray(fn(a, b)), fn(x, y))
            np.testing.assert_array_equal(np.asarray(3 - a), 3 - x)
            np.testing.assert_array_equal(np.asarray(a * 2 + 1), x * 2 + 1)
            np.testing.assert_array_equal(np.asarray(-a), -x)
            np.testing.assert_array_equal(np.asarray(abs(a)), abs(x))
            np.testing.assert_array_equal(np.asarray(a + y), x + y)               # NumPy operand
            np.testing.assert_array_equal(np.asarray(y + a), y + x)               # NumPy on the left
            np.testing.assert_array_equal(np.asarray(a + [[1, 2, 3]]), x + np.array([[1, 2, 3]]))
        self.run_all(check)

    def test_float_rows_and_columns(self):
        def check():
            x = (RNG.standard_normal((6, 5)) * 10).astype(np.float32)
            row, col = x[:1], x[:, :1]
            a = nd.array(x)
            np.testing.assert_array_equal(np.asarray((a - nd.array(row)) / nd.array(col)), (x - row) / col)
        self.run_all(check)

    def test_where_minimum_maximum_clip(self):
        def check():
            x = RNG.integers(-9, 9, (3, 4)).astype(np.int32)
            a = nd.array(x)
            row = nd.array(np.array([1, 2, 3, 4], np.int32))
            np.testing.assert_array_equal(np.asarray(nd.where(a > 0, a, row)), np.where(x > 0, x, [1, 2, 3, 4]))
            np.testing.assert_array_equal(np.asarray(nd.where(a > 0, a, 0)), np.where(x > 0, x, 0))
            np.testing.assert_array_equal(np.asarray(nd.minimum(a, row)), np.minimum(x, [1, 2, 3, 4]))
            np.testing.assert_array_equal(np.asarray(nd.maximum(a, 0)), np.maximum(x, 0))
            np.testing.assert_array_equal(np.asarray(a.clip(-2, 2)), x.clip(-2, 2))
        self.run_all(check)

    def test_types_do_not_mix(self):
        with self.assertRaises(TypeError):
            nd.zeros((2, 2), "f32") + nd.zeros((2, 2), "i32")

    def test_lazy_chain_over_views_stays_correct(self):
        def check():
            x = RNG.integers(-9, 9, (7, 6)).astype(np.int32)
            a = nd.array(x)
            got = a.T[::2, 1:] * a[1:4].reshape(3, 6)[:, ::-1].T.reshape(3, 6) + a.T[::2, 1:][0, 0]
            want = x.T[::2, 1:] * x[1:4].reshape(3, 6)[:, ::-1].T.reshape(3, 6) + x.T[::2, 1:][0, 0]
            np.testing.assert_array_equal(np.asarray(got), want)
        self.run_all(check)


class Reductions(OnEveryBackend):
    def test_axis_reductions_match_numpy(self):
        def check():
            x = RNG.integers(-99, 99, (4, 5, 6)).astype(np.int32)
            a = nd.array(x)
            for axis in (None, 0, 1, 2, -1, -3):
                for keep in (False, True):
                    np.testing.assert_array_equal(np.asarray(a.sum(axis, keep)), x.sum(axis=axis, keepdims=keep, dtype=np.int32))
                    np.testing.assert_array_equal(np.asarray(a.min(axis, keep)), x.min(axis=axis, keepdims=keep))
                    np.testing.assert_array_equal(np.asarray(a.max(axis, keep)), x.max(axis=axis, keepdims=keep))
            m = nd.array(x > 0)
            for axis in (0, 1, 2):
                np.testing.assert_array_equal(np.asarray(m.any(axis)), (x > 0).any(axis=axis))
                np.testing.assert_array_equal(np.asarray(m.all(axis)), (x > 0).all(axis=axis))
                np.testing.assert_array_equal(np.asarray(m.sum(axis)), (x > 0).sum(axis=axis, dtype=np.int32))
        self.run_all(check)

    def test_one_dimensional_axis_and_wraparound(self):
        def check():
            a = nd.array(np.array([2**31 - 1, 1, 5], np.int32))
            self.assertEqual(a.sum(axis=0), np.int32(-2**31 + 5))
            self.assertEqual(np.asarray(a.sum(axis=0, keepdims=True)).tolist(), [-2**31 + 5])
            u = nd.array(np.array([[4294967295, 2], [1, 1]], np.uint32), "u32")
            np.testing.assert_array_equal(np.asarray(u.sum(axis=1)), np.array([1, 2], np.uint32))
        self.run_all(check)

    def test_float_sum_is_sequential_and_nan_propagates(self):
        def check():
            x = (RNG.standard_normal((9, 40)) * 1e3).astype(np.float32)
            acc = x[:, 0].copy()
            for i in range(1, 40):
                acc = acc + x[:, i]
            np.testing.assert_array_equal(np.asarray(nd.array(x).sum(axis=1)), acc)
            y = x.copy()
            y[3, 7] = np.nan
            y[5, 0] = np.nan
            for fn in ("min", "max"):
                np.testing.assert_array_equal(np.asarray(getattr(nd.array(y), fn)(axis=1)), getattr(y, fn)(axis=1))
            np.testing.assert_allclose(np.asarray(nd.array(x).mean(axis=0)), x.mean(axis=0), rtol=1e-5)
        self.run_all(check)

    def test_mean_needs_float_and_axis_errors(self):
        with self.assertRaises(TypeError):
            nd.array([[1, 2]]).mean()
        with self.assertRaises(ValueError):
            nd.zeros((2, 3)).min(axis=3)


class Matmul(OnEveryBackend):
    def test_float_matches_ordered_reference_and_close_to_numpy(self):
        def check():
            for m, k, n in [(1, 1, 1), (3, 4, 5), (17, 33, 9), (8, 1, 8)]:
                x = RNG.standard_normal((m, k)).astype(np.float32)
                y = RNG.standard_normal((k, n)).astype(np.float32)
                got = np.asarray(nd.array(x) @ nd.array(y))
                np.testing.assert_array_equal(got, ordered_matmul(x, y))
                np.testing.assert_allclose(got, x @ y, rtol=1e-4, atol=1e-4)
        self.run_all(check)

    def test_integer_wraps_like_numpy(self):
        def check():
            x = RNG.integers(-2**31, 2**31, (4, 6), dtype=np.int64).astype(np.int32)
            y = RNG.integers(-2**31, 2**31, (6, 3), dtype=np.int64).astype(np.int32)
            with np.errstate(over="ignore"):
                want = x @ y
            np.testing.assert_array_equal(np.asarray(nd.array(x) @ nd.array(y)), want)
            u = RNG.integers(0, 2**32, (3, 5), dtype=np.uint64).astype(np.uint32)
            v = RNG.integers(0, 2**32, (5, 2), dtype=np.uint64).astype(np.uint32)
            np.testing.assert_array_equal(np.asarray(nd.array(u, "u32") @ nd.array(v, "u32")),
                                          (u.astype(np.uint64) @ v.astype(np.uint64)).astype(np.uint32))
        self.run_all(check)

    def test_vectors_and_batches(self):
        def check():
            x = RNG.integers(-5, 5, (2, 3, 4, 5)).astype(np.int32)
            y = RNG.integers(-5, 5, (3, 5, 6)).astype(np.int32)       # batch axes broadcast: (2,3) vs (3,)
            np.testing.assert_array_equal(np.asarray(nd.array(x) @ nd.array(y)), x @ y)
            v, w = RNG.integers(-5, 5, 5).astype(np.int32), RNG.integers(-5, 5, 5).astype(np.int32)
            self.assertEqual(nd.array(v) @ nd.array(w), v @ w)
            np.testing.assert_array_equal(np.asarray(nd.array(x[0, 0]) @ nd.array(w)), x[0, 0] @ w)
            np.testing.assert_array_equal(np.asarray(nd.array(v) @ nd.array(y[0])), v @ y[0])
            np.testing.assert_array_equal(np.asarray(nd.array(x) @ nd.array(w)), x @ w)
            np.testing.assert_array_equal(np.asarray(nd.array(v) @ nd.array(y)), v @ y)
        self.run_all(check)

    def test_transposed_inputs_and_chains(self):
        def check():
            x = RNG.integers(-5, 5, (4, 6)).astype(np.int32)
            a = nd.array(x)
            np.testing.assert_array_equal(np.asarray(a @ a.T), x @ x.T)
            np.testing.assert_array_equal(np.asarray((a @ a.T) @ (a @ a.T) + 1), (x @ x.T) @ (x @ x.T) + 1)
        self.run_all(check)

    def test_dot_outer_diagonal_trace_eye(self):
        def check():
            x = RNG.integers(-5, 5, (2, 3, 4)).astype(np.int32)
            y = RNG.integers(-5, 5, (5, 4, 6)).astype(np.int32)
            np.testing.assert_array_equal(np.asarray(nd.dot(x, y)), np.dot(x, y))
            np.testing.assert_array_equal(np.asarray(nd.dot(x, y[0, :, 0])), np.dot(x, y[0, :, 0]))
            a, b = np.array([1, 2, 3], np.int32), np.array([4, 5], np.int32)
            np.testing.assert_array_equal(np.asarray(nd.outer(a, b)), np.outer(a, b))
            m = RNG.integers(-9, 9, (4, 6)).astype(np.int32)
            np.testing.assert_array_equal(np.asarray(nd.array(m).diagonal()), np.diagonal(m))
            self.assertEqual(nd.array(m).trace(), np.trace(m, dtype=np.int32))
            np.testing.assert_array_equal(np.asarray(nd.eye(3, 4, "i32")), np.eye(3, 4, dtype=np.int32))
        self.run_all(check)

    def test_tiled_kernel_is_bit_exact_and_unread_results_survive_eviction(self):
        """Device backends with checking off: 4x4 block kernel, results left on the card until read."""
        for name in [b for b in backends() if b != "cpu"]:
            # a 1 MiB card cache is too small for all the results below, so some are evicted before being read
            with self.subTest(backend=name), mock.patch.object(nd, "TILED_CELLS", 1), \
                    sa.Context(name, verify=False, resident_bytes=1 << 20) as ctx:
                for left, right in [((1, 1), (1, 1)), ((3, 5), (5, 7)), ((5, 1), (1, 9)), ((2, 3, 6, 4), (3, 4, 10))]:
                    for dtype in (np.float32, np.int32):
                        x = (RNG.standard_normal(left) * 100).astype(dtype)
                        y = (RNG.standard_normal(right) * 100).astype(dtype)
                        got = (nd.asarray(x, context=ctx) @ nd.asarray(y, context=ctx)).to_numpy()
                        np.testing.assert_array_equal(got, ordered_matmul(x, y), err_msg=f"{left} {right}")
                x = RNG.standard_normal((300, 300)).astype(np.float32)
                a = nd.asarray(x, context=ctx)
                kept = [(a @ a).eval(), (a + a).eval(), (a * a).eval(), (a - 1.0).eval(), (a @ a @ a).eval()]
                self.assertGreater(ctx.session.usage()["remote"], 0)
                square = ordered_matmul(x, x)
                for got, want in zip(kept, [square, x + x, x * x, x - np.float32(1), ordered_matmul(square, x)]):
                    np.testing.assert_array_equal(got.to_numpy(), want)

    def test_errors(self):
        for bad in [lambda: nd.zeros((2, 3)) @ nd.zeros((2, 3)),lambda: nd.zeros((2, 3)) @ nd.zeros((3, 2), "i32"),
                    lambda: nd.zeros((2, 3), "bool") @ nd.zeros((3, 2), "bool"),
                    lambda: nd.zeros((2, 2, 3)) @ nd.zeros((3, 3, 2))]:
            with self.assertRaises((ValueError, TypeError)):
                bad()


class Joining(OnEveryBackend):
    def test_concatenate_and_stack(self):
        def check():
            x = RNG.integers(-9, 9, (2, 3)).astype(np.int32)
            y = RNG.integers(-9, 9, (4, 3)).astype(np.int32)
            z = RNG.integers(-9, 9, (2, 5)).astype(np.int32)
            np.testing.assert_array_equal(np.asarray(nd.concatenate([x, y])), np.concatenate([x, y]))
            np.testing.assert_array_equal(np.asarray(nd.concatenate([x, z], axis=1)), np.concatenate([x, z], axis=1))
            np.testing.assert_array_equal(np.asarray(nd.stack([x, x + 1], axis=1)), np.stack([x, x + 1], axis=1))
            np.testing.assert_array_equal(np.asarray(nd.stack([x, x], axis=-1)), np.stack([x, x], axis=-1))
        self.run_all(check)

    def test_errors(self):
        with self.assertRaises(ValueError):
            nd.concatenate([nd.zeros((2, 3)), nd.zeros((2, 4))])
        with self.assertRaises(ValueError):
            nd.concatenate([])


class Large(unittest.TestCase):
    def test_a_larger_fused_chain_splits_into_kernels(self):
        sa.use("cpu")
        x = RNG.integers(-9, 9, (40, 50)).astype(np.int32)
        a, want = nd.array(x), x
        for _ in range(8):
            a, want = a.T.reshape(40, 50) + 1, want.T.reshape(40, 50) + 1
        np.testing.assert_array_equal(np.asarray(a), want)


class Edges(OnEveryBackend):
    def test_array_index_and_scalar_only_functions_are_refused_clearly(self):
        a = nd.zeros((2, 3))
        with self.assertRaises(IndexError):
            a[np.array([0, 1])]
        with self.assertRaises(IndexError):
            a[a > 0]
        with self.assertRaises(TypeError):
            nd.minimum(1, 2)

    def test_arrays_of_two_contexts_do_not_mix(self):
        other = nd.asarray([[1.0]], context=sa.Context())
        here = nd.asarray([[2.0]])
        for bad in (lambda: here @ other, lambda: here + other):
            with self.assertRaises(ValueError):
                bad()

    def test_dot_over_an_empty_axis_and_where_with_one_truth_value(self):
        def check():
            got = nd.dot(nd.zeros((2, 3, 0)), nd.zeros((4, 0, 5)))
            np.testing.assert_array_equal(np.asarray(got), np.zeros((2, 3, 4, 5), np.float32))
            self.assertEqual(nd.dot(nd.zeros((2, 0, 3)), nd.zeros((4, 3, 5))).shape, (2, 0, 4, 5))
            a = nd.array([1, 2])
            self.assertEqual(nd.where(True, a, 0).tolist(), [1, 2])
            self.assertEqual(nd.where(False, a, 0).tolist(), [0, 0])
        self.run_all(check)

    def test_plain_inputs_follow_the_context_of_the_arrays(self):
        other = sa.Context()
        a = nd.asarray([[1, 2]], context=other)
        self.assertEqual(nd.outer(a, [3, 4]).tolist(), [[3, 4], [6, 8]])
        self.assertEqual(nd.concatenate([a, [[3, 4]]]).tolist(), [[1, 2], [3, 4]])
        self.assertEqual(nd.stack([a, [[3, 4]]]).tolist(), [[[1, 2]], [[3, 4]]])
        self.assertEqual((a + nd.zeros_like(a)).tolist(), [[1, 2]])
        self.assertEqual((a + nd.ones_like(a)).tolist(), [[2, 3]])
        with self.assertRaises(ValueError):
            nd.asarray(a, context=sa.context())

    def test_long_loops_run_past_the_default_budget(self):
        def check():
            n = 3_000_000
            a = nd.arange(n).astype("i32")
            self.assertEqual(np.asarray(a.reshape(2, -1).sum(axis=1)).tolist(),
                             np.arange(n, dtype=np.int32).reshape(2, -1).sum(axis=1, dtype=np.int32).tolist())
            ones = nd.ones((1, n), "i32")
            self.assertEqual(np.asarray(ones @ ones.T).tolist(), [[n]])
        self.run_all(check)

    def test_nd_eval_and_multi_card_matmul(self):
        for name in backends():
            with self.subTest(backend=name), sa.Context(name, verify=False) as ctx:
                x = nd.asarray([[1.0, 2.0], [3.0, 4.0]], context=ctx)
                a = x + 1.0
                b = x * 2.0
                before = ctx.launches
                ra, rb = nd.eval(a, b)
                self.assertEqual(ctx.launches - before, 1)
                np.testing.assert_array_equal(np.asarray(ra), np.array([[2.0, 3.0], [4.0, 5.0]], np.float32))
                np.testing.assert_array_equal(np.asarray(rb), np.array([[2.0, 4.0], [6.0, 8.0]], np.float32))
            with self.subTest(backend=name, multi=True), \
                    sa.Context(name, verify=False) as single, \
                    sa.Context(name, verify=False, devices=[0, 0], min_part=100) as multi:
                a_np = (RNG.standard_normal((25, 16)) * 5).astype(np.float32)
                b_np = (RNG.standard_normal((16, 20)) * 5).astype(np.float32)
                sa_m = nd.asarray(a_np, context=single)
                sb_m = nd.asarray(b_np, context=single)
                ma_m = nd.asarray(a_np, context=multi)
                mb_m = nd.asarray(b_np, context=multi)
                np.testing.assert_array_equal(np.asarray(ma_m @ mb_m).view(np.uint32),
                                              np.asarray(sa_m @ sb_m).view(np.uint32))
                np.testing.assert_array_equal(np.asarray(ma_m.sum(axis=1)).view(np.uint32),
                                              np.asarray(sa_m.sum(axis=1)).view(np.uint32))


if __name__ == "__main__":
    unittest.main()
