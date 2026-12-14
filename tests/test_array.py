import pathlib
import subprocess
import sys
import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import synbit.array as sb
from synbit.array import Context, SynbitError

RNG = np.random.default_rng(2026)
EDGE_I32 = np.array([0, 1, -1, 2, -2, 7, -7, 2**31 - 1, -2**31, 12345, -54321], np.int32)
EDGE_F32 = np.array([0.0, -0.0, 1.5, -1.5, 3.25, 1e30, -1e30, 1e-30, np.inf, -np.inf, np.nan], np.float32)


def backends():
    """cpu always; a card only when it runs a small kernel."""
    found = ["cpu"]
    for name in ("gpu", "vulkan"):
        try:
            with Context(name) as ctx:
                ctx.asarray([1, 2, 3]).__add__(1).eval()
            found.append(name)
        except SynbitError:
            pass
    return found


def mixed(kind, n=257):
    edge = EDGE_I32 if kind == "i32" else EDGE_F32
    body = RNG.integers(-1000, 1000, n).astype(np.int32) if kind == "i32" else \
        (RNG.standard_normal(n) * 100).astype(np.float32)
    return np.concatenate([edge, body])


def same(testcase, got, want):
    got = np.asarray(got)
    testcase.assertEqual(got.dtype, want.dtype)
    np.testing.assert_array_equal(got, want)


class CpuOnly(unittest.TestCase):
    """Behaviour that does not depend on the backend."""

    def setUp(self):
        self.ctx = Context("cpu")

    def tearDown(self):
        self.ctx.close()

    def a(self, values, dtype=None):
        return self.ctx.asarray(values, dtype)

    # ---- creation and types ----
    def test_default_types_follow_the_values(self):
        self.assertEqual(self.a([1, 2]).dtype, np.int32)
        self.assertEqual(self.a([1.5]).dtype, np.float32)
        self.assertEqual(self.a([True]).dtype, np.bool_)
        self.assertEqual(self.a(np.array([3_000_000_000], np.int64)).dtype, np.uint32)
        self.assertEqual(self.a(np.array([1.5], np.float64)).dtype, np.float32)
        self.assertEqual(self.a([]).dtype, np.float32)               # NumPy: an empty list is float64
        self.assertEqual(self.a(np.array([], np.int64)).dtype, np.int32)

    def test_values_that_do_not_fit_are_refused(self):
        with self.assertRaises(OverflowError):
            self.a([2**40])
        with self.assertRaises(OverflowError):
            self.a([-1], "u32")
        with self.assertRaises(ValueError):
            self.a([float("nan")], "i32")
        with self.assertRaises(TypeError):
            self.a(["a"])
        with self.assertRaises(ValueError):
            self.a([[1, 2], [3, 4]])

    def test_arrays_are_values_not_views_of_the_caller(self):
        source = np.array([1, 2, 3], np.int32)
        x = self.a(source)
        source[0] = 99
        same(self, x, np.array([1, 2, 3], np.int32))
        with self.assertRaises(TypeError):
            x[0] = 5

    def test_arange_full_zeros_ones(self):
        same(self, self.ctx.arange(5), np.arange(5, dtype=np.int32))
        same(self, self.ctx.arange(2, 20, 5), np.arange(2, 20, 5, dtype=np.int32))
        same(self, self.ctx.arange(10, 0, -3), np.arange(10, 0, -3, dtype=np.int32))
        same(self, self.ctx.arange(3, dtype="u32"), np.arange(3, dtype=np.uint32))
        same(self, self.ctx.arange(0), np.arange(0, dtype=np.int32))
        same(self, self.ctx.full(3, 2.5), np.full(3, 2.5, np.float32))
        same(self, self.ctx.zeros(2), np.zeros(2, np.float32))
        same(self, self.ctx.ones(2, "bool"), np.ones(2, np.bool_))
        same(self, self.ctx.zeros(0, "i32"), np.zeros(0, np.int32))
        with self.assertRaises(TypeError):
            self.ctx.arange(0.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            self.ctx.arange(0, 5, 0)

    def test_empty_arrays(self):
        e = self.a([], "f32")
        same(self, e + 1.0, np.zeros(0, np.float32))
        same(self, e.sort(), np.zeros(0, np.float32))
        self.assertEqual(e.sum(), 0)
        self.assertFalse(e.any())
        self.assertTrue(e.all())
        with self.assertRaises(ValueError):
            e.max()
        with self.assertRaises(ValueError):
            e.argmin()
        same(self, e[e > 0], np.zeros(0, np.float32))
        same(self, sb.concatenate([e, self.a([1.0])]), np.array([1.0], np.float32))

    # ---- operators and typing rules ----
    def test_a_number_adopts_the_array_type_and_types_do_not_mix(self):
        x = self.a([1, 2, 3])
        same(self, x * 2 + 1, np.array([3, 5, 7], np.int32))
        same(self, 10 - x, np.array([9, 8, 7], np.int32))
        same(self, self.a([1.0, 2.0]) * 2, np.array([2.0, 4.0], np.float32))
        with self.assertRaises(TypeError):
            x + 0.5
        with self.assertRaises(TypeError):
            x + self.a([1.0, 2.0, 3.0])
        with self.assertRaises(TypeError):
            x / 2
        with self.assertRaises(TypeError):
            self.a([1.0]) // 2
        with self.assertRaises(TypeError):
            self.a([True]) + self.a([True])
        with self.assertRaises(OverflowError):
            x + 2**31
        with self.assertRaises(ValueError):
            x + self.a([1, 2])
        with self.assertRaises(ValueError):
            x + self.ctx.asarray([1, 2, 3], "i32")[:2]
        self.assertEqual((x + np.int32(1)).dtype, np.int32)

    def test_numpy_operands_defer_to_arrays(self):
        x = self.a([1.0, 2.0])
        for result in (np.float32(2) * x, np.array([1, 1], np.float32) + x, [1.0, 1.0] + x):
            self.assertIsInstance(result, sb.Array)
        same(self, np.array([1, 1], np.float32) + x, np.array([2.0, 3.0], np.float32))

    def test_bool_arrays(self):
        m = self.a([True, False, True])
        same(self, ~m, np.array([False, True, False]))
        same(self, m & self.a([True, True, False]), np.array([True, False, False]))
        same(self, m | self.a([False, False, False]), np.array([True, False, True]))
        same(self, m ^ self.a([True, True, False]), np.array([False, True, True]))
        same(self, m.astype("i32"), np.array([1, 0, 1], np.int32))
        same(self, m == True, np.array([True, False, True]))  # noqa: E712
        self.assertEqual(int(m.sum()), 2)
        with self.assertRaises(TypeError):
            -m
        with self.assertRaises(TypeError):
            m == 1

    def test_pow_is_repeated_multiplication(self):
        x = self.a([2, 3, -4])
        same(self, x ** 3, np.array([8, 27, -64], np.int32))
        same(self, x ** 0, np.ones(3, np.int32))
        with self.assertRaises(TypeError):
            x ** 9
        with self.assertRaises(TypeError):
            x ** 0.5

    def test_ambiguous_truth_and_item(self):
        with self.assertRaises(ValueError):
            bool(self.a([1, 2]))
        self.assertTrue(bool(self.a([1])))
        self.assertEqual(self.a([7]).item(), 7)
        with self.assertRaises(ValueError):
            self.a([1, 2]).item()
        self.assertEqual(self.a([1, 2]).tolist(), [1, 2])
        self.assertEqual(len(self.a([1, 2])), 2)
        self.assertEqual(self.a([1, 2]).shape, (2,))

    # ---- indexing ----
    def test_slices_follow_numpy(self):
        base = np.arange(23, dtype=np.int32) * 3
        x = self.a(base)
        for key in (slice(None), slice(3, None), slice(None, -2), slice(2, 20, 4), slice(None, None, -1),
                    slice(20, 2, -5), slice(5, 5), slice(30, 40), slice(-3, None)):
            same(self, x[key], base[key])
        same(self, x[2:20][1::3][::-1], base[2:20][1::3][::-1])      # views of views
        same(self, (x[1:] - x[:-1]), np.diff(base))
        same(self, sb.diff(x), np.diff(base))

    def test_integer_index(self):
        x = self.a(np.array([5, 6, 7, 8], np.int32))
        self.assertEqual(x[0], 5)
        self.assertEqual(x[-1], 8)
        self.assertEqual(x[1:][0], 6)
        self.assertEqual(x[::-1][0], 8)
        self.assertIsInstance(x[0], np.int32)
        self.assertIsInstance(self.a([1.5])[0], np.float32)
        self.assertIsInstance(self.a([True])[0], np.bool_)
        with self.assertRaises(IndexError):
            x[4]
        with self.assertRaises(IndexError):
            x[-5]

    def test_index_arrays_and_masks(self):
        base = np.array([10, 20, 30, 40, 50], np.int32)
        x = self.a(base)
        same(self, x[self.a([4, 0, -1, 2, 2])], base[[4, 0, -1, 2, 2]])
        same(self, x[[1, 3]], base[[1, 3]])
        same(self, x[self.a([1, 3], "u32")], base[[1, 3]])
        mask = np.array([True, False, True, True, False])
        same(self, x[self.a(mask)], base[mask])
        same(self, x[x > 25], base[base > 25])
        same(self, x[x > 100], base[base > 100])
        same(self, x[x > 0], base)
        with self.assertRaises(IndexError):
            x[self.a([True, False])]
        with self.assertRaises(IndexError):
            x[self.a([0.0])]
        with self.assertRaises(SynbitError):
            x[self.a([5])].eval()
        with self.assertRaises(SynbitError):
            x[self.a([-6])].eval()

    # ---- fusion and memory ----
    def test_a_chain_is_one_kernel(self):
        x = self.a(np.arange(1000, dtype=np.int32))
        before = self.ctx.launches
        y = ((x * 3 + 1) ^ 5) - (x >> 1)
        self.assertEqual(self.ctx.launches, before)          # lazy
        same(self, y, ((np.arange(1000, dtype=np.int32) * 3 + 1) ^ 5) - (np.arange(1000, dtype=np.int32) >> 1))
        self.assertEqual(self.ctx.launches, before + 1)
        y.eval()
        self.assertEqual(self.ctx.launches, before + 1)      # already a value

    def test_a_shared_part_is_computed_for_each_user_unless_evaluated(self):
        x = self.a(np.arange(10, dtype=np.int32))
        shared = (x * 2).eval()
        before = self.ctx.launches
        a, b = shared + 1, shared + 2
        same(self, a, np.arange(10, dtype=np.int32) * 2 + 1)
        same(self, b, np.arange(10, dtype=np.int32) * 2 + 2)
        self.assertEqual(self.ctx.launches, before + 2)

    def test_very_long_chains_are_cut_and_still_right(self):
        base = np.arange(50, dtype=np.int32)
        x = self.a(base)
        want = base.copy()
        for k in range(150):
            x = x * 3 + (k % 7)
            want = want * 3 + np.int32(k % 7)
        same(self, x, want)
        self.assertLess(self.ctx.launches, 40)

    def test_handles_are_freed_with_the_last_array(self):
        with Context("cpu") as ctx:
            x = ctx.asarray(np.arange(1000, dtype=np.int32))
            y = (x + 1).eval()
            held = ctx.usage()["values"]
            del y
            self.assertLess(ctx.usage()["values"], held)
            z = x[2:5]
            del x
            same(self, z, np.array([2, 3, 4], np.int32))     # a view keeps its source alive

    def test_arrays_of_different_contexts_do_not_mix(self):
        with Context("cpu") as other:
            with self.assertRaises(ValueError):
                self.a([1]) + other.asarray([1])

    def test_closed_context_fails_clearly(self):
        ctx = Context("cpu")
        x = ctx.asarray([1, 2, 3]) + 1
        ctx.close()
        with self.assertRaises(SynbitError):
            x.to_numpy()

    def test_module_level_default_context(self):
        with sb.use("cpu") as ctx:
            self.assertIs(sb.context(), ctx)
            x = sb.array([3, 1, 2])
            same(self, sb.sort(x), np.array([1, 2, 3], np.int32))
            self.assertEqual(sb.sum(x), 6)
            self.assertEqual(sb.max(x), 3)
            same(self, sb.add(1, x), np.array([4, 2, 3], np.int32))
            same(self, sb.zeros_like(x), np.zeros(3, np.int32))
        self.assertIsInstance(repr(sb.use("cpu").asarray([1])), str)

    def test_source_errors_name_the_stage(self):
        x = self.a([1, 2, 3])
        with self.assertRaises(SynbitError) as caught:
            x[self.a([7])].eval()
        self.assertEqual(caught.exception.stage, "run")

    def test_bincount_and_unique_and_concatenate(self):
        values = RNG.integers(0, 40, 500).astype(np.int32)
        same(self, sb.bincount(self.a(values)), np.bincount(values).astype(np.int32))
        same(self, sb.bincount(self.a(values), 60), np.bincount(values, minlength=60).astype(np.int32))
        same(self, sb.bincount(self.a([], "i32"), 3), np.zeros(3, np.int32))
        with self.assertRaises(ValueError):
            sb.bincount(self.a([1, -1]))
        same(self, sb.unique(self.a(values)), np.unique(values))
        floats = np.array([3.0, np.nan, 1.0, 3.0, np.nan, -0.0, 0.0, np.inf], np.float32)
        got = sb.unique(self.a(floats)).to_numpy()
        want = np.unique(floats)
        self.assertEqual(len(got), len(want))
        np.testing.assert_array_equal(got, want)
        same(self, sb.concatenate([self.a([1, 2]), self.a([3]), self.a([], "i32"), self.a([4, 5])]),
             np.arange(1, 6, dtype=np.int32))
        with self.assertRaises(TypeError):
            sb.concatenate([self.a([1]), self.a([1.0])])


class LifetimeAndNumpyRules(unittest.TestCase):
    def setUp(self):
        self.ctx = Context("cpu", verify=False)

    def tearDown(self):
        self.ctx.close()

    def test_collection_during_a_session_call_does_not_deadlock(self):
        # arrays kept by a reference cycle die wherever the collector runs, also inside Session.put
        script = ("import gc, synbit.array as sb\n"
                  "ctx = sb.Context('cpu', verify=False)\n"
                  "gc.set_threshold(1, 1, 1)\n"
                  "for i in range(300):\n"
                  "    cycle = [ctx.asarray([i, i + 1])]\n"
                  "    cycle.append(cycle)\n"
                  "    del cycle\n"
                  "    ctx.asarray([i * 7]).tolist()\n")
        subprocess.run([sys.executable, "-c", script], check=True, timeout=120,
                       cwd=pathlib.Path(__file__).resolve().parents[1])

    def test_threads_holding_equal_content_do_not_free_each_others_data(self):
        def work(_):
            for _ in range(300):
                self.assertEqual(self.ctx.asarray([1, 2, 3]).tolist(), [1, 2, 3])

        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(work, range(8)))
        finally:
            sys.setswitchinterval(interval)
        self.assertEqual(self.ctx.usage()["values"], 0)

    def test_the_sign_of_zero_is_part_of_a_scalar(self):
        for value in (0.0, -0.0):
            got = self.ctx.full(2, value).to_numpy()
            self.assertEqual(np.signbit(got).tolist(), [np.signbit(value)] * 2)

    def test_running_extremes_keep_nan_like_numpy(self):
        values = np.array([1.0, 3.0, np.nan, 0.0, 5.0], np.float32)
        same(self, self.ctx.asarray(values).cummax(), np.maximum.accumulate(values))
        same(self, self.ctx.asarray(values).cummin(), np.minimum.accumulate(values))

    def test_module_functions_treat_lists_as_arrays(self):
        sb.use("cpu")
        same(self, sb.add([1, 2], [3, 4]), np.array([4, 6], np.int32))
        same(self, sb.equal([1, 2], [1, 3]), np.array([True, False]))
        same(self, sb.logical_and([1, 0, 2], [2, 2, 1]), np.array([True, False, True]))
        same(self, sb.logical_or([1, 0, 0], 0), np.array([True, False, False]))
        self.assertEqual(sb.dot(self.ctx.asarray([2]), [3]), 6)

    def test_numpy_reductions_and_empty_index(self):
        a = self.ctx.asarray([3, 1, 2])
        self.assertEqual((np.sum(a), np.max(a), np.argmin(a)), (6, 3, 1))
        self.assertEqual(a[[]].tolist(), [])
        with self.assertRaises(TypeError):
            np.sum(a, dtype=np.int64)

    def test_out_of_range_floats_and_negative_lengths_are_refused(self):
        for values, kind in (([1e20], "i32"), ([-1.5], "u32"), ([5e9], "u32")):
            with self.assertRaises(OverflowError):
                self.ctx.asarray(values, kind)
        for make in (lambda: self.ctx.zeros(-1), lambda: sb.bincount(self.ctx.asarray([1]), -1)):
            with self.assertRaises(ValueError):
                make()

    def test_a_closed_default_context_is_replaced(self):
        with sb.use("cpu"):
            pass
        self.assertEqual(sb.asarray([1]).tolist(), [1])


class EveryBackend(unittest.TestCase):
    """Same answers as NumPy, and the same bits on every backend."""

    @classmethod
    def setUpClass(cls):
        cls.names = backends()

    def each(self):
        for name in self.names:
            with self.subTest(backend=name), Context(name) as ctx:
                yield ctx

    def test_integer_operators_match_numpy(self):
        a, b = mixed("i32"), mixed("i32")[::-1].copy()
        shifts = (np.abs(b) % 32).astype(np.int32)
        cases = {
            "add": (lambda x, y: x + y, lambda x, y: x + y),
            "sub": (lambda x, y: x - y, lambda x, y: x - y),
            "mul": (lambda x, y: x * y, lambda x, y: x * y),
            "floordiv": (lambda x, y: x // y, lambda x, y: x // y),
            "mod": (lambda x, y: x % y, lambda x, y: x % y),
            "and": (lambda x, y: x & y, lambda x, y: x & y),
            "or": (lambda x, y: x | y, lambda x, y: x | y),
            "xor": (lambda x, y: x ^ y, lambda x, y: x ^ y),
            "lt": (lambda x, y: x < y, lambda x, y: x < y),
            "le": (lambda x, y: x <= y, lambda x, y: x <= y),
            "gt": (lambda x, y: x > y, lambda x, y: x > y),
            "eq": (lambda x, y: x == y, lambda x, y: x == y),
            "ne": (lambda x, y: x != y, lambda x, y: x != y),
            "min": (sb.minimum, np.minimum),
            "max": (sb.maximum, np.maximum),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ctx in self.each():
                x, y = ctx.asarray(a), ctx.asarray(b)
                for name, (ours, theirs) in cases.items():
                    with self.subTest(op=name):
                        want = theirs(a, b)
                        same(self, ours(x, y), want)
                        same(self, ours(x, 3), theirs(a, np.int32(3)))
                        same(self, ours(7, y) if name not in ("min", "max") else ours(y, 7),
                             theirs(np.int32(7), b) if name not in ("min", "max") else theirs(b, np.int32(7)))
                same(self, x << ctx.asarray(shifts), a << shifts)
                same(self, x >> ctx.asarray(shifts), a >> shifts)
                same(self, -x, -a)
                same(self, ~x, ~a)
                same(self, abs(x), np.abs(a))

    def test_unsigned_operators_match_numpy(self):
        a = np.concatenate([[0, 1, 2**32 - 1, 2**31, 7], RNG.integers(0, 2**32, 100)]).astype(np.uint32)
        b = a[::-1].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ctx in self.each():
                x, y = ctx.asarray(a, "u32"), ctx.asarray(b, "u32")
                same(self, x + y, a + b)
                same(self, x * y, a * b)
                same(self, x // y, a // b)
                same(self, x % y, a % b)
                same(self, x < y, a < b)
                same(self, x >> 3, a >> np.uint32(3))
                same(self, -x, -a)
                same(self, ~x, ~a)
                same(self, x.astype("i32"), a.astype(np.int32))

    def test_float_operators_match_numpy_bit_for_bit(self):
        a, b = mixed("f32"), mixed("f32")[::-1].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ctx in self.each():
                x, y = ctx.asarray(a), ctx.asarray(b)
                same(self, x + y, a + b)
                same(self, x - y, a - b)
                same(self, x * y, a * b)
                same(self, x / y, a / b)
                same(self, x * 2 - 0.5, a * np.float32(2) - np.float32(0.5))
                same(self, x < y, a < b)
                same(self, x <= y, a <= b)
                same(self, x > y, a > b)
                same(self, x == y, a == b)
                same(self, x != y, a != b)
                same(self, -x, -a)
                same(self, abs(x), np.abs(a))
                same(self, sb.minimum(x, y), np.minimum(a, b))
                same(self, sb.maximum(x, y), np.maximum(a, b))
                same(self, sb.clip(x, -50.0, 50.0), np.clip(a, -50.0, 50.0))
                same(self, x ** 3, a * a * a)
                self.assertEqual(np.signbit(abs(ctx.asarray([-0.0], "f32")).to_numpy())[0], False)

    def test_where_and_casts(self):
        a, b = mixed("f32"), mixed("i32")[:len(mixed("f32"))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ctx in self.each():
                x, n = ctx.asarray(a), ctx.asarray(b)
                same(self, sb.where(x > 0, x, -x), np.where(a > 0, a, -a))
                same(self, sb.where(x > 0, 1.0, 2.0), np.where(a > 0, np.float32(1), np.float32(2)))
                same(self, sb.where(n > 0, n, 0), np.where(b > 0, b, np.int32(0)))
                same(self, sb.where(n, 1, 0), np.where(b != 0, 1, 0).astype(np.int32))
                same(self, n.astype("f32"), b.astype(np.float32))
                same(self, n.astype("bool"), b != 0)
                same(self, x.astype("bool"), a != 0)
                inside = np.isfinite(a) & (np.abs(a) < 1e9)
                same(self, x[x == x].astype("f32"), a[a == a])
                same(self, ctx.asarray(a[inside]).astype("i32"), a[inside].astype(np.int32))
                with self.assertRaises(TypeError):
                    sb.where(x > 0, x, n)

    def test_reductions(self):
        ints = np.concatenate([EDGE_I32, RNG.integers(-1000, 1000, 5000).astype(np.int32)])
        floats = np.concatenate([np.array([0.0, 1.5, -2.25], np.float32), (RNG.standard_normal(5000) * 10).astype(np.float32)])
        with_nan = np.concatenate([floats, [np.nan]]).astype(np.float32)
        sums = []
        for ctx in self.each():
            i, f = ctx.asarray(ints), ctx.asarray(floats)
            self.assertEqual(i.sum(), ints.sum(dtype=np.int32))          # wraps like int32, not int64
            self.assertEqual(i.min(), ints.min())
            self.assertEqual(i.max(), ints.max())
            self.assertEqual(i.argmax(), ints.argmax())
            self.assertEqual(i.argmin(), ints.argmin())
            self.assertEqual(f.min(), floats.min())
            self.assertEqual(f.max(), floats.max())
            self.assertEqual(f.argmax(), floats.argmax())
            self.assertAlmostEqual(float(f.sum()), float(floats.sum(dtype=np.float64)), delta=1e-2)
            self.assertAlmostEqual(float(f.mean()), float(floats.mean(dtype=np.float64)), delta=1e-3)
            self.assertIsInstance(f.sum(), np.float32)
            self.assertTrue(np.isnan(ctx.asarray(with_nan).min()))
            self.assertTrue(np.isnan(ctx.asarray(with_nan).max()))
            self.assertEqual(ctx.asarray(with_nan).argmax(), len(with_nan) - 1)
            self.assertEqual(ctx.asarray(with_nan).argmin(), len(with_nan) - 1)
            self.assertTrue(i.any() and not (i * 0).any() and (i * 0 == 0).all() and not (i == 0).all())
            self.assertEqual(sb.count_nonzero(i), np.count_nonzero(ints))
            self.assertEqual(sb.dot(f, f), (f * f).sum())
            ties = ctx.asarray([3, 9, 9, 1, 1], "i32")
            self.assertEqual((ties.argmax(), ties.argmin()), (1, 3))
            sums.append(float(f.sum()).hex())
        self.assertEqual(len(set(sums)), 1, "float sums differ between backends")

    def test_reducing_a_lazy_expression_gives_the_bits_of_the_stored_one(self):
        """A lazy expression is folded inside its own kernel; a stored one by Session.reduce."""
        def bits(value):
            return "nan" if np.isnan(value) else value.tobytes()

        for ctx in self.each():
            for n in (1, 2, 7, 8, 9, 63, 65, 1001):
                floats = ((RNG.random(n) - 0.5) * 10.0 ** RNG.integers(-3, 7, n)).astype(np.float32)
                floats[RNG.random(n) < 0.05] = np.nan
                x = ctx.asarray(floats)
                index = ctx.asarray(RNG.integers(0, n, n).astype(np.int32))
                expressions = {
                    "where": lambda: sb.where(x > 0, x * 1.5 + 0.25, 0.0),
                    "gather": lambda: x[index] - x,
                    "view": lambda: x[::-1] * x,
                    "ints": lambda: ctx.arange(n) * 12345 - 7,
                    "bools": lambda: (x > 0).astype("i32"),
                }
                for name, make in expressions.items():
                    stored = make().eval()
                    for reduction in ("sum", "min", "max"):
                        with self.subTest(n=n, expression=name, reduction=reduction):
                            self.assertEqual(bits(getattr(make(), reduction)()), bits(getattr(stored, reduction)()))

    def test_reducing_a_lazy_expression_never_stores_it_whole(self):
        for ctx in self.each():
            x = ctx.asarray(np.arange(8000, dtype=np.int32))
            before = ctx.usage()["ram"]
            y = x * 3
            total = y.sum()
            self.assertEqual(total, np.int32(3) * np.arange(8000, dtype=np.int32).sum(dtype=np.int32))
            self.assertLess(ctx.usage()["ram"] - before, x.size * 4)

    def test_an_expression_too_big_to_fold_in_one_kernel_still_reduces(self):
        base = RNG.integers(-50, 50, 300).astype(np.int32)
        for ctx in self.each():
            parts = [ctx.asarray(base + k) for k in range(12)]          # more arrays than a kernel takes
            total, want = parts[0], base.copy()
            for k, part in enumerate(parts[1:], 1):
                total, want = total + part, want + (base + k)
            self.assertEqual(total.sum(), want.sum(dtype=np.int32))

    def test_cumulative(self):
        ints = RNG.integers(-1000, 1000, 3000).astype(np.int32)
        for ctx in self.each():
            x = ctx.asarray(ints)
            same(self, x.cumsum(), np.cumsum(ints, dtype=np.int32))
            same(self, x.cummax(), np.maximum.accumulate(ints))
            same(self, x.cummin(), np.minimum.accumulate(ints))
            same(self, x[1:].cumsum(), np.cumsum(ints[1:], dtype=np.int32))

    def test_sorting(self):
        ints = mixed("i32", 5000)
        floats = mixed("f32", 5000)
        for ctx in self.each():
            same(self, ctx.asarray(ints).sort(), np.sort(ints, kind="stable"))
            same(self, ctx.asarray(ints).argsort(), np.argsort(ints, kind="stable").astype(np.int32))
            same(self, ctx.asarray(floats).sort(), np.sort(floats))
            same(self, ctx.asarray(ints).sort(descending=True), np.sort(ints)[::-1])
            same(self, sb.unique(ctx.asarray(ints)), np.unique(ints))
            x = ctx.asarray(ints)
            same(self, x[x.argsort()], np.sort(ints, kind="stable"))

    def test_indexing_and_masks_on_large_inputs(self):
        base = RNG.integers(-100, 100, 20000).astype(np.int32)
        for ctx in self.each():
            x = ctx.asarray(base)
            same(self, x[x > 0], base[base > 0])
            same(self, x[(x > 0) & (x % 2 == 0)], base[(base > 0) & (base % 2 == 0)])
            picks = RNG.integers(-20000, 20000, 3000).astype(np.int32)
            same(self, x[ctx.asarray(picks)], base[picks])
            same(self, x[10:19000:7][::-1], base[10:19000:7][::-1])
            same(self, sb.bincount(ctx.asarray(np.abs(base))), np.bincount(np.abs(base)).astype(np.int32))
            same(self, sb.concatenate([x[:5], x[-5:]]), np.concatenate([base[:5], base[-5:]]))
            self.assertEqual(ctx.arange(20000).sum(), np.arange(20000, dtype=np.int32).sum(dtype=np.int32))

    def test_gather_out_of_bounds_is_an_error_on_every_backend(self):
        for ctx in self.each():
            with self.assertRaises(SynbitError):
                ctx.asarray([1, 2, 3])[ctx.asarray([3])].eval()

    def test_results_stay_on_the_device_between_calls(self):
        for ctx in self.each():
            x = ctx.asarray(np.arange(100_000, dtype=np.float32))
            total = (x * 2).sum()
            again = (x * 2).sum()
            self.assertEqual(total, again)
            self.assertAlmostEqual(float(total), float(np.arange(100_000, dtype=np.float64).sum() * 2),
                                   delta=1e-5 * 1e10)

    def test_eval_fuses_multiple_arrays_into_one_kernel(self):
        base = mixed("f32", 300)
        for name in self.names:
            with self.subTest(backend=name), Context(name) as ctx:
                x = ctx.asarray(base)
                a = x + 1.5
                b = x * 2.0 - 0.5
                c = sb.where(x > 0.0, a, b)
                d = ctx.arange(17) * 3
                empty = ctx.zeros(0, "f32")
                before = ctx.launches
                got = ctx.eval(a, b, c, d, empty, a)
                self.assertEqual(len(got), 6)
                self.assertEqual(ctx.launches - before, 1)
                same(self, a, base + np.float32(1.5))
                same(self, b, base * np.float32(2.0) - np.float32(0.5))
                same(self, c, np.where(base > 0.0, base + np.float32(1.5), base * np.float32(2.0) - np.float32(0.5)))
                same(self, d, np.arange(17, dtype=np.int32) * np.int32(3))
                same(self, empty, np.zeros(0, np.float32))
                many = [x + float(k) for k in range(12)]      # exceeds 8 array slots -> auto-splits cleanly
                sb.eval(*many)
                for k, arr in enumerate(many):
                    same(self, arr, base + np.float32(k))
                with Context("cpu") as other:
                    with self.assertRaises(ValueError):
                        ctx.eval(a, other.asarray([1.0]))
                with self.assertRaises(TypeError):
                    ctx.eval([1, 2, 3])

    def test_per_thread_default_contexts_run_in_parallel(self):
        for name in self.names:
            with self.subTest(backend=name):
                ctxs = []
                barrier = threading.Barrier(4)

                def worker(k):
                    c = sb.context()
                    ctxs.append(c)
                    barrier.wait(timeout=10)
                    x = sb.arange(100) + k
                    if k == 0:
                        with self.assertRaises(SynbitError):
                            x[sb.asarray([500])].eval()
                    return (x * 2).sum()

                with sb.use(name, verify=False, per_thread=True) as main_ctx:
                    with ThreadPoolExecutor(4) as pool:
                        results = list(pool.map(worker, range(4)))
                self.assertEqual(len({id(c) for c in ctxs}), 4)
                self.assertTrue(all(c._closed for c in ctxs))
                self.assertTrue(main_ctx._closed)
                want = [int(((np.arange(100, dtype=np.int32) + k) * 2).sum(dtype=np.int32))
                        for k in range(4)]
                self.assertEqual([int(r) for r in results], want)

    def test_devices_and_multi_card_sharding(self):
        self.assertEqual(sb.devices("cpu"), [{"name": "cpu", "kind": "cpu"}])
        for bad in (lambda: Context("cpu", devices=[]),
                    lambda: Context("cpu", devices=[-1]),
                    lambda: Context("cpu", min_part=0),
                    lambda: Context("cpu", devices=[0, 1], session=sb.Session())):
            with self.assertRaises(ValueError):
                bad()
        if "gpu" in self.names:
            self.assertGreaterEqual(len(sb.devices("gpu")), 1)
            with self.assertRaises(SynbitError):
                Context("gpu", devices=[999])
        for name in self.names:
            with self.subTest(backend=name), Context(name, verify=False) as single, \
                    Context(name, verify=False, devices=[0, 0], min_part=100) as multi:
                floats = mixed("f32", 1007)
                other_f = mixed("f32", 1007)[::-1].copy()
                ints = RNG.integers(-500, 500, 1007).astype(np.int32)
                sx, sy, si = single.asarray(floats), single.asarray(other_f), single.asarray(ints)
                mx, my, mi = multi.asarray(floats), multi.asarray(other_f), multi.asarray(ints)
                self.assertEqual(mx._op, "sharded")
                expr_s = sb.where(sx > 0.0, sx * 2.0 + 1.0, sy)
                expr_m = sb.where(mx > 0.0, mx * 2.0 + 1.0, my)
                same(self, expr_m.eval(), expr_s.eval())
                self.assertEqual(expr_m._op, "sharded")
                for fn in ("sum", "min", "max"):
                    got = getattr(expr_m, fn)()
                    want = getattr(expr_s, fn)()
                    if np.isnan(want):
                        self.assertTrue(np.isnan(got))
                    else:
                        self.assertEqual(got.tobytes(), want.tobytes())
                self.assertEqual(sb.dot(mx, my).tobytes(), sb.dot(sx, sy).tobytes())
                same(self, mi.cumsum(), si.cumsum())
                same(self, mx.cummax(), sx.cummax())
                same(self, mx.cummin(), sx.cummin())
                same(self, mx[multi.asarray([0, 500, 1006])], sx[single.asarray([0, 500, 1006])])
                same(self, mi.sort(), si.sort())
                same(self, multi.asarray([1, 2, 3]) + 4, np.array([5, 6, 7], np.int32))
                same(self, multi.asarray([], "f32").eval(), np.zeros(0, np.float32))
                self.assertGreater(multi._cards[0].launches, 0)
                self.assertGreater(multi._cards[1].launches, 0)
            with self.assertRaises(SynbitError):
                mx.to_numpy()


if __name__ == "__main__":
    unittest.main()
