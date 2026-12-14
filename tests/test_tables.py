"""Sort, group and join: every backend against plain NumPy/Python models."""
import unittest
from unittest import mock

import numpy as np

from machine import BACKENDS, CARDS, needs
from synbit import tables
from synbit.blocks import BlockError, Flow, put
from synbit.tables import argsort, group_by, join, sort, take

F32 = np.float32


def bits(array):
    return np.asarray(array).view(np.uint32)


class TablesTest(unittest.TestCase):
    rng = np.random.default_rng(2026)

    def setUp(self):
        # the small inputs here must still reach the kernels; HostPathTest covers the other path
        patcher = mock.patch.dict(tables.HOST_ROWS, gpu=0, vulkan=0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def keys(self, kind, n):
        """Many ties, plus the values that are awkward to order."""
        if kind == "i32":
            array = self.rng.integers(-40, 40, n, dtype=np.int32)
            special = [-2**31, 2**31 - 1, -1, 0]
        elif kind == "u32":
            array = self.rng.integers(0, 80, n, dtype=np.uint32)
            special = [0, 2**32 - 1, 2**31]
        else:
            array = (self.rng.integers(-40, 40, n) / 4).astype(F32)
            special = [np.nan, -np.nan, 0.0, -0.0, np.inf, -np.inf, 1e-45, -1e-45]
        spots = self.rng.permutation(n)[:len(special)]
        array[spots] = np.array(special, array.dtype)[:len(spots)]
        return array

    def test_sort_is_stable_and_matches_numpy(self):
        for kind in ("i32", "u32", "f32"):
            for n in (1, 7, 300, 700):
                data = self.keys(kind, n)
                want = np.argsort(data, kind="stable")
                for backend in BACKENDS:
                    order = argsort(data, backend)
                    np.testing.assert_array_equal(order, want, (kind, n, backend))
                    np.testing.assert_array_equal(bits(sort(data, backend)), bits(data[want]),
                                                  (kind, n, backend))

    def test_descending_keeps_the_input_order_of_ties_and_nan_last(self):
        for kind in ("i32", "u32", "f32"):
            data = self.keys(kind, 500)
            plain = [(x != x, -float(x) if x == x else 0.0, i) for i, x in enumerate(data)]
            want = [i for *_, i in sorted(plain)]
            for backend in BACKENDS:
                np.testing.assert_array_equal(argsort(data, backend, descending=True), want,
                                              (kind, backend))

    def test_sort_of_random_bit_patterns_on_the_cards(self):
        words = self.rng.integers(0, 2**32, (1 << 20) + 12345, dtype=np.uint32)   # many blocks
        for data in (words, words.view(np.int32), words.view(F32)):
            want = np.argsort(data, kind="stable")
            for backend in CARDS:
                np.testing.assert_array_equal(argsort(data, backend), want, (data.dtype, backend))

    def model_groups(self, keys, values, op):
        """Group totals folded in input order (sorted by key, stable)."""
        order = np.argsort(keys, kind="stable")
        table = []
        for row in order:
            key, value = keys[row], values[row]
            if table and (table[-1][0] == key or (key != key and table[-1][0] != table[-1][0])):
                group = table[-1]
                group[1] += 1
                if op == "add":
                    group[2] = group[2] + value
                elif (value < group[2]) if op == "min" else (value > group[2]):
                    group[2] = value
            else:
                table.append([key, 1, value])
        return table

    def test_group_by_matches_model(self):
        with np.errstate(all="ignore"):
            for kind in ("i32", "u32", "f32"):
                keys = self.keys(kind, 600)
                values = self.rng.integers(-1000, 1000, keys.size, dtype=np.int32)
                for backend in BACKENDS:
                    got = group_by(keys, values, ("add", "min", "max"), backend)
                    for op in ("add", "min", "max"):
                        want = self.model_groups(keys, values, op)
                        np.testing.assert_array_equal(bits(got["key"]),
                                                      bits(np.array([g[0] for g in want], keys.dtype)))
                        np.testing.assert_array_equal(got["count"], [g[1] for g in want])
                        np.testing.assert_array_equal(got[op], [g[2] for g in want], (kind, op, backend))

    def test_float_group_sums_are_the_same_bits_everywhere(self):
        keys = self.rng.integers(0, 5, 900, dtype=np.int32)
        keys[:400] = 2                       # one group across many chunks and levels
        values = (self.rng.standard_normal(keys.size) * 1000).astype(F32)
        want = group_by(keys, values, ("add", "min"), "ref")
        for k, key in enumerate(want["key"]):
            self.assertAlmostEqual(float(want["add"][k]),
                                   float(values[keys == key].astype(np.float64).sum()), delta=0.5)
            self.assertEqual(want["min"][k], values[keys == key].min())
        for backend in ("cpu",) + CARDS:
            got = group_by(keys, values, ("add", "min"), backend)
            for name in ("key", "count", "add", "min"):
                np.testing.assert_array_equal(bits(got[name]), bits(want[name]), (backend, name))

    def test_colliding_hash_keys_stay_in_one_group_each(self):
        rng = np.random.default_rng(2026)
        n = 1 << 18
        capacity = 2 * n
        slots = rng.choice(capacity, n // 4, replace=False).astype(np.uint32)
        # Invert the hash mixer so different keys deliberately start at the same slot.
        hashes = np.concatenate((slots, slots | capacity))
        words = hashes ^ (hashes >> 16)
        words *= np.uint32(pow(3266489909, -1, 1 << 32))
        words ^= (words >> 13) ^ (words >> 26)
        words *= np.uint32(pow(2246822507, -1, 1 << 32))
        wanted = np.sort(words ^ (words >> 16))
        keys = np.tile(wanted, 2)
        rng.shuffle(keys)
        for backend in CARDS:
            group = group_by(keys, backend=backend)
            np.testing.assert_array_equal(group["key"], wanted, backend)
            np.testing.assert_array_equal(group["count"], np.full(wanted.size, 2), backend)

    def model_join(self, left, right, how):
        pairs = []
        for i, key in enumerate(left):
            matches = [j for j, other in enumerate(right) if key == other]
            pairs += [(i, j) for j in matches] or ([(i, -1)] if how == "left" else [])
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def test_join_matches_model(self):
        for kind in ("i32", "u32", "f32"):
            left, right = self.keys(kind, 200), self.keys(kind, 90)
            for how in ("inner", "left"):
                want_left, want_right = self.model_join(left, right, how)
                for backend in BACKENDS:
                    got_left, got_right = join(left, right, how, backend)
                    np.testing.assert_array_equal(got_left, want_left, (kind, how, backend))
                    np.testing.assert_array_equal(got_right, want_right, (kind, how, backend))

    def test_empty_inputs(self):
        none = np.empty(0, np.int32)
        some = np.arange(4, dtype=np.int32)
        for backend in BACKENDS:
            self.assertEqual(len(argsort(none, backend)), 0)
            self.assertEqual(len(sort(none, backend)), 0)
            table = group_by(none, none, ("add",), backend)
            self.assertEqual([len(table[name]) for name in ("key", "count", "add")], [0, 0, 0])
            for left, right in ((none, some), (some, none), (some, some + 10)):
                self.assertEqual([len(rows) for rows in join(left, right, backend=backend)], [0, 0])
            rows = join(some, none, "left", backend)
            np.testing.assert_array_equal(rows[0], some)
            np.testing.assert_array_equal(rows[1], [-1] * 4)
            np.testing.assert_array_equal(take(none, rows[1], backend, fill=7), [7] * 4)
            self.assertEqual(len(take(some, none, backend)), 0)

    def test_take_and_bad_requests(self):
        data = np.array([1.5, 2.5, 3.5], F32)
        rows = np.array([2, -1, 0], np.int32)
        for backend in BACKENDS:
            np.testing.assert_array_equal(take(data, rows, backend, fill=-1.0), [3.5, -1.0, 1.5])
            with self.assertRaises(Exception):          # the kernel's own bounds fault
                np.asarray(take(data, np.array([3], np.int32), backend))
            np.testing.assert_array_equal(take(data, rows[:1], backend), [3.5])   # still usable
        for call in (lambda: argsort([1, 2]),            # int64: the caller names the type
                     lambda: group_by(rows, data),
                     lambda: group_by(rows, data[:2], ("add",)),
                     lambda: group_by(rows, ops=("add",)),
                     lambda: group_by(rows, data, ("mean",)),
                     lambda: join(rows, data),
                     lambda: join(rows, rows, "outer"),
                     lambda: take(data, data),
                     lambda: argsort(rows, "tpu")):
            with self.assertRaises(BlockError):
                call()

    @needs("vulkan")
    def test_vulkan_batched_launches_survive_a_device_that_forgot_its_kernels(self):
        from synbit.blocks import _device
        device = _device("vulkan")
        keys = self.rng.integers(-1000, 1000, 5000).astype(np.int32)
        expected = np.argsort(keys, kind="stable")
        np.testing.assert_array_equal(argsort(keys, "vulkan"), expected)
        device._call("forget_kernel", key=next(iter(device._built)))
        np.testing.assert_array_equal(argsort(keys, "vulkan"), expected)   # sent again, not an error
        device._built.add(1)                       # a key the device never built: sent again too
        device._keys.clear()
        np.testing.assert_array_equal(argsort(keys, "vulkan"), expected)

    @needs("vulkan")
    def test_a_fault_of_an_earlier_launch_is_reported_once_and_the_next_run_is_clean(self):
        data = np.arange(8, dtype=np.int32)
        with self.assertRaises(Exception):
            np.asarray(take(data, np.array([8], np.int32), "vulkan"))
        np.testing.assert_array_equal(take(data, np.array([7, 0], np.int32), "vulkan"), [7, 0])

    @needs("gpu")
    def test_join_that_is_too_large_is_refused(self):
        same = np.zeros(1 << 16, np.int32)
        with self.assertRaisesRegex(BlockError, "limit"):
            join(same, same, backend="gpu")

    def test_tables_stay_on_the_card_and_feed_the_blocks(self):
        keys = self.rng.integers(0, 50, 5000, dtype=np.int32)
        values = self.rng.integers(0, 100, keys.size, dtype=np.int32)
        ids = np.arange(50, dtype=np.int32)
        for backend in CARDS:
            with put(keys, backend) as held:
                table = group_by(held, values, ("add",))
                self.assertEqual(table["add"].backend, backend)
                self.assertEqual(Flow("i32").reduce(table["add"]), int(values.sum()))
                left, right = join(held, ids)
                looked_up = take(ids, right)
                np.testing.assert_array_equal(looked_up, keys)
                np.testing.assert_array_equal(left, np.arange(keys.size))
                # two keys: sort by the second, then stably by the first
                order = argsort(values, backend)
                order = take(order, argsort(take(held, order)))
                np.testing.assert_array_equal(order, np.lexsort((values, keys)))
            other = "vulkan" if backend == "gpu" else "gpu"
            with self.assertRaises(BlockError):
                argsort(table["add"], other)

    def test_no_atomics(self):
        sources = [tables._COUNT_SOURCE, tables._SCATTER_SOURCE, tables._START_SOURCE,
                   tables._EXPAND_SOURCE, tables._segment_scan_source("add", "f32", True)]
        self.assertNotIn("atomic", " ".join(sources))


class HostPathTest(unittest.TestCase):
    """Small inputs are computed with NumPy: same bits, faults and types as the kernels."""
    rng = np.random.default_rng(7)
    keys = TablesTest.keys

    def both(self, call):
        with mock.patch.dict(tables.HOST_ROWS, gpu=0, vulkan=0):
            card = call()
        with mock.patch.dict(tables.HOST_ROWS, gpu=1 << 16, vulkan=1 << 16):
            here = call()
        return card, here

    def same(self, call, message):
        card, here = self.both(call)
        if isinstance(card, dict):
            self.assertEqual(list(card), list(here))
            card, here = list(card.values()), list(here.values())
        elif not isinstance(card, tuple):
            card, here = [card], [here]
        for want, got in zip(card, here):
            self.assertEqual((got.backend, got.dtype, len(got)), (want.backend, want.dtype, len(want)))
            np.testing.assert_array_equal(bits(got), bits(want), str(message))

    def test_same_results_as_the_kernels(self):
        for backend in CARDS:
            for kind in ("i32", "u32", "f32"):
                for n in (0, 1, 500):
                    keys, other = self.keys(kind, n), self.keys(kind, 90)
                    values = self.rng.integers(-2**31, 2**31 - 1, n, dtype=np.int32)   # sums wrap
                    note = backend, kind, n
                    self.same(lambda: argsort(keys, backend), note)
                    self.same(lambda: argsort(keys, backend, descending=True), note)
                    self.same(lambda: sort(keys, backend), note)
                    self.same(lambda: group_by(keys, values, ("add", "min", "max"), backend), note)
                    self.same(lambda: group_by(keys, backend=backend), note)
                    for how in ("inner", "left"):
                        self.same(lambda: join(keys, other, how, backend), note)
                    rows = self.rng.integers(-1, max(n, 1), 40, dtype=np.int32) if n else \
                        np.full(3, -1, np.int32)
                    self.same(lambda: take(keys, rows, backend, fill=3), note)

    def test_a_long_join_result_goes_to_the_card(self):
        same = np.zeros(100, np.int32)
        with mock.patch.dict(tables.HOST_ROWS, gpu=500, vulkan=500):
            for backend in CARDS:
                left, right = join(same, same, backend=backend)
                np.testing.assert_array_equal(left, np.repeat(np.arange(100), 100))
                np.testing.assert_array_equal(right, np.tile(np.arange(100), 100))

    def test_same_faults(self):
        data, rows = np.arange(3, dtype=np.int32), np.array([3], np.int32)
        for backend in CARDS:
            errors = []
            for limit in (0, 1 << 16):
                with mock.patch.dict(tables.HOST_ROWS, gpu=limit, vulkan=limit):
                    with self.assertRaises(Exception) as caught:
                        np.asarray(take(data, rows, backend))
                    errors.append((type(caught.exception), str(caught.exception)))
            self.assertEqual(errors[0], errors[1], backend)

    def test_a_small_result_still_feeds_the_blocks(self):
        data = self.rng.integers(0, 100, 1000, dtype=np.int32)
        for backend in CARDS:
            with mock.patch.dict(tables.HOST_ROWS, gpu=1 << 16, vulkan=1 << 16):
                with sort(data, backend) as ordered:
                    self.assertEqual(Flow("i32").reduce(ordered), int(data.sum()))
                    np.testing.assert_array_equal(ordered.get(), np.sort(data))
                    ordered.get()[:] = 0                  # a copy: the array does not change
                    np.testing.assert_array_equal(ordered.get(), np.sort(data))
                with self.assertRaises(BlockError):
                    ordered.get()
                with put(data, backend) as held:          # already on the card and small
                    np.testing.assert_array_equal(sort(held), np.sort(data))


if __name__ == "__main__":
    unittest.main()
