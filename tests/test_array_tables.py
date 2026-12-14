"""sort / argsort of synbit.array that stay on the card (synbit/card_order.py)."""
from __future__ import annotations

import gc
import threading
import unittest
from unittest import mock

import numpy as np

import synbit.array as sb
from machine import CARDS, needs_a_card
from synbit import tables

_FLOATS = np.array([2.5, -0.0, np.nan, 0.0, np.inf, -np.inf, -2.5, 1e-45, np.nan, 7.0], np.float32)


def samples(n, seed):
    rng = np.random.default_rng(seed)
    floats = rng.choice(np.concatenate([_FLOATS, rng.standard_normal(40).astype(np.float32)]), n)
    floats.view(np.uint32)[floats != floats] = 0xFFC00001        # a NaN with its own bits
    return {
        "i32": rng.integers(-50, 50, n).astype(np.int32),
        "u32": rng.choice(np.array([0, 1, 7, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF], np.uint32), n),
        "f32": floats,
        "bool": rng.integers(0, 2, n).astype(np.bool_),
    }


def on_card(backend):
    """Send every size to the card, not only those above the host limit."""
    return mock.patch.dict(tables.HOST_ROWS, {backend: 0})


def host_answers(values, descending):
    plain = values.astype(np.int32) if values.dtype == np.bool_ else values
    positions = np.asarray(tables.argsort(plain, backend="cpu", descending=descending))
    return values[positions], positions.astype(np.int32)


def same_bits(test, got, want):
    test.assertEqual(got.dtype, want.dtype)
    test.assertEqual(got.tobytes(), want.tobytes())


@needs_a_card
class OrderOnCard(unittest.TestCase):
    def test_sort_and_argsort_match_the_host_bit_for_bit(self):
        for backend in CARDS:
            for verify in (True, False):
                with on_card(backend), sb.Context(backend, verify=verify) as ctx:
                    for n in (1, 2, 1000):
                        for kind, values in samples(n, n).items():
                            a = ctx.asarray(values, values.dtype)
                            for descending in (False, True):
                                with self.subTest(backend=backend, verify=verify, n=n, kind=kind, down=descending):
                                    ordered, positions = host_answers(values, descending)
                                    same_bits(self, a.sort(descending).to_numpy(), ordered)
                                    same_bits(self, a.argsort(descending).to_numpy(), positions)

    def test_card_results_go_in_and_come_out_without_a_host_copy(self):
        values = samples(5000, 1)["i32"]
        for backend in CARDS:
            with self.subTest(backend), on_card(backend), sb.Context(backend, verify=False) as ctx:
                doubled = (ctx.asarray(values) * 2).eval()
                session = ctx.session
                self.assertIn(doubled._held.handle, session._remote)
                ordered = doubled.sort()
                self.assertIn(doubled._held.handle, session._remote, "the input was copied back")
                self.assertIn(ordered._held.handle, session._remote, "the result was copied back")
                self.assertEqual(doubled.sort()._held.handle, ordered._held.handle)
                again = (ordered + 1).argsort()
                self.assertIn(ordered._held.handle, session._remote)
                np.testing.assert_array_equal(ordered.to_numpy(), np.sort(values * 2))
                np.testing.assert_array_equal(again.to_numpy(), np.arange(values.size, dtype=np.int32))

    def test_views_blanks_lazy_inputs_and_unique(self):
        values = samples(999, 2)["i32"]
        for backend in CARDS:
            with self.subTest(backend), on_card(backend), sb.Context(backend) as ctx:
                a = ctx.asarray(values)
                np.testing.assert_array_equal(a[::-3].sort().to_numpy(), np.sort(values[::-3]))
                np.testing.assert_array_equal((a * -1).sort().to_numpy(), np.sort(-values))
                np.testing.assert_array_equal(sb.unique(a).to_numpy(), np.unique(values))
                np.testing.assert_array_equal(ctx.zeros(30, "i32").sort().to_numpy(), np.zeros(30, np.int32))
                self.assertEqual(ctx.asarray(np.empty(0, np.int32)).sort().to_numpy().size, 0)
                blank = ctx._blank(12, "f32")
                np.testing.assert_array_equal(blank.argsort().to_numpy(), np.arange(12, dtype=np.int32))

    def test_below_the_host_limit_the_answer_is_the_same(self):
        values = samples(100, 3)["f32"]
        for backend in CARDS:
            with self.subTest(backend), mock.patch.dict(tables.HOST_ROWS, {backend: 1000}), \
                    sb.Context(backend) as ctx:
                same_bits(self, ctx.asarray(values).sort().to_numpy(), host_answers(values, False)[0])

    def test_result_outlives_its_input_and_memory_does_not_grow(self):
        for backend in CARDS:
            with self.subTest(backend), on_card(backend), sb.Context(backend, verify=False) as ctx:
                a = ctx.asarray(samples(4096, 4)["i32"])
                kept = a.sort()
                want = np.sort(a.to_numpy())
                del a
                gc.collect()
                ctx.asarray([1, 2, 3])          # frees what the dead arrays held
                np.testing.assert_array_equal(kept.to_numpy(), want)
                held = []
                for turn in range(30):
                    values = samples(4096, 100 + turn)["i32"]
                    np.testing.assert_array_equal(ctx.asarray(values).sort().to_numpy(), np.sort(values))
                    gc.collect()
                    held.append(ctx.usage()["gpu" if backend == "gpu" else "vulkan"]["used"])
                self.assertLessEqual(held[-1], held[5])

    def test_threads_sharing_a_context(self):
        for backend in CARDS:
            with self.subTest(backend), on_card(backend), sb.Context(backend, verify=False) as ctx:
                failures = []

                def work(seed):
                    try:
                        for turn in range(5):
                            values = samples(2000, seed * 10 + turn)["i32"]
                            got = (ctx.asarray(values) + seed).sort().to_numpy()
                            np.testing.assert_array_equal(got, np.sort(values + seed))
                    except BaseException as error:      # reported on the main thread
                        failures.append(error)

                threads = [threading.Thread(target=work, args=(seed,)) for seed in range(6)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                self.assertEqual(failures, [])

    def test_closed_context_and_several_cards(self):
        values = samples(3000, 5)["i32"]
        for backend in CARDS:
            with self.subTest(backend), on_card(backend):
                ctx = sb.Context(backend)
                a = ctx.asarray(values)
                ctx.close()
                with self.assertRaises(sb.SynbitError):
                    a.sort()
                with sb.Context(backend, devices=[0, 0], min_part=64) as two:
                    np.testing.assert_array_equal(two.asarray(values).sort().to_numpy(), np.sort(values))


if __name__ == "__main__":
    unittest.main()
