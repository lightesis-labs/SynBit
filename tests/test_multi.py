"""Splitting blocks over several cards must not change a bit.

One card listed several times stands in for several cards: the cutting, the threads and the
putting together are the same. Speed with real separate cards is not covered here.
"""
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np

from machine import CARDS, needs
from synbit import multi
from synbit.blocks import BlockError, Flow, _Vulkan, execute, put, reduce_plan
from synbit.multi import Cards

PART = 100


def values(kind, n, seed=2026):
    rng = np.random.default_rng(seed)
    if kind == "f32":   # magnitudes far apart: adding in another order gives other bits
        return (rng.standard_normal(n) * 10.0 ** rng.integers(-3, 6, n)).astype(np.float32)
    if kind == "i32":
        return rng.integers(-2**31, 2**31, n, dtype=np.int64).astype(np.int32)
    return rng.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32)


def bits(x):
    return None if x is None else np.asarray(x).tobytes()


FLOWS = [Flow("f32"), Flow("f32").filter("x > 0.0").map("x * x"), Flow("i32").map("x * 3"),
         Flow("u32").filter("x > u32(1000)"), Flow("i32").filter("x > 0").filter("x < 100000000")]
SIZES = [1, 2, 3 * PART - 1, 3 * PART, 1234, 5000]


class SameBits(unittest.TestCase):
    def cards(self, backend):
        return Cards(backend, devices=[0, 0, 0], min_part=PART)

    def test_reduce_and_count(self):
        for backend in CARDS:
            cards = self.cards(backend)
            for flow in FLOWS:
                for n in SIZES:
                    data = values(flow.dtype, n)
                    for op in ("add", "min", "max"):
                        for threads, fan in ((65536, 32), (7, 2), (PART + 1, 5)):
                            with self.subTest(backend=backend, flow=flow, n=n, op=op, threads=threads):
                                want = flow.reduce(data, op, backend, threads, fan)
                                got = cards.reduce(flow, data, op, threads, fan)
                                self.assertEqual(bits(got), bits(want))
                    self.assertEqual(cards.count(flow, data), flow.count(data, "cpu"))

    def test_float_sum_depends_on_order_and_matches_the_reference(self):
        data = values("f32", 3000)
        flow = Flow("f32")
        want = flow.reduce(data, "add", "ref", threads=64)
        in_runs = np.float32(0)
        for start in range(0, data.size, 1000):
            in_runs += np.float32(flow.reduce(data[start:start + 1000], "add", "cpu", threads=64))
        self.assertNotEqual(bits(np.float32(want)), bits(in_runs))   # the data tells orders apart
        for backend in CARDS:
            got = self.cards(backend).reduce(flow, data, "add", threads=64)
            self.assertEqual(bits(got), bits(want))

    def test_scan_and_collect(self):
        for backend in CARDS:
            cards = self.cards(backend)
            for flow in FLOWS:
                for n in SIZES:
                    data = values(flow.dtype, n)
                    for chunk in (2, 8, 700):
                        with self.subTest(backend=backend, flow=flow, n=n, chunk=chunk):
                            self.assertEqual(
                                bits(cards.collect(flow, data, chunk)),
                                bits(np.asarray(flow.collect(data, backend, chunk))))
                            if flow.filters:
                                continue
                            for op, inclusive in (("add", True), ("add", False), ("max", True)):
                                self.assertEqual(
                                    bits(cards.scan(flow, data, op, inclusive, chunk)),
                                    bits(np.asarray(flow.scan(data, op, inclusive, backend, chunk))))

    def test_nan_and_infinity(self):
        data = values("f32", 2000)
        data[::97], data[5::191], data[7::211] = np.nan, np.inf, -np.inf
        flow = Flow("f32")
        for backend in CARDS:
            cards = self.cards(backend)
            for op in ("add", "min", "max"):
                self.assertEqual(bits(cards.reduce(flow, data, op)),
                                 bits(flow.reduce(data, op, backend)))
            self.assertEqual(bits(cards.scan(flow, data)),
                             bits(np.asarray(flow.scan(data, backend=backend))))

    def test_empty_and_nothing_kept(self):
        empty = np.empty(0, np.int32)
        none = Flow("i32").filter("x > 0")
        for backend in CARDS:
            cards = self.cards(backend)
            for data in (empty, np.full(1000, -1, np.int32)):
                self.assertEqual(cards.reduce(none, data), 0)
                self.assertIsNone(cards.reduce(none, data, "min"))
                self.assertIsNone(cards.reduce(none, data, "max"))
                self.assertEqual(cards.count(none, data), 0)
                self.assertEqual(cards.collect(none, data).size, 0)
            self.assertEqual(cards.scan(Flow("i32"), empty).size, 0)


class Sharing(unittest.TestCase):
    def test_every_card_gets_parts(self):
        data = values("i32", 5000)
        for backend in CARDS:
            for call in ("reduce", "collect", "scan"):
                cards = Cards(backend, devices=[0, 0, 0], min_part=PART)
                getattr(cards, call)(Flow("i32"), data)
                with self.subTest(backend=backend, call=call):
                    self.assertTrue(all(cards.parts_run), cards.parts_run)

    @needs("gpu")
    def test_position_and_small_inputs_stay_on_one_card(self):
        data = values("i32", 5000)
        flow = Flow("i32").filter("i < 4000").map("x + i32(i)")
        cards = Cards("gpu", devices=[0, 0], min_part=PART)
        self.assertEqual(cards.reduce(flow, data), flow.reduce(data, "add", "cpu"))
        self.assertEqual(bits(cards.collect(flow, data)), bits(flow.collect(data, "cpu")))
        self.assertEqual(cards.parts_run[1], 0)
        small = Cards("gpu", devices=[0, 0], min_part=data.size)
        small.reduce(Flow("i32"), data)
        self.assertEqual(small.parts_run, [1, 0])

    def test_many_callers_at_once(self):
        flow = Flow("f32").map("x * 2.0")
        arrays = [values("f32", 2000 + 101 * k, seed=k) for k in range(8)]
        for backend in CARDS:
            cards = Cards(backend, devices=[0, 0], min_part=PART)
            with ThreadPoolExecutor(8) as pool:
                got = list(pool.map(lambda a: (cards.reduce(flow, a), cards.scan(flow, a)), arrays))
            for data, (total, running) in zip(arrays, got):
                self.assertEqual(bits(total), bits(flow.reduce(data, "add", backend)))
                self.assertEqual(bits(running), bits(np.asarray(flow.scan(data, backend=backend))))

    @needs("vulkan")
    def test_two_vulkan_contexts_at_once(self):
        flow = Flow("i32").map("x * 7")
        data = values("i32", 100_000)
        want = flow.reduce(data, "add", "cpu")
        first, second = _Vulkan(), _Vulkan()

        def work(card):
            for _ in range(20):
                plan = reduce_plan(flow, data.size, "add")
                got = execute(plan, multi._upload(card, data.view(np.uint32)), "vulkan")
                self.assertEqual(int(got.view(np.int32)[0]), want)

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(work, (first, second)))

    @needs("gpu")
    def test_one_failing_card_fails_the_call(self):
        data = values("i32", 5000)
        cards = Cards("gpu", devices=[0, 0], min_part=PART)
        real, seen = multi._on_card, []

        def breaking(card, plan, piece):
            seen.append(1)
            if len(seen) == 2:
                raise RuntimeError("card lost")
            return real(card, plan, piece)

        with mock.patch.object(multi, "_on_card", breaking):
            with self.assertRaisesRegex(RuntimeError, "card lost"):
                cards.collect(Flow("i32"), data)
        self.assertEqual(bits(cards.collect(Flow("i32"), data)), bits(data))


class Choosing(unittest.TestCase):
    def test_default_prefers_graphics_cards(self):
        found = [{"name": n, "kind": k} for n, k in
                 (("a", "cpu"), ("b", "integrated"), ("c", "discrete"), ("d", "discrete"))]
        self.assertEqual(multi._default_devices(found), [2, 3])
        self.assertEqual(multi._default_devices(found[:2]), [1])
        self.assertEqual(multi._default_devices(found[:1]), [0])
        self.assertEqual(multi._default_devices([]), [])

    def test_lists_this_machine(self):
        for backend in CARDS:
            found = multi.listed_devices(backend)
            self.assertTrue(found and all(d["name"] for d in found))
            cards = Cards(backend)
            self.assertEqual(cards.names, [found[i]["name"] for i in cards.devices])

    @needs("gpu")
    def test_refuses_bad_choices_and_inputs(self):
        with self.assertRaises(BlockError):
            Cards("cpu")
        for devices in ([], [99], [-1], ["0"]):
            with self.subTest(devices=devices), self.assertRaises(BlockError):
                Cards("gpu", devices=devices)
        for keyword in ({"min_part": 0}, {"parts": 0}):
            with self.assertRaises(BlockError):
                Cards("gpu", **keyword)
        cards = Cards("gpu", devices=[0, 0], min_part=PART)
        flow, data = Flow("i32"), values("i32", 1000)
        bad = [lambda: cards.reduce(flow, data.astype(np.float32)),
               lambda: cards.reduce(flow, data.reshape(10, 100)),
               lambda: cards.reduce(flow, put(data, "gpu")),
               lambda: cards.reduce("x", data),
               lambda: cards.reduce(flow, data, "mul"),
               lambda: cards.reduce(flow, data, threads=0),
               lambda: cards.scan(flow.filter("x > 0"), data),
               lambda: cards.scan(flow, data, chunk=0),
               lambda: cards.collect(flow, data, chunk=1),
               lambda: flow.scan(data, chunk=1)]
        for number, call in enumerate(bad):
            with self.subTest(number=number), self.assertRaises(BlockError):
                call()
        with self.assertRaises(Exception):
            cards.reduce(flow.map("x % 1.5"), data)
        self.assertEqual(cards.parts_run, [0, 0])


if __name__ == "__main__":
    unittest.main()
