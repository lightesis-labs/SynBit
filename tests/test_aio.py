"""Calling blocks without waiting: same values as the direct call, errors and cancels reach the caller."""
import asyncio
import threading
import time
import unittest

import numpy as np

from machine import CARDS
from synbit import aio
from synbit.blocks import BlockError, Flow


class AioTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def tearDown(self):
        aio.shutdown()

    def test_awaited_blocks_give_the_direct_values(self):
        data = self.rng.integers(0, 100, 20_000, dtype=np.int32)
        flows = [Flow("i32").map("x * 2"), Flow("i32").filter("x > 30"), Flow("i32").map("x + 5")]
        want = [f.reduce(data, "add", backend="cpu") for f in flows]

        async def main():
            return await aio.gather(*[(f.reduce, data, "add", "cpu") for f in flows])

        self.assertEqual(asyncio.run(main()), want)
        for card in CARDS:
            got = asyncio.run(aio.gather(*[(f.reduce, data, "add", card) for f in flows]))
            self.assertEqual(got, want)

    def test_a_loop_keeps_running_while_a_call_waits(self):
        release = threading.Event()
        ticks = []

        async def main():
            async def tick():
                while not release.is_set():
                    ticks.append(1)
                    await asyncio.sleep(0.005)
            ticker = asyncio.create_task(tick())
            await aio.run(lambda: (time.sleep(0.15), release.set()))
            await ticker

        asyncio.run(main())
        self.assertGreater(len(ticks), 5)

    def test_an_error_is_raised_where_it_is_awaited(self):
        flow = Flow("i32").map("x * 2")
        with self.assertRaises(BlockError):
            asyncio.run(aio.run(flow.reduce, np.zeros(4, np.int32), "nonsense"))

    def test_a_queued_call_can_be_cancelled_and_a_running_one_finishes(self):
        aio.shutdown()
        aio.pool(1)
        started, release = threading.Event(), threading.Event()
        first = aio.submit(lambda: (started.set(), release.wait(5), "done")[2])
        second = aio.submit(lambda: "never")
        self.assertTrue(started.wait(5))
        self.assertTrue(second.cancel())
        self.assertFalse(first.cancel())
        release.set()
        self.assertEqual(first.result(5), "done")
        self.assertTrue(second.cancelled())

    def test_shutdown_then_use_makes_a_new_pool(self):
        self.assertEqual(aio.submit(lambda: 1).result(5), 1)
        aio.shutdown()
        self.assertEqual(aio.submit(lambda: 2).result(5), 2)


if __name__ == "__main__":
    unittest.main()
