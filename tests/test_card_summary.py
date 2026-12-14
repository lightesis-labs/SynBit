"""The summary taken on the card must be the one taken from the downloaded result, bit for bit."""
import json
import unittest
from unittest import mock

import numpy as np

from synbit import agent, card_summary

SAME = {dtype: f"def k(t: index, a: {dtype}s) -> {dtype}:\n    return a[t]\n" for dtype in agent.DTYPES}
SIZES = (513, 640, 4096, 65537, 1 << 20)     # above the sampled check, around block boundaries


def _gpu_missing():
    with agent.Session() as session:
        reply = session.run("def one(t: index) -> i32:\n    return 1\n", 1, backend="gpu", verify=False)
    return None if reply["ok"] else reply["err"]


def _text(reply):
    """As a caller sees it: JSON tells -0.0 from 0.0 and keeps every digit of a float."""
    return json.dumps({"stats": reply["stats"], "head": reply["head"]}, allow_nan=False)


def _spread(rng, n):
    """Floats of very different sizes, so another order of addition changes the sum."""
    return (rng.standard_normal(n) * 10.0 ** rng.integers(-20, 20, n)).astype(np.float32)


class CardSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        error = _gpu_missing()
        if error:
            raise unittest.SkipTest(error)

    def setUp(self):
        self.s = agent.Session()
        self.addCleanup(self.s.close)
        small = mock.patch.object(card_summary, "MIN_VALUES", card_summary.LANES)
        small.start()
        self.addCleanup(small.stop)

    def check(self, values, dtype, downloaded=False, **options):
        """downloaded: the card cannot give NumPy's bits, so the reply must come from a download."""
        h = self.s.put(values, dtype)["h"]
        reply = self.s.run(SAME[dtype], len(values), [h], backend="gpu", **options)
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(reply["out"] not in self.s._remote, downloaded)
        got = _text(reply)
        out = self.s.read(reply["out"])
        np.testing.assert_array_equal(out.view(np.uint32), np.asarray(values).view(np.uint32))
        self.assertEqual(got, _text(agent._summary(out)))
        return reply

    def test_integers(self):
        rng = np.random.default_rng(1)
        for dtype, kind in (("i32", np.int32), ("u32", np.uint32)):
            info = np.iinfo(kind)
            for n in SIZES:
                with self.subTest(dtype=dtype, n=n):
                    self.check(rng.integers(info.min, info.max, n, kind, endpoint=True), dtype)
                    self.check(np.full(n, info.max, kind), dtype)     # sum far beyond 32 bits

    def test_floats_add_in_the_same_order_as_numpy(self):
        rng = np.random.default_rng(2)
        for n in SIZES:
            with self.subTest(n=n):
                self.check(_spread(rng, n), "f32")
                self.check(rng.random(n).astype(np.float32), "f32", verify=False)
        self.assertTrue(card_summary._numpy_sums_as_assumed())

    def test_small_blocks_on_the_card(self):
        rng = np.random.default_rng(3)
        for n in (*range(8, 40), 127, 128, 129, 255, 256, 257, 300):
            with self.subTest(n=n):
                self.check(_spread(rng, n), "f32", verify=False)

    def test_zeros_subnormals_and_values_without_a_number(self):
        n = 2048
        tiny = np.full(n, 1e-44, np.float32)
        only_minus = np.full(n, -0.0, np.float32)
        mixed = np.where(np.arange(n) % 2, 0.0, -0.0).astype(np.float32)
        below = mixed.copy()
        below[0] = -1.0                 # both zeros present, but neither is the minimum
        below[1] = 1.0
        odd = _spread(np.random.default_rng(4), n)
        odd[[0, 700, -1]] = np.inf, np.nan, -np.inf
        for name, values, downloaded in (
                ("tiny", tiny, False), ("minus", only_minus, False), ("mixed", mixed, True),
                ("below", below, False), ("plus", np.zeros(n, np.float32), False), ("nonfinite", odd, True),
                ("none finite", np.full(n, np.nan, np.float32), True)):
            with self.subTest(name):
                self.check(values, "f32", downloaded)

    def test_without_summary_the_result_is_not_read(self):
        values = np.arange(1000, dtype=np.int32)
        h = self.s.put(values)["h"]
        reply = self.s.run(SAME["i32"], 1000, [h], backend="gpu", stats=False)
        self.assertIn(reply["out"], self.s._remote)
        again = self.s.run(SAME["i32"], 1000, [h], backend="gpu")     # cached, summary added now
        self.assertEqual((again["cached"], again["stats"]["sum"]), (True, int(values.sum())))

    def test_the_next_call_uses_the_result(self):
        h = self.s.put(list(range(1000)))["h"]
        first = self.s.run(SAME["i32"], 1000, [h], backend="gpu")
        twice = self.s.run("def k(t: index, a: i32s) -> i32:\n    return a[t] * 2\n", 1000, [first["out"]],
                           backend="gpu")
        self.assertEqual(twice["stats"]["sum"], 999000)

    def test_a_failed_check_keeps_no_result(self):
        h = self.s.put(list(range(1000)))["h"]
        with mock.patch.object(agent, "_same_bits", return_value=False):
            reply = self.s.run(SAME["i32"], 1000, [h], backend="gpu")
        self.assertEqual(reply["stage"], "verify")
        self.assertEqual(self.s._remote, {})

    def test_a_failed_check_leaves_an_earlier_result_alone(self):
        h = self.s.put(list(range(1000)))["h"]
        first = self.s.run(SAME["i32"], 1000, [h], backend="gpu", verify=False, stats=False)
        with mock.patch.object(agent, "_same_bits", return_value=False):
            reply = self.s.run(SAME["i32"], 1000, [h], backend="gpu")
        self.assertEqual(reply["stage"], "verify")
        np.testing.assert_array_equal(self.s.read(first["out"]), np.arange(1000, dtype=np.int32))

    def test_cases_that_still_download(self):
        h = self.s.put(list(range(1000)))["h"]
        write = "def k(t: index, a: i32s) -> i32:\n    a[t] = a[t] + 1\n    return t\n"
        for reply in (self.s.run(SAME["i32"], 1000, [h], backend="gpu", verify="full"),
                      self.s.run(write, 1000, [h], backend="gpu")):
            self.assertTrue(reply["ok"], reply)
            self.assertNotIn(reply["out"], self.s._remote)


if __name__ == "__main__":
    unittest.main()
