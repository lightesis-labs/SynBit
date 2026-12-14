"""Blocks over chunked data: same results as one pass, and the reader thread cleans up."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from machine import BACKENDS
from synbit import streaming
from synbit.blocks import BlockError, Flow

F32 = np.float32


class StreamingTest(unittest.TestCase):
    rng = np.random.default_rng(2026)
    ints = rng.integers(-1000, 1000, 10_007).astype(np.int32)
    floats = rng.normal(size=10_007).astype(F32)

    def test_integer_results_equal_one_pass_on_every_backend(self):
        flow = Flow("i32").filter("x > -500").map("x * 3")
        for backend in BACKENDS:
            for op in ("add", "min", "max"):
                self.assertEqual(streaming.reduce(flow, self.ints, op, rows=1500, backend=backend),
                                 flow.reduce(self.ints, op, backend), (backend, op))
            self.assertEqual(streaming.count(flow, self.ints, rows=1500, backend=backend),
                             flow.count(self.ints, backend))

    def test_wrapping_sum_equals_one_pass(self):
        big = np.full(5000, 2_000_000_000, np.int32)
        flow = Flow("i32")
        self.assertEqual(streaming.reduce(flow, big, rows=700, backend="cpu"), flow.reduce(big, "add", "cpu"))

    def test_float_sum_is_the_chunk_order_fold_and_the_same_on_every_backend(self):
        flow = Flow("f32").map("x * x")
        expected = F32(0)
        for begin in range(0, self.floats.size, 1500):
            expected = F32(expected + F32(flow.reduce(self.floats[begin:begin + 1500], "add", "ref")))
        for backend in BACKENDS:
            got = streaming.reduce(flow, self.floats, "add", rows=1500, backend=backend)
            self.assertEqual(np.float32(got).view(np.uint32), expected.view(np.uint32), backend)

    def test_collect_equals_one_pass(self):
        flow = Flow("f32").filter("x > 0.5").map("x + 1.0")
        for backend in BACKENDS:
            np.testing.assert_array_equal(streaming.collect(flow, self.floats, rows=999, backend=backend),
                                          flow.collect(self.floats, backend))

    def test_nothing_kept(self):
        flow = Flow("i32").filter("x > 5000")
        self.assertIsNone(streaming.reduce(flow, self.ints, "max", rows=2000, backend="cpu"))
        self.assertEqual(streaming.reduce(flow, self.ints, "add", rows=2000, backend="cpu"), 0)
        self.assertEqual(streaming.collect(flow, self.ints, rows=2000, backend="cpu").size, 0)
        self.assertEqual(streaming.reduce(flow, self.ints[:0], "add", backend="cpu"), 0)

    def test_a_file_is_read_in_chunks_and_the_result_goes_to_a_file(self):
        flow = Flow("i32").filter("x > 0")
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "in.npy"
            np.save(source, self.ints)
            self.assertEqual(streaming.reduce(flow, source, rows=1234, backend="cpu"),
                             flow.reduce(self.ints, "add", "cpu"))
            kept = flow.collect(self.ints, "cpu")
            out = np.lib.format.open_memmap(Path(folder) / "out.npy", "w+", np.int32, (self.ints.size,))
            count = streaming.collect(flow, source, rows=1234, backend="cpu", out=out)
            np.testing.assert_array_equal(out[:count], kept)
            small = np.zeros(1, np.int32)
            with self.assertRaises(BlockError):
                streaming.collect(flow, source, rows=1234, backend="cpu", out=small)
            del out

    def test_bad_requests(self):
        for call in (lambda: streaming.reduce(Flow("i32").map("x + i"), self.ints, backend="cpu"),
                     lambda: streaming.reduce(Flow("f32"), self.ints, backend="cpu"),
                     lambda: streaming.reduce(Flow("i32"), self.ints, rows=0, backend="cpu"),
                     lambda: streaming.reduce(Flow("i32"), self.ints, "mean", backend="cpu"),
                     lambda: streaming.reduce(Flow("i32"), self.ints.reshape(-1, 1)[:10000], backend="cpu"),
                     lambda: streaming.reduce(Flow("i32"), "no such file.npy", backend="cpu")):
            with self.assertRaises((BlockError, OSError)):
                call()

    def test_float_sum_propagates_nan_on_every_backend(self):
        flow = Flow("f32")
        for values in ([np.nan, 1.0], [np.inf, -np.inf]):
            data = np.array(values, dtype=F32)
            for backend in BACKENDS:
                with self.subTest(values=values, backend=backend):
                    self.assertTrue(np.isnan(streaming.reduce(flow, data, rows=1, backend=backend)))


if __name__ == "__main__":
    unittest.main()
