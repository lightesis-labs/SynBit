"""Regressions at the boundary between file readers and Flow."""
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from machine import BACKENDS, needs
from synbit import streaming
from synbit.blocks import BlockError, Flow
from synbit.fileio import FileReader


class FlowStreamTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "data.npy"
        self.data = np.arange(-2050, 2053, dtype=np.int32)
        np.save(self.path, self.data)

    def test_unaligned_file_and_partial_tail(self):
        flow = Flow("i32").filter("x > 0").map("x * x")
        expected = self.data[self.data > 0] ** 2
        for backend in BACKENDS:
            for direct in (False, True) if backend == "gpu" else (False,):
                with self.subTest(backend=backend, direct=direct):
                    opts = dict(rows=1025, backend=backend, direct=direct)
                    got = streaming.collect(flow, self.path, **opts)
                    np.testing.assert_array_equal(got, expected)
                    self.assertEqual(streaming.count(flow, self.path, **opts), len(expected))
                    self.assertEqual(streaming.reduce(flow, self.path, **opts),
                                     int(expected.sum(dtype=np.int32)))
                    self.assertEqual(streaming.reduce(flow, self.path, "min", **opts), 1)

    @needs("gpu")
    def test_cuda_file_avoids_standard_upload_and_honors_output_type(self):
        flow = Flow("i32").map("f32(x)", "f32")
        out = np.empty(len(self.data), np.float32)
        with patch("synbit.blocks._upload", side_effect=AssertionError("second upload")):
            n = streaming.collect(flow, self.path, rows=1280, backend="gpu", out=out)
        self.assertEqual(n, self.data.size)
        np.testing.assert_array_equal(out, self.data)

    def test_mapped_views_are_read_as_seen_by_the_caller(self):
        data = np.load(self.path, mmap_mode="c")
        data[-1] = 42
        view = data[::-3]
        for backend in BACKENDS:
            for ahead in (0, 1, 2):
                got = streaming.collect(Flow("i32"), view, rows=513, backend=backend, ahead=ahead)
                np.testing.assert_array_equal(got, view)

    def test_prefetch_actually_reads_and_can_stop_before_last_chunk(self):
        data = np.load(self.path, mmap_mode="r")
        with closing(streaming._chunks(data, 2052, 1)) as chunks:
            first = next(chunks)
            self.assertFalse(np.shares_memory(first, data))
            np.testing.assert_array_equal(first, self.data[:2052])
        with closing(streaming._chunks(self.data, 2052, 1)) as chunks:
            self.assertTrue(np.shares_memory(next(chunks), self.data))

    @needs("gpu")
    def test_reader_failure_and_early_consumer_failure_release_buffers(self):
        opts = dict(rows=1024, backend="gpu")
        flow = Flow("i32")
        with patch.object(FileReader, "_load", side_effect=OSError("read failed")):
            with self.assertRaisesRegex(OSError, "read failed"):
                streaming.reduce(flow, self.path, **opts)
        with self.assertRaisesRegex(BlockError, "too small"):
            streaming.collect(flow, self.path, out=np.empty(1024, np.int32), **opts)
        self.assertEqual(streaming.reduce(flow, self.path, **opts), self.data.sum())

    def test_consumer_failure_closes_the_running_host_reader(self):
        before = set(threading.enumerate())
        original_collect = Flow.collect

        def collect_while_reader_is_active(flow, *args, **kwargs):
            self.assertTrue(set(threading.enumerate()) - before)
            return original_collect(flow, *args, **kwargs)

        with patch.object(Flow, "collect", collect_while_reader_is_active):
            with self.assertRaisesRegex(BlockError, "too small"):
                streaming.collect(Flow("i32"), self.path, rows=2052, ahead=1, backend="cpu",
                                  out=np.empty(1, np.int32))
        self.assertFalse(set(threading.enumerate()) - before)

    def test_strided_output_must_have_distinct_elements(self):
        flow = Flow("i32")
        for stride in (0, 1, 2):
            out = np.ndarray((6,), np.int32, buffer=bytearray(24), strides=(stride,))
            with self.assertRaisesRegex(BlockError, "overlap"):
                streaming.collect(flow, self.data[:6], rows=2, out=out)
        out = np.empty(12, np.int32)[::-2]
        streaming.collect(flow, self.data[:6], rows=2, out=out)
        np.testing.assert_array_equal(out, self.data[:6])

    def test_invalid_output_and_options_fail_even_on_empty_input(self):
        flow = Flow("i32")
        for opts in (dict(backend="unknown"), dict(ahead=-1), dict(rows=0.5),
                     dict(direct=True), dict(out=np.empty(0, np.uint8)),
                     dict(out=np.empty((1, 1), np.int32))):
            with self.assertRaises(BlockError):
                streaming.collect(flow, self.data[:0], **opts)
        with self.assertRaises(BlockError):
            streaming.collect(flow, self.data, out=self.data[::-1])
        out = np.load(self.path, mmap_mode="r+")
        with self.assertRaises(BlockError):
            streaming.collect(flow, self.path, out=out[::-1])
        np.testing.assert_array_equal(out, self.data)


if __name__ == "__main__":
    unittest.main()
