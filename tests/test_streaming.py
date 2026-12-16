"""Blocks over chunked data: same results as one pass, and the reader thread cleans up."""
import tempfile
import unittest.mock
import unittest
from pathlib import Path

import numpy as np

from machine import BACKENDS
from synbit import columns, streaming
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

    def test_auto_rows_depends_only_on_the_length_and_equals_one_pass(self):
        flow = Flow("i32").filter("x > -500").map("x * 3")
        floats = Flow("f32").map("x * x")
        small = unittest.mock.patch.object(streaming, "AUTO_ROWS", 1500)
        for backend in BACKENDS:
            self.assertEqual(streaming.reduce(flow, self.ints, rows="auto", backend=backend),
                             flow.reduce(self.ints, "add", backend), backend)
            with small:   # several chunks: the same fold as rows=1500, bit for bit
                got = streaming.reduce(floats, self.floats, rows="auto", backend=backend)
                want = streaming.reduce(floats, self.floats, rows=1500, backend=backend)
                self.assertEqual(np.float32(got).view(np.uint32), np.float32(want).view(np.uint32), backend)
                self.assertEqual(streaming.count(flow, self.ints, rows="auto", backend=backend),
                                 flow.count(self.ints, backend))

    def test_auto_rows_on_empty_input_and_bad_words(self):
        flow = Flow("i32")
        self.assertEqual(streaming.count(flow, np.empty(0, np.int32), rows="auto", backend="cpu"), 0)
        with self.assertRaises(BlockError):
            streaming.count(flow, self.ints, rows="fast", backend="cpu")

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

    def test_a_column_file_gives_the_same_answers_as_memory(self):
        flow = Flow("i32").filter("x > -500").map("x * 3")
        kept = flow.collect(self.ints, "cpu")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.sbcl"
            columns.write(path, {"v": self.ints, "w": self.floats})
            column = columns.ColumnRef(path, "v")
            for backend in BACKENDS:
                uncached = {"gpu": ((True, 2),), "vulkan": ((True, 0), (True, 2))}.get(backend, ())
                for direct, ahead in ((False, 0), (False, 2)) + uncached:
                    with self.subTest(backend=backend, direct=direct, ahead=ahead):
                        opts = dict(rows=1500, backend=backend, direct=direct, ahead=ahead)
                        np.testing.assert_array_equal(streaming.collect(flow, column, **opts), kept)
                        self.assertEqual(streaming.count(flow, column, **opts), kept.size)
                        self.assertEqual(streaming.reduce(flow, column, "add", **opts),
                                         flow.reduce(self.ints, "add", backend))
            np.testing.assert_array_equal(
                streaming.collect(Flow("f32"), columns.ColumnRef(path, "w"), rows=1500, backend="cpu"),
                self.floats)

    def test_a_path_gives_the_bits_of_the_same_array_in_memory(self):
        # Vulkan reads a path straight into the card's upload buffer, CUDA through FileReader:
        # each chunk must still hold the same values as the array in memory, short last chunk too.
        ints, floats = Flow("i32").filter("x > -500").map("x * 3"), Flow("f32").map("x * x")
        with tempfile.TemporaryDirectory() as folder:
            int_path, float_path = Path(folder) / "i.npy", Path(folder) / "f.npy"
            np.save(int_path, self.ints)
            np.save(float_path, self.floats)
            for backend in BACKENDS:
                for rows in (1500, 4096, 20_000):
                    with self.subTest(backend=backend, rows=rows):
                        opts = dict(rows=rows, backend=backend)
                        for op in ("add", "min", "max"):
                            self.assertEqual(streaming.reduce(ints, int_path, op, **opts),
                                             streaming.reduce(ints, self.ints, op, **opts))
                        got = streaming.reduce(floats, float_path, "add", **opts)
                        want = streaming.reduce(floats, self.floats, "add", **opts)
                        self.assertEqual(F32(got).view(np.uint32), F32(want).view(np.uint32))
                        np.testing.assert_array_equal(streaming.collect(ints, int_path, **opts),
                                                      ints.collect(self.ints, "cpu"))

    def test_stopping_a_vulkan_file_stream_early_ends_the_read_started_ahead(self):
        # After the first chunk Rust is already reading the next ones in threads. Closing
        # the stream must wait for them: the file can then be deleted and a new stream works.
        if "vulkan" not in BACKENDS:
            self.skipTest("no Vulkan device")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "i.npy"
            np.save(path, self.ints)
            data = np.load(path, mmap_mode="r")
            stream = streaming._vulkan_file(data, "i32", 1500, 3)
            with next(stream):
                pass
            stream.close()
            del data
            path.unlink()                 # Windows refuses while a handle is still open
            np.save(path, self.floats)
            flow = Flow("f32").map("x * x")
            got = streaming.reduce(flow, path, "add", rows=1500, backend="vulkan")
            want = streaming.reduce(flow, self.floats, "add", rows=1500, backend="vulkan")
            self.assertEqual(F32(got).view(np.uint32), F32(want).view(np.uint32))

    def test_vulkan_file_reads_ahead_any_depth_and_survives_a_change_of_order(self):
        if "vulkan" not in BACKENDS:
            self.skipTest("no Vulkan device")
        flow = Flow("i32").map("x ^ 77")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "i.npy"
            np.save(path, self.ints)
            want = streaming.reduce(flow, self.ints, "add", rows=1500, backend="cpu")
            for ahead in (0, 1, 2, 5, 40):
                with self.subTest(ahead=ahead):
                    self.assertEqual(streaming.reduce(flow, path, "add", rows=1500, backend="vulkan",
                                                      ahead=ahead), want)
            # Announce chunks 1 and 2, then ask for 2 and 0: both reads ahead are dropped
            # (the one for 2 too, since 1 was skipped) and each range is read as asked.
            data = np.load(path, mmap_mode="r")
            device = streaming._device("vulkan")
            offset = data.offset
            with device.lock:
                buffer = device.shared._new(4 * 1500)
            try:
                for start, upcoming in ((0, [[offset + 6000, 1500], [offset + 12000, 1500]]),
                                        (3000, [[offset + 18000, 1500]]), (0, []), (1500, [[offset, 1500]])):
                    with device.lock:
                        device._call("upload_file", id=buffer, path=str(path), offset=offset + 4 * start,
                                     words=1500, next=upcoming)
                    np.testing.assert_array_equal(device.download(buffer, 1500).view(np.int32),
                                                  self.ints[start:start + 1500])
            finally:
                with device.lock:
                    device._call("upload_end")
                    device.free(buffer)
            del data

    def test_vulkan_direct_reads_see_a_file_just_written(self):
        # Uncached reads cover whole 4 KiB sectors around each chunk: chunk starts off a sector,
        # a file end inside one and a file still in the cache (just written) must not matter.
        if "vulkan" not in BACKENDS:
            self.skipTest("no Vulkan device")
        flow = Flow("i32").map("x ^ 77")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "i.npy"
            for size, rows in ((6000, 1500), (6000, 1499), (6000, 10_000), (3, 2), (1, 1)):
                values = self.ints[:size] * 7 + size
                np.save(path, values)
                with self.subTest(size=size, rows=rows):
                    for ahead in (0, 2):
                        got = streaming.reduce(flow, path, "add", rows=rows, backend="vulkan",
                                               ahead=ahead, direct=True)
                        self.assertEqual(got, flow.reduce(values, "add", "cpu"))
                    np.testing.assert_array_equal(
                        streaming.collect(Flow("i32"), path, rows=rows, backend="vulkan", direct=True), values)
                path.unlink()

    def test_a_column_that_cannot_be_streamed_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.sbcl"
            columns.write(path, {"v": self.ints, "gappy": (self.ints, self.ints > 0)})
            for ref, flow in ((columns.ColumnRef(path, "gappy"), Flow("i32")),
                              (columns.ColumnRef(path, "nope"), Flow("i32")),
                              (columns.ColumnRef(path, "v"), Flow("f32")),
                              (columns.ColumnRef(Path(folder) / "missing.sbcl", "v"), Flow("i32"))):
                with self.subTest(column=ref.name, path=str(ref.path)):
                    with self.assertRaises((BlockError, OSError)):
                        streaming.reduce(flow, ref, backend="cpu")
            damaged = bytearray(path.read_bytes())
            damaged[30] ^= 0xFF
            path.write_bytes(damaged)
            with self.assertRaises(BlockError):
                streaming.reduce(Flow("i32"), columns.ColumnRef(path, "v"), backend="cpu")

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
