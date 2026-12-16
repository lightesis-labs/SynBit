from __future__ import annotations  # `index` and `i32s` in the kernel are not Python names

import os
import pathlib
import struct
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import numpy as np
from machine import needs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synbit import columns  # noqa: E402
from synbit.columns import ColumnsError, Table  # noqa: E402

ROWS = 10_001  # not a multiple of 32, of a word or of a sector


DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FIXTURE = os.path.join(DATA, "sample.sbcl")
FIXTURE_V1 = os.path.join(DATA, "sample_v1.sbcl")  # written by format version 1: still read, without chunk bounds
FIXTURE_ZONE_ROWS = 16


def fixture_table():
    """The small table rust/src/columns.rs also builds; both must write FIXTURE byte for byte
    (with FIXTURE_ZONE_ROWS). Its last three columns exercise the bounds: a chunk with no present row,
    NaN, infinity and negative zero."""
    n = np.arange(70)
    mixed = (n - 35).astype(np.float32)
    mixed[5], mixed[20], mixed[64:] = np.nan, np.inf, -0.0
    return {"id": n.astype(np.uint32),
            "prix_€": (n * 1.5 - 20.0).astype(np.float32),
            "delta": ((n * 7 - 200).astype(np.int32), n % 3 != 0),
            "gone": ((n * 3).astype(np.uint32), (n < 16) | (n >= 32)),
            "mixed": mixed,
            "swing": (n * 1000003 % 97 - 48).astype(np.int32)}


def sample(rows=ROWS):
    rng = np.random.default_rng(7)
    price = rng.random(rows, dtype=np.float32)
    price[::97] = np.nan  # NaN bits must survive
    return {"id": np.arange(rows, dtype=np.uint32),
            "delta": rng.integers(-2**31, 2**31, rows, dtype=np.int32),
            "price": price}


class ColumnFileTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = os.path.join(self.folder.name, "t.sbcl")

    def open(self):
        table = Table.open(self.path)
        self.addCleanup(table.close)
        return table

    def write_sample(self):
        data = sample()
        present = np.arange(ROWS) % 5 != 0
        columns.write(self.path, {**data, "maybe": (data["delta"], present)})
        return data, present

    def test_values_round_trip_bit_for_bit(self):
        data, present = self.write_sample()
        table = self.open()
        self.assertEqual((table.rows, table.names), (ROWS, ["id", "delta", "price", "maybe"]))
        for name, values in data.items():
            self.assertEqual(table.type(name), {"u": "u32", "i": "i32", "f": "f32"}[values.dtype.kind])
            np.testing.assert_array_equal(table.column(name).view(np.uint32), values.view(np.uint32))
        np.testing.assert_array_equal(table.present("maybe"), present)
        self.assertIsNone(table.present("id"))
        # absent rows are stored as zero, present rows keep their value
        np.testing.assert_array_equal(table.column("maybe"), np.where(present, data["delta"], 0))
        table.verify()
        table.verify(workers=4)

    def test_data_starts_on_a_sector_boundary(self):
        self.write_sample()
        table = self.open()
        for _, _, data, valid, _, _ in table._columns.values():
            self.assertEqual((data % columns.ALIGN, valid % columns.ALIGN), (0, 0))

    def test_row_ranges_and_random_rows(self):
        data, present = self.write_sample()
        table = self.open()
        np.testing.assert_array_equal(table.column("id", 100, 200), data["id"][100:200])
        self.assertEqual(table.column("id", 5, 5).size, 0)
        self.assertEqual(table.column("id", ROWS, ROWS).size, 0)
        rng = np.random.default_rng(1)
        rows = rng.integers(0, ROWS, 500)  # unsorted, with repeats
        values, seen = table.take("maybe", rows)
        np.testing.assert_array_equal(values, np.where(present, data["delta"], 0)[rows])
        np.testing.assert_array_equal(seen, present[rows])
        values, seen = table.take("id", [])
        self.assertEqual((values.size, seen), (0, None))
        for bad in ([-1], [ROWS], [0.5], [True]):
            with self.assertRaises(ColumnsError, msg=str(bad)):
                table.take("id", bad)
        for start, stop in ((-1, 3), (3, 2), (0, ROWS + 1)):
            with self.assertRaises(ColumnsError):
                table.column("id", start, stop)
        with self.assertRaisesRegex(ColumnsError, "no column"):
            table.column("missing")

    def test_empty_table_and_one_row(self):
        columns.write(self.path, {"a": np.empty(0, np.int32), "b": (np.empty(0, np.float32), np.empty(0, bool))})
        table = self.open()
        self.assertEqual((table.rows, table.column("a").size, table.present("b").size), (0, 0, 0))
        table.verify()
        table.close()
        columns.write(self.path, {"a": np.array([-5], np.int32), "b": (np.array([1.5], np.float32), np.array([False]))})
        table = self.open()
        self.assertEqual((table.column("a")[0], table.column("b")[0], table.present("b")[0]), (-5, 0, False))

    def test_bad_input_is_refused_and_leaves_no_file(self):
        good = np.zeros(4, np.int32)
        cases = {"no columns": {}, "type": {"a": np.zeros(4, np.float64)}, "2-d": {"a": np.zeros((2, 2), np.int32)},
                 "lengths": {"a": good, "b": np.zeros(3, np.int32)}, "empty name": {"": good},
                 "long name": {"x" * 256: good}, "validity": {"a": (good, np.ones(3, bool))}}
        for name, value in cases.items():
            with self.subTest(name), self.assertRaises(ColumnsError):
                columns.write(self.path, value)
        self.assertEqual(os.listdir(self.folder.name), [])

    def test_names_may_be_any_unicode(self):
        columns.write(self.path, {"giá": np.arange(3, dtype=np.int32), "名前": np.arange(3, dtype=np.uint32)})
        self.assertEqual(self.open().names, ["giá", "名前"])

    def test_damage_is_refused(self):
        self.write_sample()
        good = pathlib.Path(self.path).read_bytes()
        header_len = struct.unpack_from("<I", good, 8)[0]

        def attempt(content):
            with open(self.path, "wb") as f:
                f.write(content)
            Table.open(self.path).close()

        def flipped(at):
            return good[:at] + bytes([good[at] ^ 1]) + good[at + 1:]

        for label, content in {"empty": b"", "short": good[:7], "bad magic": flipped(0),
                               "newer version": struct.pack("<I", 3).join([good[:4], good[8:]]),
                               "header bit": flipped(header_len - 9), "crc bit": flipped(header_len - 1),
                               "header length": struct.pack("<I", 1 << 30).join([good[:8], good[12:]]),
                               "truncated data": good[:len(good) - 5000]}.items():
            with self.subTest(label), self.assertRaises(ColumnsError):
                attempt(content)
        # a flipped data bit is only found by verify()
        with open(self.path, "wb") as f:
            f.write(flipped(len(good) - 6000))
        table = self.open()
        with self.assertRaisesRegex(ColumnsError, "checksum"):
            table.verify()
        for workers in (2, 8):
            with self.assertRaisesRegex(ColumnsError, "checksum"):
                table.verify(workers=workers)

    def test_crc_pieces_join_into_the_crc_of_the_whole(self):
        rng = np.random.default_rng(7)
        data = rng.bytes(5000)
        for cut in (0, 1, 31, 32, 33, 2500, 4999, 5000):
            self.assertEqual(columns.crc32_combine(zlib.crc32(data[:cut]), zlib.crc32(data[cut:]), 5000 - cut),
                             zlib.crc32(data), cut)

    def test_parallel_verify_agrees_with_the_serial_one_on_every_block_size(self):
        self.write_sample()
        good = pathlib.Path(self.path).read_bytes()
        table = self.open()
        for block in (100, 1024, 4096, 1 << 20):
            with self.subTest(block=block), mock.patch.object(columns, "VERIFY_BLOCK", block):
                table.verify(workers=3)
        table.close()
        damaged = bytearray(good)
        damaged[len(good) - 6000] ^= 1
        pathlib.Path(self.path).write_bytes(damaged)
        table = self.open()
        for block in (1024, 4096, 1 << 20):
            with self.subTest(block=block, damaged=True), mock.patch.object(columns, "VERIFY_BLOCK", block):
                with self.assertRaisesRegex(ColumnsError, "checksum"):
                    table.verify(workers=3)

    def test_failed_rewrite_keeps_the_old_file(self):
        self.write_sample()
        before = pathlib.Path(self.path).read_bytes()
        with self.assertRaises(ColumnsError):
            columns.write(self.path, {"a": np.zeros((2, 2), np.int32)})
        self.assertEqual(pathlib.Path(self.path).read_bytes(), before)
        self.assertEqual(os.listdir(self.folder.name), ["t.sbcl"])

    def test_rewrite_while_open(self):
        # a reader that has the file open still sees one complete file; where the operating
        # system refuses to replace an open file (Windows) the old file stays intact
        data, _ = self.write_sample()
        table = self.open()
        try:
            columns.write(self.path, {"id": np.arange(3, dtype=np.uint32)})
            replaced = True
        except PermissionError:
            replaced = False
        np.testing.assert_array_equal(table.column("id"), data["id"])  # the open table never changes
        self.assertEqual(os.listdir(self.folder.name), ["t.sbcl"])
        if replaced:
            with Table.open(self.path) as fresh:
                self.assertEqual(fresh.rows, 3)

    def test_arrow_round_trip(self):
        pa = self.skip_without("pyarrow")
        data, present = self.write_sample()
        table = self.open()
        arrow = table.to_arrow()
        self.assertEqual(arrow.num_rows, ROWS)
        self.assertEqual(arrow["maybe"].null_count, int((~present).sum()))
        other = os.path.join(self.folder.name, "back.sbcl")
        columns.from_arrow(other, arrow)
        with Table.open(other) as back:
            for name in table.names:
                np.testing.assert_array_equal(back.column(name).view(np.uint32), table.column(name).view(np.uint32))
            np.testing.assert_array_equal(back.present("maybe"), present)
        with self.assertRaises(ColumnsError):
            columns.from_arrow(other, pa.table({"a": pa.array([1.0], pa.float64())}))

    def test_the_shared_fixture_is_what_this_writes_and_reads(self):
        columns.write(self.path, fixture_table(), zone_rows=FIXTURE_ZONE_ROWS)
        with open(self.path, "rb") as mine, open(FIXTURE, "rb") as theirs:
            self.assertEqual(mine.read(), theirs.read())
        with Table.open(FIXTURE) as table:
            table.verify()
            self.assertEqual(table.names, ["id", "prix_€", "delta", "gone", "mixed", "swing"])
            np.testing.assert_array_equal(table.present("delta"), np.arange(70) % 3 != 0)

    def test_chunk_bounds_are_the_extremes_of_the_present_values(self):
        data, present = self.write_sample()  # price holds NaN; "maybe" has absent rows
        columns.write(self.path, {**data, "maybe": (data["delta"], present)}, zone_rows=100)
        table = self.open()
        table.verify()
        for name, values in {**data, "maybe": data["delta"]}.items():
            keep = present if name == "maybe" else np.ones(ROWS, bool)
            for chunk in (100, 300, 1000, 64, 250, 7000, ROWS, 3 * ROWS):
                with self.subTest(column=name, chunk=chunk):
                    low, high = table.chunk_bounds(name, chunk)
                    self.assertEqual((low.dtype, low.size), (values.dtype, -(-ROWS // chunk)))
                    for k in range(low.size):
                        rows = values[k * chunk:(k + 1) * chunk][keep[k * chunk:(k + 1) * chunk]]
                        if values.dtype.kind == "f" and np.isnan(rows).any():
                            self.assertEqual((low[k], high[k]), (-np.inf, np.inf))
                        elif rows.size:
                            # never narrower than the truth; exactly the truth when the chunk is a whole number of zones
                            self.assertTrue(low[k] <= rows.min() and high[k] >= rows.max())
                            if chunk % 100 == 0:
                                self.assertEqual((low[k], high[k]), (rows.min(), rows.max()))
                        elif chunk % 100 == 0:
                            self.assertTrue(low[k] > high[k])

    def test_chunk_bounds_of_the_shared_fixture_cover_the_edge_cases(self):
        with Table.open(FIXTURE) as table:
            self.assertEqual(table.zone_rows, FIXTURE_ZONE_ROWS)
            low, high = table.chunk_bounds("id", 16)
            self.assertEqual((low.tolist(), high.tolist()), ([0, 16, 32, 48, 64], [15, 31, 47, 63, 69]))
            low, high = table.chunk_bounds("gone", 16)  # the second chunk has no present row
            self.assertEqual((low[1], high[1]), (0xFFFFFFFF, 0))
            low, high = table.chunk_bounds("mixed", 16)
            self.assertEqual((low[0], high[0]), (-np.inf, np.inf))  # NaN inside: never skipped
            self.assertEqual(high[1], np.inf)
            self.assertEqual((low[4], high[4]), (0.0, 0.0))
            self.assertFalse(np.signbit(low[4]) or np.signbit(high[4]))  # -0.0 is stored as +0.0
            low, high = table.chunk_bounds("swing", 32)
            self.assertEqual((low.size, low.dtype), (3, np.int32))

    def test_a_file_without_bounds_and_bad_requests(self):
        columns.write(self.path, {"a": np.arange(10, dtype=np.int32)}, zone_rows=0)
        table = self.open()
        self.assertIsNone(table.chunk_bounds("a", 4))
        table.verify()
        table.close()
        columns.write(self.path, {"a": np.arange(10, dtype=np.int32)})
        table = self.open()
        for bad in (0, -1, 1.5, "x"):
            with self.assertRaises(ColumnsError):
                table.chunk_bounds("a", bad)
        with self.assertRaises(ColumnsError):
            table.chunk_bounds("nope", 4)
        for bad in (-1, 2 ** 32, 1.5):
            with self.assertRaises(ColumnsError):
                columns.write(self.path, {"a": np.arange(3, dtype=np.int32)}, zone_rows=bad)
        table.close()
        columns.write(self.path, {"a": np.empty(0, np.int32)})
        table = self.open()
        low, high = table.chunk_bounds("a", 4)
        self.assertEqual((low.size, high.size), (0, 0))

    def test_damaged_bounds_are_refused_not_used(self):
        columns.write(self.path, {"a": np.arange(1000, dtype=np.int32)}, zone_rows=100)
        table = self.open()
        offset = table._bounds["a"][0]
        table.close()
        content = bytearray(pathlib.Path(self.path).read_bytes())
        content[offset + 9] ^= 1
        pathlib.Path(self.path).write_bytes(content)
        table = self.open()  # the header is intact: found when the bounds are used or verified
        with self.assertRaisesRegex(ColumnsError, "chunk bounds"):
            table.chunk_bounds("a", 100)
        with self.assertRaisesRegex(ColumnsError, "chunk bounds"):
            table.verify()
        with self.assertRaisesRegex(ColumnsError, "chunk bounds"):
            table.verify(workers=2)

    def test_a_version_1_file_is_still_read_without_bounds(self):
        with Table.open(FIXTURE_V1) as table:
            table.verify(workers=2)
            self.assertEqual((table.names, table.rows, table.zone_rows), (["id", "prix_€", "delta"], 70, 0))
            self.assertIsNone(table.chunk_bounds("id", 16))
            np.testing.assert_array_equal(table.column("id"), np.arange(70))

    def skip_without(self, module):
        try:
            return __import__(module)
        except ImportError:
            self.skipTest(f"{module} is not installed")


def doubled(i: index, data: i32s) -> i32:  # noqa: F821
    return data[i] * 2


@needs("gpu")
class ColumnsOnTheCardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from synbit.cuda import Gpu
        cls.gpu = Gpu()

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = os.path.join(self.folder.name, "t.sbcl")
        self.data = sample()
        self.present = np.arange(ROWS) % 3 != 0
        columns.write(self.path, {**self.data, "maybe": (self.data["delta"], self.present)})

    def test_columns_and_ranges_reach_the_card_unchanged(self):
        from synbit.fileio import FileReader
        with Table.open(self.path) as table, FileReader(self.gpu, block=64 * 1024, depth=3) as reader:
            for start, stop in ((0, None), (0, 0), (1, 2), (32, 4000), (4099, ROWS), (ROWS, ROWS)):
                buffers = table.to_gpu(reader, ["id", "price"], start, stop)
                for name, buffer in buffers.items():
                    count = (ROWS if stop is None else stop) - start
                    got = buffer.download(max(count, 1))[:count]
                    np.testing.assert_array_equal(got, self.data[name].view(np.uint32)[start:stop])
                    buffer.free()
            with self.assertRaises(ColumnsError):
                table.to_gpu(reader, ["id"], 0, ROWS + 1)

    def test_validity_bits_reach_the_card(self):
        from synbit.fileio import FileReader
        with Table.open(self.path) as table, FileReader(self.gpu, block=64 * 1024) as reader:
            for start, stop in ((0, None), (64, 5000)):
                buffer = table.present_to_gpu(reader, "maybe", start, stop)
                end = ROWS if stop is None else stop
                words = buffer.download(-(-(end - start) // 32))
                bits = np.unpackbits(words.view(np.uint8), bitorder="little")[:end - start].astype(bool)
                np.testing.assert_array_equal(bits, self.present[start:end])
                buffer.free()
            with self.assertRaises(ColumnsError):
                table.present_to_gpu(reader, "maybe", 5)
            with self.assertRaises(ColumnsError):
                table.present_to_gpu(reader, "id")

    def test_a_kernel_reads_the_loaded_column(self):
        from synbit.backends import Runner
        from synbit.compiler import compile_kernel
        from synbit.fileio import FileReader
        runner = Runner(self.gpu, compile_kernel(doubled))
        with Table.open(self.path) as table, FileReader(self.gpu) as reader:
            buffer = table.to_gpu(reader, ["delta"])["delta"]
            out = self.gpu.alloc(4 * ROWS)
            runner.reset_status()
            runner.launch(ROWS, out, (), [(buffer, ROWS)])
            runner.check()
            got = out.download(ROWS).view(np.int32)
        np.testing.assert_array_equal(got, (self.data["delta"].astype(np.int64) * 2).astype(np.int32))


if __name__ == "__main__":
    unittest.main()
