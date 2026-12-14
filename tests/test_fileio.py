from __future__ import annotations  # `index` and `i32s` in the kernel are not Python names

import os
import sys
import tempfile
import unittest

import numpy as np
from machine import needs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synbit.backends import Runner  # noqa: E402
from synbit.compiler import compile_kernel  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402
from synbit.fileio import FileReader  # noqa: E402


def twice(i: index, data: i32s) -> i32:  # noqa: F821
    return data[i] * 2


@needs("gpu")
class FileReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu()
        # not a multiple of the sector, block or word size
        cls.data = np.random.default_rng(3).integers(0, 256, (3 << 20) + 123, dtype=np.uint8)
        fd, cls.path = tempfile.mkstemp(suffix=".bin")
        os.write(fd, cls.data.tobytes())
        os.close(fd)

    @classmethod
    def tearDownClass(cls):
        os.remove(cls.path)

    def fetch(self, buffer, nbytes):
        return buffer.download((nbytes + 3) // 4).view(np.uint8)

    def check(self, got, offset, length):
        np.testing.assert_array_equal(got[:length], self.data[offset:offset + length])
        self.assertFalse(got[length:].any())  # padding of the last word is zero

    def test_ranges_match_the_file(self):
        total = self.data.size
        for direct in (True, False):
            with FileReader(self.gpu, block=64 * 1024, depth=3, direct=direct) as reader:
                for offset, length in ((0, None), (1, 1), (4095, 4098), (5000, 700001),
                                       (total - 7, 7), (total, 0)):
                    buffer, n = reader.load(self.path, offset, length)
                    self.assertEqual(n, total - offset if length is None else length)
                    self.check(self.fetch(buffer, n), offset, n)
                    buffer.free()

    def test_buffer_is_reused_and_too_small_is_rejected(self):
        with FileReader(self.gpu, block=64 * 1024) as reader:
            out = self.gpu.alloc(4096)
            buffer, n = reader.load(self.path, 100, 4000, out=out)
            self.assertIs(buffer, out)
            self.check(self.fetch(out, n), 100, n)
            with self.assertRaises(ValueError):
                reader.load(self.path, 0, 5000, out=out)
            with self.assertRaises(ValueError):
                reader.load(self.path, 0, self.data.size + 1)
            out.free()

    def test_chunks_feed_a_kernel_while_the_next_one_loads(self):
        chunk = 256 * 1024
        words = self.data.size // 4
        runner = Runner(self.gpu, compile_kernel(twice))
        results, outs = [], []
        runner.reset_status()
        with FileReader(self.gpu, block=64 * 1024, depth=2) as reader:
            for buffer, n in reader.chunks(self.path, chunk, length=4 * words):
                out = self.gpu.alloc(n)
                runner.launch(n // 4, out, (), [(buffer, n // 4)])  # no sync on purpose
                outs.append((out, n // 4))
            runner.check()
        for out, count in outs:
            results.append(out.download(count))
            out.free()
        np.testing.assert_array_equal(np.concatenate(results), self.data[:4 * words].view(np.uint32) * 2)

    def test_stopping_early_and_reading_again(self):
        with FileReader(self.gpu, block=64 * 1024) as reader:
            for buffer, n in reader.chunks(self.path, 1 << 20):
                self.check(self.fetch(buffer, n), 0, n)
                break
            buffer, n = reader.load(self.path)
            self.check(self.fetch(buffer, n), 0, n)
            buffer.free()


if __name__ == "__main__":
    unittest.main()
