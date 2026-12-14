"""Kiểm tra vòng đời của bộ nhớ ghim trên đường tải về thông thường."""
import gc
import unittest
from unittest.mock import patch

import numpy as np

from machine import needs
from synbit.cuda import Gpu, _is_pinned


@needs("gpu")
class Downloads(unittest.TestCase):
    def setUp(self):
        with patch.dict("os.environ", SYNBIT_PINNED_MB="1"):
            self.gpu = Gpu()
        self.values = np.arange(1 << 18, dtype=np.uint32)
        self.buf = self.gpu.alloc(self.values.nbytes).upload(self.values)
        self.addCleanup(self.buf.free)

    def test_reuse_waits_for_last_view(self):
        view = self.buf.download(self.values.size).view(np.int32)[1:]
        self.assertTrue(_is_pinned(view))
        address = view.ctypes.data - 4
        self.buf.zero()
        fallback = self.buf.download(self.values.size)
        self.assertFalse(_is_pinned(fallback))
        self.assertFalse(fallback.any())
        np.testing.assert_array_equal(view, self.values[1:])
        del view
        gc.collect()
        self.assertEqual(self.buf.download(self.values.size).ctypes.data, address)

    def test_stream_and_reupload(self):
        stream = self.gpu.stream()
        self.addCleanup(self.gpu.free_stream, stream)
        self.gpu.sync()
        result = self.buf.download(self.values.size, stream=stream)
        self.assertTrue(_is_pinned(result))
        self.buf.zero(stream).upload_in_order(result, stream)
        result.fill(0)
        np.testing.assert_array_equal(self.buf.download(result.size, stream=stream), self.values)

    def test_small_empty_and_invalid(self):
        self.assertFalse(_is_pinned(self.buf.download(1)))
        self.assertEqual(self.buf.download(0).size, 0)
        for count, dtype in [(-1, np.uint32), (1, object), (self.values.size + 1, np.uint32)]:
            with self.assertRaises(ValueError):
                self.buf.download(count, dtype)
