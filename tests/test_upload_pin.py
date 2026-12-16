"""Big uploads pin the array where it is for the copy; the bytes on the card are the same either way."""
import ctypes as C
import mmap
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from machine import needs
from synbit import rust_core
from synbit.cuda import Gpu

MB = 1 << 20


@needs("gpu")
class UploadPin(unittest.TestCase):
    def setUp(self):
        self.gpu = Gpu()
        self.values = np.random.default_rng(11).integers(0, 2**32, 6 * MB, dtype=np.uint32)  # 24 MB
        self.registered = []
        real = self.gpu.cu.cuMemHostRegister_v2

        def spy(*args):
            code = real(*args)
            self.registered.append(code)
            return code

        self.gpu.cu = _Driver(self.gpu.cu, spy)

    def copy(self, a):
        buf = self.gpu.alloc(a.nbytes).upload(a)
        self.addCleanup(buf.free)
        return buf.download(a.size)

    def test_a_big_array_is_pinned_and_unpinned_and_arrives_intact(self):
        np.testing.assert_array_equal(self.copy(self.values), self.values)
        self.assertEqual(self.registered, [0])
        np.testing.assert_array_equal(self.copy(self.values), self.values)  # unpinned again: can repeat
        self.assertEqual(self.registered, [0, 0])
        self.assertFalse(self.gpu._pin_lock.locked())

    def test_small_arrays_and_the_off_switch_use_the_plain_copy(self):
        np.testing.assert_array_equal(self.copy(self.values[:MB]), self.values[:MB])
        with patch.dict(os.environ, SYNBIT_PIN_UPLOAD_MB="0"):
            off = Gpu()
        off.cu = _Driver(off.cu, lambda *a: self.fail("registered although switched off"))
        buf = off.alloc(self.values.nbytes).upload(self.values)
        np.testing.assert_array_equal(buf.download(self.values.size), self.values)
        buf.free()
        self.assertEqual(self.registered, [])

    def test_an_array_that_cannot_be_registered_still_uploads(self):
        read_only = self.values.copy()
        read_only.flags.writeable = False
        np.testing.assert_array_equal(self.copy(read_only), self.values)
        # already registered by someone else: the second registration is refused, the copy goes on
        pointer = self.values.ctypes
        import ctypes as C
        self.gpu._ck(self.gpu.cu.cuMemHostRegister_v2(C.c_void_p(pointer.data), C.c_size_t(self.values.nbytes), 0))
        try:
            self.registered.clear()
            np.testing.assert_array_equal(self.copy(self.values), self.values)
            self.assertNotEqual(self.registered, [0])
            self.assertFalse(self.gpu._pin_lock.locked())
        finally:
            self.gpu.cu.cuMemHostUnregister(C.c_void_p(pointer.data))

    def test_a_file_mapping_uploads(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = os.path.join(folder, "x.bin")
            self.values.tofile(path)
            with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                view = np.frombuffer(m, np.uint32)
                try:
                    np.testing.assert_array_equal(self.copy(view), self.values)
                finally:
                    del view

    def test_a_big_result_is_copied_back_intact_by_the_rust_core(self):
        flip = rust_core.compile_source("def flip(t: index, x: u32s) -> u32:\n    x[t] = x[t] ^ 7\n    return x[t] + 1\n")
        x = self.values.copy()
        for _ in range(2):  # the second time the result memory is reused
            want = x ^ 7
            got = rust_core.run(flip, x.size, arrays=[x])
            np.testing.assert_array_equal(got, want + np.uint32(1))
            np.testing.assert_array_equal(x, want)
            del got

    def test_the_lock_is_not_held_after_a_failed_copy(self):
        buf = self.gpu.alloc(MB)  # too small for the array: the copy fails
        self.addCleanup(buf.free)
        with self.assertRaises(Exception):
            buf.upload(self.values)
        self.assertFalse(self.gpu._pin_lock.locked())
        self.assertEqual(self.registered[-1], 0)


@needs("gpu")
class CopyThatRunsPastAPinnedRange(unittest.TestCase):
    """While one thread has a range pinned, the driver refuses another thread's copy that starts
    inside that range and ends after it (two overlapping slices of one array). The pin is made by
    hand here, which is the other thread held still."""

    def setUp(self):
        self.gpu = Gpu()
        self.values = np.random.default_rng(12).integers(0, 2**32, 12 * MB, dtype=np.uint32)  # 48 MB
        self.pin = C.c_void_p(self.values.ctypes.data)
        self.gpu._ck(self.gpu.cu.cuMemHostRegister_v2(self.pin, C.c_size_t(24 * MB), 0))  # first 6M words
        self.addCleanup(self.gpu.cu.cuMemHostUnregister, self.pin)

    def test_upload_in_the_python_backend(self):
        for tail in (self.values[4 * MB:], self.values[4 * MB:4 * MB + 4096 * 1024]):  # pinned or plain path
            buf = self.gpu.alloc(tail.nbytes)
            self.addCleanup(buf.free)
            np.testing.assert_array_equal(buf.upload(tail).download(tail.size), tail)
            buf.zero()
            buf.upload_in_order(tail)
            np.testing.assert_array_equal(buf.download(tail.size), tail)

    def test_upload_and_copy_back_in_the_rust_core(self):
        flip = rust_core.compile_source("def flip(t: index, x: u32s) -> u32:\n    x[t] = x[t] ^ 7\n    return x[t]\n")
        tail = self.values[4 * MB:]
        want = tail ^ 7
        got = rust_core.run(flip, tail.size, arrays=[tail])
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(tail, want)


class _Driver:
    """The CUDA driver library with cuMemHostRegister_v2 replaced."""

    def __init__(self, real, register):
        self._real, self._register = real, register

    def __getattr__(self, name):
        return self._register if name == "cuMemHostRegister_v2" else getattr(self._real, name)


if __name__ == "__main__":
    unittest.main()
