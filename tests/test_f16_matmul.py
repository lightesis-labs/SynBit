"""matmul_f16: lựa chọn bật khi chạy; đúng trong cận sai số, đúng từng bit với số nguyên nhỏ, lặp lại giống từng bit."""
import unittest
from unittest import mock

import numpy as np

from synbit import f16_matmul
from tests.machine import needs


@needs("gpu")
class TensorCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from synbit.cuda import Gpu
        cls.gpu = Gpu()
        if not f16_matmul.tensor_core_ready(cls.gpu):
            raise unittest.SkipTest("card dưới sm_80")

    def test_small_integers_are_bit_exact(self):
        """Số nguyên nhỏ: mọi thứ tự cộng đều đúng, nên khớp NumPy từng bit, kể cả cạnh lẻ."""
        rng = np.random.default_rng(3)
        for m, k, n in [(1, 1, 1), (3, 5, 7), (16, 32, 32), (17, 33, 31), (100, 200, 50), (65, 31, 129)]:
            a = rng.integers(-8, 9, (m, k)).astype(np.float16)
            b = rng.integers(-8, 9, (k, n)).astype(np.float16)
            with self.subTest(shape=(m, k, n)):
                np.testing.assert_array_equal(f16_matmul.matmul_f16(a, b, self.gpu), f16_matmul.reference(a, b))

    def test_random_within_error_bound(self):
        rng = np.random.default_rng(4)
        for m, k, n in [(64, 64, 64), (130, 300, 77), (512, 512, 512)]:
            a = rng.standard_normal((m, k)).astype(np.float16)
            b = rng.standard_normal((k, n)).astype(np.float16)
            got = f16_matmul.matmul_f16(a, b, self.gpu)
            err = np.abs(got.astype(np.float64) - f16_matmul.reference(a, b))
            with self.subTest(shape=(m, k, n)):
                self.assertTrue((err <= f16_matmul.error_bound(a, b)).all(), err.max())

    def test_repeat_run_is_bit_identical(self):
        rng = np.random.default_rng(5)
        a = rng.standard_normal((200, 333)).astype(np.float16)
        b = rng.standard_normal((333, 150)).astype(np.float16)
        x, y = f16_matmul.matmul_f16(a, b, self.gpu), f16_matmul.matmul_f16(a, b, self.gpu)
        self.assertEqual(x.tobytes(), y.tobytes())

    def test_special_values_pass_through(self):
        a = np.array([[np.inf, 1], [np.nan, 1]], np.float16)
        b = np.array([[1, 2], [1, 1]], np.float16)
        got = f16_matmul.matmul_f16(a, b, self.gpu)
        self.assertTrue(np.isinf(got[0, 0]) and np.isinf(got[0, 1]) and np.isnan(got[1, 0]) and np.isnan(got[1, 1]))
        zero = np.array([[1, 0], [1, 1]], np.float16)   # inf * 0 = NaN, như IEEE
        self.assertTrue(np.isnan(f16_matmul.matmul_f16(a, zero, self.gpu)[0, 1]))

    def test_large_values_do_not_overflow_to_f16(self):
        """Tổng tích lớn hơn 65504 vẫn đúng vì cộng trong f32."""
        a, b = np.full((4, 64), 100, np.float16), np.full((64, 4), 100, np.float16)
        np.testing.assert_array_equal(f16_matmul.matmul_f16(a, b, self.gpu), np.full((4, 4), 640000, np.float32))

    def test_empty(self):
        self.assertEqual(f16_matmul.matmul_f16(np.zeros((2, 0), np.float16), np.zeros((0, 3), np.float16)).shape, (2, 3))

    def test_bad_launch_is_refused(self):
        real = self.gpu.launch

        def lie(fn, threads, args, block=256, stream=None):
            args = list(args)
            if len(args) == 12:
                args[5] = f16_matmul.C.c_uint32(args[5].value + 64)
            return real(fn, threads, args, block, stream)

        from synbit.cuda import CudaError
        a, b = np.ones((16, 32), np.float16), np.ones((32, 32), np.float16)
        with mock.patch.object(self.gpu, "launch", lie), self.assertRaises(CudaError):
            f16_matmul.matmul_f16(a, b, self.gpu)


class Everywhere(unittest.TestCase):
    def test_input_checks(self):
        with self.assertRaises(TypeError):
            f16_matmul.matmul_f16(np.zeros((2, 2), np.float32), np.zeros((2, 2), np.float16))
        with self.assertRaises(ValueError):
            f16_matmul.matmul_f16(np.zeros((2, 3), np.float16), np.zeros((2, 3), np.float16))

    def test_no_card_is_an_error_not_a_silent_fallback(self):
        with mock.patch("synbit.int8_matmul._default_gpu", return_value=None):
            with self.assertRaises(f16_matmul.NoTensorCore):
                f16_matmul.matmul_f16(np.ones((2, 2), np.float16), np.ones((2, 2), np.float16))


if __name__ == "__main__":
    unittest.main()
