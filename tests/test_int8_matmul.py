"""matmul_int8: tensor core cho cùng từng giá trị với NumPy, kể cả cạnh lẻ, giá trị cực trị và tràn int32."""
import unittest
from unittest import mock

import numpy as np

from synbit import int8_matmul
from tests.machine import BACKENDS, needs_a_card


def random_int8(rng, shape):
    x = rng.integers(-128, 128, shape, dtype=np.int8)
    return x


@needs_a_card
class TensorCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from synbit.cuda import Gpu
        cls.gpu = Gpu()
        if not int8_matmul.tensor_core_ready(cls.gpu):
            raise unittest.SkipTest("card dưới sm_80, không có mma int8")

    def check(self, a, b):
        np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b, self.gpu), int8_matmul.reference(a, b))

    def test_odd_sizes(self):
        rng = np.random.default_rng(2026)
        for m, k, n in [(1, 1, 1), (3, 5, 7), (16, 32, 32), (17, 33, 31), (100, 200, 50), (65, 31, 129)]:
            with self.subTest(shape=(m, k, n)):
                self.check(random_int8(rng, (m, k)), random_int8(rng, (k, n)))

    def test_extremes(self):
        for x in (-128, 127, 0, -1):
            for y in (-128, 127, 1):
                with self.subTest(x=x, y=y):
                    self.check(np.full((20, 64), x, np.int8), np.full((64, 40), y, np.int8))

    def test_wraps_like_numpy(self):
        """K đủ lớn để tổng vượt int32: cả hai đường cùng cuốn vòng."""
        k = 140_000
        a, b = np.full((16, k), -128, np.int8), np.full((k, 32), -128, np.int8)
        self.assertGreater(16384 * k, 2**31)
        self.check(a, b)

    def test_empty(self):
        self.assertEqual(int8_matmul.matmul_int8(np.zeros((0, 4), np.int8), np.zeros((4, 3), np.int8)).shape, (0, 3))
        self.assertEqual(int8_matmul.matmul_int8(np.zeros((2, 0), np.int8), np.zeros((0, 3), np.int8)).sum(), 0)

    def test_bad_launch_is_refused(self):
        """Kích thước đệm khai sai: nhân ghi lỗi chứ không đọc ra ngoài vùng."""
        real = self.gpu.launch

        def lie(fn, threads, args, block=256, stream=None):
            args = list(args)
            if len(args) == 12:   # nhân chính (nhân đệm có 10 tham số)
                args[5] = int8_matmul.C.c_uint32(args[5].value + 64)   # Mp lớn hơn vùng đã cấp
            return real(fn, threads, args, block, stream)

        a, b = np.ones((16, 32), np.int8), np.ones((32, 32), np.int8)
        from synbit.cuda import CudaError
        with mock.patch.object(self.gpu, "launch", lie), self.assertRaises(CudaError):
            int8_matmul.matmul_int8(a, b, self.gpu)


class CooperativeMatrix(unittest.TestCase):
    """Đường Vulkan ma trận hợp tác (lõi Rust); bỏ qua khi máy không có card hay lõi chưa dựng lại."""

    @classmethod
    def setUpClass(cls):
        if int8_matmul.coop_ready() is None:
            raise unittest.SkipTest("không có card Vulkan chạy ma trận hợp tác int8")

    def check(self, a, b):
        np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b, backend="coop"), int8_matmul.reference(a, b))

    def test_odd_sizes(self):
        rng = np.random.default_rng(2026)
        for m, k, n in [(1, 1, 1), (5, 3, 7), (16, 32, 32), (70, 33, 65), (257, 129, 300)]:
            with self.subTest(shape=(m, k, n)):
                self.check(random_int8(rng, (m, k)), random_int8(rng, (k, n)))

    def test_extremes(self):
        for x in (-128, 127, 0, -1):
            for y in (-128, 127, 1):
                with self.subTest(x=x, y=y):
                    self.check(np.full((20, 64), x, np.int8), np.full((64, 40), y, np.int8))

    def test_wraps_like_numpy(self):
        k = 140_000
        self.check(np.full((16, k), -128, np.int8), np.full((k, 32), -128, np.int8))

    def test_empty(self):
        self.assertEqual(int8_matmul.matmul_int8(np.zeros((0, 4), np.int8), np.zeros((4, 3), np.int8), backend="coop").shape, (0, 3))
        self.assertEqual(int8_matmul.matmul_int8(np.zeros((2, 0), np.int8), np.zeros((0, 3), np.int8), backend="coop").sum(), 0)


class CooperativeMatrixMissing(unittest.TestCase):
    def test_forced_coop_is_refused_without_support(self):
        a, b = np.ones((4, 4), np.int8), np.ones((4, 4), np.int8)
        no = int8_matmul._NoCoop("không hỗ trợ")
        with mock.patch.object(int8_matmul, "_coop_lib", side_effect=no), self.assertRaises(int8_matmul._NoCoop):
            int8_matmul.matmul_int8(a, b, backend="coop")

    def test_auto_falls_through_to_other_paths(self):
        rng = np.random.default_rng(3)
        a, b = random_int8(rng, (6, 9)), random_int8(rng, (9, 5))
        with mock.patch.object(int8_matmul, "_default_gpu", return_value=None), \
                mock.patch.object(int8_matmul, "_coop_lib", side_effect=int8_matmul._NoCoop("không hỗ trợ")):
            np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b), int8_matmul.reference(a, b))


class Everywhere(unittest.TestCase):
    def test_portable_path_matches_on_every_backend(self):
        """Chương trình SynBit dùng dot4 (CPU, Vulkan, CUDA): cùng từng giá trị với NumPy, K không chia hết cho 4."""
        rng = np.random.default_rng(5)
        for m, k, n in [(1, 1, 1), (7, 13, 5), (40, 129, 33)]:
            a, b = random_int8(rng, (m, k)), random_int8(rng, (k, n))
            for backend in BACKENDS:
                with self.subTest(shape=(m, k, n), backend=backend):
                    np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b, backend=backend),
                                                  int8_matmul.reference(a, b))

    def test_portable_extremes_wrap_like_numpy(self):
        a, b = np.full((4, 70_000), -128, np.int8), np.full((70_000, 3), -128, np.int8)
        np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b, backend="cpu"), int8_matmul.reference(a, b))

    def test_unknown_backend_is_refused(self):
        with self.assertRaises(ValueError):
            int8_matmul.matmul_int8(np.ones((2, 2), np.int8), np.ones((2, 2), np.int8), backend="tpu")

    def test_input_checks(self):
        with self.assertRaises(TypeError):
            int8_matmul.matmul_int8(np.zeros((2, 2), np.int32), np.zeros((2, 2), np.int8))
        with self.assertRaises(ValueError):
            int8_matmul.matmul_int8(np.zeros((2, 3), np.int8), np.zeros((2, 3), np.int8))

    def test_falls_back_without_a_card(self):
        rng = np.random.default_rng(1)
        a, b = random_int8(rng, (5, 9)), random_int8(rng, (9, 4))
        with mock.patch.object(int8_matmul, "_default_gpu", return_value=None):
            np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b), a.astype(np.int32) @ b.astype(np.int32))


if __name__ == "__main__":
    unittest.main()
