"""matmul_int8 / matmul_int4 / Weights: mọi đường (tensor core, Vulkan, chương trình SynBit) cho cùng từng giá trị
với NumPy, kể cả cạnh lẻ, giá trị cực trị, tràn int32, đổi cỡ liên tục và mọi cỡ ô Vulkan; lượng tử lại (Requant),
kiểm Freivalds (verify) và trọng số thưa 2:4 cũng cho cùng từng giá trị trên mọi đường."""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from synbit import int8_matmul
from tests.machine import BACKENDS, needs_a_card


def random_int8(rng, shape):
    x = rng.integers(-128, 128, shape, dtype=np.int8)
    return x


def random_int4(rng, shape):
    return rng.integers(-8, 8, shape, dtype=np.int8)


def random_requant(rng, n, lo=-128, hi=127):
    """Tham số theo từng cột, đủ lớn để kẹp ở cả hai đầu."""
    return int8_matmul.Requant(rng.integers(-(1 << 20), 1 << 20, n), rng.integers(0, 30, n),
                               rng.integers(-(1 << 20), 1 << 20, n), lo, hi)


def requant_by_hand(c, mult, shift, bias, lo, hi):
    """Bản đối chiếu độc lập bằng số nguyên Python (không dùng NumPy): từng phần tử một."""
    out = np.zeros(c.shape, np.int8)
    for (i, j), v in np.ndenumerate(c):
        s = (int(v) + int(bias[j]) + (1 << 31)) % (1 << 32) - (1 << 31)
        y = (s * int(mult[j]) + ((1 << int(shift[j])) >> 1)) >> int(shift[j])
        out[i, j] = min(max(y, lo), hi)
    return out


def flip_first_result(gpu):
    """Thay gpu.launch: sau nhân chính (18 tham số), đổi một bit của kết quả int32 trên card, như lỗi phần cứng."""
    real = gpu.launch

    def launch(fn, threads, args, block=256, stream=None):
        real(fn, threads, args, block, stream)
        if len(args) == 18:
            gpu.sync()
            c = args[2]
            x = c.download(1, np.int32).copy()
            x[0] ^= 1 << 30
            c.upload(x)
    return launch


class Int4Checks:
    """Các phép thử int4 và Weights dùng chung cho mọi đường; lớp con đặt `backend` (và `kw` nếu cần)."""
    kw = {}

    def int4(self, a, b):
        np.testing.assert_array_equal(int8_matmul.matmul_int4(a, b, backend=self.backend, **self.kw),
                                      int8_matmul.reference(a, b))

    def test_int4_odd_sizes(self):
        rng = np.random.default_rng(44)
        for m, k, n in [(1, 1, 1), (3, 5, 7), (17, 63, 31), (70, 129, 65), (130, 200, 129)]:
            with self.subTest(shape=(m, k, n)):
                self.int4(random_int4(rng, (m, k)), random_int4(rng, (k, n)))

    def test_int4_extremes(self):
        for x in (-8, 7, 0, -1):
            for y in (-8, 7, 1):
                with self.subTest(x=x, y=y):
                    self.int4(np.full((20, 130), x, np.int8), np.full((130, 40), y, np.int8))

    def test_int4_out_of_range_is_refused(self):
        good, bad = np.ones((8, 8), np.int8), np.full((8, 8), 8, np.int8)
        for a, b in [(bad, good), (good, bad), (good, -bad - 1)]:
            with self.assertRaises(ValueError):
                int8_matmul.matmul_int4(a, b, backend=self.backend, **self.kw)

    def test_weights(self):
        rng = np.random.default_rng(45)
        for bits, make in [(8, random_int8), (4, random_int4)]:
            b = make(rng, (129, 70))
            with int8_matmul.Weights(b, bits=bits, backend=self.backend, **self.kw) as w:
                for m in (1, 65, 3, 200):   # đổi cỡ A liên tục: vùng nhớ dùng lại phải không giữ rác
                    with self.subTest(bits=bits, m=m):
                        a = make(rng, (m, 129))
                        np.testing.assert_array_equal(w.matmul(a), int8_matmul.reference(a, b))
                with self.assertRaises(ValueError):
                    w.matmul(make(rng, (4, 128)))
            with self.assertRaises(RuntimeError):
                w.matmul(make(rng, (4, 129)))

    def test_requant_verify_and_sparse(self):
        """Lượng tử lại, kiểm Freivalds và trọng số 2:4 trên đường này: cùng từng giá trị với NumPy."""
        rng = np.random.default_rng(51)
        for m, k, n in [(1, 1, 1), (17, 130, 31), (70, 257, 129)]:
            a, b = random_int8(rng, (m, k)), random_int8(rng, (k, n))
            ref = int8_matmul.reference(a, b)
            for lo in (-128, 0):
                rq = random_requant(rng, n, lo)
                with self.subTest(shape=(m, k, n), lo=lo):
                    got = int8_matmul.matmul_int8(a, b, backend=self.backend, requant=rq, verify=True, **self.kw)
                    self.assertEqual(got.dtype, np.int8)
                    np.testing.assert_array_equal(got, rq.apply(ref))
            a4, b4 = a // 16, b // 16
            np.testing.assert_array_equal(int8_matmul.matmul_int4(a4, b4, backend=self.backend, verify=True, **self.kw),
                                          int8_matmul.reference(a4, b4))
            bs = int8_matmul.prune_2_4(b)
            with int8_matmul.Weights(bs, backend=self.backend, sparse=True, **self.kw) as w:
                for rows in (m, 3, 65):
                    with self.subTest(shape=(m, k, n), sparse_rows=rows):
                        x = random_int8(rng, (rows, k))
                        ref = int8_matmul.reference(x, bs)
                        np.testing.assert_array_equal(w.matmul(x, verify=True), ref)
                        np.testing.assert_array_equal(w.matmul(x, requant=rq, verify=True), rq.apply(ref))


@needs_a_card
class TensorCore(Int4Checks, unittest.TestCase):
    backend = "tensor"

    @classmethod
    def setUpClass(cls):
        from synbit.cuda import Gpu
        cls.gpu = Gpu()
        if not int8_matmul.tensor_core_ready(cls.gpu):
            raise unittest.SkipTest("card dưới sm_80, không có mma int8")
        cls.kw = {"gpu": cls.gpu}

    def test_reused_buffers_hold_no_stale_values(self):
        """Vùng nhớ trên card chỉ lớn lên và được dùng lại: lớn, nhỏ, lại lớn đều phải đúng."""
        rng = np.random.default_rng(46)
        for m, k, n in [(300, 400, 200), (5, 7, 3), (300, 64, 200), (64, 400, 1)]:
            with self.subTest(shape=(m, k, n)):
                self.check(random_int8(rng, (m, k)), random_int8(rng, (k, n)))
        int8_matmul.release_buffers()
        self.check(random_int8(rng, (9, 9)), random_int8(rng, (9, 9)))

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
            if len(args) == 18:   # nhân chính (nhân đệm có 10 tham số, nhân kiểm 9)
                args[9] = int8_matmul.C.c_uint32(args[9].value + 128)   # Mp lớn hơn vùng đã cấp
            return real(fn, threads, args, block, stream)

        a, b = np.ones((16, 32), np.int8), np.ones((32, 32), np.int8)
        from synbit.cuda import CudaError
        with mock.patch.object(self.gpu, "launch", lie), self.assertRaises(CudaError):
            int8_matmul.matmul_int8(a, b, self.gpu)
        with mock.patch.object(self.gpu, "launch", lie), self.assertRaises(CudaError), \
                int8_matmul.Weights(int8_matmul.prune_2_4(b), gpu=self.gpu, sparse=True) as w:
            w.matmul(a)

    def test_both_tiles(self):
        """Ô 128 x 128 và ô 64 x 128 (chọn theo số ô so với sức chứa của card) cho cùng từng giá trị."""
        rng = np.random.default_rng(52)
        card = int8_matmul._card(self.gpu)
        a, b = random_int8(rng, (200, 300)), random_int8(rng, (300, 260))
        for blocks, size in [(1, 128), (1 << 30, 64)]:
            with self.subTest(tile=size), mock.patch.object(card, "wave", return_value=blocks):
                self.assertEqual(card.tile(200, int8_matmul._Prepared(None, 260, 300, 8, False))[1], size)
                self.check(a, b)
                np.testing.assert_array_equal(int8_matmul.matmul_int4(a // 16, b // 16, self.gpu),
                                              int8_matmul.reference(a // 16, b // 16))

    def test_requant_extremes(self):
        """Cộng bias tràn int32 (cuốn vòng), mult cực trị, shift 0 và 62: trên card như hai bản đối chiếu."""
        a, b = np.full((5, 64), -128, np.int8), np.full((64, 6), -128, np.int8)   # mỗi ô = 2^20
        n = 6
        cases = [(np.full(n, -(1 << 31)), np.full(n, 62), np.full(n, (1 << 31) - 1)),
                 (np.full(n, (1 << 31) - 1), np.zeros(n, int), np.zeros(n, int)),
                 (np.arange(n) - 3, np.array([0, 1, 2, 20, 21, 62]), np.array([-(1 << 31), 5, -5, 0, 1, 7]))]
        c = int8_matmul.reference(a, b)
        for mult, shift, bias in cases:
            for lo, hi in [(-128, 127), (0, 127), (-3, -3)]:
                rq = int8_matmul.Requant(mult, shift, bias, lo, hi)
                with self.subTest(mult=mult[0], shift=shift[0], lo=lo, hi=hi):
                    want = requant_by_hand(c, mult, shift, bias, lo, hi)
                    np.testing.assert_array_equal(rq.apply(c), want)
                    np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b, self.gpu, requant=rq), want)

    def test_requant_table_is_resent_when_it_changes(self):
        """Card nhớ bảng Requant đã gửi: đổi tham số, đổi số cột, hay sửa chính đối tượng cũ đều phải đúng."""
        rng = np.random.default_rng(59)
        a = random_int8(rng, (9, 70))
        wide, narrow = random_int8(rng, (70, 6)), random_int8(rng, (70, 3))
        q1, q2 = random_requant(rng, 6), random_requant(rng, 6)
        scalar = int8_matmul.Requant(3, 4, -100)
        for b, rq in [(wide, q1), (wide, q1), (wide, q2), (wide, q1), (narrow, scalar), (wide, scalar)]:
            want = rq.apply(int8_matmul.reference(a, b))
            np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b, self.gpu, requant=rq), want)
        q1.bias = q1.bias + 1
        np.testing.assert_array_equal(int8_matmul.matmul_int8(a, wide, self.gpu, requant=q1),
                                      q1.apply(int8_matmul.reference(a, wide)))

    def test_verify_catches_a_wrong_result(self):
        """Một bit kết quả bị đổi trên card: verify=True báo ResultMismatch ở mọi đường tensor core."""
        rng = np.random.default_rng(53)
        a, b = random_int8(rng, (40, 300)), random_int8(rng, (300, 50))
        def held(weights, **kw):
            with int8_matmul.Weights(weights, gpu=self.gpu, **kw) as w:
                return w.matmul(a, verify=True)

        with mock.patch.object(self.gpu, "launch", flip_first_result(self.gpu)):
            for name, run in [
                    ("dày", lambda: int8_matmul.matmul_int8(a, b, self.gpu, verify=True)),
                    ("int4", lambda: int8_matmul.matmul_int4(a // 16, b // 16, self.gpu, verify=True)),
                    ("lượng tử lại", lambda: int8_matmul.matmul_int8(a, b, self.gpu, verify=True,
                                                                    requant=int8_matmul.Requant(1, 8))),
                    ("giữ trên card", lambda: held(b)),
                    ("2:4", lambda: held(int8_matmul.prune_2_4(b), sparse=True))]:
                with self.subTest(name), self.assertRaises(int8_matmul.ResultMismatch):
                    run()
            # không kiểm thì lỗi lọt qua: chứng tỏ phép đổi bit thật sự xảy ra
            self.assertFalse(np.array_equal(int8_matmul.matmul_int8(a, b, self.gpu), int8_matmul.reference(a, b)))


class CooperativeMatrix(Int4Checks, unittest.TestCase):
    """Đường Vulkan ma trận hợp tác (lõi Rust); bỏ qua khi máy không có card hay lõi chưa dựng lại."""
    backend = "coop"

    @classmethod
    def setUpClass(cls):
        if int8_matmul.coop_ready() is None:
            raise unittest.SkipTest("không có card Vulkan chạy ma trận hợp tác int8")

    def test_every_tile_gives_the_same_values(self):
        rng = np.random.default_rng(47)
        a, b = random_int8(rng, (300, 129)), random_int8(rng, (129, 270))
        for tile in int8_matmul.TILES:
            with self.subTest(tile=tile), mock.patch.dict(os.environ, {"SYNBIT_COOP_TILE": "%dx%d" % tile}):
                self.check(a, b)
                self.assertEqual(int8_matmul._coop_tiles[-1], tile)

    def test_shape_classes(self):
        c = int8_matmul.shape_class
        self.assertEqual([c(1, 1), c(64, 65), c(16, 4000), c(129, 256), c(5000, 100000)],
                         ["64x64", "64x128", "64x4096", "256x256", "4096x4096"])

    def test_tile_is_chosen_per_shape_and_remembered_per_card(self):
        """Mỗi lớp cỡ kết quả đo một lần rồi ghi nhớ theo tên card; đọc lại từ tệp không đo lại; ép được."""
        plan = dict(int8_matmul._coop_plan)
        rng = np.random.default_rng(48)
        a, b = random_int8(rng, (16, 64)), random_int8(rng, (64, 130))
        try:
            with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"SYNBIT_CACHE_DIR": folder}):
                os.environ.pop("SYNBIT_COOP_TILE", None)
                int8_matmul._coop_plan.clear()
                best, times = int8_matmul.tune_coop(m=16, n=130, k=64, runs=1)
                self.assertEqual(set(times), set(int8_matmul.TILES))
                saved = json.loads(int8_matmul._tile_file().read_text("utf8"))
                self.assertEqual(saved[int8_matmul.coop_ready()], {"64x256": list(best)})
                int8_matmul._coop_plan.clear()
                with mock.patch.object(int8_matmul, "tune_coop", side_effect=AssertionError("đo lại")):
                    self.check(a, b)   # đọc lại từ tệp, không đo lại
                self.assertEqual(int8_matmul._coop_tiles[-1], best)
                self.check(random_int8(rng, (300, 64)), b)   # lớp mới: đo rồi ghi thêm
                saved = json.loads(int8_matmul._tile_file().read_text("utf8"))
                self.assertEqual(set(saved[int8_matmul.coop_ready()]), {"64x256", "512x256"})
                os.environ["SYNBIT_COOP_TILE"] = "1x2"
                self.check(a, b)
                self.assertEqual(int8_matmul._coop_tiles[-1], (1, 2))
        finally:
            int8_matmul._coop_plan.clear()
            int8_matmul._coop_plan.update(plan)

    def test_step_times_are_reported(self):
        self.check(np.ones((64, 64), np.int8), np.ones((64, 64), np.int8))
        times = int8_matmul.coop_last_times()
        self.assertEqual(set(times), {"stage", "upload", "kernel", "download", "readout", "wait"})
        self.assertTrue(all(np.isnan(v) or v >= 0 for v in times.values()))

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

    def test_sparse_weights_every_pattern_and_tile(self):
        """B 2:4 giữ nén trên card và bung trong nhân: mọi cách đặt 0, 1, 2 số khác 0 trong nhóm 4, giá trị
        cực trị, K lẻ, mọi cỡ ô; cùng từng giá trị với NumPy, kể cả tràn int32."""
        rng = np.random.default_rng(53)
        places = [()] + [(r,) for r in range(4)] + [(r, s) for r in range(4) for s in range(r + 1, 4)]
        k, n = 131, 150
        b = np.zeros((k, n), np.int8)
        for g in range(k // 4):
            for c in range(n):
                for r in places[(g * n + c) % len(places)]:
                    b[4 * g + r, c] = rng.choice([-128, 127, -1, 1, rng.integers(-128, 128)])
        b[[k - 3, k - 1], ::3] = -128   # nhóm cuối thiếu hàng
        self.assertTrue(int8_matmul.is_2_4(b))
        for tile in int8_matmul.TILES:
            with mock.patch.dict(os.environ, {"SYNBIT_COOP_TILE": "%dx%d" % tile}), \
                    int8_matmul.Weights(b, sparse=True, backend="coop") as w:
                for m in (1, 37, 130):
                    with self.subTest(tile=tile, m=m):
                        a = rng.choice(np.array([-128, 127, -1], np.int8), (m, k))
                        np.testing.assert_array_equal(w.matmul(a), int8_matmul.reference(a, b))
        kk = 140_000
        b = np.zeros((kk, 32), np.int8)
        b[0::4], b[3::4] = -128, -128
        with int8_matmul.Weights(b, sparse=True, backend="coop") as w:
            a = np.full((16, kk), -128, np.int8)
            np.testing.assert_array_equal(w.matmul(a), int8_matmul.reference(a, b))

    def test_sparse_weights_must_be_2_4_in_the_core(self):
        """Lõi Rust tự từ chối B không theo 2:4, không trông vào bước kiểm của Python."""
        import ctypes
        lib = int8_matmul._coop_lib()
        b = np.zeros((8, 5), np.int8)
        b[4:7, 2] = 1
        made = ctypes.c_uint64(0)
        err = lib.synbit_coop_weights_2_4(-1, b.ctypes.data, 8, 5, ctypes.byref(made))
        with self.assertRaisesRegex(RuntimeError, "column 2, rows 4..7"):
            int8_matmul._call(lib, err)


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

    def test_portable_int4_on_every_backend(self):
        rng = np.random.default_rng(48)
        a, b = random_int4(rng, (9, 33)), random_int4(rng, (33, 7))
        for backend in BACKENDS + ("numpy",):
            with self.subTest(backend=backend):
                np.testing.assert_array_equal(int8_matmul.matmul_int4(a, b, backend=backend),
                                              int8_matmul.reference(a, b))
        with self.assertRaises(ValueError):
            int8_matmul.matmul_int4(a, b * 2 + 1, backend="cpu")

    def test_weights_kept_on_the_host(self):
        rng = np.random.default_rng(49)
        b = random_int8(rng, (13, 6))
        with int8_matmul.Weights(b, backend="cpu") as w:
            self.assertEqual(w.backend, "cpu")
            a = random_int8(rng, (4, 13))
            np.testing.assert_array_equal(w.matmul(a), int8_matmul.reference(a, b))
        with int8_matmul.Weights(np.zeros((0, 6), np.int8)) as w:
            np.testing.assert_array_equal(w.matmul(np.zeros((3, 0), np.int8)), np.zeros((3, 6), np.int32))
        with self.assertRaises(ValueError):
            int8_matmul.Weights(b, bits=4)
        with self.assertRaises(ValueError):
            int8_matmul.Weights(b, bits=2)

    def test_int4_without_a_card(self):
        rng = np.random.default_rng(50)
        a, b = random_int4(rng, (5, 9)), random_int4(rng, (9, 4))
        with mock.patch.object(int8_matmul, "_default_gpu", return_value=None), \
                mock.patch.object(int8_matmul, "_coop_lib", side_effect=int8_matmul._NoCoop("không hỗ trợ")):
            np.testing.assert_array_equal(int8_matmul.matmul_int4(a, b), int8_matmul.reference(a, b))
            with self.assertRaises(ValueError):
                int8_matmul.matmul_int4(a, b * 3)

    def test_requant_by_hand(self):
        c = np.array([[5, -5, 100, -(1 << 31)], [7, -7, 0, (1 << 31) - 1]], np.int32)
        rq = int8_matmul.Requant([1, 1, 3, 1], [1, 1, 2, 0], [1, 1, 0, -1])
        np.testing.assert_array_equal(rq.apply(c), [[3, -2, 75, 127], [4, -3, 0, 127]])
        rng = np.random.default_rng(54)
        c = rng.integers(-(1 << 31), 1 << 31, (30, 9), dtype=np.int64).astype(np.int32)
        mult, shift, bias = rng.integers(-(1 << 31), 1 << 31, 9), rng.integers(0, 63, 9), rng.integers(-(1 << 31), 1 << 31, 9)
        for lo, hi in [(-128, 127), (0, 127), (-20, 20)]:
            np.testing.assert_array_equal(int8_matmul.Requant(mult, shift, bias, lo, hi).apply(c),
                                          requant_by_hand(c, mult, shift, bias, lo, hi))

    def test_requant_refuses_bad_parameters(self):
        R = int8_matmul.Requant
        for bad in [lambda: R(1.5, 0), lambda: R(1, 63), lambda: R(1, -1), lambda: R(1 << 31, 0),
                    lambda: R(1, 0, lo=5, hi=4), lambda: R(1, 0, lo=-129), lambda: R(np.ones((2, 2), int), 0),
                    lambda: R([1, 2], 0).table(3)]:
            with self.subTest(bad), self.assertRaises((TypeError, ValueError)):
                bad()
        rq = R([1, 2], 3)
        for bad in [lambda: setattr(rq, "shift", 63), lambda: rq.mult.__setitem__(0, 5),
                    lambda: rq.table(2).__setitem__((0, 0), 5)]:
            with self.subTest(bad), self.assertRaises((TypeError, ValueError)):   # sửa ngầm làm bảng cũ sai
                bad()
        np.testing.assert_array_equal(rq.table(2), [[0, 1, 3], [0, 2, 3]])
        a = np.ones((2, 2), np.int8)
        with self.assertRaises(TypeError):
            int8_matmul.matmul_int8(a, a, requant=(1, 0))
        with self.assertRaises(ValueError):
            int8_matmul.matmul_int8(a, a, backend="cpu", requant=R([1, 2, 3], 0))

    def test_requant_and_verify_on_every_backend(self):
        rng = np.random.default_rng(55)
        a, b = random_int8(rng, (9, 70)), random_int8(rng, (70, 11))
        rq = random_requant(rng, 11, lo=0)
        want = rq.apply(int8_matmul.reference(a, b))
        for backend in BACKENDS + ("numpy",):
            with self.subTest(backend=backend):
                np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b, backend=backend, requant=rq, verify=True), want)
                with int8_matmul.Weights(b, backend=backend) as w:
                    np.testing.assert_array_equal(w.matmul(a, requant=rq, verify=True), want)

    def test_freivalds(self):
        rng = np.random.default_rng(56)
        a, b = random_int8(rng, (30, 200)), random_int8(rng, (200, 20))
        c = int8_matmul.reference(a, b)
        self.assertTrue(int8_matmul.freivalds(a, b, c))
        for i, j, change in [(0, 0, 1), (29, 19, -1), (5, 7, 1 << 30), (3, 3, 1 << 20)]:
            bad = c.copy()
            bad[i, j] += change
            with self.subTest(at=(i, j), change=change):
                self.assertFalse(int8_matmul.freivalds(a, b, bad))
        with self.assertRaises(ValueError):
            int8_matmul.freivalds(a, b, c.astype(np.int64))
        k = int8_matmul._verify_limit(8) + 1
        with self.assertRaises(ValueError):
            int8_matmul.freivalds(np.zeros((1, k), np.int8), np.zeros((k, 1), np.int8), np.zeros((1, 1), np.int32))
        with self.assertRaises(ValueError):
            int8_matmul.matmul_int8(np.zeros((1, k), np.int8), np.zeros((k, 1), np.int8), verify=True)
        int8_matmul.matmul_int4(np.zeros((1, k), np.int8), np.zeros((k, 1), np.int8), backend="numpy", verify=True)

    def test_verify_catches_a_wrong_result_on_the_host(self):
        rng = np.random.default_rng(57)
        a, b = random_int8(rng, (6, 40)), random_int8(rng, (40, 5))
        wrong = int8_matmul.reference(a, b)
        wrong[2, 3] += 1
        with mock.patch.object(int8_matmul, "_int32", return_value=wrong), \
                self.assertRaises(int8_matmul.ResultMismatch):
            int8_matmul.matmul_int8(a, b, backend="cpu", verify=True)

    def test_prune_2_4(self):
        b = np.array([[1, 0], [-5, 0], [3, 0], [5, 9], [7, 0], [-7, 0]], np.int8)
        p = int8_matmul.prune_2_4(b)
        np.testing.assert_array_equal(p, [[0, 0], [-5, 0], [0, 0], [5, 9], [7, 0], [-7, 0]])
        self.assertTrue(int8_matmul.is_2_4(p))
        self.assertFalse(int8_matmul.is_2_4(b))
        rng = np.random.default_rng(58)
        x = int8_matmul.prune_2_4(random_int8(rng, (131, 9)))
        self.assertTrue(int8_matmul.is_2_4(x))
        np.testing.assert_array_equal(int8_matmul.prune_2_4(x), x)
        with self.assertRaises(ValueError):
            int8_matmul.Weights(b, sparse=True, backend="cpu")
        with self.assertRaises(ValueError):
            int8_matmul.Weights(np.zeros((8, 2), np.int8), bits=4, sparse=True, backend="cpu")

    def test_compressed_layout(self):
        """Giải nén bố cục 2:4 (mô tả ở _SPARSE_SOURCE) bằng tay phải ra lại đúng B chuyển vị đã đệm."""
        rng = np.random.default_rng(59)
        b = int8_matmul.prune_2_4(random_int8(rng, (200, 7)))
        b[:8] = 0   # có cả nhóm toàn số 0
        np_, kp, row = int8_matmul._padded(7, 200, 8, sparse=True)
        packed = int8_matmul._compress_2_4(b, np_, kp).reshape(np_, kp // 128, 80)
        self.assertEqual(packed.shape[1] * 80, row)
        back = np.zeros((np_, kp), np.int8)
        for n in range(np_):
            for blk in range(kp // 128):
                vals = packed[n, blk, :64].view(np.int8)
                meta = packed[n, blk, 64:].view(np.uint32)
                for grp in range(32):
                    nib = (int(meta[grp // 8]) >> (4 * (grp % 8))) & 15
                    for slot, pos in enumerate((nib & 3, nib >> 2)):
                        back[n, blk * 128 + grp * 4 + pos] += vals[grp * 2 + slot]
        expect = np.zeros((np_, kp), np.int8)
        expect[:7, :200] = b.T
        np.testing.assert_array_equal(back, expect)

    def test_sparse_weights_on_the_host(self):
        rng = np.random.default_rng(60)
        b = int8_matmul.prune_2_4(random_int8(rng, (37, 6)))
        a = random_int8(rng, (4, 37))
        for backend in BACKENDS:
            with self.subTest(backend=backend), int8_matmul.Weights(b, backend=backend, sparse=True) as w:
                np.testing.assert_array_equal(w.matmul(a, verify=True), int8_matmul.reference(a, b))

    def test_falls_back_without_a_card(self):
        rng = np.random.default_rng(1)
        a, b = random_int8(rng, (5, 9)), random_int8(rng, (9, 4))
        with mock.patch.object(int8_matmul, "_default_gpu", return_value=None):
            np.testing.assert_array_equal(int8_matmul.matmul_int8(a, b), a.astype(np.int32) @ b.astype(np.int32))


if __name__ == "__main__":
    unittest.main()
