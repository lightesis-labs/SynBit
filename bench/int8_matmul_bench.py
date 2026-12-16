"""Nhân ma trận int8: tensor core so với NumPy (int32) và NumPy float32 (BLAS), trọn gói và chỉ nhân.
Chạy: PYTHONPATH=. python bench/int8_matmul_bench.py [số lần] [--coop: đường Vulkan]. Hạt giống 2026; đúng sai: so từng giá trị với NumPy."""
import ctypes as C
import statistics
import sys
import time

import numpy as np

from synbit import int8_matmul as m
from synbit.cuda import Gpu


def med(f, n):
    f()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        f()
        t.append((time.perf_counter() - s) * 1000)
    return statistics.median(t)


def main(n=9):
    gpu = Gpu()
    print(gpu.name, gpu.arch, "| ms, trung vị", n, "lần")
    print("cạnh | tensor trọn gói | tensor chỉ nhân | NumPy int32 | NumPy f32 (BLAS) | khớp")
    rng = np.random.default_rng(2026)
    fn = m._kernels_for(gpu)[0]
    for s in (256, 512, 1024, 2048, 4096):
        a, b = (rng.integers(-128, 128, (s, s), dtype=np.int8) for _ in range(2))
        ok = np.array_equal(m.matmul_int8(a, b, gpu), m.reference(a, b)) if s <= 2048 else "bỏ qua"
        full = med(lambda: m.matmul_int8(a, b, gpu), n)
        sp = -(-s // 64) * 64   # cỡ đã đệm
        pad = lambda x: np.pad(x, ((0, sp - s), (0, sp - s)))
        da, db, dc, ds = gpu.alloc(sp * sp), gpu.alloc(sp * sp), gpu.alloc(s * s * 4), gpu.alloc(4)
        da.upload(pad(a)); db.upload(pad(np.ascontiguousarray(b.T))); ds.zero()
        u32, u64 = C.c_uint32, C.c_uint64
        args = [da, db, dc, u32(s), u32(s), u32(sp), u32(sp), u32(sp),
                u64(sp * sp), u64(sp * sp), u64(s * s), ds]

        def kernel():
            gpu.launch(fn, (sp // 64) ** 2 * 128, args, block=128)
            gpu.sync()
        k = med(kernel, n)
        for x in (da, db, dc, ds):
            x.free()
        ni = med(lambda: m.reference(a, b), 3 if s >= 2048 else n) if s <= 2048 else float("nan")
        af, bf = a.astype(np.float32), b.astype(np.float32)
        nf = med(lambda: af @ bf, n)
        print(f"{s} | {full:.2f} | {k:.3f} | {ni:.1f} | {nf:.2f} | {ok}")


def coop(n=9):
    """Đường Vulkan ma trận hợp tác (lõi Rust), trọn gói; chạy được cả khi không có CUDA."""
    name = m.coop_ready()
    if name is None:
        print("không có card Vulkan chạy được ma trận hợp tác int8 (hay lõi Rust chưa dựng lại)")
        return
    print(name, "| Vulkan ma trận hợp tác, ms trung vị", n, "lần")
    print("cạnh | Vulkan trọn gói | NumPy f32 (BLAS) | khớp NumPy int32")
    rng = np.random.default_rng(2026)
    for s in (256, 512, 1024, 2048, 4096):
        a, b = (rng.integers(-128, 128, (s, s), dtype=np.int8) for _ in range(2))
        ok = np.array_equal(m.matmul_int8(a, b, backend="coop"), m.reference(a, b)) if s <= 2048 else "bỏ qua"
        full = med(lambda: m.matmul_int8(a, b, backend="coop"), n)
        af, bf = a.astype(np.float32), b.astype(np.float32)
        print(f"{s} | {full:.2f} | {med(lambda: af @ bf, n):.2f} | {ok}")


if __name__ == "__main__":
    runs = 9
    if "--coop" in sys.argv:
        coop(runs)
    else:
        main(runs)
