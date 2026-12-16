"""Nhân ma trận f16 (tensor core, lựa chọn bật khi chạy) so với NumPy float32 (BLAS): tốc độ và sai số.
Chạy: PYTHONPATH=. python bench/f16_matmul_bench.py [số lần]. Hạt giống 2026, dữ liệu chuẩn tắc N(0,1) làm tròn f16.
Sai số: so với tổng float64 của cùng đầu vào f16; 'tối đa/cận' = sai lệch lớn nhất chia cận lý thuyết K*2^-23*sum|tích|."""
import ctypes as C
import statistics
import sys
import time

import numpy as np

from synbit import f16_matmul as m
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
    print("cạnh | f16 trọn gói | f16 chỉ nhân | NumPy f32 (BLAS) | sai lệch tối đa | tối đa/cận | sai lệch f32 BLAS")
    rng = np.random.default_rng(2026)
    fn = m._kernels_for(gpu)[0]
    for s in (256, 512, 1024, 2048, 4096):
        a, b = (rng.standard_normal((s, s)).astype(np.float16) for _ in range(2))
        full = med(lambda: m.matmul_f16(a, b, gpu), n)
        sp = -(-s // 64) * 64
        pad = lambda x: np.pad(x, ((0, sp - s), (0, sp - s)))
        da, db, dc, ds = gpu.alloc(sp * sp * 2), gpu.alloc(sp * sp * 2), gpu.alloc(s * s * 4), gpu.alloc(4)
        da.upload(pad(a)); db.upload(pad(np.ascontiguousarray(b.T))); ds.zero()
        u32, u64 = C.c_uint32, C.c_uint64
        args = [da, db, dc, u32(s), u32(s), u32(sp), u32(sp), u32(sp), u64(sp * sp), u64(sp * sp), u64(s * s), ds]

        def kernel():
            gpu.launch(fn, (sp // 64) ** 2 * 128, args, block=128)
            gpu.sync()
        k = med(kernel, n)
        for x in (da, db, dc, ds):
            x.free()
        af, bf = a.astype(np.float32), b.astype(np.float32)
        nf = med(lambda: af @ bf, n)
        if s <= 2048:
            got = m.matmul_f16(a, b, gpu).astype(np.float64)
            exact = m.reference(a, b).astype(np.float64)
            err = np.abs(got - exact)
            ratio = float((err / np.maximum(m.error_bound(a, b), 1e-30)).max())
            blas = float(np.abs((af @ bf).astype(np.float64) - exact).max())
            print(f"{s} | {full:.2f} | {k:.3f} | {nf:.2f} | {err.max():.2e} | {ratio:.3f} | {blas:.2e}")
        else:
            print(f"{s} | {full:.2f} | {k:.3f} | {nf:.2f} | - | - | -")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 9)
