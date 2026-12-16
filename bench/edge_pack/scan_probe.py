"""Đường quét 8 bit trên CPU: hàm hiện tại so với cách xếp theo hàng (cùng kết quả số nguyên)."""
import os
import sys
import time

import numpy as np

sys.path.append(r"H:\SynVec")
from synvec import kernels as K

ROWS, DIM = 100_000, 768
rng = np.random.default_rng(7)
rows = rng.integers(-127, 128, (ROWS, DIM), dtype=np.int8)
q = rng.integers(-127, 128, (1, DIM), dtype=np.int32)
codes = np.ascontiguousarray(rows.view(np.uint32).T)


def by_row(chunk=2048):
    qf, out = q[0].astype(np.float32), np.empty((1, ROWS), np.int32)

    def block(lo):
        out[0, lo:lo + chunk] = (rows[lo:lo + chunk].astype(np.float32) @ qf).astype(np.int32)

    list(K._POOL.map(block, range(0, ROWS, chunk)))
    return out


def median(fn):
    fn()
    times = []
    for _ in range(9):
        t = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(times)), 1), out


now, a = median(lambda: K.cpu_scores(codes, ROWS, q))
alt, b = median(by_row)
print(f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', '-')} current={now}ms row_layout={alt}ms identical={np.array_equal(a, b)}")

import ctypes as C
lib = C.CDLL(os.path.abspath("dot.dll"))
lib.dot_rows.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t, C.c_void_p, C.c_void_p]
lib.dot_rows.restype = None


def native(chunk=4096):
    qs, out = q[0].astype(np.int16), np.empty((1, ROWS), np.int32)

    def block(lo):
        lib.dot_rows(rows.ctypes.data + lo * DIM, min(chunk, ROWS - lo), DIM, qs.ctypes.data, out.ctypes.data + lo * 4)

    list(K._POOL.map(block, range(0, ROWS, chunk)))
    return out


simd, c = median(native)
print(f"native_avx2={simd}ms identical={np.array_equal(a, c)}")
