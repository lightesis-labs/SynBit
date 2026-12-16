"""Đo thử: thay vòng lặp truy hồi tuyến tính bằng lũy thừa ma trận 2x2 (viết tay, chưa tự động).

Số nguyên: Fibonacci theo modulo 2^32, phải giống từng bit.
Số thực f32: x = a*x + b, đếm số ô lệch bit sau khi đổi thứ tự tính.
Chạy: .venv-duel\\Scripts\\python experiments\\loop_to_matrix\\recurrence.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from synbit import rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu
from matmul_gap_bench import timed

SEED = 2026
THREADS = 1 << 20
CHECK_THREADS = 4096
STEPS = (4, 16, 64, 256, 1024, 16384)
FLOAT_A, FLOAT_B = 0.999, 0.5

FIB_LOOP = """def f(t: index, x0: u32s, x1: u32s, out: u32s, m: i32) -> None:
    prev = x0[t]
    cur = x1[t]
    k = 0
    while k < m:
        step = prev + cur
        prev = cur
        cur = step
        k += 1
    out[t] = cur
"""

FIB_MATRIX = """def f(t: index, x0: u32s, x1: u32s, out: u32s, m: i32) -> None:
    prev = x0[t]
    cur = x1[t]
    a: u32 = 1
    b: u32 = 1
    c: u32 = 1
    d: u32 = 0
    e = m
    while e > 0:
        if e & 1:
            top = a * cur + b * prev
            prev = c * cur + d * prev
            cur = top
        na = a * a + b * c
        nb = a * b + b * d
        nc = c * a + d * c
        nd = c * b + d * d
        a = na
        b = nb
        c = nc
        d = nd
        e >>= 1
    out[t] = cur
"""

FLOAT_LOOP = """def f(t: index, x: f32s, out: f32s, a: f32, b: f32, m: i32) -> None:
    v = x[t]
    k = 0
    while k < m:
        v = a * v + b
        k += 1
    out[t] = v
"""

# [[p, q], [0, 1]] is the matrix of v -> p*v + q; squaring it doubles the number of steps.
FLOAT_MATRIX = """def f(t: index, x: f32s, out: f32s, a: f32, b: f32, m: i32) -> None:
    v = x[t]
    p = a
    q = b
    e = m
    while e > 0:
        if e & 1:
            v = p * v + q
        q = p * q + q
        p = p * p
        e >>= 1
    out[t] = v
"""


def fib_reference(x0, x1, m):
    prev, cur = x0.copy(), x1.copy()
    for _ in range(m):
        prev, cur = cur, prev + cur
    return cur


def measure(gpu, source, inputs, scalars):
    """Kernel time with the data already on the card, and the output words."""
    runner = Runner(gpu, rust_core.compile_source(source))
    buffers = [gpu.alloc(a.nbytes).upload(a) for a in inputs]
    out = gpu.alloc(4 * THREADS).zero()
    scratch = gpu.alloc(4 * THREADS)
    arrays = [(buf, THREADS) for buf in buffers] + [(out, THREADS)]

    def launch():
        runner.reset_status()
        runner.launch(THREADS, scratch, scalars, arrays)
        runner.check()

    ms = timed(launch)
    return ms, out.download(THREADS)


def check_backends(source, x0, x1, m, expected):
    program = rust_core.compile_source(source)
    for backend in ("cpu", "gpu", "vulkan"):
        out = np.zeros(x0.size, np.uint32)
        rust_core.run(program, x0.size, (m,), [x0.copy(), x1.copy(), out], backend=backend)
        if not np.array_equal(out, expected):
            raise AssertionError(f"{backend} m={m}: khác bản tham chiếu")


def main():
    gpu = Gpu(0)
    rng = np.random.default_rng(SEED)
    x0 = rng.integers(0, 2**32, THREADS, dtype=np.uint32)
    x1 = rng.integers(0, 2**32, THREADS, dtype=np.uint32)

    print("Số nguyên (Fibonacci mod 2^32)")
    for m in STEPS:
        expected = fib_reference(x0, x1, m)
        results = [measure(gpu, source, [x0, x1], (m,)) for source in (FIB_LOOP, FIB_MATRIX)]
        for name, (_, out) in zip(("lặp", "ma trận"), results):
            if not np.array_equal(out, expected):
                raise AssertionError(f"{name} m={m}: khác bản tham chiếu")
        for source in (FIB_LOOP, FIB_MATRIX):
            check_backends(source, x0[:CHECK_THREADS], x1[:CHECK_THREADS], m, expected[:CHECK_THREADS])
        loop, matrix = results[0][0], results[1][0]
        print(f"m={m:>6}  lặp {loop:9.3f} ms  ma trận {matrix:7.3f} ms  tỉ lệ {loop / matrix:8.2f}")

    print("Số thực f32 (x = a*x + b)")
    x = rng.random(THREADS, dtype=np.float32).view(np.uint32)
    for m in STEPS:
        (loop, exact), (matrix, jumped) = [
            measure(gpu, source, [x], (FLOAT_A, FLOAT_B, m)) for source in (FLOAT_LOOP, FLOAT_MATRIX)]
        differ = int(np.count_nonzero(exact != jumped))
        a, b = exact.view(np.float32), jumped.view(np.float32)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise AssertionError(f"m={m}: kết quả không hữu hạn")
        worst = float(np.max(np.abs(a - b) / np.abs(a)))
        print(f"m={m:>6}  lặp {loop:9.3f} ms  ma trận {matrix:7.3f} ms  tỉ lệ {loop / matrix:8.2f}"
              f"  ô lệch {differ}/{THREADS}  lệch tương đối lớn nhất {worst:.2g}")


main()
