"""Bộ thông dịch CUDA giữ mảng thanh ghi r[MAX_REGS] trong bộ nhớ cục bộ: so r[64] với r[256].
Chạy: python experiments/regs_v6/interp_regs_ab.py (cần card NVIDIA)."""
import statistics
import time

import numpy as np

from synbit import backends, compiler
from synbit.cuda import Gpu

SRC = """
def f(i: index, n: i32, a: f32s) -> f32:
    x = a[i % len(a)]
    k = 0
    while k < n:
        x = x * 1.0001 + 0.5
        k += 1
    return x
"""


def measure(regs, threads=1 << 22, rounds=15):
    backends.MAX_REGS = regs
    gpu = Gpu()
    p = compiler.compile_source(SRC)
    runner = backends.Runner(gpu, p, "interp")
    a = np.linspace(0, 1, 4096, dtype=np.float32).view(np.uint32)
    runner.run(threads, [64], [a.copy()])
    times = []
    for _ in range(rounds):
        t = time.perf_counter()
        runner.run(threads, [64], [a.copy()])
        times.append((time.perf_counter() - t) * 1e3)
    runner.close()
    return statistics.median(times)


if __name__ == "__main__":
    for regs in (64, 256, 64, 256):
        print(f"r[{regs}]: {measure(regs):.2f} ms (trung vị 15 lần)")
