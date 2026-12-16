"""Where one NumPy-in, NumPy-out a*x+y call spends its time, and whether pinning helps the way back.

    PYTHONPATH=. .venv-duel/Scripts/python.exe experiments/ram_to_card/call_breakdown.py
"""
import ctypes as C
import statistics
import sys
import time

sys.path[:0] = [".", "bench"]
import numpy as np

import duel_bench as duel
from synbit import cuda


def ms(run, runs=9):
    run()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def main():
    n = duel.LONG
    x = np.random.default_rng(2026).random(n, np.float32)
    y = x[::-1].copy()
    call = duel.SynBit("gpu").workload("saxpy", {"x": x, "y": y})["call"]
    gpu = cuda.Gpu()
    buffer = gpu.alloc(n * 4 * 4)

    def plain(out):
        gpu._ck(gpu.cu.cuMemcpyDtoH_v2(C.c_void_p(out.ctypes.data), buffer.ptr, C.c_size_t(out.nbytes)))

    def pinned(out):
        source, size = C.c_void_p(out.ctypes.data), C.c_size_t(out.nbytes)
        gpu._ck(gpu.cu.cuMemHostRegister_v2(source, size, 0))
        try:
            plain(out)
        finally:
            gpu.cu.cuMemHostUnregister(source)

    print(f"whole call                 {ms(call):7.2f} ms")
    print(f"upload one array           {ms(lambda: buffer.upload(x)):7.2f} ms")
    print(f"card alloc + free x3       {ms(lambda: [gpu.alloc(n * 4).free() for _ in range(3)]):7.2f} ms")
    for words in (n // 16, n // 4, n, n * 4):
        warm = np.ones(words, np.uint32)
        print(f"download {words * 4 >> 20:4d} MB  new array: plain {ms(lambda: plain(np.zeros(words, np.uint32))):6.2f}"
              f"  pinned {ms(lambda: pinned(np.zeros(words, np.uint32))):6.2f} |"
              f" reused array: plain {ms(lambda: plain(warm)):6.2f}  pinned {ms(lambda: pinned(warm)):6.2f}")


if __name__ == "__main__":
    main()
