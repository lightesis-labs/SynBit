"""Fixed cost of one small synbit.array expression: upload, fused kernels, one number back.

    python bench/overhead_bench.py gpu      # or vulkan
"""
import pathlib
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import synbit.array as sb  # noqa: E402


def main(backend):
    rng = np.random.default_rng(1)
    for verify in (False, True):
        for n in (1024, 16384):
            sb.use(backend, verify=verify)
            data = [rng.random(n, dtype=np.float32) for _ in range(205)]
            times = []
            for values in data:
                start = time.perf_counter()
                x = sb.array(values)
                sb.where(x > 0.5, x * 2 + 1, 0.0).sum()
                times.append((time.perf_counter() - start) * 1000)
            print(f"{backend} verify={verify} n={n}: {statistics.median(times[5:]):.2f} ms")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gpu")
