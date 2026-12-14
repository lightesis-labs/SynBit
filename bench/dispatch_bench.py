"""Điểm hoà vốn CPU (Rust) / card của phép tính mảng kiểu NumPy (synbit.array).

python bench/dispatch_bench.py [backend]   -> in bảng ms; mỗi lượt dùng dữ liệu mới (không trúng đệm)
"""
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, ".")
import synbit.array as sb          # noqa: E402

card = sys.argv[1] if len(sys.argv) > 1 else "gpu"
rng = np.random.default_rng(2026)


def run(backend, n, repeat=5):
    sb.use(backend, verify=False)
    times = []
    for i in range(repeat + 1):
        a = rng.random(n, dtype=np.float32)
        t = time.perf_counter()
        x = sb.array(a)
        got = float(sb.where(x > 0.5, x * 2 + 1, 0.0).sum())
        times.append((time.perf_counter() - t) * 1e3)
    return round(statistics.median(times[1:]), 2)


for p in range(8, 23, 2):
    n = 1 << p
    print(n, "cpu", run("cpu", n), card, run(card, n), flush=True)
