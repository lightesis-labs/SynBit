"""Lớp mảng kiểu NumPy (synbit/array.py) so với NumPy.

Chạy: PYTHONPATH=. python bench/array_bench.py [số lần] [n ...]
Mỗi số đo là trung vị (ms) của cả lời gọi, tính tới khi giá trị đã về Python; lần chạy đầu (dựng
kernel, mở thiết bị) bị bỏ. Backend cpu là trình thông dịch kernel nên chỉ đo ở n nhỏ nhất.
"""
import json
import platform
import statistics
import sys
import time

import numpy as np

import synbit.array as sb

REPEAT = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SIZES = [int(a) for a in sys.argv[2:]] or [1 << 16, 1 << 20, 1 << 24]


def median_ms(work):
    work()
    times = []
    for _ in range(REPEAT):
        started = time.perf_counter()
        work()
        times.append((time.perf_counter() - started) * 1000)
    return round(statistics.median(times), 2)


def long_chain(x, y):
    """Twenty element-wise operations: NumPy makes a pass and a temporary for each."""
    z = x
    for _ in range(10):
        z = z * 0.5 + y
    return z


def measure(n, backends):
    rng = np.random.default_rng(2026)
    host = rng.standard_normal(n).astype(np.float32)
    other = rng.standard_normal(n).astype(np.float32)
    ms = {"numpy": {
        "filter_sum": median_ms(lambda: np.where(host > 0, host * 2 + 1, 0.0).sum(dtype=np.float32)),
        "dot": median_ms(lambda: np.dot(host, other)),
        "filter_array": median_ms(lambda: np.where(host > 0, host * 2 + 1, 0.0).astype(np.float32)),
        "long_chain_sum": median_ms(lambda: long_chain(host, other).sum(dtype=np.float32)),
    }}
    for backend in backends:
        try:
            with sb.Context(backend, verify=False) as ctx:
                x, y = ctx.asarray(host), ctx.asarray(other)

                def chain():
                    return sb.where(x > 0, x * 2 + 1, 0.0)

                ms[backend] = {
                    "filter_sum": median_ms(lambda: chain().sum()),
                    "dot": median_ms(lambda: sb.dot(x, y)),
                    # to_numpy chứ không eval: eval để kết quả nằm lại trên card
                    "filter_array": median_ms(lambda: chain().to_numpy()),
                    "filter_sum_stored_first": median_ms(lambda: chain().eval().sum()),
                    "long_chain_sum": median_ms(lambda: long_chain(x, y).sum()),
                }
        except sb.SynbitError as error:
            ms[backend] = f"unavailable: {error}"
    return ms


def main():
    result = {"repeat": REPEAT, "python": platform.python_version(), "numpy": np.__version__, "ms": {}}
    for n in SIZES:
        result["ms"][n] = measure(n, ("cpu", "gpu", "vulkan") if n == min(SIZES) else ("gpu", "vulkan"))
        print(n, json.dumps(result["ms"][n]), file=sys.stderr, flush=True)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
