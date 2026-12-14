"""Mảng nhiều chiều (synbit/ndarray.py) so với NumPy: nhân ma trận, cộng theo trục, chuyển vị.

Chạy: PYTHONPATH=. python bench/ndarray_bench.py [số lần] [cạnh ...]
Ma trận vuông f32 cạnh x cạnh, seed 2026. Mỗi số đo là trung vị (ms) của cả lời gọi, tính tới khi
kết quả đã về NumPy; dữ liệu vào đã nằm sẵn trên card; lần chạy đầu (dựng kernel) bị bỏ.
verify=False (không chạy lại mẫu trên CPU). "bit_exact" so với bản cộng tuần tự theo chỉ số.
"""
import json
import platform
import statistics
import sys
import time

import numpy as np

import synbit.array as sb
import synbit.ndarray as nd

REPEAT = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SIDES = [int(a) for a in sys.argv[2:]] or [256, 1024, 2048]


def median_ms(work):
    work()
    times = []
    for _ in range(REPEAT):
        started = time.perf_counter()
        work()
        times.append((time.perf_counter() - started) * 1000)
    return round(statistics.median(times), 2)


def ordered_matmul(a, b):
    total = a[:, :1] * b[:1]
    for i in range(1, a.shape[1]):
        total = total + a[:, i:i + 1] * b[i:i + 1]
    return total


def measure(side):
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((side, side)).astype(np.float32)
    y = rng.standard_normal((side, side)).astype(np.float32)
    reference = ordered_matmul(x, y)
    result = {"ms": {"numpy": {
        "matmul": median_ms(lambda: x @ y),
        "chain": median_ms(lambda: (x @ y + x) * y),
        "sum_axis0": median_ms(lambda: x.sum(axis=0)),
        "sum_axis1": median_ms(lambda: x.sum(axis=1)),
        "transpose_add": median_ms(lambda: np.ascontiguousarray(x.T + y)),
    }}, "bit_exact": {}}
    for backend in ("gpu", "vulkan"):
        try:
            with sb.Context(backend, verify=False) as ctx:
                a, b = nd.asarray(x, context=ctx).eval(), nd.asarray(y, context=ctx).eval()
                result["ms"][backend] = {
                    "matmul": median_ms(lambda: (a @ b).to_numpy()),
                    # .eval() ends each step, so the next one starts from an array, not a graph
                    "chain": median_ms(lambda: (((a @ b).eval() + a).eval() * b).to_numpy()),
                    "sum_axis0": median_ms(lambda: a.sum(axis=0).to_numpy()),
                    "sum_axis1": median_ms(lambda: a.sum(axis=1).to_numpy()),
                    "transpose_add": median_ms(lambda: (a.T + b).to_numpy()),
                }
                result["bit_exact"][backend] = bool(np.array_equal((a @ b).to_numpy(), reference))
        except sb.SynbitError as error:
            result["ms"][backend] = f"unavailable: {error}"
    return result


def main():
    report = {"repeat": REPEAT, "python": platform.python_version(), "numpy": np.__version__, "sides": {}}
    for side in SIDES:
        report["sides"][side] = measure(side)
        print(side, json.dumps(report["sides"][side]), file=sys.stderr, flush=True)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
