"""Exact against fast f32 arithmetic on the CUDA card: kernel time and how far results move.

    python bench/fast_mode_bench.py

Times are medians of the bare kernel (launch and wait, data already on the card), the two
modes taking turns. Writes results/fast_mode.json.
"""
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import kernels  # noqa: E402
from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

SEED, REPEATS = 2026, 61
POLY = """def poly(t: index, x: f32s) -> f32:
    v = x[t]
    s = 0.5
    k = 0
    while k < 64:
        s = s * v + 0.25
        k += 1
    return s
"""
BODIES = """def bodies(t: index, px: f32s, py: f32s, pz: f32s) -> f32:
    total = 0.0
    j = 0
    while j < len(px):
        dx = px[j] - px[t]
        dy = py[j] - py[t]
        dz = pz[j] - pz[t]
        inv = 1.0 / sqrt(dx * dx + dy * dy + dz * dz + 0.01)
        total = total + dx * inv * inv * inv
        j += 1
    return total
"""
SAXPY = """def saxpy(t: index, x: f32s, y: f32s, a: f32) -> f32:
    return a * x[t] + y[t]
"""
MATMUL = """def matmul(t: index, a: f32s, b: f32s, n: i32) -> f32:
    i = t // n
    j = t % n
    s = 0.0
    k = 0
    while k < n:
        s += a[i * n + k] * b[k * n + j]
        k += 1
    return s
"""


def workloads():
    """name -> (program, threads, scalars, input arrays)"""
    rng = np.random.default_rng(SEED)

    def numbers(n):
        return rng.random(n, dtype=np.float32)

    build = rust_core.compile_source
    side, long, short, bodies, order = 2048, 1 << 24, 1 << 22, 1 << 14, 1024
    return {
        "mandelbrot 2048x2048": (rust_core.compile_kernel(kernels.mandelbrot), side * side,
                                 (side, -2.0, -1.5, 3.0 / side, 3.0 / side, 1000), []),
        "16384 bodies, one axis": (build(BODIES), bodies, (), [numbers(bodies) for _ in range(3)]),
        "polynomial, 64 rounds, 4M": (build(POLY), short, (), [numbers(short)]),
        "a*x+y, 16M": (build(SAXPY), long, (2.5,), [numbers(long), numbers(long)]),
        "matrix product 1024": (build(MATMUL), order * order, (order,),
                                [numbers(order * order), numbers(order * order)]),
    }


def measure(gpu, program, n, scalars, arrays):
    buffers = [(gpu.alloc(a.nbytes).upload(a.view(np.uint32)), a.size) for a in arrays]
    out = gpu.alloc(4 * n).zero()
    runners = {fast: Runner(gpu, program, fast=fast) for fast in (False, True)}
    times, results = {False: [], True: []}, {}
    try:
        for round_ in range(REPEATS + 1):
            for fast in (False, True) if round_ % 2 else (True, False):
                runner = runners[fast]
                runner.reset_status()
                start = time.perf_counter()
                runner.launch(n, out, scalars, buffers)
                runner.check()
                if round_:   # the first round warms up
                    times[fast].append((time.perf_counter() - start) * 1000)
                    if round_ == REPEATS:
                        results[fast] = out.download(n).copy()
    finally:
        for runner in runners.values():
            runner.close()
        for buffer, _ in buffers:
            buffer.free()
        out.free()
    exact, fast = results[False], results[True]
    row = {"exact_ms": float(np.median(times[False])), "fast_ms": float(np.median(times[True])),
           "values": n, "different": int(np.count_nonzero(exact != fast))}
    if program.returns == "f32":
        want, got = exact.view(np.float32).astype(np.float64), fast.view(np.float32).astype(np.float64)
        nonzero = want != 0
        row["max_relative"] = float(np.max(np.abs(got - want)[nonzero] / np.abs(want[nonzero]), initial=0.0))
    return row


def main():
    gpu = Gpu(0)
    rows = {name: measure(gpu, *job) for name, job in workloads().items()}
    for name, row in rows.items():
        print(f"{name}: exact {row['exact_ms']:.3f} ms, fast {row['fast_ms']:.3f} ms "
              f"(x{row['exact_ms'] / row['fast_ms']:.2f}), {row['different']}/{row['values']} values differ, "
              f"max relative {row.get('max_relative', '-')}")
    report = {"device": gpu.name, "python": platform.python_version(), "os": platform.platform(),
              "seed": SEED, "repeats": REPEATS, "rows": rows}
    path = os.path.join(ROOT, "results", "fast_mode.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(path)


if __name__ == "__main__":
    main()
