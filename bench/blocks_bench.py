"""Building blocks on the GPU: fused versus step by step, and the new scan versus the old one.

Data: N float32 values from a normal distribution (seed 2026). CUDA: the plan's buffers stay
on the device and each launch sequence is timed from the host with a sync at the end (median
of REPEATS after one warm-up). Vulkan: vulkan_steps' GPU timestamps (median of REPEATS).
Every variant's result is checked against the CPU backend first.

    PYTHONPATH=. python bench/blocks_bench.py [N] [REPEATS] [RUN-LABEL]
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from synbit import rust_core
from synbit.blocks import (DeviceRun, Flow, Plan, _device, _program, collect_plan, execute, put,
                           reduce_plan, scan_plan)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 24
REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
RUN = f"_{sys.argv[3]}" if len(sys.argv) > 3 else ""
OUT = Path(__file__).resolve().parent.parent / "results" / f"blocks_bench{RUN}.json"

# the agent layer's scan (synbit/agent.py, Session.scan): log2(n) launches of n threads
HILLIS = ("def scan_step(t: index, a: f32s, d: i32) -> f32:\n    x = a[t]\n"
          "    if t >= d:\n        y = a[t - d]\n        x = x + y\n    return x\n")


def hillis_plan(n):
    plan = Plan()
    current, d = plan.buffer(n), 1
    while d < n:
        nxt = plan.buffer(n)
        plan.step(HILLIS, n, [d], [current], nxt)
        current, d = nxt, d * 2
    plan.result = current
    return plan


def time_cuda(plan, bits):
    programs = [_program(s, False) for s in plan.sources]
    with put(bits) as data:
        run = DeviceRun(_device("gpu"), plan, programs, data._materialize().buffer)
        try:
            run.run()                        # makes the buffers; the timed runs reuse them
            times = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                run.run()
                times.append((time.perf_counter() - start) * 1e3)
            return statistics.median(times)
        finally:
            run.free()


def time_vulkan(plan, bits):
    programs = [_program(s, False) for s in plan.sources]
    buffers = [np.array(i, np.uint32) if i is not None else np.zeros(s, np.uint32) for s, i in plan.buffers]
    buffers[0] = bits.copy()
    timing = rust_core.vulkan_steps(programs, plan.steps, buffers, repeats=REPEATS)
    return statistics.median(timing["gpu_ms"] or timing["ms"])


def check(plan, bits, want):
    if not np.array_equal(execute(plan, bits, "gpu"), want):
        raise SystemExit(f"GPU result differs from the CPU backend for {plan.sources[0][:40]!r}")


def main():
    data = np.random.default_rng(2026).standard_normal(N).astype(np.float32)
    bits = data.view(np.uint32).copy()
    small = bits[:1 << 16]
    rows = []

    def measure(name, plan, small_plan):
        check(small_plan, small, execute(small_plan, small, "cpu"))
        row = {"name": name, "launches": len(plan.steps), "cuda_ms": time_cuda(plan, bits),
               "vulkan_ms": time_vulkan(plan, bits)}
        row["cuda_GBps"] = round(N * 4 / row["cuda_ms"] / 1e6, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)

    # 1. filter -> map -> sum: one fused pass, versus materialising the kept values first
    flow = Flow("f32").filter("x > 0.0").map("x * x")
    fused, fused_small = reduce_plan(flow, N, "add"), reduce_plan(flow, small.size, "add")
    measure("fused filter+map+sum", fused, fused_small)
    unfused, unfused_small = collect_plan(flow, N), collect_plan(flow, small.size)
    measure("step 1 of unfused: collect kept values", unfused, unfused_small)
    kept = int((data > 0).sum())
    rest = reduce_plan(Flow("f32"), kept, "add")
    rows[-1]["note"] = f"then step 2 sums {kept} kept values"
    rows.append({"name": "step 2 of unfused: sum kept values", "launches": len(rest.steps),
                 "cuda_ms": time_cuda(rest, bits[:kept]), "vulkan_ms": time_vulkan(rest, bits[:kept])})
    print(json.dumps(rows[-1]), flush=True)

    # 2. plain sum: number of first-pass workers and the agent layer's pairwise tree
    for threads in (16384, 65536, 262144):
        plan = reduce_plan(Flow("f32"), N, "add", threads)
        measure(f"sum, {threads} workers, fan 32", plan, reduce_plan(Flow("f32"), small.size, "add", threads))
    tree = reduce_plan(Flow("f32"), N, "add", N // 2, 2)
    tree_small = reduce_plan(Flow("f32"), small.size, "add", small.size // 2, 2)
    measure("sum, pairwise tree (agent layer)", tree, tree_small)

    # 3. running sum: chunked scan versus Hillis-Steele
    for chunk in (4, 8, 16, 32, 128):
        plan, plan_small = scan_plan(Flow("f32"), N, "add", True, chunk), scan_plan(Flow("f32"), small.size, "add", True, chunk)
        measure(f"scan, chunk {chunk}", plan, plan_small)
    hillis, hillis_small = hillis_plan(N), hillis_plan(small.size)
    measure("scan, Hillis-Steele (agent layer)", hillis, hillis_small)

    start = time.perf_counter()
    np.cumsum(data)
    rows.append({"name": "numpy cumsum (CPU, one thread)", "cpu_ms": (time.perf_counter() - start) * 1e3})
    start = time.perf_counter()
    np.sum(data[data > 0] ** 2)
    rows.append({"name": "numpy filter+square+sum (CPU)", "cpu_ms": (time.perf_counter() - start) * 1e3})
    print(json.dumps(rows[-2:]))

    OUT.write_text(json.dumps({"n": N, "repeats": REPEATS, "seed": 2026, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
