"""Compare executing a kernel as plain Python with running it through SynBit.

Run: .venv\\Scripts\\python bench\\python_vs_synbit.py [--quick]
Writes results/python_vs_synbit.md and results/python_vs_synbit.json.

Columns (ms, median of 3 after one warm-up unless noted):
  cpython   the same source called once per thread in a Python loop; above
            CPYTHON_CAP threads a strided sample is timed and scaled (marked est)
  numpy     hand-vectorised NumPy (where a natural vectorisation exists)
  rust-cpu  rust_core.run(backend="cpu"): the Rust reference interpreter, whole call
  cuda call rust_core.run(backend="gpu"): whole call incl. driver load, context, copies
  vulkan    rust_core.run_timed GPU kernel time (device-side), and the whole call
  cuda res  Runner with data already on the GPU: launch + sync only
"whole call" includes JSON transfer of arrays; that is the cost a Python caller pays.
Results from every SynBit backend must be bit-identical or the run stops.
"""
import inspect
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import kernels  # noqa: E402
from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

REPEATS = 3
CPYTHON_CAP = 20000

# Sizes stay <= 2**16: larger starts exceed 32 bits mid-trajectory, where SynBit wraps and Python does not.
COLLATZ = '''def collatz(i: index) -> i32:
    x = i + 1
    steps = 0
    while x != 1:
        if x % 2 == 0:
            x = x // 2
        else:
            x = 3 * x + 1
        steps += 1
    return steps
'''
AXPY = '''def axpy(i: index, a: i32s, b: i32s) -> i32:
    return a[i] * 3 + b[i]
'''


def median_ms(fn, repeats=REPEATS):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def python_function(source):
    scope = {"f32": float, "i32": int, "u32": int}
    exec("from __future__ import annotations\n" + source, scope)
    defined = [v for k, v in scope.items() if inspect.isfunction(v)]
    return defined[0]


def mandelbrot_numpy(n, side, limit, x0, y0, step):
    i = np.arange(n, dtype=np.int32)
    cx = np.float32(x0) + (i % side).astype(np.float32) * np.float32(step)
    cy = np.float32(y0) + (i // side).astype(np.float32) * np.float32(step)
    x = np.zeros(n, np.float32)
    y = np.zeros(n, np.float32)
    count = np.zeros(n, np.int32)
    four = np.float32(4)
    for _ in range(limit):
        live = (x * x + y * y <= four) & (count < limit)
        if not live.any():
            break
        nx = x * x - y * y + cx
        ny = np.float32(2) * x * y + cy
        x, y = np.where(live, nx, x), np.where(live, ny, y)
        count += live
    return count


def workloads(quick):
    rng = np.random.default_rng(1)

    def mandel(side):
        n = side * side
        scalars = [side, -2.0, -1.5, 3.0 / side, 3.0 / side, 200]
        return dict(n=n, scalars=scalars, arrays=[],
                    numpy=lambda: mandelbrot_numpy(n, side, 200, -2.0, -1.5, 3.0 / side),
                    py_args=lambda arrays: scalars)

    def lookup(nq):
        data = np.sort(rng.integers(0, 1 << 30, 1 << 20, dtype=np.int32))
        queries = rng.integers(0, 1 << 30, nq, dtype=np.int32)
        return dict(n=nq, scalars=[], arrays=[data.view(np.uint32), queries.view(np.uint32)],
                    numpy=lambda: np.searchsorted(data, queries).astype(np.int32),
                    py_args=lambda arrays: [data.tolist(), queries.tolist()])

    def collatz(n):
        def numpy_impl():
            x = np.arange(1, n + 1, dtype=np.int32)
            steps = np.zeros(n, np.int32)
            live = x != 1
            while live.any():
                x = np.where(live, np.where(x % 2 == 0, x // 2, 3 * x + 1), x)
                steps += live
                live = x != 1
            return steps
        return dict(n=n, scalars=[], arrays=[], numpy=numpy_impl, py_args=lambda arrays: [])

    def axpy(n):
        a = rng.integers(0, 1000, n, dtype=np.int32)
        b = rng.integers(0, 1000, n, dtype=np.int32)
        return dict(n=n, scalars=[], arrays=[a.view(np.uint32), b.view(np.uint32)],
                    numpy=lambda: a * 3 + b, py_args=lambda arrays: [a.tolist(), b.tolist()])

    sizes = (lambda s: s[:2]) if quick else (lambda s: s)
    plan = [
        ("mandelbrot", inspect.getsource(kernels.mandelbrot), [(side * side, mandel(side)) for side in sizes([128, 512, 1024])]),
        ("collatz", COLLATZ, [(n, collatz(n)) for n in sizes([1 << 12, 1 << 14, 1 << 16])]),
        ("lookup", inspect.getsource(kernels.lookup), [(n, lookup(n)) for n in sizes([1 << 12, 1 << 16, 1 << 20])]),
        ("axpy", AXPY, [(n, axpy(n)) for n in sizes([1 << 14, 1 << 18, 1 << 20])]),
    ]
    return plan


def time_cpython(fn, case):
    n = case["n"]
    stride = max(1, -(-n // CPYTHON_CAP))
    threads = range(0, n, stride)
    args = case["py_args"](case["arrays"])
    start = time.perf_counter()
    sample = [fn(t, *args) for t in threads]
    ms = (time.perf_counter() - start) * 1000
    return ms * n / len(threads), stride > 1, threads, sample


def run_case(name, source, case, program, gpu, runner):
    n, scalars = case["n"], case["scalars"]

    def call(backend):
        arrays = [a.copy() for a in case["arrays"]]
        return rust_core.run(program, n, scalars, arrays, backend=backend)

    reference = call("cpu")
    for backend in ("gpu", "vulkan"):
        if not np.array_equal(reference, call(backend)):
            raise SystemExit(f"{name} n={n}: {backend} differs from the CPU reference")
    row = {"n": n}
    py_fn = python_function(source)
    row["cpython"], estimated, threads, sample = time_cpython(py_fn, case)
    row["cpython_estimated"] = estimated
    ref_signed = reference.view(np.int32)
    row["cpython_match"] = float(np.mean(np.asarray(sample) == ref_signed[list(threads)]))
    if case["numpy"]:
        row["numpy"] = median_ms(case["numpy"])
        row["numpy_match"] = bool(np.array_equal(case["numpy"](), ref_signed))
    row["rust_cpu"] = median_ms(lambda: call("cpu"))
    row["cuda_call"] = median_ms(lambda: call("gpu"))
    row["vulkan_call"] = median_ms(lambda: call("vulkan"))
    kernel_ms = []

    def vulkan_kernel():
        arrays = [a.copy() for a in case["arrays"]]
        kernel_ms.append(rust_core.run_timed(program, n, scalars, arrays, backend="vulkan")[1])
    median_ms(vulkan_kernel)
    row["vulkan_kernel"] = statistics.median(kernel_ms[1:])
    bufs = [(gpu.alloc(a.nbytes).upload(a), len(a)) for a in case["arrays"]]
    out = gpu.alloc(4 * n).zero()
    try:
        def resident():
            runner.reset_status()
            runner.launch(n, out, scalars, bufs)
            runner.check()
        row["cuda_resident"] = median_ms(resident)
        if not np.array_equal(out.download(n), reference):
            raise SystemExit(f"{name} n={n}: resident CUDA differs from the CPU reference")
    finally:
        for b, _ in bufs:
            b.free()
        out.free()
    return row


def one_time_costs(source, gpu):
    start = time.perf_counter()
    program = rust_core.compile_source(source)
    compile_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    runner = Runner(gpu, program)
    load_ms = (time.perf_counter() - start) * 1000
    return program, runner, {"compile": compile_ms, "ptx_load": load_ms}


def environment():
    def query(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "unavailable"
    return {
        "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
        "cpu": platform.processor(),
        "gpu": query("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        "repeats": REPEATS, "cpython_cap_threads": CPYTHON_CAP,
    }


def fmt(ms):
    return "-" if ms is None else (f"{ms:,.0f}" if ms >= 100 else f"{ms:.2f}")


def report(results, costs, env):
    lines = ["# Python vs SynBit", "", "Generated by `bench/python_vs_synbit.py`. Times in ms (median of "
             f"{env['repeats']} after warm-up). `est` = CPython timed on a strided sample (<= "
             f"{env['cpython_cap_threads']} threads) and scaled to n.", "",
             f"Environment: Python {env['python']}, NumPy {env['numpy']}, {env['platform']}, GPU {env['gpu']}.", "",
             "'call' columns include JSON array transfer and a private GPU context per call, as seen from Python. "
             "'resident' / 'vk kernel' are device-side only (data already on the GPU).", ""]
    for name, rows in results.items():
        lines += [f"## {name}", "",
                  "| n | cpython | numpy | rust-cpu | cuda call | vulkan call | cuda resident | vk kernel | speed-up vs cpython (resident) | cpython agrees |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            est = " est" if r["cpython_estimated"] else ""
            agree = f"{r['cpython_match']:.1%}" + ("" if r.get("numpy_match", True) else "; numpy differs")
            lines.append(f"| {r['n']:,} | {fmt(r['cpython'])}{est} | {fmt(r.get('numpy'))} | {fmt(r['rust_cpu'])} | "
                         f"{fmt(r['cuda_call'])} | {fmt(r['vulkan_call'])} | {fmt(r['cuda_resident'])} | "
                         f"{fmt(r['vulkan_kernel'])} | {r['cpython'] / r['cuda_resident']:,.0f}x | {agree} |")
        lines.append("")
    lines += ["## One-time costs (ms)", "", "| kernel | compile | CUDA init | PTX load |", "|---|---|---|---|"]
    for name, c in costs.items():
        lines.append(f"| {name} | {fmt(c['compile'])} | {fmt(c['cuda_init'])} | {fmt(c['ptx_load'])} |")
    lines += ["", "'cpython agrees' is the share of sampled threads where plain Python equals SynBit. "
              "Mandelbrot differs where Python's 64-bit floats round differently from SynBit's 32-bit floats; "
              "integer kernels must read 100%.", ""]
    return "\n".join(lines)


def main():
    quick = "--quick" in sys.argv
    env = environment()
    results, costs = {}, {}
    start = time.perf_counter()
    gpu = Gpu()
    cuda_init_ms = (time.perf_counter() - start) * 1000
    for name, source, cases in workloads(quick):
        program, runner, cost = one_time_costs(source, gpu)
        costs[name] = {**cost, "cuda_init": cuda_init_ms}
        results[name] = []
        for _, case in cases:
            row = run_case(name, source, case, program, gpu, runner)
            results[name].append(row)
            print(name, row["n"], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    out = os.path.join(ROOT, "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "python_vs_synbit.json"), "w", encoding="utf8") as f:
        json.dump({"environment": env, "results": results, "one_time_ms": costs}, f, indent=1)
    with open(os.path.join(out, "python_vs_synbit.md"), "w", encoding="utf8") as f:
        f.write(report(results, costs, env))


if __name__ == "__main__":
    main()
