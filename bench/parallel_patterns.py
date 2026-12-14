"""Same answer, same amount of work, different shape: what does the GPU prefer?

    PYTHONPATH=. python bench/parallel_patterns.py [--json out.json]

Every kernel is written in today's SynBit subset and checked against NumPy.
Times are resident-data launch + wait on CUDA, median of 7.
"""
import argparse
import json
import statistics
import time

import numpy as np

from synbit import backends, rust_core
from synbit.cuda import Gpu

# --- adding up 4M numbers ---------------------------------------------------
ONE_WORKER = """
def k(t: index, a: u32s) -> u32:
    s = u32(0)
    for i in range(len(a)):
        s += a[i]
    return s
"""
OWN_BLOCK = """
def k(t: index, a: u32s, size: i32) -> u32:
    s = u32(0)
    base = t * size
    for i in range(size):
        s += a[base + i]
    return s
"""
INTERLEAVED = """
def k(t: index, a: u32s, size: i32, workers: i32) -> u32:
    s = u32(0)
    for i in range(size):
        s += a[t + i * workers]
    return s
"""

# --- loops of unequal length ------------------------------------------------
MIXED = """
def k(t: index) -> u32:
    s = u32(t)
    for i in range(((t * 37) % 64) * 16):
        s = s * u32(1664525) + u32(1013904223)
    return s
"""
GROUPED = """
def k(t: index) -> u32:
    s = u32(t)
    for i in range((((t // 32) * 37) % 64) * 16):
        s = s * u32(1664525) + u32(1013904223)
    return s
"""


def timed(gpu, source, threads, scalars=(), arrays=()):
    runner = backends.Runner(gpu, rust_core.compile_source(source), mode="rust")
    out = gpu.alloc(4 * threads).zero()
    bufs = [(gpu.alloc(a.nbytes).upload(a), len(a)) for a in arrays]

    def once():
        t = time.perf_counter()
        runner.launch(threads, out, scalars, bufs)
        gpu.sync()
        return (time.perf_counter() - t) * 1000

    runner.reset_status()
    once()
    ms = statistics.median(once() for _ in range(7))
    runner.check()
    result = out.download(threads)
    out.free()
    for b, _ in bufs:
        b.free()
    return ms, result


def full_sum(gpu, a, expected):
    """4M numbers down to one: three parallel launches, data stays on the card."""
    runner = backends.Runner(gpu, rust_core.compile_source(INTERLEAVED), mode="rust")
    steps = [(256, len(a) // 256), (256, len(a) // 256 // 256), (len(a) // 256 // 256, 1)]
    bufs = [gpu.alloc(a.nbytes).upload(a)] + [gpu.alloc(4 * w).zero() for _, w in steps]
    # each launch has its own parameter buffers, so none is overwritten early
    runners = [runner] + [backends.Runner(gpu, runner.p, mode="rust") for _ in steps[1:]]

    def once():
        t = time.perf_counter()
        for i, (r, (size, workers)) in enumerate(zip(runners, steps)):
            r.launch(workers, bufs[i + 1], (size, workers), [(bufs[i], size * workers)])
        gpu.sync()
        return (time.perf_counter() - t) * 1000

    for r in runners:
        r.reset_status()
    once()
    ms = statistics.median(once() for _ in range(7))
    for r in runners:
        r.check()
    assert bufs[-1].download(1)[0] == expected
    for b in bufs:
        b.free()
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    gpu = Gpu()
    res = {"gpu": gpu.name}

    n, size = 1 << 22, 256
    workers = n // size
    a = np.random.default_rng(2024).integers(0, 1000, n, dtype=np.uint32)
    total = a.sum(dtype=np.uint32)

    res["sum_one_worker_ms"], out = timed(gpu, ONE_WORKER, 1, arrays=[a])
    assert out[0] == total
    res["sum_own_block_ms"], out = timed(gpu, OWN_BLOCK, workers, (size,), [a])
    assert (out == a.reshape(workers, size).sum(axis=1, dtype=np.uint32)).all()
    res["sum_interleaved_ms"], out = timed(gpu, INTERLEAVED, workers, (size, workers), [a])
    assert (out == a.reshape(size, workers).sum(axis=0, dtype=np.uint32)).all()
    res["sum_to_one_number_ms"] = full_sum(gpu, a, total)

    threads = 1 << 20
    res["loops_mixed_ms"], mixed = timed(gpu, MIXED, threads)
    res["loops_grouped_ms"], grouped = timed(gpu, GROUPED, threads)
    trips = lambda key: int((((key * 37) % 64) * 16).sum())
    t = np.arange(threads, dtype=np.int64)
    res["loops_total_trips"] = {"mixed": trips(t), "grouped": trips(t // 32)}
    for source, out in ((MIXED, mixed), (GROUPED, grouped)):
        cpu = rust_core.run(rust_core.compile_source(source), 256, backend="cpu")
        assert (cpu == out[:256]).all()

    for key, value in res.items():
        print(f"{key:24s} {value:.3f}" if isinstance(value, float) else f"{key:24s} {value}")
    if args.json:
        with open(args.json, "w", encoding="utf8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
