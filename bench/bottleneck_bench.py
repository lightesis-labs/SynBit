"""Where does the time of a Synbit call go? CUDA, stage by stage, then through agent.Session.

    PYTHONPATH=. python bench/bottleneck_bench.py [--repeats 5] [--sizes 10000 1000000 16000000]

Stages are measured one by one with a wait after each, so each number is that step alone.
The driver's shader cache is off, so "load" is a first-time load.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

os.environ["CUDA_CACHE_DISABLE"] = "1"

import numpy as np

from synbit import rust_core
from synbit.agent import Session
from synbit.backends import Runner
from synbit.cuda import Gpu

KERNELS = {   # name: (element type, body computing the return value from x = a[t])
    "light": ("i32", "x * 2 + k"),
    "math": ("f32", "exp(sin(x)) + k"),
    "heavy": ("i32", None),
}
CHAIN = 5


def source(name, salt=0):
    dtype, expr = KERNELS[name]
    head = f"def kern(t: index, a: {dtype}s, k: {dtype}) -> {dtype}:\n    x = a[t]\n"
    mark = f"    x = x + {dtype}({salt})\n" if salt else ""
    if expr is None:
        return head + mark + "    for i in range(200):\n        x = x * 1103515245 + k\n    return x\n"
    return head + mark + f"    return {expr}\n"


def fused_source(steps):
    body = "".join("    x = x * 2 + k\n" for _ in range(steps))
    return "def kern(t: index, a: i32s, k: i32) -> i32:\n    x = a[t]\n" + body + "    return x\n"


def ms(fn):
    start = time.perf_counter()
    value = fn()
    return value, (time.perf_counter() - start) * 1000


def median_ms(fn, repeats):
    return statistics.median(ms(lambda: fn(i))[1] for i in range(repeats))


def data_for(dtype, n):
    values = np.random.default_rng(2026).random(n)
    return (values * 4).astype(np.float32) if dtype == "f32" else (values * 1000).astype(np.int32)


def program_cost(gpu, name):
    """One-time cost of a new program: source -> instructions -> PTX -> loaded on the card."""
    salt = time.time_ns() % 100000 + 1
    program, compile_ms = ms(lambda: rust_core.compile_source(source(name, salt)))
    _, load_ms = ms(lambda: Runner(gpu, program))
    return {"compile_ms": compile_ms, "load_ms": load_ms}


def raw_stages(gpu, name, n, repeats):
    data = data_for(KERNELS[name][0], n).view(np.uint32)
    runner = Runner(gpu, rust_core.compile_source(source(name)))
    a, out = gpu.alloc(data.nbytes), gpu.alloc(data.nbytes)

    def synced(fn):
        def step(_):
            fn()
            gpu.sync()
        return median_ms(step, repeats)

    def kernel(threads):
        def step():
            runner.reset_status()
            runner.launch(threads, out, (3,), [(a, n)])
            runner.check()
        return step

    try:
        a.upload(data)
        kernel(n)()
        return {"upload_ms": synced(lambda: a.upload(data)),
                "zero_ms": synced(out.zero),
                "launch_only_ms": synced(kernel(1)),
                "kernel_ms": synced(kernel(n)),
                "download_ms": synced(lambda: out.download(n))}
    finally:
        a.free()
        out.free()
        runner.close()


def session_stages(name, n, repeats):
    """The same work through the library. A new scalar per call defeats the result cache."""
    dtype = KERNELS[name][0]
    data, src = data_for(dtype, n), source(name)
    res = {}
    with Session() as s:
        handle, res["put_ms"] = ms(lambda: s.put(data, dtype)["h"])
        scalar = [0]

        def call(**options):
            scalar[0] += 1
            reply = s.run(src, n, [handle, scalar[0]], backend="gpu", **options)
            if not reply["ok"]:
                raise RuntimeError(reply)
            return reply

        call(verify=False)
        for label, options in (("run_default_ms", {}),
                               ("run_no_check_ms", {"verify": False}),
                               ("run_stay_on_card_ms", {"verify": False, "stats": False})):
            res[label] = median_ms(lambda _: call(**options), repeats)
    return res


def chain_stages(n, repeats):
    """CHAIN small steps as separate calls (results stay on the card) against one fused kernel."""
    data = data_for("i32", n)
    res = {}
    with Session() as s:
        handle = s.put(data, "i32")["h"]
        scalar = [0]

        def run(src, arg):
            reply = s.run(src, n, [arg, scalar[0]], backend="gpu", verify=False, stats=False)
            if not reply["ok"]:
                raise RuntimeError(reply)
            return reply["out"]

        def separate(_=None):
            scalar[0] += 1
            h = handle
            for _ in range(CHAIN):
                h = run(fused_source(1), h)
            return h

        def fused(_=None):
            scalar[0] += 1
            return run(fused_source(CHAIN), handle)

        separate(), fused()
        for label, step in (("separate", separate), ("fused", fused)):
            # read one value so that queued work has finished
            res[f"{label}_ms"] = median_ms(lambda i: s.get(step(), 0, 1), repeats)
        scalar[0] += 1
        one = separate()
        scalar[0] -= 1
        if not np.array_equal(s.read(one), s.read(fused())):
            raise RuntimeError("fused and separate chains differ")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 1_000_000, 16_000_000])
    ap.add_argument("--json", default=str(Path(__file__).resolve().parent.parent / "results" / "bottleneck.json"))
    args = ap.parse_args()
    gpu = Gpu()
    res = {"gpu": gpu.name, "repeats": args.repeats, "program": {}, "stages": [], "chain": []}
    for name in KERNELS:
        res["program"][name] = program_cost(gpu, name)
    for n in args.sizes:
        for name in KERNELS:
            row = {"kernel": name, "n": n, **raw_stages(gpu, name, n, args.repeats),
                   **session_stages(name, n, args.repeats)}
            res["stages"].append(row)
            print(json.dumps(row), flush=True)
        row = {"n": n, "steps": CHAIN, **chain_stages(n, args.repeats)}
        res["chain"].append(row)
        print(json.dumps(row), flush=True)
    print(json.dumps(res["program"]))
    Path(args.json).write_text(json.dumps(res, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
