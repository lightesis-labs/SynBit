"""Why the CUDA sort of the Rust core took longer than synbit.tables.

Times sort/argsort of the Rust core against synbit.tables (arrays already on the card, results
left there), and what allocating and freeing the core's scratch arrays costs by itself.

    python experiments/interop_card/sort_gap.py
"""
import ctypes
import itertools
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synbit import rust_core, tables  # noqa: E402
from synbit.blocks import put  # noqa: E402

SIZES = [int(s) for s in os.environ.get("ROWS", "1048576,4194304,16777216").split(",")]
ROUNDS = 41                              # the first is discarded
SEED = 2026


def timed(call):
    times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times[1:]), 2)


def alloc_cost(rows):
    """Median ms of allocating and freeing four arrays of `rows` words (a sort's scratch)."""
    cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    context = ctypes.c_void_p()
    assert cuda.cuInit(0) == 0
    device = ctypes.c_int()
    assert cuda.cuDeviceGet(ctypes.byref(device), 0) == 0
    assert cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device) == 0
    pointers = [ctypes.c_uint64() for _ in range(4)]

    def once():
        for p in pointers:
            assert cuda.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(rows * 4)) == 0
        for p in pointers:
            assert cuda.cuMemFree_v2(p) == 0

    result = timed(once)
    assert cuda.cuCtxDestroy_v2(context) == 0
    return result


def main():
    found = {}
    for rows in SIZES:
        keys = np.random.default_rng(SEED).integers(0, 2**32, rows, dtype=np.uint32)
        ctx = rust_core.cuda_resident("open")["ctx"]
        number = itertools.count(1)
        held, out = next(number), next(number)
        rust_core.cuda_resident("upload", keys, ctx=ctx, id=held)
        column = put(keys, "gpu")
        row = {
            "sort_native_ms": timed(lambda: rust_core.cuda_resident(
                "sort", ctx=ctx, values=held, kind="u32", out=out)),
            "sort_python_ms": timed(lambda: tables.sort(column)),
            "argsort_native_ms": timed(lambda: rust_core.cuda_resident(
                "argsort", ctx=ctx, keys=held, kind="u32", out=out)),
            "argsort_python_ms": timed(lambda: tables.argsort(column)),
            "alloc_free_4_arrays_ms": alloc_cost(rows),
        }
        got = np.empty(rows, np.uint32)
        rust_core.cuda_resident("sort", ctx=ctx, values=held, kind="u32", out=out)
        rust_core.cuda_resident("download", got, ctx=ctx, id=out)
        assert np.array_equal(got, np.sort(keys)), "wrong order"
        rust_core.cuda_resident("close", ctx=ctx)
        found[rows] = row
        print(rows, row, flush=True)
    print(json.dumps({"seed": SEED, "rounds": ROUNDS - 1, "results": found}))


if __name__ == "__main__":
    main()
