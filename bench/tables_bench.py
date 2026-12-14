"""Whole-call time of sort, group-by and join on a card, against NumPy.

Random i32 keys (seed 2026): sort over the full range, group-by into about n/100 groups, join of
n rows against n/16 distinct keys. The card inputs are left there with put(), and each call is
waited for but not read back. Median of REPEATS calls after one warm-up.

The *_sort/_group/_join columns of a card force every call through its kernels
(tables.HOST_ROWS = 0): where they cross the numpy_* columns is what HOST_ROWS should be.
`python -m synbit.calibrate` finds that crossover on any machine (see results/calibrate.md).

    PYTHONPATH=. python bench/tables_bench.py [REPEATS] [--tune]

--tune times the sort alone for other radix digit sizes and elements per thread.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from synbit import tables
from synbit.blocks import put
from synbit.calibrate import inputs

REPEATS = next((int(a) for a in sys.argv[1:] if a.isdigit()), 5)
CARDS = ("gpu", "vulkan")
SIZES = (1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 24)
OUT = Path(__file__).resolve().parent.parent / "results" / "tables_bench.json"


def median_ms(call):
    call()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1e3)
    return round(statistics.median(times), 2)


def numpy_join(left, right):
    order = np.argsort(right, kind="stable")
    ordered = right[order]
    first = np.searchsorted(ordered, left, "left")
    count = np.searchsorted(ordered, left, "right") - first
    rows = np.repeat(np.arange(left.size), count)
    offset = np.arange(rows.size) - np.repeat(np.cumsum(count) - count, count)
    return rows, order[np.repeat(first, count) + offset]


def numpy_group(keys, values):
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    return ordered[starts], np.add.reduceat(values[order], starts)


def measure():
    tables.HOST_ROWS = {}
    rows = []
    for n in SIZES:
        keys, groups, values, left, right = inputs(n)
        row = {"n": n,
               "numpy_sort": median_ms(lambda: np.argsort(keys, kind="stable")),
               "numpy_group": median_ms(lambda: numpy_group(groups, values)),
               "numpy_join": median_ms(lambda: numpy_join(left, right))}
        for backend in CARDS:
            with put(keys, backend) as k, put(groups, backend) as g, put(values, backend) as v, \
                    put(left, backend) as a, put(right, backend) as b:
                row[f"{backend}_sort"] = median_ms(lambda: tables.argsort(k))
                row[f"{backend}_group"] = median_ms(lambda: tables.group_by(g, v, ("add",)))
                row[f"{backend}_join"] = median_ms(lambda: tables.join(a, b))
        rows.append(row)
        print(json.dumps(row), flush=True)
    OUT.write_text(json.dumps({"repeats": REPEATS, "seed": 2026, "unit": "ms",
                               "digit_bits": tables._DIGIT_BITS,
                               "block_range": tables._BLOCK_RANGE, "rows": rows}, indent=1))


def tune():
    tables.HOST_ROWS = {}
    for n in (1 << 20, 1 << 24):
        keys = inputs(n)[0]
        for backend in CARDS:
            with put(keys, backend) as held:
                for bits, block in ((4, 64), (4, 256), (4, 1024), (8, 256), (8, 1024), (8, 4096)):
                    tables._DIGIT_BITS, tables._BLOCK_RANGE = bits, (block, block)
                    print(json.dumps({"n": n, "backend": backend, "digit_bits": bits, "block": block,
                                      "sort_ms": median_ms(lambda: tables.argsort(held))}), flush=True)


if __name__ == "__main__":
    tune() if "--tune" in sys.argv else measure()
