"""Đo top_k trên CPU (NumPy), card (radix select) và sắp xếp cả mảng trên card.

python bench/topk_bench.py [backend]   (mặc định gpu); ghi results/topk.json
"""
import json
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from synbit import blocks, tables          # noqa: E402
from synbit.selection import top_k          # noqa: E402


def timed(fn, repeat=7):
    fn()
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1e3)
    return round(statistics.median(times), 2)


backend = sys.argv[1] if len(sys.argv) > 1 else "gpu"
rows = []
rng = np.random.default_rng(2026)
for n in (1 << 20, 1 << 24):
    a = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)
    on_card = blocks.put(a, backend=backend) if hasattr(blocks, "put") else a
    for k in (1, 100, 10000):
        want = top_k(a, k)
        got = top_k(on_card, k, backend=backend)
        assert np.array_equal(want, got)
        row = {"n": n, "k": k,
               "numpy_ms": timed(lambda: top_k(a, k)),
               "card_topk_ms": timed(lambda: top_k(on_card, k, backend=backend)),
               "card_fullsort_ms": timed(lambda: tables.sort(on_card, backend=backend,
                                                             descending=True).get())}
        print(row)
        rows.append(row)
json.dump({"backend": backend, "rows": rows}, open("results/topk.json", "w"), indent=1)
