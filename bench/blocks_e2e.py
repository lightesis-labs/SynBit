"""Whole-call time of a building-block chain (setup + transfers + kernels), against NumPy.

filter x > 0, map x * x, sum; float32 from a normal distribution (seed 2026); median of
REPEATS calls after one warm-up. "held" is the same call on an array left on the card by
put(). "split" is collect() then reduce() as two calls (filter first; "map_split" with a map
first, which is fused into one kernel), "copied" the same with the first result read back.
"chain" is map, running sum, then max of it, on a host array; "held_chain" does the
same on a held array, so nothing is copied back in between. The CPU backend is skipped above
2^20 elements: it passes arrays to the Rust core as JSON and takes minutes there.

    PYTHONPATH=. python bench/blocks_e2e.py [REPEATS]
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from synbit.blocks import Flow, put

REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
CPU_LIMIT = 1 << 20
OUT = Path(__file__).resolve().parent.parent / "results" / "blocks_e2e.json"


def median_ms(call):
    call()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1e3)
    return round(statistics.median(times), 2)


def main():
    flow = Flow("f32").filter("x > 0.0").map("x * x")
    rows = []
    for n in (1 << 12, 1 << 20, 1 << 24):
        data = np.random.default_rng(2026).standard_normal(n).astype(np.float32)
        row = {"n": n, "numpy": median_ms(lambda: np.sum(data[data > 0] ** 2))}
        for backend in ("gpu", "vulkan") + (("cpu",) if n <= CPU_LIMIT else ()):
            row[backend] = median_ms(lambda: flow.reduce(data, "add", backend=backend))
        # two separate calls; "copied" reads the first result back, as host arrays had to be
        for backend in ("gpu", "vulkan"):
            for name, first in (("", flow), ("map_", Flow("f32").map("x * x"))):
                def pair(read):
                    Flow("f32").reduce(read(first.collect(data, backend=backend)), backend=backend)
                row[f"{backend}_{name}split"] = median_ms(lambda: pair(lambda out: out))
                row[f"{backend}_{name}copied"] = median_ms(lambda: pair(np.asarray))
        double, top = Flow("f32").map("x * 2.0"), Flow("f32")
        for backend in ("gpu", "vulkan"):
            with put(data, backend) as held:
                row[f"{backend}_held"] = median_ms(lambda: flow.reduce(held, "add"))

                def chain():
                    with double.scan(held) as running:
                        top.reduce(running, "max")
                row[f"{backend}_held_chain"] = median_ms(chain)
            row[f"{backend}_chain"] = median_ms(
                lambda: top.reduce(double.scan(data, backend=backend), "max", backend=backend))
        rows.append(row)
        print(json.dumps(row), flush=True)
    OUT.write_text(json.dumps({"repeats": REPEATS, "seed": 2026, "unit": "ms", "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
