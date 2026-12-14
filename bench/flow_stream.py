"""Compare end-to-end transfer costs for the same integer reduction.

Run python -m bench.flow_stream. Prints JSON. The file is freshly written, so
buffered results include OS caching. Creation, reference and resident upload are untimed.
"""
import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from synbit import streaming
from synbit.blocks import Flow, put


def measure(path, values, rows, repeats):
    flow = Flow("i32").filter("x > 0").map("x * x")
    positive = values[values > 0]
    expected = int(np.sum(positive * positive, dtype=np.int32))
    del positive
    mapped = np.load(path, mmap_mode="r")
    options = dict(rows=rows, backend="gpu")
    with put(values) as resident:
        cases = {
            "resident": lambda: flow.reduce(resident),
            "ram": lambda: streaming.reduce(flow, values, **options),
            "file_serial": lambda: streaming.reduce(flow, path, ahead=0, **options),
            "file_prefetch_ram": lambda: streaming.reduce(flow, mapped, **options),
            "file_pinned": lambda: streaming.reduce(flow, path, **options),
            "file_direct": lambda: streaming.reduce(flow, path, direct=True, **options),
        }
        times = {key: [] for key in cases}
        keys = list(cases)
        for turn in range(repeats + 1):
            for key in keys:
                start = time.perf_counter()
                result = cases[key]()
                ms = (time.perf_counter() - start) * 1000
                if result != expected:
                    raise AssertionError((key, result, expected))
                if turn:
                    times[key].append(round(ms, 3))
            keys = keys[1:] + keys[:1]
        return dict(gpu=resident.device.shared.gpu.name, sum_i32=expected, samples_ms=times,
                    median_ms={key: statistics.median(t) for key, t in times.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--elements", type=int, default=(1 << 26) + 17)
    parser.add_argument("--rows", type=int, default=streaming.DEFAULT_ROWS)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.repeats < 1 or not 0 < args.rows < args.elements:
        parser.error("need at least one repeat and at least two chunks")
    rng = np.random.default_rng(args.seed)
    values = rng.integers(-1000, 1000, args.elements, dtype=np.int32)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "data.npy"
        np.save(path, values)
        results = measure(path, values, args.rows, args.repeats)
        print(json.dumps(dict(**vars(args), python=platform.python_version(), numpy=np.__version__,
                              os=platform.platform(), **results), indent=2))


if __name__ == "__main__":
    main()
