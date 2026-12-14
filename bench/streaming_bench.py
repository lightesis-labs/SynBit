"""Chunked blocks over a file: read-ahead queue of 2 against 1, and against the whole array in RAM.

python bench/streaming_bench.py [million_elements=256] [rows=4194304]
Writes results/streaming.json. The file is a fresh .npy of f32 in the temp folder; the
operating system's file cache may hold it (the numbers say "warm file", not a cold SSD).
"""
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synbit import streaming  # noqa: E402
from synbit.blocks import Flow  # noqa: E402

MILLIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 256
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 22
REPEATS = 5


def timed(call):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        value = call()
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 1), value


def main():
    flow = Flow("f32").filter("x > 0.0").map("x * x")
    n = MILLIONS * 1_000_000
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "data.npy"
        out = np.lib.format.open_memmap(path, "w+", np.float32, (n,))
        rng = np.random.default_rng(2026)
        for begin in range(0, n, 1 << 24):
            out[begin:begin + (1 << 24)] = rng.normal(size=min(1 << 24, n - begin)).astype(np.float32)
        out.flush()
        del out
        for backend in ("gpu", "vulkan"):       # "cpu" is the reference: ~3.6 s per 4M chunk
            flow.reduce(np.ones(ROWS, np.float32), "add", backend)    # compile outside the timing
            ahead, value = timed(lambda: streaming.reduce(flow, path, "add", ROWS, backend, ahead=2))
            serial, same = timed(lambda: streaming.reduce(flow, path, "add", ROWS, backend, ahead=1))
            mapped = np.load(path, mmap_mode="r")
            whole = None
            if n <= 1 << 28:
                whole_ms, whole = timed(lambda: flow.reduce(np.ascontiguousarray(mapped), "add", backend))
            rows.append({"backend": backend, "elements": n, "rows": ROWS, "readahead_ms": ahead,
                         "queue1_ms": serial, "whole_file_in_ram_ms": whole_ms if whole is not None else None,
                         "sum": value})
            print(json.dumps(rows[-1]), flush=True)
            del mapped      # Windows cannot delete the temp file while it is mapped
    Path(__file__).resolve().parent.parent.joinpath("results", "streaming.json").write_text(
        json.dumps({"repeats": REPEATS, "seed": 2026, "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
