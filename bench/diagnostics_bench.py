"""What the diagnostics cost: the good path (must be ~0) and the fault path (paid once).

Run:  python bench/diagnostics_bench.py          (CUDA rows are skipped without a GPU)
"""
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synbit import agent, diagnostics, rust_core  # noqa: E402

REPEATS = 31
SQUARE = "def k(t: index, a: u32s) -> u32:\n    return a[t] * a[t]"
LOAD = "def f(i: index, a: u32s) -> u32:\n    return a[i]"


def median_us(fn, repeats=REPEATS):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1e6)
    return statistics.median(times), (max(times) - min(times))


def good_path(rows):
    """Session._call with the real counters against the same call with the counters switched off."""
    for backend in ("cpu", "gpu"):
        with agent.Session() as s:
            for n in (1 << 10, 1 << 20):
                program, kinds = s.compile(SQUARE)
                bits = np.arange(n, dtype=np.uint32)
                handle = s.put(bits, "u32")["h"]
                arrays = [(handle, bits)]
                phash = agent._program_hash(program)
                try:
                    run = lambda: s._call(program, phash, n, [], arrays, backend)
                    run()
                except Exception as e:   # no CUDA device on this machine
                    rows.append({"what": f"good path {backend}", "n": n, "skipped": f"{type(e).__name__}: {e}"})
                    break
                with_counters = median_us(run)
                with mock.patch.object(diagnostics.COUNTERS, "add", lambda *a, **k: None):
                    without = median_us(run)
                rows.append({"what": f"good path {backend}", "n": n, "us_with": with_counters[0],
                             "us_without": without[0], "spread_us": max(with_counters[1], without[1])})
    add = median_us(lambda: [diagnostics.COUNTERS.add("cpu", calls=1, threads=1, seconds=0.0) for _ in range(1000)])
    rows.append({"what": "COUNTERS.add (one call)", "us": add[0] / 1000})


def fault_path(rows):
    program = rust_core.compile_source(LOAD)
    for n in (1 << 10, 1 << 14, 1 << 16):
        data = np.arange(n - 1, dtype=np.uint32)   # the last thread is the one that faults
        fault, _ = diagnostics.locate_fault(program, n, (), [data], limit=n)
        us, _ = median_us(lambda: diagnostics.locate_fault(program, n, (), [data], limit=n), 3)
        rows.append({"what": "locate_fault (fault in the last thread)", "n": n, "thread": fault.thread, "ms": us / 1000})
    with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"SYNBIT_DEBUG_DIR": folder}):
        for mib in (1, 64):
            data = np.zeros(mib << 18, np.uint32)
            us, _ = median_us(lambda: diagnostics.save_bundle(program, 8, (), [data], "gpu", "x"), 3)
            rows.append({"what": "save_bundle", "mib": mib, "ms": us / 1000})


def main():
    rows = []
    good_path(rows)
    fault_path(rows)
    meta = {"python": platform.python_version(), "numpy": np.__version__, "os": platform.platform(),
            "repeats": REPEATS, "note": "medians; spread = max-min of the repeats"}
    print(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
