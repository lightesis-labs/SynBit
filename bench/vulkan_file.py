"""Vulkan streaming from a file: read straight into the upload buffer (path) vs the
older route (memmap -> reader thread copy -> upload copy). Interleaved repeats.

    python bench/vulkan_file.py [reps]
Result: results/chunk_sweep.md ("Vulkan đọc tệp thẳng")."""
import gc
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synbit import streaming  # noqa: E402
from synbit.blocks import Flow  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 7
LIGHT = Flow("i32").filter("x > 0")
HEAVY = Flow("f32").map("x * x + 1.0")


def timed(call):
    start = time.perf_counter()
    value = call()
    return (time.perf_counter() - start) * 1e3, value


def main():
    folder = Path(tempfile.mkdtemp())
    try:
        rng = np.random.default_rng(7)
        for n in (1 << 24, 1 << 26):
            files = {"i32": folder / f"i{n}.npy", "f32": folder / f"f{n}.npy"}
            np.save(files["i32"], rng.integers(-1000, 1000, n, dtype=np.int32))
            np.save(files["f32"], rng.normal(size=n).astype(np.float32))
            for name, flow in (("light", LIGHT), ("heavy", HEAVY)):
                path = files[flow.dtype]
                mapped = np.load(path, mmap_mode="r")
                routes = {
                    "vulkan path": lambda: streaming.reduce(flow, path, "add", backend="vulkan"),
                    "vulkan memmap": lambda: streaming.reduce(flow, mapped, "add", backend="vulkan"),
                    "cuda path": lambda: streaming.reduce(flow, path, "add", backend="gpu"),
                }
                times = {k: [] for k in routes}
                values = {}
                for route in routes.values():
                    route()  # warm: kernels, file cache
                for _ in range(REPS):
                    for key, route in routes.items():
                        ms, value = timed(route)
                        times[key].append(ms)
                        values[key] = value
                same = np.float32(values["vulkan path"]).tobytes() == np.float32(values["vulkan memmap"]).tobytes()
                line = ", ".join(f"{k} {np.median(v):.0f} ms ({min(v):.0f}-{max(v):.0f})" for k, v in times.items())
                print(f"{n >> 20}M {name}: {line}; same bits path/memmap: {same}", flush=True)
                del mapped
                gc.collect()
    finally:
        gc.collect()
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
