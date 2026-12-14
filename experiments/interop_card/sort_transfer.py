"""Bytes moved between card and host when an array already on the card is sorted, through
`synbit.array` and through `synbit.tables`. Needs a CUDA card.

    python experiments/interop_card/sort_transfer.py
"""
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

import synbit.array as sa  # noqa: E402
import synbit.cuda as cuda  # noqa: E402
from synbit import blocks, tables  # noqa: E402

ROWS, ROUNDS, SEED = 1 << 24, 6, 2026
moved = {"up": 0, "down": 0}


def count(name, key, size):
    original = getattr(cuda.Buffer, name)

    def counted(self, *args, **kwargs):
        moved[key] += size(self, args)
        return original(self, *args, **kwargs)

    setattr(cuda.Buffer, name, counted)


count("upload", "up", lambda buffer, args: args[0].nbytes)
count("upload_in_order", "up", lambda buffer, args: args[0].nbytes)
count("download", "down", lambda buffer, args: 4 * args[0])

rng = np.random.default_rng(SEED)
context = sa.Context("gpu", verify=False)
base = context.asarray(rng.integers(-2**30, 2**30, ROWS, dtype=np.int32))
kept = blocks.put(rng.integers(-2**30, 2**30, ROWS, dtype=np.int32), "gpu")
times = {"array": [], "tables": []}
for round_ in range(ROUNDS):
    through_array = base + round_
    through_array[:1].tolist()   # computed before the clock starts
    fresh = blocks.put(np.asarray(blocks.Flow("i32").map(f"x + {round_}").collect(kept, backend="gpu")), "gpu")
    for name, sort in (("array", through_array.sort), ("tables", lambda: tables.sort(fresh, backend="gpu"))):
        moved.update(up=0, down=0)
        start = time.perf_counter()
        result = sort()
        if name == "tables":
            result.device.check()
        elapsed = (time.perf_counter() - start) * 1e3
        if round_:               # the first round compiles the kernels
            times[name].append(elapsed)
        if round_ == 1:
            print(f"{name}: up {moved['up'] / 1e6:.0f} MB, down {moved['down'] / 1e6:.0f} MB")
for name, values in times.items():
    print(f"{name}: median {statistics.median(values):.0f} ms, min {min(values):.0f}, max {max(values):.0f}")
