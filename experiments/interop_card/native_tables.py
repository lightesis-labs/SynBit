"""Time of the table operations of the Rust core against synbit.tables, both with every input
already on the card and every output left there.

    python experiments/interop_card/native_tables.py            # both cards
    ROWS=1000000 python experiments/interop_card/native_tables.py
"""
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
from synbit.multi import listed_devices  # noqa: E402

ROWS = int(os.environ.get("ROWS", 1 << 22))
ROUNDS = 7          # the first is discarded
SEED = 2026


def timed(call):
    times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times[1:]), 2)


def measure(backend):
    rng = np.random.default_rng(SEED)
    keys = rng.integers(0, 2**32, ROWS, dtype=np.uint32)
    few = rng.integers(0, 1000, ROWS, dtype=np.uint32)
    many = rng.integers(0, ROWS // 2, ROWS, dtype=np.uint32)
    amounts = rng.random(ROWS, np.float32)
    ids = rng.permutation(1 << 16).astype(np.uint32)           # unique right keys
    orders = rng.integers(0, 1 << 17, ROWS, dtype=np.uint32)   # about half of them match
    repeated = np.repeat(ids[:1 << 15], 2)                     # every right key twice

    call = rust_core.cuda_resident if backend == "gpu" else rust_core.vulkan_resident
    ctx = call("open")["ctx"]
    number = itertools.count(1)

    def native_put(values):
        id = next(number)
        call("upload", np.ascontiguousarray(values).view(np.uint32), ctx=ctx, id=id)
        return id

    held = {name: (native_put(a), put(a, backend)) for name, a in dict(
        keys=keys, few=few, many=many, amounts=amounts, ids=ids, orders=orders, repeated=repeated).items()}
    n = {name: pair[0] for name, pair in held.items()}
    py = {name: pair[1] for name, pair in held.items()}
    out = [next(number) for _ in range(5)]

    def group(name, ops, kind="u32"):
        request = dict(keys=n[name], kind="u32", ops=ops,
                       out={"key": out[0], "count": out[1]} | {op: out[2 + i] for i, op in enumerate(ops)})
        if ops:
            request |= dict(values=n["amounts" if kind == "f32" else "keys"], values_kind=kind)
        return lambda: call("group_by", ctx=ctx, **request)

    def join(left, right):
        return lambda: call("join", ctx=ctx, left=n[left], right=n[right], kind="u32", how="inner",
                            out=out[:2])

    cases = {
        "sort": (lambda: call("sort", ctx=ctx, values=n["keys"], kind="u32", out=out[0]),
                 lambda: tables.sort(py["keys"])),
        "group_by 1000 groups, count": (group("few", []), lambda: tables.group_by(py["few"])),
        "group_by 1000 groups, int add": (
            group("few", ["add"]), lambda: tables.group_by(py["few"], py["keys"], ("add",))),
        "group_by 1000 groups, f32 add": (
            group("few", ["add"], "f32"), lambda: tables.group_by(py["few"], py["amounts"], ("add",))),
        "group_by many groups, int add": (
            group("many", ["add"]), lambda: tables.group_by(py["many"], py["keys"], ("add",))),
        "join unique right keys": (join("orders", "ids"),
                                   lambda: tables.join(py["orders"], py["ids"])),
        "join repeated right keys": (join("orders", "repeated"),
                                     lambda: tables.join(py["orders"], py["repeated"])),
    }
    result = {}
    for name, (native, python) in cases.items():
        result[name] = {"native_ms": timed(native), "python_ms": timed(python)}
        print(f"{backend:7} {name:32} native {result[name]['native_ms']:9.2f} ms"
              f"   python {result[name]['python_ms']:9.2f} ms", flush=True)
    call("close", ctx=ctx)
    return result


if __name__ == "__main__":
    found = {backend: measure(backend) for backend in ("gpu", "vulkan") if listed_devices(backend)}
    print(json.dumps({"rows": ROWS, "seed": SEED, "results": found}))
