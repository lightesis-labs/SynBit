"""End to end over HTTP: synbit-server (Rust front end + batched GPU kernel) against Node.

    cd server && cargo build --release
    python bench/net_bench.py

Everything runs on this machine, so the load generator competes with the servers
for CPU. Every answer is checked against NumPy."""
from __future__ import annotations  # `index` and `i32s` in the kernel are not Python names

import argparse
import contextlib
import ctypes
import dataclasses
import json
import os
import statistics
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
from bandwidth import cpu_busy  # noqa: E402
from synbit.compiler import compile_kernel  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""
BINARIES = os.path.join(ROOT, "server", "target", "release")
SERVER = os.path.join(BINARIES, "synbit-server" + EXE)
LOAD = os.path.join(BINARIES, "load" + EXE)


def lookup(q: index, table: i32s, queries: i32s) -> i32:  # noqa: F821
    target = queries[q]
    lo = 0
    hi = len(table)
    while lo < hi:
        mid = (lo + hi) >> 1
        if table[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


# The distance between two i32 values needs all 32 bits, so the `nearest`
# kernels take it as the unsigned difference of the larger and the smaller.
def nearest(q: index, table: i32s, queries: i32s) -> i32:  # noqa: F821
    target = queries[q]
    best = 0
    distance = u32(0xFFFFFFFF)  # noqa: F821
    j = 0
    while j < len(table):
        value = table[j]
        if value > target:
            d = u32(value) - u32(target)  # noqa: F821
        else:
            d = u32(target) - u32(value)  # noqa: F821
        if d < distance:
            distance = d
            best = j
        j += 1
    return best


def nearest_part(t: index, table: i32s, queries: i32s, best_distance: u32s, best_at: i32s, parts: i32) -> None:  # noqa: F821
    """Pass 1 of `nearest` split in parts: thread t = request * parts + part scans
    its slice of the table. Same tie rule: the first index at the smallest distance."""
    target = queries[t // parts]
    size = (len(table) + parts - 1) // parts
    j = (t % parts) * size
    end = min(j + size, len(table))
    best = 0
    distance = u32(0xFFFFFFFF)  # noqa: F821
    while j < end:
        value = table[j]
        if value > target:
            d = u32(value) - u32(target)  # noqa: F821
        else:
            d = u32(target) - u32(value)  # noqa: F821
        if d < distance:
            distance = d
            best = j
        j += 1
    best_distance[t] = distance
    best_at[t] = best


def nearest_join(q: index, table: i32s, queries: i32s, best_distance: u32s, best_at: i32s, parts: i32) -> i32:  # noqa: F821
    """Pass 2: the best of the `parts` partial answers of request q (earlier part wins ties)."""
    best = 0
    distance = u32(0xFFFFFFFF)  # noqa: F821
    p = q * parts
    end = p + parts
    while p < end:
        if best_distance[p] < distance:
            distance = best_distance[p]
            best = best_at[p]
        p += 1
    return best


def expected_lookup(table, queries):
    return np.searchsorted(table, queries, side="left").astype(np.int32)


def expected_nearest(table, queries):
    """First index of the closest value; table is sorted with distinct values."""
    right = np.clip(np.searchsorted(table, queries), 1, len(table) - 1)
    left = right - 1
    table, queries = table.astype(np.int64), queries.astype(np.int64)
    closer_left = queries - table[left] <= table[right] - queries
    return np.where(closer_left, left, right).astype(np.int32)


# name -> (kernel, NumPy answer, table length, also time the CPU reference, what one
# request costs). The reference takes seconds per batch on the largest table, so
# requests would outlive the measured window there.
WORKLOADS = {
    "lookup": (lookup, expected_lookup, 1 << 20, True, "tìm nhị phân trong 1 triệu số"),
    "nearest": (nearest, expected_nearest, 1 << 14, True, "quét 16.384 số tìm số gần nhất"),
    "nearest_big": (nearest, expected_nearest, 1 << 18, False, "quét 262.144 số tìm số gần nhất"),
}
# workload -> (pass 1, pass 2) of the same job split over many threads per request
SPLIT = {"nearest_split": (nearest_part, nearest_join)}
WORKLOADS["nearest_split"] = (nearest, expected_nearest, 1 << 18, False,
                              "quét 262.144 số tìm số gần nhất, chia cho nhiều luồng card")
VALUES = 10 ** 7


def write_program(path, kernel):
    with open(path, "w", encoding="utf8") as f:
        json.dump(dataclasses.asdict(compile_kernel(kernel)), f)


def write_inputs(folder, name, count=4096, seed=2024):
    """Write program, table, queries and expected answers -> dict of paths."""
    kernel, expected, length, _, _ = WORKLOADS[name]
    rng = np.random.default_rng(seed)
    table = np.sort(rng.choice(2 * VALUES, length, replace=False) - VALUES).astype(np.int32)
    queries = rng.integers(-VALUES, VALUES, count, dtype=np.int32)
    paths = {k: os.path.join(folder, f"{name}_{k}") for k in ("program.json", "table.bin", "queries.bin", "expected.bin")}
    passes = SPLIT.get(name, (kernel,))
    write_program(paths["program.json"], passes[0])
    if len(passes) > 1:
        paths["reduce.json"] = os.path.join(folder, name + "_reduce.json")
        write_program(paths["reduce.json"], passes[1])
    table.tofile(paths["table.bin"])
    queries.tofile(paths["queries.bin"])
    expected(table, queries).tofile(paths["expected.bin"])
    return paths


def full_speed(process):
    """Windows moves a background process to the efficiency cores under load; opt this one out."""
    if os.name != "nt":
        return
    state = (ctypes.c_ulong * 3)(1, 1, 0)  # version, control execution speed, throttling off
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    if not kernel32.SetProcessInformation(int(process._handle), 4, state, ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())


@contextlib.contextmanager
def server(command):
    """Start a server that prints 'listening on HOST:PORT' -> that address."""
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        try:
            full_speed(process)
            line = process.stdout.readline()
            if not line.startswith("listening on "):
                raise RuntimeError(f"server did not start: {command}")
            yield line.split()[-1]
        finally:
            process.kill()


def rust_command(paths, backend, *extra):
    reduce = ["--reduce", paths["reduce.json"]] if "reduce.json" in paths else []
    return [SERVER, "--program", paths["program.json"], "--table", paths["table.bin"], *reduce,
            "--listen", "127.0.0.1:0", "--backend", backend, *extra]


def load(address, paths, connections, warmup=1, seconds=3, client=(LOAD,)):
    """One run of the load generator -> its figures. `client` is the command that starts it."""
    command = [*client, "--addr", address, "--queries", paths["queries.bin"],
               "--expected", paths["expected.bin"], "--connections", str(connections),
               "--warmup", str(warmup), "--seconds", str(seconds)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            full_speed(process)
            out, errors = process.communicate(timeout=warmup + seconds + 120)
        finally:
            process.kill()
    if process.returncode:
        raise RuntimeError(errors)
    return json.loads(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connections", type=int, nargs="+", default=[64, 1024])
    ap.add_argument("--workloads", nargs="+", choices=list(WORKLOADS), default=list(WORKLOADS))
    ap.add_argument("--seconds", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "net.json"))
    args = ap.parse_args()

    cores = os.cpu_count()
    node = os.path.join(ROOT, "bench", "net_node.js")
    report = {"cpu_count": cores, "cpu_busy_before_pct": cpu_busy(), "rows": []}
    with tempfile.TemporaryDirectory() as folder:
        for name in args.workloads:
            kernel, _, _, reference, meaning = WORKLOADS[name]
            paths = write_inputs(folder, name)
            servers = {
                "synbit_gpu": rust_command(paths, "gpu"),
                **({"synbit_cpu_1core": rust_command(paths, "cpu")} if reference else {}),
                "node_1": ["node", node, kernel.__name__, paths["table.bin"], "1"],
                f"node_{cores}": ["node", node, kernel.__name__, paths["table.bin"], str(cores)],
            }
            for label, command in servers.items():
                with server(command) as address:
                    for connections in args.connections:
                        runs = [load(address, paths, connections, seconds=args.seconds)
                                for _ in range(args.repeat)]
                        row = {"workload": name, "meaning": meaning, "server": label, "connections": connections,
                               **{k: statistics.median(r[k] for r in runs) for k in runs[0]}}
                        report["rows"].append(row)
                        print(json.dumps(row), flush=True)  # ascii: any console encoding
    report["cpu_busy_after_pct"] = cpu_busy()
    with open(args.out, "w", encoding="utf8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
