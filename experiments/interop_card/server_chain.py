"""Three steps in one synbit-server (--then) against three servers called in turn.

    python experiments/interop_card/server_chain.py [--backend gpu]

Needs `cargo build --release` in server/. Every answer is checked against NumPy."""
from __future__ import annotations  # `index` and `i32s` in the kernels are not Python names

import argparse
import contextlib
import os
import statistics
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
import net_bench  # noqa: E402
from synbit.client import ServerClient  # noqa: E402

SEED, LENGTH, REPEATS = 2026, 1 << 20, 60


def jump(i: index, table: i32s, values: i32s) -> i32:  # noqa: F821
    return table[values[i]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="gpu", choices=("gpu", "vulkan", "cpu"))
    backend = parser.parse_args().backend
    rng = np.random.default_rng(SEED)
    table = rng.integers(0, LENGTH, LENGTH).astype(np.int32)
    with tempfile.TemporaryDirectory() as folder:
        table.tofile(os.path.join(folder, "table.bin"))
        program = os.path.join(folder, "jump.json")
        net_bench.write_program(program, jump)
        single = [net_bench.SERVER, "--program", program, "--table", os.path.join(folder, "table.bin"),
                  "--backend", backend, "--listen", "127.0.0.1:0"]
        chained = single + ["--then", program, "--then", program]
        for rows in (1, 1024, 65536):
            queries = rng.integers(0, LENGTH, rows).astype(np.int32)
            expected = table[table[table[queries]]]
            for name, commands, hops in (("one server, --then", [chained], 1), ("three servers", [single] * 3, 3)):
                with contextlib.ExitStack() as stack:
                    clients = []
                    for command in commands:
                        address = stack.enter_context(net_bench.server(command))
                        clients.append(stack.enter_context(ServerClient(f"http://{address}")))
                    times = []
                    for _ in range(REPEATS):
                        started = time.perf_counter()
                        values = queries
                        for client in clients:
                            values = client.batch(values, "i32", "i32")
                        times.append((time.perf_counter() - started) * 1e3)
                        np.testing.assert_array_equal(values, expected)
                print(f"{backend} rows={rows:6d} {name:20s} calls={hops} median {statistics.median(times):.3f} ms")


if __name__ == "__main__":
    main()
