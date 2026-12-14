"""synbit-server with several programs chained on the card (--then).
Needs `cargo build --release` in server/."""
from __future__ import annotations  # `index` and `i32s` in the kernels are not Python names

import concurrent.futures
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from machine import BACKENDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
import net_bench  # noqa: E402
from synbit.client import ServerClient, ServerError  # noqa: E402
from synbit.compiler import compile_kernel  # noqa: E402


def lookup_value(q: index, table: i32s, queries: i32s) -> i32:  # noqa: F821
    return table[queries[q]]


def half(i: index, values: i32s) -> f32:  # noqa: F821
    return f32(values[i]) * 0.5  # noqa: F821


def add_first(i: index, table: i32s, values: f32s) -> f32:  # noqa: F821
    return values[i] + f32(table[0])  # noqa: F821


def jump(i: index, table: i32s, values: i32s) -> i32:  # noqa: F821
    return table[values[i]]


def overwrite(i: index, table: i32s, values: i32s) -> i32:  # noqa: F821
    table[0] = values[i]
    return 0


@unittest.skipUnless(os.path.exists(net_bench.SERVER), "synbit-server is not built")
class ServerChainTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        rng = np.random.default_rng(1)
        # Values are positions in the table, except the few that lead outside it.
        self.table = rng.integers(0, 1000, 1000).astype(np.int32)
        self.table[7] = 5000
        self.table.tofile(os.path.join(self.folder, "table.bin"))
        self.queries = rng.integers(0, 1000, 5000).astype(np.int32)

    def command(self, backend, first, *then, extra=()):
        paths = []
        for kernel in (first, *then):
            path = os.path.join(self.folder, kernel.__name__ + ".json")
            with open(path, "w", encoding="utf8") as f:
                json.dump(dataclasses.asdict(compile_kernel(kernel)), f)
            paths.append(path)
        command = [net_bench.SERVER, "--program", paths[0], "--table", os.path.join(self.folder, "table.bin"),
                   "--backend", backend, "--listen", "127.0.0.1:0", *extra]
        for path in paths[1:]:
            command += ["--then", path]
        return command

    def test_stages_pass_answers_on_in_order(self):
        safe = self.queries[self.table[self.queries] < 1000]
        expected = self.table[self.table[safe]].astype(np.float32) * 0.5 + np.float32(self.table[0])
        for backend in BACKENDS:
            # A small --max-batch splits one call into several batches in flight.
            command = self.command(backend, lookup_value, jump, half, add_first, extra=("--max-batch", "512"))
            with net_bench.server(command) as address, ServerClient(f"http://{address}") as client:
                got = client.batch(safe, dtype="i32", out_dtype="f32")
                np.testing.assert_array_equal(got, expected, backend)
                with concurrent.futures.ThreadPoolExecutor(8) as pool:
                    singles = list(pool.map(lambda q: client.batch([q], "i32", "f32")[0], safe[:200]))
                np.testing.assert_array_equal(singles, expected[:200], backend)

    def test_stages_follow_the_reduce_pass_of_a_split_kernel(self):
        paths = net_bench.write_inputs(self.folder, "nearest_split", count=300)
        table = np.fromfile(paths["table.bin"], np.int32)
        queries = np.fromfile(paths["queries.bin"], np.int32)
        nearest_value = table[np.fromfile(paths["expected.bin"], np.int32)]
        path = os.path.join(self.folder, "jump.json")
        net_bench.write_program(path, jump)
        for backend in BACKENDS:
            command = net_bench.rust_command(paths, backend, "--then", path, "--max-batch", "128")
            with net_bench.server(command) as address, ServerClient(f"http://{address}") as client:
                np.testing.assert_array_equal(client.batch(queries, "i32"), nearest_value, backend)

    def test_a_fault_in_a_later_stage_is_reported_and_the_server_goes_on(self):
        outside = np.array([7], np.int32)  # table[7] = 5000, which `jump` cannot read
        inside = np.flatnonzero(self.table < 1000)[:3].astype(np.int32)
        for backend in BACKENDS:
            command = self.command(backend, lookup_value, jump)
            with net_bench.server(command) as address, ServerClient(f"http://{address}") as client:
                for _ in range(2):
                    with self.assertRaisesRegex(ServerError, "index out of bounds", msg=backend):
                        client.batch(outside, "i32")
                    np.testing.assert_array_equal(client.batch(inside, "i32"), self.table[self.table[inside]])

    def test_stages_that_do_not_fit_are_refused_at_start(self):
        for then, message in ((add_first, "stage 1 must take"), (overwrite, "read-only")):
            command = self.command("cpu", lookup_value, then)
            failed = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(failed.returncode, 0, then.__name__)
            self.assertIn(message, failed.stderr)


if __name__ == "__main__":
    unittest.main()
