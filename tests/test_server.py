"""synbit-server over real sockets. Needs `cargo build --release` in server/."""
import http.client
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from machine import BACKENDS, needs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
import net_bench  # noqa: E402
from synbit import columns as synbit_columns  # noqa: E402


@unittest.skipUnless(os.path.exists(net_bench.SERVER), "synbit-server is not built")
class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.paths = net_bench.write_inputs(cls.folder.name, "lookup", count=200)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def get(self, connection, path):
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read().decode()

    def test_answers_and_bad_requests_on_every_backend(self):
        queries = np.fromfile(self.paths["queries.bin"], np.int32)
        expected = np.fromfile(self.paths["expected.bin"], np.int32)
        for backend in BACKENDS:
            with net_bench.server(net_bench.rust_command(self.paths, backend)) as address:
                connection = http.client.HTTPConnection(address, timeout=30)
                for q, answer in zip(queries[:50], expected[:50]):
                    self.assertEqual(self.get(connection, f"/?q={q}"), (200, str(answer)), backend)
                for path in ("/", "/?q=abc", "/?q=99999999999", "/?x=1"):
                    self.assertEqual(self.get(connection, path)[0], 400, path)
                connection.close()

    def test_split_scan_matches_on_every_backend_and_odd_thread_budgets(self):
        # 7 and 50 threads do not divide the table: slices differ in length, and a
        # budget below the batch size must still give each request one part
        paths = net_bench.write_inputs(self.folder.name, "nearest_split", count=300)
        queries = np.fromfile(paths["queries.bin"], np.int32)
        expected = np.fromfile(paths["expected.bin"], np.int32)
        for backend, budget in (("gpu", "0"), ("gpu", "7"), ("gpu", "100000"), ("cpu", "50"),
                                ("vulkan", "0"), ("vulkan", "7"), ("vulkan", "100000")):
            if backend not in BACKENDS:
                continue
            command = net_bench.rust_command(paths, backend, "--split-threads", budget)
            with net_bench.server(command) as address:
                connection = http.client.HTTPConnection(address, timeout=60)
                for q, answer in zip(queries[:30], expected[:30]):
                    self.assertEqual(self.get(connection, f"/?q={q}"), (200, str(answer)), (backend, budget))
                connection.close()
                result = net_bench.load(address, paths, connections=100, warmup=0, seconds=1)
            self.assertGreater(result["requests_per_s"], 0)

    def test_nearest_covers_the_whole_i32_range(self):
        # distances up to 2**32 - 1 do not fit in a signed subtraction
        lowest, highest = -2 ** 31, 2 ** 31 - 1
        cases = [([lowest, 0], highest), ([0, highest], lowest), ([lowest, highest], -1), ([lowest], highest)]
        for name in ("nearest", "nearest_split"):
            for table, q in cases:
                paths = net_bench.write_inputs(self.folder.name, name, count=2)
                np.array(table, np.int32).tofile(paths["table.bin"])
                answer = int(np.argmin(np.abs(np.array(table, np.int64) - q)))
                for backend in BACKENDS:
                    command = net_bench.rust_command(paths, backend, "--split-threads", "2")
                    with net_bench.server(command) as address:
                        connection = http.client.HTTPConnection(address, timeout=30)
                        self.assertEqual(self.get(connection, f"/?q={q}"), (200, str(answer)),
                                         (name, table, q, backend))
                        connection.close()

    def test_oversized_options_are_reported_not_crashed_on(self):
        paths = net_bench.write_inputs(self.folder.name, "nearest_split", count=2)
        for option in ("--max-batch", "--split-threads", "--device"):
            command = net_bench.rust_command(paths, "cpu" if option != "--device" else "gpu",
                                             option, str(2 ** 64 - 1))
            failed = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(failed.returncode, 0, option)
            self.assertIn(option, failed.stderr)
            self.assertNotIn("panicked", failed.stderr)
        # the largest accepted values only bound a batch: nothing is reserved up front
        single = net_bench.write_inputs(self.folder.name, "nearest", count=2)
        with net_bench.server(net_bench.rust_command(single, "cpu", "--max-batch", str(2 ** 32 - 1))) as address:
            connection = http.client.HTTPConnection(address, timeout=30)
            self.assertEqual(self.get(connection, "/?q=0")[0], 200)
            connection.close()

    def test_split_needs_matching_passes(self):
        paths = net_bench.write_inputs(self.folder.name, "nearest_split", count=10)
        single = net_bench.write_inputs(self.folder.name, "nearest", count=10)
        command = net_bench.rust_command(single, "cpu", "--reduce", paths["reduce.json"])
        failed = subprocess.run(command, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("split kernel needs", failed.stderr)

    @needs("gpu")
    def test_many_connections_get_their_own_answers(self):
        for name in net_bench.WORKLOADS:
            paths = net_bench.write_inputs(self.folder.name, name, count=500)
            with net_bench.server(net_bench.rust_command(paths, "gpu")) as address:
                # the load generator fails on any wrong or missing answer
                result = net_bench.load(address, paths, connections=200, warmup=0, seconds=1)
            self.assertGreater(result["requests_per_s"], 0)


    def column_paths(self, **columns):
        """The lookup workload with its table stored in a column file next to the raw one."""
        paths = net_bench.write_inputs(self.folder.name, "lookup", count=100)
        table = np.fromfile(paths["table.bin"], np.int32)
        paths["columns.sbcl"] = os.path.join(self.folder.name, "lookup.sbcl")
        synbit_columns.write(paths["columns.sbcl"], {"table": table, **columns})
        return paths

    def test_a_column_file_is_a_table_like_the_raw_one(self):
        paths = self.column_paths()
        queries = np.fromfile(paths["queries.bin"], np.int32)
        expected = np.fromfile(paths["expected.bin"], np.int32)
        command = net_bench.rust_command(paths, "cpu")
        command[command.index("--table") + 1] = paths["columns.sbcl"]
        with net_bench.server(command + ["--column", "table"]) as address:
            connection = http.client.HTTPConnection(address, timeout=30)
            for q, answer in zip(queries[:30], expected[:30]):
                self.assertEqual(self.get(connection, f"/?q={q}"), (200, str(answer)))
            connection.close()

    def test_a_column_file_that_does_not_fit_is_refused_before_listening(self):
        paths = self.column_paths(other=np.zeros(1_048_576, np.float32),
                                  gaps=(np.zeros(1_048_576, np.int32), np.arange(1_048_576) % 2 == 0))
        damaged = os.path.join(self.folder.name, "damaged.sbcl")
        with open(paths["columns.sbcl"], "rb") as f:
            raw = bytearray(f.read())
        raw[30] ^= 1
        with open(damaged, "wb") as f:
            f.write(raw)
        for table, extra, message in (
                (paths["columns.sbcl"], [], "--column"),                       # which column?
                (paths["columns.sbcl"], ["--column", "nope"], "no column"),
                (paths["columns.sbcl"], ["--column", "other"], "f32"),         # not the program's type
                (paths["columns.sbcl"], ["--column", "gaps"], "absent"),
                (damaged, ["--column", "table"], "damaged"),
                (paths["table.bin"], ["--column", "table"], "--column")):      # raw file has no columns
            command = net_bench.rust_command(paths, "cpu", *extra)
            command[command.index("--table") + 1] = table
            failed = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(failed.returncode, 0, extra)
            self.assertIn(message, failed.stderr)
            self.assertNotIn("panicked", failed.stderr)


if __name__ == "__main__":
    unittest.main()
