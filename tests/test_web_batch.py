"""Đối chiếu máy chủ với Python độc lập, cả khi đổi bảng và một lô bị lỗi."""
import http.client
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from machine import BACKENDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import web_batch
from synbit import compiler, cpu_ref

net = web_batch.net_bench
JSON = "application/json"
BIN = "application/octet-stream"
FIRST_CARD = BACKENDS[:2][-1]  # "cpu" on a machine without a card


def call(address, method, path, token=None, body=None, kind=JSON):
    conn = http.client.HTTPConnection(address, timeout=30)
    headers = {"Content-Type": kind}
    if token:
        headers["Authorization"] = "Bearer " + token
    try:
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


@unittest.skipUnless(os.path.isfile(net.SERVER), "Cần dựng máy chủ")
class WebBatch(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.paths = web_batch.inputs(self.folder.name)
        self.token, self.admin = secrets.token_hex(), secrets.token_hex()
        self.enterContext(patch.dict(os.environ, SYNBIT_TOKEN=self.token, SYNBIT_ADMIN_TOKEN=self.admin))

    def server(self, backend, *extra):
        return net.server(net.rust_command(self.paths, backend, "--max-batch", "3", *extra))

    def test_info_describes_the_batch_contract(self):
        with self.server("cpu", "--max-body-bytes", "1024", "--pipeline-depth", "1") as address:
            self.assertEqual(call(address, "GET", "/info")[0], 401)
            self.assertEqual(call(address, "GET", "/info", self.admin)[0], 401)
            status, data = call(address, "GET", "/info", self.token)
            self.assertEqual(status, 200)
            info = json.loads(data)
            expected = {
                "arguments": ["u32", "i32", "f32"],
                "argument_names": ["key", "delta", "weight"],
                "returns": "f32",
                "table_type": "f32",
                "generation": 0,
                "max_batch": 3,
                "max_body_bytes": 1024,
                "pipeline_depth": 1,
                "auth": True,
                "table_replace": True,
            }
            self.assertEqual({key: info[key] for key in expected}, expected)
            status, data = call(address, "GET", "/readyz", self.token)
            self.assertEqual(status, 200)
            health = json.loads(data)
            self.assertTrue(health["ready"])
            self.assertEqual(health["argument"], info["arguments"][0])

            status, data = call(address, "POST", "/batch", self.token, "[[0,-1,0.5],[1,3,1.5]]")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(data), [1.5, 16.5])

    def test_rows_split_fault_and_recovery(self):
        rows = [[0, -1, 0.5], [1, 3, 1.5], [2, -3, -2.5], [1, 0, 0]] * 12
        arrays = [np.array([4, 8, 16], np.float32).view(np.uint32)]
        for col, dtype in zip(zip(*rows), ("u4", "i4", "f4")):
            arrays.append(np.asarray(col, dtype).view(np.uint32))
        program = compiler.compile_kernel(web_batch.score)
        reference = np.asarray(cpu_ref.run(program, len(rows), [], arrays), np.uint32)
        body = np.column_stack(arrays[1:]).astype("<u4").tobytes()
        for backend in BACKENDS:
            with self.server(backend) as address:
                def post(data, kind=JSON):
                    return call(address, "POST", "/batch", self.token, data, kind)
                self.assertEqual(call(address, "GET", "/?q=1", self.token)[0], 400)
                for bad in ["[1,2,3]", "[[0,2]]", "[[-1,1,2]]", "[[1,1,1e90]]", "[[1,1.5,2]]"]:
                    self.assertEqual(post(bad)[0], 400)
                self.assertEqual(post(body[:-4], BIN)[0], 400)
                self.assertEqual(post(json.dumps([[99, 0, 1]] + rows))[0], 500)
                self.assertEqual(post(body, BIN), (200, reference.astype("<u4").tobytes()))
                status, data = post(json.dumps(rows))
                self.assertEqual(status, 200)
                np.testing.assert_array_equal(json.loads(data), reference.view(np.float32))
                stats = json.loads(call(address, "GET", "/stats", self.token)[1])
                self.assertEqual(stats["largest_batch"], 3)
                if backend == "gpu":
                    self.assertGreater(stats["overlap_submissions"], 0)

    def test_token_and_atomic_table(self):
        for backend in BACKENDS:
            with self.server(backend) as address:
                self.assertEqual(call(address, "GET", "/healthz")[0], 401)
                self.assertEqual(call(address, "GET", "/metrics", self.admin)[0], 401)
                self.assertEqual(call(address, "PUT", "/table", self.token, "[9]")[0], 401)
                self.assertEqual(call(address, "PUT", "/table", self.admin, b"abc", BIN)[0], 400)
                def read():
                    status, data = call(address, "POST", "/batch", self.token, json.dumps([[0, 0, 1]] * 120))
                    self.assertEqual(status, 200)
                    result = json.loads(data)
                    self.assertEqual(len(result), 120)
                    self.assertEqual(len(set(result)), 1)
                    return result[0]
                self.assertEqual(read(), 4)
                with ThreadPoolExecutor(5) as pool:
                    jobs = [pool.submit(read) for _ in range(8)]
                    status, data = call(address, "PUT", "/table", self.admin, "[17, 23]")
                    self.assertEqual(status, 200)
                    self.assertEqual(json.loads(data)["generation"], 1)
                    for job in jobs:
                        self.assertIn(job.result(), (4, 17))
                self.assertEqual(read(), 17)
                raw = np.array([73], "<f4").tobytes()
                status, data = call(address, "PUT", "/table", self.admin, raw, BIN)
                self.assertEqual(status, 200)
                generation = json.loads(data)["generation"]
                self.assertEqual(generation, 2)
                status, data = call(address, "GET", "/info", self.token)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(data)["generation"], generation)
                self.assertEqual(read(), 73)

    def test_default_admin_disabled_and_remote_requires_auth(self):
        os.environ.pop("SYNBIT_ADMIN_TOKEN")
        os.environ.pop("SYNBIT_TOKEN")
        with self.server("cpu") as address:
            self.assertEqual(call(address, "PUT", "/table", self.admin, "[9]")[0], 403)
        cmd = net.rust_command(self.paths, "cpu", "--listen", "0.0.0.0:0")
        result = subprocess.run(cmd, capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"SYNBIT_TOKEN", result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Cần Node.js")
    def test_node_named_fields(self):
        script = """
import { connect } from './examples/web_client.mjs';
import assert from 'node:assert/strict';
const batch = await connect(process.argv[1], {codes: {key: new Map([['X', 1]])}});
assert.deepEqual(await batch([{delta: 2, weight: 0.5, key: 'X'}, [0, -1, 1]]), [5, 3]);
await assert.rejects(batch([['Y', 1, 1]]), RangeError);
await assert.rejects(batch([[0, 1.5, 1]]), RangeError);
"""
        with self.server(FIRST_CARD) as address:
            subprocess.run(["node", "--input-type=module", "-e", script, "http://" + address],
                           cwd=ROOT, timeout=30, check=True)
