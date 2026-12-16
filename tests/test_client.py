"""Python clients of synbit-server over real sockets. Needs `cargo build --release` in server/."""
from __future__ import annotations  # `index` and `i32s` in the kernel are not Python names

import asyncio
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
from machine import BACKENDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
import net_bench  # noqa: E402
from synbit import columns  # noqa: E402
from synbit.client import AsyncServerClient, ServerClient, ServerError, _encode_batch  # noqa: E402


class EncodeBatchTest(unittest.TestCase):
    def test_input_of_wire_type_is_sent_without_a_copy(self):
        for name, dtype in (("i32", np.int32), ("u32", np.uint32), ("f32", np.float32)):
            values = np.arange(1000, dtype=dtype)
            view = _encode_batch(values, name)
            self.assertTrue(np.shares_memory(np.asarray(view), values), name)

    def test_a_column_read_from_a_file_is_sent_without_a_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "queries.sbcl")
            columns.write(path, {"q": np.arange(1000, dtype=np.int32)})
            with columns.Table.open(path) as table:
                view = _encode_batch(table.column("q"), "i32")
                self.assertTrue(np.shares_memory(np.asarray(view), table.column("q")))
                del view

    def test_other_types_are_converted_and_checked(self):
        view = _encode_batch(np.arange(4, dtype=np.int64), "i32")
        self.assertEqual(bytes(view), np.arange(4, dtype="<i4").tobytes())
        with self.assertRaises(ValueError):
            _encode_batch(np.array([2**40], dtype=np.int64), "i32")


def pick(q: index, table: i32s, a: i32s, b: i32s) -> i32:  # noqa: F821
    return table[a[q]] + b[q]


@unittest.skipUnless(os.path.exists(net_bench.SERVER), "synbit-server is not built")
class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.paths = net_bench.write_inputs(cls.folder.name, "lookup", count=3000)
        cls.queries = np.fromfile(cls.paths["queries.bin"], np.int32)
        cls.expected = np.fromfile(cls.paths["expected.bin"], np.int32)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def start(self, backend="cpu", *extra):
        return net_bench.server(net_bench.rust_command(self.paths, backend, *extra))

    def test_sync_batch_matches_numpy_on_both_backends(self):
        for backend in BACKENDS:
            with self.start(backend) as address, ServerClient(f"http://{address}") as client:
                np.testing.assert_array_equal(client.batch(self.queries[:1000]), self.expected[:1000], backend)
                self.assertEqual(client.query(self.queries[0]), str(self.expected[0]))

    def test_queries_stored_in_a_column_file_get_the_same_answers(self):
        path = os.path.join(self.folder.name, "queries.sbcl")
        columns.write(path, {"q": self.queries})
        with self.start("cpu") as address, ServerClient(f"http://{address}") as client:
            with columns.Table.open(path) as table:
                np.testing.assert_array_equal(client.batch(table.column("q")), self.expected)

    def test_batch_larger_than_max_batch_is_split_and_reassembled(self):
        with self.start("cpu", "--max-batch", "64") as address, ServerClient(f"http://{address}") as client:
            np.testing.assert_array_equal(client.batch(self.queries), self.expected)
            self.assertLessEqual(client.stats()["largest_batch"], 64)

    def test_two_field_requests_in_parts_and_in_ragged_pieces(self):
        program = os.path.join(self.folder.name, "pick.json")
        table_file = os.path.join(self.folder.name, "pick.bin")
        net_bench.write_program(program, pick)
        table = np.arange(100, dtype=np.int32) * 1000
        table.tofile(table_file)
        rows = np.stack([self.queries[:500] % 100, self.queries[500:1000] % 1000], axis=1)
        rows = np.abs(rows).astype(np.int32)
        expected = table[rows[:, 0]] + rows[:, 1]
        flat = rows.reshape(-1)
        # not contiguous, not the wire type: the client has to lay these out itself
        strided = np.repeat(flat, 2)[::2]
        for backend in BACKENDS:
            for max_batch in ("64", "65536"):
                command = [net_bench.SERVER, "--program", program, "--table", table_file, "--fields", "2",
                           "--listen", "127.0.0.1:0", "--backend", backend, "--max-batch", max_batch]
                with net_bench.server(command) as address, ServerClient(f"http://{address}") as client:
                    for values in (flat, strided, flat.astype(np.int64), flat.tolist()):
                        answers = client.batch(values)
                        np.testing.assert_array_equal(answers, expected, (backend, max_batch))
                        self.assertTrue(answers.flags.writeable)
                    np.testing.assert_array_equal(flat, rows.reshape(-1))
                    # the network may cut the body anywhere, also inside a word
                    host, port = address.rsplit(":", 1)
                    body = flat[:40].tobytes()
                    with socket.create_connection((host, int(port)), timeout=30) as sock:
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        sock.sendall(b"POST /batch HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                                     b"Content-Length: %d\r\n\r\n" % len(body))
                        for start in range(0, len(body), 7):
                            sock.sendall(body[start:start + 7])
                            time.sleep(0.002)
                        reply = b"".join(iter(lambda: sock.recv(65536), b""))
                    self.assertEqual(reply.partition(b"\r\n\r\n")[2], expected[:20].tobytes(), backend)

    def test_json_batch_and_wrong_input_are_reported(self):
        with self.start("cpu") as address:
            connection = http.client.HTTPConnection(address, timeout=30)

            def post(body, content_type):
                connection.request("POST", "/batch", body=body, headers={"Content-Type": content_type})
                response = connection.getresponse()
                return response.status, response.read()

            status, body = post(json.dumps(self.queries[:20].tolist()), "application/json")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), self.expected[:20].tolist())
            for body, content_type in [(b"", "application/octet-stream"),
                                       (b"\x00\x01\x02", "application/octet-stream"),
                                       (b"[]", "application/json"),
                                       (b'["a"]', "application/json"),
                                       (b"[1.5]", "application/json"),
                                       (b"[99999999999]", "application/json"),
                                       (b"{}", "application/json"),
                                       (b"1234", "text/plain")]:
                status, _ = post(body, content_type)
                self.assertIn(status, (400, 415), (body, content_type))
            # a refusal sent before the body was read must say the connection is done
            connection.request("POST", "/batch", body=b"1234", headers={"Content-Type": "text/plain"})
            refusal = connection.getresponse()
            refusal.read()
            self.assertEqual((refusal.status, refusal.getheader("Connection")), (415, "close"))
            connection.request("GET", "/batch")
            self.assertEqual(connection.getresponse().status, 405)
            connection.close()

    def test_oversized_body_is_refused_and_the_server_keeps_serving(self):
        with self.start("cpu", "--max-body-bytes", "400") as address, ServerClient(f"http://{address}") as client:
            with self.assertRaises(ServerError) as caught:
                client.batch(self.queries[:200])
            self.assertEqual(caught.exception.status, 413)
            np.testing.assert_array_equal(client.batch(self.queries[:50]), self.expected[:50])

    def test_health_stats_and_metrics(self):
        with self.start("cpu") as address, ServerClient(f"http://{address}") as client:
            health = client.health()
            self.assertEqual((health["status"], health["argument"], health["returns"]), ("ok", "i32", "i32"))
            client.batch(self.queries[:10])
            stats = client.stats()
            self.assertEqual((stats["requests"], stats["batches"]), (10, 1))
            connection = http.client.HTTPConnection(address, timeout=30)
            connection.request("GET", "/metrics")
            text = connection.getresponse().read().decode()
            connection.close()
            self.assertIn("synbit_requests_total 10", text)

    def test_sync_client_is_thread_safe(self):
        from concurrent.futures import ThreadPoolExecutor
        with self.start("cpu") as address, ServerClient(f"http://{address}", pool_size=4) as client:
            chunks = [slice(i, i + 100) for i in range(0, 2000, 100)]
            with ThreadPoolExecutor(8) as pool:
                answers = list(pool.map(lambda s: client.batch(self.queries[s]), chunks))
            for chunk, answer in zip(chunks, answers):
                np.testing.assert_array_equal(answer, self.expected[chunk])

    def test_async_submit_coalesces_and_keeps_answers_in_place(self):
        async def run(address):
            async with AsyncServerClient(f"http://{address}", batch_max_size=512) as client:
                answers = await asyncio.gather(*(client.submit(int(q)) for q in self.queries[:2000]))
                return answers, await client.stats()
        with self.start("cpu") as address:
            answers, stats = asyncio.run(run(address))
        self.assertEqual(answers, self.expected[:2000].tolist())
        # 2000 coroutines went out as a few batches, not 2000 requests
        self.assertLess(stats["batches"], 100)
        self.assertEqual(stats["requests"], 2000)

    def test_async_concurrent_batches_and_errors(self):
        async def run(address):
            async with AsyncServerClient(f"http://{address}", max_connections=4, timeout=30) as client:
                parts = await asyncio.gather(*(client.batch(self.queries[i:i + 250]) for i in range(0, 2000, 250)))
                with self.assertRaises(ServerError):
                    await client.query("abc")
                return np.concatenate(parts)
        with self.start("cpu") as address:
            np.testing.assert_array_equal(asyncio.run(run(address)), self.expected[:2000])

    def test_async_client_survives_a_server_that_closes_idle_connections(self):
        async def run(address):
            async with AsyncServerClient(f"http://{address}") as client:
                first = await client.batch(self.queries[:10])
                for connection in list(client._idle):
                    connection.close()           # the peer is gone: the next call must reconnect
                return first, await client.batch(self.queries[10:20])
        with self.start("cpu") as address:
            first, second = asyncio.run(run(address))
        np.testing.assert_array_equal(first, self.expected[:10])
        np.testing.assert_array_equal(second, self.expected[10:20])

    def test_client_rejects_bad_arguments_and_closed_use(self):
        with self.assertRaises(ValueError):
            ServerClient("https://127.0.0.1:1")
        with self.assertRaises(ValueError):
            AsyncServerClient("http://127.0.0.1:1", max_connections=0)
        with self.start("cpu") as address:
            client = ServerClient(f"http://{address}")
            with self.assertRaises(ValueError):
                client.batch([])
            with self.assertRaises(ValueError):
                client.batch([[1, 2], [3, 4]])
            client.close()
            with self.assertRaises(RuntimeError):
                client.batch([1])

            async def closed(address):
                client = AsyncServerClient(f"http://{address}")
                await client.close()
                with self.assertRaises(RuntimeError):
                    await client.submit(1)
            asyncio.run(closed(address))

    def test_pending_submissions_fail_cleanly_when_the_server_dies(self):
        command = net_bench.rust_command(self.paths, "cpu")
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            address = process.stdout.readline().split()[-1]

            async def run():
                async with AsyncServerClient(f"http://{address}", timeout=5) as client:
                    self.assertEqual(await client.submit(int(self.queries[0])), int(self.expected[0]))
                    process.kill()
                    process.wait()
                    with self.assertRaises(OSError):
                        await asyncio.gather(*(client.submit(int(q)) for q in self.queries[:50]))
            asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
