"""How fast can an application talk to synbit-server? One GET per value, many
coroutines sharing batches (`submit`), and whole arrays (`batch`), from Python.

    cd server && cargo build --release
    python bench/client_bench.py [--values 200000] [--repeat 3]

Server and client share this machine, so they compete for CPU. Every answer is
checked against NumPy. Results: results/net.md ("Cách ứng dụng gọi máy chủ")."""
import argparse
import asyncio
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time

import numpy as np

import net_bench
from synbit.client import AsyncServerClient, ServerClient


async def workers_loop(call, queries, concurrency):
    """`concurrency` coroutines, each sending its next value as soon as the last answer is in."""
    answers = np.empty(len(queries), np.int32)
    cursor = iter(range(len(queries)))

    async def worker():
        for i in cursor:
            answers[i] = int(await call(int(queries[i])))
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return answers


async def one_get_each(client, queries, concurrency=64):
    return await workers_loop(client.query, queries, concurrency)


async def coroutines_submit(client, queries, concurrency=1024):
    return await workers_loop(client.submit, queries, concurrency)


async def array_batches(client, queries, chunk=1 << 16):
    parts = await asyncio.gather(*(client.batch(queries[i:i + chunk]) for i in range(0, len(queries), chunk)))
    return np.concatenate(parts)


def timed(run, expected):
    started = time.perf_counter()
    answers = run()
    seconds = time.perf_counter() - started
    np.testing.assert_array_equal(answers, expected)
    return seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--values", type=int, default=200_000)
    ap.add_argument("--get-values", type=int, default=20_000, help="values for the one-GET-each mode (it is slow)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--backend", default="gpu")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        paths = net_bench.write_inputs(folder, "lookup", count=args.values)
        queries = np.fromfile(paths["queries.bin"], np.int32)
        expected = np.fromfile(paths["expected.bin"], np.int32)
        with net_bench.server(net_bench.rust_command(paths, args.backend)) as address:
            url = f"http://{address}"

            def with_async(coro_fn, count):
                async def go():
                    async with AsyncServerClient(url, max_connections=64) as client:
                        return await coro_fn(client, queries[:count])
                return lambda: asyncio.run(go())

            def sync_batch():
                with ServerClient(url) as client:
                    return client.batch(queries)

            modes = {
                "async, one GET per value (64 connections)": (with_async(one_get_each, args.get_values), args.get_values),
                "async submit(), 1024 coroutines": (with_async(coroutines_submit, args.values), args.values),
                "async batch(), chunks of 65536": (with_async(array_batches, args.values), args.values),
                "sync batch(), whole array": (sync_batch, args.values),
            }
            rows = []
            for name, (run, count) in modes.items():
                runs = [timed(run, expected[:count]) for _ in range(args.repeat)]
                row = {"mode": name, "values": count, "seconds": statistics.median(runs),
                       "values_per_s": count / statistics.median(runs)}
                rows.append(row)
                print(json.dumps(row), flush=True)
            # the same workload from the other client libraries, against the same server
            other = [paths["queries.bin"], paths["expected.bin"], str(args.repeat)]
            if shutil.which("node"):
                node = os.path.join(net_bench.ROOT, "bench", "client_bench.ts")
                subprocess.run(["node", node, url, *other], check=True)
            go = shutil.which("go")
            if go:
                subprocess.run([go, "run", "./cmd/clientbench", url, *other],
                               cwd=os.path.join(net_bench.ROOT, "go"), check=True)
    return rows


if __name__ == "__main__":
    main()
