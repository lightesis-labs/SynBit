"""Đo đường truyền và gọi thật qua HTTP. So từng hàng với kết quả đã biết."""
from __future__ import annotations  # `index`, `f32s`... trong kernel không phải tên Python

import argparse
import http.client
import json
import os
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import net_bench
from synbit import rust_core
from synbit.cuda import Gpu, _is_pinned


def score(i: index, table: f32s, key: u32s, delta: i32s, weight: f32s) -> f32:
    return (table[i32(key[i])] + f32(delta[i])) * weight[i]


def inputs(folder):
    paths = {k: os.path.join(folder, k) for k in ["program.json", "table.bin"]}
    net_bench.write_program(paths["program.json"], score)
    np.asarray([4, 8, 16], "<f4").tofile(paths["table.bin"])
    return paths


def transfer():
    n = 1 << 24
    x = np.arange(n, dtype=np.uint32)
    gpu = Gpu()
    buf = gpu.alloc(x.nbytes).upload(x)
    program = rust_core.compile_source("def copy(i: index, x: u32s) -> u32:\n    return x[i]")
    try:
        limit = gpu._downloads.limit
        def sample(fn, pinned=None):
            times = []
            for i in range(9):
                start = time.perf_counter()
                y = fn()
                times.append((time.perf_counter() - start) * 1000)
                assert np.array_equal(y, x)
                if pinned is not None:
                    assert _is_pinned(y) == pinned
                del y
            return round(statistics.median(times[2:]), 3)
        for mb in [0, limit]:
            gpu._downloads.limit = mb
            print("download ms", mb, sample(lambda: buf.download(n), bool(mb)), flush=True)
        print("rust gpu ms", sample(lambda: rust_core.run(program, n, [], [x])), flush=True)
    finally:
        buf.free()


def network(paths, depth):
    size = 8192
    clients = 8
    query = np.array([(0, -1, 0.5), (1, 3, 1.5)] * (size // 2),
                     dtype=[("key", "<u4"), ("delta", "<i4"), ("weight", "<f4")]).tobytes()
    expected = np.asarray([1.5, 16.5] * (size // 2), "<f4").tobytes()
    headers = {"Content-Type": "application/octet-stream"}
    if os.getenv("SYNBIT_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["SYNBIT_TOKEN"]
    command = net_bench.rust_command(paths, "gpu", "--max-batch", str(size), "--pipeline-depth", str(depth))
    with net_bench.server(command) as address, ThreadPoolExecutor(clients) as pool:
        def run(_):
            conn = http.client.HTTPConnection(address, timeout=30)
            try:
                for _ in range(20):
                    conn.request("POST", "/batch", query, headers)
                    res = conn.getresponse()
                    assert res.status == 200 and res.read() == expected
            finally:
                conn.close()
        times = []
        for _ in range(6):
            start = time.perf_counter()
            list(pool.map(run, range(clients)))
            times.append(time.perf_counter() - start)
        conn = http.client.HTTPConnection(address, timeout=30)
        conn.request("GET", "/stats", headers=headers)
        stats = json.load(conn.getresponse())
        conn.close()
        print("depth", depth, "rows/s", round(clients * 20 * size / statistics.median(times[1:])),
              "overlap submissions", stats["overlap_submissions"], "seconds", times, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["transfer", "network"])
    args = parser.parse_args()
    if args.only != "network":
        transfer()
    if args.only != "transfer":
        with tempfile.TemporaryDirectory() as folder:
            for depth in (1, 2):
                network(inputs(folder), depth)
