"""Serving throughput: SynBit batch server vs Node (single thread and worker threads).

Run: .venv\\Scripts\\python bench\\serve_bench.py [--quick]
Writes results/serve.md and results/serve.json.

Workload: each request is one i32 key; the answer is its position in a resident
sorted table (binary search, the kernel in tests/test_serve.py). No network is
involved: this measures the compute + batching core only (see the notes in the report).
Median of 3 runs after a warm-up. Answers of all engines are compared (checksum).
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from synbit.serve import BatchServer  # noqa: E402


def lookup(q: index, data: i32s, queries: i32s) -> i32:  # noqa: F821
    target = queries[q]
    lo = 0
    hi = len(data)
    while lo < hi:
        mid = (lo + hi) >> 1
        if data[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def median_time(fn, repeats=3):
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    quick = "--quick" in sys.argv
    table_n = 1 << (20 if quick else 24)
    queries_n = 1 << (17 if quick else 20)
    rng = np.random.default_rng(2024)
    table = np.sort(rng.integers(-2**31, 2**31 - 1, table_n, dtype=np.int32))
    queries = rng.integers(-2**31, 2**31 - 1, queries_n, dtype=np.int32)
    expected = np.searchsorted(table, queries, side="left")
    checksum = int(expected.astype(np.uint64).sum() & 0xFFFFFFFF)
    out = {"table": table_n, "queries": queries_n, "seed": 2024}

    out["numpy_searchsorted_s"] = median_time(lambda: np.searchsorted(table, queries, side="left"))

    workdir = os.path.join(ROOT, "results", "_serve_tmp")
    os.makedirs(workdir, exist_ok=True)
    table.tofile(os.path.join(workdir, "table.bin"))
    queries.tofile(os.path.join(workdir, "queries.bin"))
    node = subprocess.run(["node", os.path.join(HERE, "serve_node.js"), os.path.join(workdir, "table.bin"),
                           os.path.join(workdir, "queries.bin")], capture_output=True, text=True, check=True)
    out["node"] = json.loads(node.stdout)
    assert out["node"]["checksum"] == checksum == out["node"]["multi_checksum"], "Node answers differ"

    engines = {}
    for max_batch in (1 << 10, 1 << 14, 1 << 16, 1 << 18):
        server = BatchServer(lookup, table, max_batch=max_batch)
        try:
            def whole_batches():
                futures = [server.submit_array(queries[i:i + max_batch]) for i in range(0, queries_n, max_batch)]
                return np.concatenate([f.result() for f in futures])
            assert np.array_equal(whole_batches(), expected), "GPU batch answers differ"
            engines[f"gpu_batches_{max_batch}"] = median_time(whole_batches)
        finally:
            server.close()

    # Single requests through Python Futures (what a Python front end could do).
    server = BatchServer(lookup, table, max_batch=1 << 16)
    try:
        def single_requests():
            return [f.result() for f in server.submit_many(queries)]
        assert single_requests() == expected.tolist(), "GPU single-request answers differ"
        engines["gpu_single_requests_via_python"] = median_time(single_requests)
        out["largest_batch"] = server.stats["largest"]
        latencies = []
        for v in queries[:300]:
            t0 = time.perf_counter()
            server.submit(v).result()
            latencies.append((time.perf_counter() - t0) * 1000)
        out["idle_latency_ms"] = {"p50": float(np.percentile(latencies, 50)), "p99": float(np.percentile(latencies, 99))}
    finally:
        server.close()
    out["engines_s"] = engines

    rate = lambda s: queries_n / s
    rows = [("NumPy searchsorted (1 thread)", out["numpy_searchsorted_s"]),
            ("Node, 1 thread", out["node"]["single_s"]),
            (f"Node, {out['node']['workers']} worker threads", out["node"]["multi_s"])]
    rows += [(k.replace("_", " "), v) for k, v in engines.items()]
    lines = ["# SynBit phục vụ theo lô so với Node", "",
             f"Máy: {platform.platform()}; Python {platform.python_version()}; Node (`node --version`: "
             f"{subprocess.run(['node', '--version'], capture_output=True, text=True).stdout.strip()}).",
             f"Bảng tra {table_n:,} số, {queries_n:,} yêu cầu, hạt giống 2024. Trung vị 3 lần sau 1 lần chạy nóng.",
             "Chưa có mạng: chỉ đo phần tính toán và gom lô. Mọi đáp án được so khớp với NumPy.", "",
             "| Cách chạy | Thời gian (ms) | Yêu cầu / giây |", "|---|---:|---:|"]
    lines += [f"| {name} | {s * 1000:.1f} | {rate(s):,.0f} |" for name, s in rows]
    lines += ["", f"Độ trễ khi rảnh (1 yêu cầu lẻ): p50 {out['idle_latency_ms']['p50']:.2f} ms, "
              f"p99 {out['idle_latency_ms']['p99']:.2f} ms. Lô lớn nhất khi gửi lẻ: {out['largest_batch']}."]
    with open(os.path.join(ROOT, "results", "serve.md"), "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(ROOT, "results", "serve.json"), "w", encoding="utf8") as f:
        json.dump(out, f, indent=1)
    sys.stdout.reconfigure(encoding="utf8")
    print("\n".join(lines))
    for name in ("table.bin", "queries.bin"):
        os.remove(os.path.join(workdir, name))
    os.rmdir(workdir)


if __name__ == "__main__":
    main()
