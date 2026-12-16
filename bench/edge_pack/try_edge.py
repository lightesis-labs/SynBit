"""Thử synedge.exe như người dùng cuối (cả hai dịch vụ): máy có card và giả lập không card, so kết quả.

  python try_edge.py <đường dẫn synedge.exe> [thư mục mã SynVec]
Chỉ cần NumPy. "Không card" là CUDA_VISIBLE_DEVICES=-1, không thay được máy thật không có trình điều khiển NVIDIA.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

exe = Path(sys.argv[1]).resolve()
sys.path.append(sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[3] / "SynVec"))
from synvec.client import Client  # noqa: E402

rng = np.random.default_rng(7)
vectors = rng.standard_normal((20000, 768)).astype(np.float32)
queries = vectors[:20] + 0.3 * rng.standard_normal((20, 768)).astype(np.float32)
# synGraph: các cụm, để điểm giống nhau đủ cao mà nối cạnh.
centers = rng.standard_normal((200, 128))
nodes = [(centers[rng.integers(0, 200, 5000)] + 0.4 * rng.standard_normal((5000, 128))).astype(np.float32)
         for _ in range(2)]
nodes = [m / np.linalg.norm(m, axis=1, keepdims=True) for m in nodes]     # synGraph nhận vector độ dài 1

system = os.environ.get("SystemRoot", r"C:\Windows")
CLEAN = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "SYNBIT", "SYNVEC", "VIRTUAL_ENV"))}
CLEAN["PATH"] = os.pathsep.join([system, os.path.join(system, "System32")])  # không Python, không Rust


def tree_mb(pid):
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid} or ParentProcessId={pid}' | "
                          "Measure-Object WorkingSetSize -Sum).Sum"], capture_output=True, text=True).stdout.strip()
    return round(int(out or 0) / 2**20)


def serve(args, env, work, ready):
    """Chạy một dịch vụ tới khi ready() thành công; trả (tiến trình, số giây khởi động, tệp nhật ký)."""
    log = work / f"{args[0]}.log"
    started = time.perf_counter()
    with open(log, "wb") as sink:
        server = subprocess.Popen([str(exe), *args], env=env, cwd=work, stdout=sink, stderr=subprocess.STDOUT)
    while True:
        try:
            ready()
            return server, round(time.perf_counter() - started, 2), log
        except OSError:
            if server.poll() is not None or time.perf_counter() - started > 60:
                stop(server)
                raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-1500:])
            time.sleep(0.05)


def stop(server):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(server.pid)], capture_output=True)
    server.wait(10)


def timed(calls):
    times, found = [], []
    for call in calls:
        t = time.perf_counter()
        found.append(call())
        times.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(times)), 1), found


def vec(work, env, port):
    cfg = work / "vec.json"
    init = subprocess.run([str(exe), "vec", "init", "--config", str(cfg), "--port", str(port)], env=env, cwd=work,
                          capture_output=True, check=True)
    client = Client(f"http://127.0.0.1:{port}", init.stdout.decode("utf-8").split()[-1])
    server, started, log = serve(["vec", "serve", "--config", str(cfg)], env, work,
                                 lambda: client.create("kb", dim=768, normalize=True))
    try:
        for i in range(0, len(vectors), 2000):
            client.upsert("kb", list(range(i, i + 2000)), vectors[i:i + 2000])
        ms, found = timed([lambda q=q: client.search("kb", q, k=10) for q in queries])
        info = client.info("kb")
        return dict(started_s=started, search_ms=ms, ram_mb=tree_mb(server.pid), cpu_scan=info.get("cpu_scan"),
                    log=log.read_text(encoding="utf-8", errors="replace").splitlines()[:1]), found
    finally:
        stop(server)


def graph(work, env, port):
    cfg = work / "graph.json"
    cfg.write_text(json.dumps(dict(data="graph-data", dim=128, k=16, relations=[["a", "b"], ["b", "a"]],
                                   threshold=0.5, hop_decay=0.8, max_hops=3, beam=8, per_node_limit=8,
                                   max_results=20, port=port, compute="auto")), encoding="utf-8")

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data)
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return json.loads(reply.read())
        except urllib.error.HTTPError as error:     # HTTPError là OSError: ready() vẫn thử lại như thường
            raise RuntimeError(f"{path}: {error.code} {error.read()[:400]}") from error

    server, started, log = serve(["graph", str(cfg)], env, work, lambda: call("/health"))
    try:
        for i in range(0, 5000, 500):
            call("/records/batch", {"records": [
                {"key": f"n{j}", "vectors": {"a": nodes[0][j].tolist(), "b": nodes[1][j].tolist()}}
                for j in range(i, i + 500)]})
        ms, found = timed([lambda j=j: call("/search", {"vector": nodes[0][j].tolist(), "field": "a", "limit": 10})
                           for j in range(20)])
        walk_ms, walks = timed([lambda j=j: call("/expand", {"seeds": {f"n{j}": 1.0}, "max_hops": 2})
                                for j in range(20)])
        return dict(started_s=started, search_ms=ms, walk_ms=walk_ms, ram_mb=tree_mb(server.pid),
                    walked=sum(len(w["results"]) for w in walks),
                    log=[line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                         if "[synedge]" in line][:1]), [found, walks]
    finally:
        stop(server)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    results = {}
    for name, extra in (("card", {}), ("nocard", {"CUDA_VISIBLE_DEVICES": "-1"})):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            env = dict(CLEAN, **extra)
            results[name] = vec(Path(folder), env, 7791), graph(Path(folder), env, 7793)
            for service, (numbers, _) in zip(("vec", "graph"), results[name]):
                print(name, service, numbers)
    for index, service in enumerate(("vec", "graph")):
        a, b = results["card"][index][1], results["nocard"][index][1]
        print(f"identical_{service}", json.dumps(a) == json.dumps(b))
    for part, (a, b) in zip(("search", "walk"), zip(results["card"][1][1], results["nocard"][1][1])):
        same_keys = all([k for k, _ in x["results"]] == [k for k, _ in y["results"]] for x, y in zip(a, b))
        gap = max((abs(p - q) for x, y in zip(a, b) for (_, p), (_, q) in zip(x["results"], y["results"])), default=0)
        print(f"graph {part}: same_keys_and_order={same_keys} max_score_gap={gap:.1e}")
