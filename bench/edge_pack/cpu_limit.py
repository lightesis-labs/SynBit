"""Máy không card: thời gian một câu tìm theo số đoạn (768 chiều), qua synedge.exe; 20 luồng và 4 nhân.

  python cpu_limit.py <đường dẫn synedge.exe>   (kết quả ghi vào results/edge_pack_cpu_native.json)
"""
import ctypes
import json
import tempfile
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from try_edge import CLEAN, Client, exe, tree_mb

sys.stdout.reconfigure(encoding="utf-8")
SIZES, STEP = (20_000, 100_000, 200_000, 500_000), 10_000
rows = []
work = Path(tempfile.mkdtemp())
env = dict(CLEAN, CUDA_VISIBLE_DEVICES="-1")
cfg = work / "cfg.json"
key = subprocess.run([str(exe), "vec", "init", "--config", str(cfg), "--port", "7793"], env=env, cwd=work,
                     capture_output=True, check=True).stdout.decode("utf-8").split()[-1]
kernel = ctypes.windll.kernel32
kernel.GetCurrentProcess.restype = ctypes.c_void_p
kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def affinity(mask):
    assert kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask)


def load_percent():
    return subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                          capture_output=True, text=True).stdout.strip()


def measure(client, queries):
    times = []
    for q in queries:
        t = time.perf_counter()
        client.search("kb", q, k=10)
        times.append((time.perf_counter() - t) * 1000)
    done, stop = [], time.perf_counter() + 5

    def user(j):
        while time.perf_counter() < stop:
            client.search("kb", queries[(j + len(done)) % len(queries)], k=10)
            done.append(1)

    threads = [threading.Thread(target=user, args=(j,)) for j in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return round(float(np.median(times)), 1), round(float(np.percentile(times, 95)), 1), round(len(done) / 5, 1)


def serve(mask):
    """Máy chủ thừa hưởng tập nhân của tiến trình gọi nó."""
    affinity(mask)
    log = open(work / "serve.log", "ab")
    server = subprocess.Popen([str(exe), "vec", "serve", "--config", str(cfg)], env=env, cwd=work, stdout=log, stderr=log)
    affinity((1 << 20) - 1)
    client = Client("http://127.0.0.1:7793", key)
    for _ in range(2400):
        try:
            client._request("GET", "/v1/collections") if hasattr(client, "_request") else client.search("kb", np.zeros(768), k=1)
            break
        except OSError:
            time.sleep(0.05)
        except Exception:
            break
    return server, log, client


def stop(server, log):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(server.pid)], capture_output=True)
    server.wait()
    log.close()
    time.sleep(1)


rng = np.random.default_rng(7)
queries = rng.standard_normal((30, 768)).astype(np.float32)
loaded = 0
server, log, client = serve((1 << 20) - 1)
try:
    client.create("kb", dim=768, normalize=True)
    for size in SIZES:
        while loaded < size:
            client.upsert("kb", list(range(loaded, loaded + STEP)), rng.standard_normal((STEP, 768)).astype(np.float32))
            loaded += STEP
        for label, mask in (("20 luong", (1 << 20) - 1), ("4 nhan", 0x55)):
            stop(server, log)
            server, log, client = serve(mask)
            client.search("kb", queries[0], k=10)  # làm ấm
            busy = load_percent()
            p50, p95, qps8 = measure(client, queries)
            row = dict(rows=size, cpu=label, p50_ms=p50, p95_ms=p95, qps_8_users=qps8, ram_mb=tree_mb(server.pid),
                       machine_load_before=busy)
            rows.append(row)
            print(json.dumps(row), flush=True)
finally:
    stop(server, log)
    shutil.rmtree(work, ignore_errors=True)
    (Path(__file__).resolve().parents[2] / "results" / "edge_pack_cpu_native.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
