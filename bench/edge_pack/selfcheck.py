"""Tự kiểm khi bấm đúp synedge.exe: chạy thử hai dịch vụ trên chính máy này với dữ liệu giả, in ĐẠT/KHÔNG ĐẠT.
Không giữ lại dữ liệu, chỉ nghe trong máy (127.0.0.1, cổng trống bất kỳ)."""
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from synvec.client import Client


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def service(command, work, ready, use):
    """Bật một dịch vụ, chờ nó trả lời, gọi use(); trả nhật ký. Luôn tắt dịch vụ trước khi trả."""
    log = work / "log.txt"
    with open(log, "wb") as sink:
        server = subprocess.Popen(command, cwd=work, stdout=sink, stderr=subprocess.STDOUT)
    try:
        started = time.perf_counter()
        while True:
            try:
                ready()
                break
            except OSError:
                if server.poll() is not None or time.perf_counter() - started > 90:
                    raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-1500:]) from None
                time.sleep(0.1)
        use()
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(server.pid)], capture_output=True)
        server.wait(30)
    return log.read_text(encoding="utf-8", errors="replace")


def vec(me, work):
    cfg, port = work / "vec.json", free_port()
    init = subprocess.run([*me, "vec", "init", "--config", str(cfg), "--port", str(port)], cwd=work,
                          capture_output=True, check=True)
    client = Client(f"http://127.0.0.1:{port}", init.stdout.decode("utf-8").split()[-1])
    data = np.random.default_rng(1).standard_normal((2000, 768)).astype(np.float32)

    def use():
        client.upsert("kb", list(range(len(data))), data)
        found = client.search("kb", data[5], k=1)
        if "5" not in json.dumps(found):
            raise RuntimeError(f"tìm sai: {found}")

    return service([*me, "vec", "serve", "--config", str(cfg)], work,
                   lambda: client.create("kb", dim=768, normalize=True), use)


def graph(me, work):
    cfg, port = work / "graph.json", free_port()
    cfg.write_text(json.dumps(dict(data="graph-data", dim=32, k=8, relations=[["a", "a"]], threshold=0.5,
                                   hop_decay=0.8, max_hops=2, beam=8, per_node_limit=8, max_results=10,
                                   port=port, compute="auto")), encoding="utf-8")
    data = np.random.default_rng(2).standard_normal((200, 32)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)

    def call(path, body=None):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                         data=None if body is None else json.dumps(body).encode("utf-8"))
        with urllib.request.urlopen(request, timeout=60) as reply:
            return json.loads(reply.read())

    def use():
        call("/records/batch", {"records": [{"key": f"n{i}", "vectors": {"a": row.tolist()}}
                                            for i, row in enumerate(data)]})
        found = call("/search", {"vector": data[5].tolist(), "field": "a", "limit": 1})["results"]
        if found[0][0] != "n5":
            raise RuntimeError(f"tìm sai: {found}")

    return service([*me, "graph", str(cfg)], work, lambda: call("/health"), use)


def run(me):
    passed = True
    for name, check in (("SynVec (tìm theo nghĩa)", vec), ("synGraph (quan hệ)", graph)):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            try:
                log = check(me, Path(folder))
                card = "không có card, chạy bằng chip chính" if "không dùng được card" in log else "dùng card NVIDIA"
                print(f"{name}: ĐẠT ({card})", flush=True)
            except Exception as error:
                passed = False
                print(f"{name}: KHÔNG ĐẠT\n{error}", flush=True)
    print("\nKẾT QUẢ CHUNG:", "ĐẠT" if passed else "KHÔNG ĐẠT")
    if sys.stdin is not None and sys.stdin.isatty():      # bấm đúp: giữ cửa sổ lại để đọc
        try:
            input("Bấm Enter để đóng.")
        except EOFError:        # Windows coi NUL là cửa sổ dòng lệnh
            pass
    return 0 if passed else 1
