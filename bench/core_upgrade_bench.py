"""Đo đường gọi mới của lõi Rust so với đường cũ (mảng đổi sang chữ JSON,
mỗi lần gọi CUDA tạo ngữ cảnh mới và dịch lại kernel).

    python bench/core_upgrade_bench.py BASELINE_DLL [lặp]

BASELINE_DLL: bản thư viện lõi dựng trước nâng cấp (chỉ có synbit_request);
"-" thì chỉ đo đường mới. Ghi results/core_upgrade.json (SYNBIT_BENCH_OUT đổi tên tệp). Mỗi ô là trung vị ms của cả lời gọi từ Python
(gồm chép dữ liệu qua PCIe), dữ liệu đầu vào giống nhau, kết quả được so khớp.
"""
from dataclasses import asdict
import ctypes as C
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synbit import rust_core  # noqa: E402

SOURCE = """
def f(i: index, k: u32, a: u32s) -> u32:
    a[i] = a[i] * k + u32(1)
    return a[i] ^ u32(i)
"""
SIZES = [1 << 10, 1 << 16, 1 << 20, 1 << 22]
BACKENDS = ["cpu", "gpu", "vulkan"]


class Old:
    """Đường cũ: gọi synbit_request với mảng dạng danh sách số JSON."""

    def __init__(self, path):
        self.lib = C.CDLL(path)
        self.lib.synbit_request.argtypes = [C.c_char_p]
        self.lib.synbit_request.restype = C.c_void_p
        self.lib.synbit_free.argtypes = [C.c_void_p]

    def run(self, program, n, scalars, arrays, backend):
        text = json.dumps({"op": backend, "program": asdict(program), "n": n, "scalars": scalars,
                           "arrays": [a.tolist() for a in arrays], "device": 0}).encode()
        ptr = self.lib.synbit_request(text)
        try:
            reply = json.loads(C.string_at(ptr))
        finally:
            self.lib.synbit_free(ptr)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        for a, values in zip(arrays, reply["ok"]["arrays"]):
            a[:] = values
        return np.asarray(reply["ok"]["out"], np.uint32)


def timed(call, data, repeats):
    times, result = [], None
    for _ in range(repeats + 1):            # lượt đầu là khởi động, bỏ
        a = data.copy()
        t = time.perf_counter()
        out = call([a])
        times.append((time.perf_counter() - t) * 1e3)
        result = (out, a)
    return statistics.median(times[1:]), result


def expected(data):
    """Kết quả mong đợi tính thẳng bằng NumPy (không qua lõi)."""
    a = data * np.uint32(3) + np.uint32(1)
    return a ^ np.arange(data.size, dtype=np.uint32), a


def main():
    old = Old(sys.argv[1]) if sys.argv[1] != "-" else None
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    p = rust_core.compile_source(SOURCE)
    rows = []
    for backend in BACKENDS:
        for n in SIZES:
            data = (np.arange(n, dtype=np.uint64) * 2654435761 % (1 << 32)).astype(np.uint32)
            r = max(1, repeats if n <= 1 << 16 else 2)
            new_ms, new = timed(lambda arrays: rust_core.run(p, n, [3], arrays, backend=backend), data, repeats)
            want_out, want_a = expected(data)
            assert np.array_equal(new[0], want_out) and np.array_equal(new[1], want_a), (backend, n)
            row = {"backend": backend, "n": n, "new_ms": round(new_ms, 3)}
            if old is not None:
                old_ms, was = timed(lambda arrays: old.run(p, n, [3], arrays, backend), data, r)
                assert np.array_equal(new[0], was[0]) and np.array_equal(new[1], was[1]), (backend, n)
                row.update(old_ms=round(old_ms, 3), speedup=round(old_ms / new_ms, 1))
            rows.append(row)
            print(backend, n, row, flush=True)
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        gpu = "unknown"
    meta = {"gpu": gpu, "vulkan": [d["name"] for d in rust_core.vulkan_resident("devices")],
            "os": platform.platform(), "python": platform.python_version(),
            "repeats": repeats, "kernel": SOURCE.strip(), "rows": rows}
    name = os.environ.get("SYNBIT_BENCH_OUT", "core_upgrade.json")
    out = Path(__file__).resolve().parent.parent / "results" / name
    out.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
