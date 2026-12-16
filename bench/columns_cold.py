"""Đo: tệp cột đọc lên card khi bỏ qua bộ đệm hệ điều hành (gần với tệp "lạnh") so với đọc qua bộ đệm.

Không có quyền quản trị nên không xả được bộ đệm; `direct=True` mở tệp với FILE_FLAG_NO_BUFFERING, mỗi lần đọc
đi thẳng xuống đĩa. Chạy: .venv-duel\\Scripts\\python bench\\columns_cold.py [thư mục đo]
"""
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from synbit import columns
from synbit.cuda import Gpu
from synbit.fileio import FileReader

ROWS = (1 << 20, 1 << 24, 1 << 26)
REPEATS = 5


def run(gpu, path, direct):
    times = []
    with FileReader(gpu, direct=direct) as reader:
        for _ in range(REPEATS + 1):
            start = time.perf_counter()
            with columns.Table.open(path) as table:
                for buffer in table.to_gpu(reader).values():
                    buffer.free()
            times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times[1:])), times[0]


def main():
    gpu = Gpu(0)
    rng = np.random.default_rng(2026)
    base = sys.argv[1] if len(sys.argv) > 1 else None
    with tempfile.TemporaryDirectory(dir=base) as folder:
        print("thư mục đo:", folder)
        for rows in ROWS:
            data = {"a": rng.integers(-2**31, 2**31, rows, dtype=np.int32),
                    "b": rng.integers(0, 2**32, rows, dtype=np.uint32),
                    "c": rng.random(rows, dtype=np.float32)}
            path = os.path.join(folder, f"t{rows}.sbcl")
            size = columns.write(path, data)
            del data
            cached, _ = run(gpu, path, False)
            direct, first = run(gpu, path, True)
            print(f"{rows} dòng, {size / 1e6:.0f} MB: qua bộ đệm {cached:8.1f} ms | "
                  f"thẳng xuống đĩa {direct:8.1f} ms (lần đầu {first:.1f}) = {size / 1e6 / direct * 1000:.0f} MB/s")


main()
