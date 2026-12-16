"""Đo: vừa đọc vừa tính (gối đầu) so với đọc tuần tự, trên một cột của tệp cột, qua bộ đệm và thẳng xuống đĩa.

Cùng phép tính (lọc x>0, bình phương, cộng i32) cho mọi cách; kết quả phải bằng nhau.
Chạy: .venv-duel\\Scripts\\python bench\\columns_overlap.py [thư mục đo] (đặt PYTHONIOENCODING=utf-8)
"""
import os
import statistics
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from synbit import columns, streaming
from synbit.blocks import Flow, put

ROWS_LIST = (1 << 24, 1 << 26)
CHUNKS = (1 << 20, 1 << 22)
REPEATS = 11
HEAVY = 24   # số phép map nối tiếp trong bài "nặng"


def median_ms(fn, expected):
    times = []
    for turn in range(REPEATS + 1):
        start = time.perf_counter()
        result = fn()
        ms = (time.perf_counter() - start) * 1000
        assert result == expected, (result, expected)
        if turn:
            times.append(ms)
    return statistics.median(times)


def make_flows():
    light = Flow("i32").filter("x > 0").map("x * x")
    heavy = Flow("i32").filter("x > 0")
    for k in range(HEAVY):
        heavy = heavy.map(f"x * {2 * k + 3} + {k}")
    return {"nhẹ": light, "nặng": heavy}


def main():
    rng = np.random.default_rng(2026)
    flows = make_flows()
    base = sys.argv[1] if len(sys.argv) > 1 else None
    with tempfile.TemporaryDirectory(dir=base, ignore_cleanup_errors=True) as folder:
        for rows in ROWS_LIST:
            values = rng.integers(-1000, 1000, rows, dtype=np.int32)
            with put(values) as resident:   # kết quả chuẩn: dữ liệu nằm sẵn trên card
                expected = {name: flow.reduce(resident) for name, flow in flows.items()}
                start = time.perf_counter()
                for _ in range(3):
                    flows["nặng"].reduce(resident)
                compute_ms = (time.perf_counter() - start) * 1000 / 3
            path = os.path.join(folder, f"t{rows}.sbcl")
            size = columns.write(path, {"x": values})
            del values
            ref = columns.ColumnRef(path, "x")
            print(f"{rows} dòng, {size / 1e6:.0f} MB (tính bài nặng khi dữ liệu nằm sẵn trên card: {compute_ms:.1f} ms)")
            for name, flow in flows.items():
                for chunk in CHUNKS:
                    for direct in (False, True):
                        aheads = (streaming.PREFETCH,) if direct else (0, streaming.PREFETCH)
                        row = [median_ms(lambda: streaming.reduce(flow, ref, rows=chunk, backend="gpu",
                                                                  ahead=ahead, direct=direct), expected[name])
                               for ahead in aheads]
                        serial = f"tuần tự {row[0]:7.1f} ms | " if len(row) == 2 else "tuần tự   (không có) | "
                        print(f"  bài {name}, khúc {chunk:>8}, {'thẳng đĩa ' if direct else 'qua đệm   '}"
                              f"{serial}gối đầu {row[-1]:7.1f} ms"
                              + (f" | nhanh hơn {row[0] / row[1]:.2f} lần" if len(row) == 2 else ""))


main()
