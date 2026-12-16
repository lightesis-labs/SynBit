"""Đo: min/max theo khúc của tệp cột (SBCL v2, `Table.chunk_bounds`) giúp bỏ qua khúc khi lọc.

Cột đã sắp xếp theo thời gian (giá trị tăng dần có nhiễu), lọc `x > ngưỡng` chọn một phần nhỏ. Đọc min/max đã ghi sẵn trong tệp
, rồi chỉ đọc các khúc có max > ngưỡng. Kết quả phải bằng đọc cả cột.
Chạy: PYTHONIOENCODING=utf-8 .venv-duel\\Scripts\\python bench\\columns_zonemap.py [thư mục đo]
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
from synbit.blocks import Flow

ROWS = 1 << 26
CHUNK = 1 << 22
REPEATS = 7
SELECT = (0.001, 0.01, 0.1, 0.5)   # tỉ lệ dòng được chọn (từ cuối cột)


def timed(fn):
    times = []
    for turn in range(REPEATS + 1):
        start = time.perf_counter()
        result = fn()
        if turn:
            times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times), result


def main():
    rng = np.random.default_rng(2026)
    base = sys.argv[1] if len(sys.argv) > 1 else None
    values = (np.arange(ROWS, dtype=np.int64) // 4 + rng.integers(0, 1000, ROWS)).astype(np.int32)
    with tempfile.TemporaryDirectory(dir=base, ignore_cleanup_errors=True) as folder:
        path = os.path.join(folder, "t.sbcl")
        columns.write(path, {"x": values})
        data = columns.ColumnRef(path, "x").open()
        spans = [(s, min(s + CHUNK, ROWS)) for s in range(0, ROWS, CHUNK)]
        start = time.perf_counter()
        with columns.Table.open(path) as table:
            _, highs = table.chunk_bounds("x", CHUNK)
            bounds = [(None, high) for high in highs.tolist()]
        print(f"{ROWS} dòng, khúc {CHUNK}: đọc min/max {len(spans)} khúc từ tệp = {(time.perf_counter() - start) * 1000:.2f} ms")
        for fraction in SELECT:
            threshold = int(np.sort(values[::997])[int(len(values[::997]) * (1 - fraction))])
            flow = Flow("i32").filter(f"x > {threshold}").map("x % 7")
            full_ms, full = timed(lambda: streaming.reduce(flow, columns.ColumnRef(path, "x"), rows=CHUNK, backend="gpu"))
            keep = [span for span, (_, high) in zip(spans, bounds) if high > threshold]

            def skipping():
                return sum(streaming.reduce(flow, data[a:b], rows=CHUNK, backend="gpu") for a, b in keep)

            skip_ms, skipped = timed(skipping)
            assert full == skipped, (full, skipped)
            print(f"  chọn ~{fraction:>5.1%}: đọc {len(keep):2}/{len(spans)} khúc | cả cột {full_ms:7.1f} ms | bỏ khúc {skip_ms:7.1f} ms | nhanh hơn {full_ms / skip_ms:.1f} lần")


main()
