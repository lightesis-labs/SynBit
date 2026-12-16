"""Đo: thời gian đọc từ tệp theo cỡ khúc, cho bài nhẹ/nặng và cột nhỏ/lớn.
Chạy: .venv-duel\\Scripts\\python bench\\chunk_sweep.py  (đặt PYTHONIOENCODING=utf-8)"""
import os, statistics, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synbit import columns, streaming
from synbit.blocks import Flow, put

REPEATS = 7
CHUNKS = tuple(1 << k for k in range(16, 25, 1))
light = Flow("i32").filter("x > 0").map("x * x")
heavy = Flow("i32").filter("x > 0")
for k in range(24):
    heavy = heavy.map(f"x * {2 * k + 3} + {k}")


def median(fn, expected):
    out = []
    for turn in range(REPEATS + 1):
        t = time.perf_counter()
        r = fn()
        ms = (time.perf_counter() - t) * 1000
        assert r == expected
        if turn:
            out.append(ms)
    return statistics.median(out)


rng = np.random.default_rng(2026)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    for rows in (1 << 20, 1 << 22, 1 << 24, 1 << 26):
        values = rng.integers(-1000, 1000, rows, dtype=np.int32)
        path = os.path.join(folder, f"t{rows}.sbcl")
        columns.write(path, {"x": values})
        ref = columns.ColumnRef(path, "x")
        for name, flow in (("nhẹ", light), ("nặng", heavy)):
            with put(values) as card:
                expected = flow.reduce(card)
            line = []
            for chunk in CHUNKS:
                if chunk > rows * 2:
                    continue
                ms = median(lambda: streaming.reduce(flow, ref, rows=chunk, backend="gpu", direct=True), expected)
                line.append((ms, chunk))
            auto = median(lambda: streaming.reduce(flow, ref, rows="auto", backend="gpu", direct=True), expected)
            default = median(lambda: streaming.reduce(flow, ref, backend="gpu", direct=True), expected)
            best = min(line)
            print(f"  mặc định (4M) {default:.1f} ms | auto {auto:.1f} ms | auto nhanh hơn {default / auto:.2f} lần")
            print(f"{rows:>9} dòng, {name}: " + " ".join(f"{c >> 10}K:{ms:.1f}" for ms, c in sorted(line, key=lambda p: p[1]))
                  + f" | tốt nhất {best[1] >> 10}K")
        del values
