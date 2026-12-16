"""Tìm lỗi chập chờn: cộng theo khúc trên card từ tệp cột, lặp nhiều lần, so từng khúc với NumPy.

    .venv\\Scripts\\python experiments\\ram_to_card\\stream_flake.py [số vòng]
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from synbit import columns, streaming
from synbit.blocks import Flow

rng = np.random.default_rng(2026)
ints = rng.integers(-1000, 1000, 10_007).astype(np.int32)
floats = rng.normal(size=10_007).astype(np.float32)
flow = Flow("i32").filter("x > -500").map("x * 3")
want = int((ints[ints > -500] * 3).sum())
parts = [int((p[p > -500] * 3).sum()) for p in (ints[i:i + 1500] for i in range(0, ints.size, 1500))]

bad = {}
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "table.sbcl"
    columns.write(path, {"v": ints, "w": floats})
    column = columns.ColumnRef(path, "v")
    for turn in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300):
        whole = flow.reduce(ints, "add", "gpu")
        if whole != want:
            bad.setdefault("cả mảng", []).append((turn, whole))
        for name, source in (("tệp cột", column), ("mảng trong RAM", ints)):
            seen = []
            real = Flow.reduce  # Flow is frozen: wrap the class method
            Flow.reduce = lambda *a, **k: seen.append(real(*a, **k)) or seen[-1]
            try:
                total = streaming.reduce(flow, source, "add", rows=1500, backend="gpu", ahead=0)
            finally:
                Flow.reduce = real
            if total != want:
                wrong = [(i, got, right) for i, (got, right) in enumerate(zip(seen, parts)) if got != right]
                bad.setdefault(name, []).append((turn, total, wrong))
print("đúng là", want)
for name, rows in bad.items():
    print(name, "sai", len(rows), "lần; vài lần đầu:", rows[:3])
if not bad:
    print("không sai lần nào")
