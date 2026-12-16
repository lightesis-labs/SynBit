"""Đo: giữ cột trên card để trả lời nhiều câu hỏi liên tiếp, so với đọc lại từ tệp mỗi lần.

Cùng bài (lọc x>0, bình phương, cộng). Hoà vốn = số câu hỏi để tải một lần rồi tính nhanh hơn đọc tệp mỗi lần.
Chạy: .venv-duel\\Scripts\\python bench\\columns_resident.py  (đặt PYTHONIOENCODING=utf-8)
"""
import os, statistics, sys, tempfile, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from synbit import columns, streaming
from synbit.blocks import Flow, put
from synbit.column_cache import ColumnCache

ROWS = (1 << 24, 1 << 26)
REPEATS = 7
CHUNK = 1 << 22


def timed(fn, expected=None):
    out = []
    for turn in range(REPEATS + 1):
        t = time.perf_counter()
        r = fn()
        ms = (time.perf_counter() - t) * 1000
        if expected is not None:
            assert r == expected, (r, expected)
        if turn:
            out.append(ms)
    return statistics.median(out)


def main():
    rng = np.random.default_rng(2026)
    flow = Flow("i32").filter("x > 0").map("x * x")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for rows in ROWS:
            values = rng.integers(-1000, 1000, rows, dtype=np.int32)
            expected = flow.reduce(values, backend="cpu") if False else None
            path = os.path.join(folder, f"t{rows}.sbcl")
            columns.write(path, {"x": values})
            ref = columns.ColumnRef(path, "x")
            with put(values) as res:
                expected = flow.reduce(res)
            del values
            file_ms = timed(lambda: streaming.reduce(flow, ref, rows=CHUNK, backend="gpu", direct=True), expected)
            def load():
                data = streaming._open(ref)
                return put(np.ascontiguousarray(data))
            load_ms = timed(lambda: load().free() or expected, expected)
            res = load()
            held_ms = timed(lambda: flow.reduce(res), expected)
            res.free()
            cache = ColumnCache(rows * 4, "gpu")
            first = time.perf_counter()
            streaming.reduce(flow, ref, rows=CHUNK, backend="gpu", cache=cache)
            first_ms = (time.perf_counter() - first) * 1000
            cached_ms = timed(lambda: streaming.reduce(flow, ref, rows=CHUNK, backend="gpu", cache=cache), expected)
            print(f"  bộ đệm tự động: câu đầu {first_ms:.1f} ms, các câu sau {cached_ms:.1f} ms "
                  f"(trúng {cache.hits}, hụt {cache.misses})")
            cache.clear()
            print(f"{rows} dòng: đọc tệp mỗi lần {file_ms:.1f} ms | tải lên card một lần {load_ms:.1f} ms | "
                  f"mỗi câu khi đã nằm sẵn {held_ms:.1f} ms | hoà vốn sau "
                  f"{load_ms / max(file_ms - held_ms, 1e-9):.1f} câu")


main()
