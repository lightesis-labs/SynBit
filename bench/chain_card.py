"""Đo: nối hai bước (lọc+map rồi map+cộng) với kết quả giữ trên card, so với chép về máy giữa hai bước.
Chạy: .venv-duel\\Scripts\\python bench\\chain_card.py  (đặt PYTHONIOENCODING=utf-8)"""
import os, statistics, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synbit.blocks import Flow, put

REPEATS = 15
first = Flow("i32").filter("x > 0").map("x * 3 + 1")
second = Flow("i32").map("x * x")


def median(fn, expected):
    times = []
    for turn in range(REPEATS + 1):
        t = time.perf_counter()
        r = fn()
        ms = (time.perf_counter() - t) * 1000
        assert r == expected, (r, expected)
        if turn:
            times.append(ms)
    return statistics.median(times)


rng = np.random.default_rng(2026)
for rows in (1 << 16, 1 << 20, 1 << 24):
    values = rng.integers(-1000, 1000, rows, dtype=np.int32)
    expected = second.reduce(first.collect(values, "cpu"), "add", "cpu")
    with put(values) as card:
        on_card = median(lambda: second.reduce(first.collect(card), "add"), expected)
        via_host = median(lambda: second.reduce(np.asarray(first.collect(card)), "add"), expected)
    print(f"{rows:>9} dòng: giữ trên card {on_card:7.2f} ms | chép về máy giữa hai bước {via_host:7.2f} ms "
          f"| nhanh hơn {via_host / on_card:.2f} lần")
