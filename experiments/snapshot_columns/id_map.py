"""Đo các cách dựng bảng id -> (đoạn, vị trí) cho 1 triệu dòng (SynVec nạp ảnh chụp).

Chỉ đo, không sửa SynVec. Chạy: .venv-duel\\Scripts\\python experiments\\snapshot_columns\\id_map.py
"""
import statistics
import time
from itertools import repeat

import numpy as np

N = 1_013_692
rng = np.random.default_rng(2026)
ids = rng.permutation(np.arange(1, N + 1, dtype=np.int64) * 7)
live = np.arange(N)


def med(fn, runs=5):
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        r = fn()
        t.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(t), r


def today():  # đúng như collection.py dòng ~1333
    w = {}
    w.update(zip(ids[live].tolist(), ((0, int(p)) for p in live)))
    return w


def no_int_call():  # bỏ int(p) trên mỗi dòng
    w = {}
    w.update(zip(ids.tolist(), zip(repeat(0), range(N))))
    return w


def pack():  # mỗi giá trị một số nguyên (đoạn << 32 | vị trí): ít đối tượng hơn
    return dict(zip(ids.tolist(), range(N)))


def sorted_index():  # không dùng dict: mảng id đã sắp + tra bằng searchsorted
    order = np.argsort(ids, kind="stable")
    return ids[order], order


for name, fn in [("hiện tại", today), ("bỏ int()", no_int_call),
                 ("giá trị là một số nguyên", pack), ("mảng sắp xếp", sorted_index)]:
    ms, r = med(fn)
    print(f"{name:28s} {ms:8.1f} ms")

a, b = today(), no_int_call()
assert a == b
s_ids, order = sorted_index()
probe = ids[rng.integers(0, N, 100_000)]
t0 = time.perf_counter()
pos = order[np.searchsorted(s_ids, probe)]
t1 = time.perf_counter()
keys = probe.tolist()
t2 = time.perf_counter()
for k in keys:
    b[k]
t3 = time.perf_counter()
assert (ids[pos] == probe).all()
print(f"tra 100k id: searchsorted {1e3*(t1-t0):.1f} ms | dict {1e3*(t3-t2):.1f} ms (chưa kể tolist {1e3*(t2-t1):.1f})")
