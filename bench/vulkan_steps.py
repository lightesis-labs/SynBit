"""Vulkan, cột 64M dòng từ tệp: thời gian từng lệnh gửi card (upload/run/flush...) theo cỡ khúc và đọc trước (ahead). Xem results/chunk_sweep.md."""
import sys, time, collections, tempfile, os
import numpy as np
sys.path.insert(0, "H:/SynBit")
from synbit import blocks, streaming, columns
from synbit.blocks import Flow
fl = Flow("i32").map("x + 1")
dev = blocks._open_card("vulkan", 0)
orig = dev.shared.call
stats = collections.defaultdict(float)
def timed(op, data=None, **a):
    t = time.perf_counter(); r = orig(op, data, **a); stats[op] += time.perf_counter() - t; return r
dev.shared.call = timed
v = np.random.default_rng(1).integers(-1000, 1000, 1 << 26, dtype=np.int32)
d = tempfile.mkdtemp(); p = os.path.join(d, "c.sbcl"); columns.write(p, {"x": v}); ref = columns.ColumnRef(p, "x")
for ch in (1 << 22, 1 << 24):
    for ahead in (0, 2):
        streaming.reduce(fl, ref, rows=ch, backend="vulkan", ahead=ahead)
        stats.clear(); t = time.perf_counter()
        for r in range(3): streaming.reduce(fl, ref, rows=ch, backend="vulkan", ahead=ahead)
        tot = (time.perf_counter() - t) / 3
        print(f"khúc {ch>>20}M ahead={ahead}: tổng {tot*1e3:.0f} ms |", " ".join(f"{k}={stats[k]/3*1e3:.0f}" for k in stats if stats[k] > 3e-3), flush=True)

import gc, shutil
gc.collect(); shutil.rmtree(d, ignore_errors=True)   # tệp cột tạm (hàng trăm MB)
