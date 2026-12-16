"""Vulkan: ahead=0 so với ahead=2, khúc 4M/16M, cột 16M và 64M dòng từ tệp; 7 lần xen kẽ. Xem results/chunk_sweep.md."""
import sys, time, statistics, tempfile, os
import numpy as np
sys.path.insert(0, "H:/SynBit")
from synbit import columns, streaming
from synbit.blocks import Flow
flows = {"nhẹ": Flow("i32").map("x + 1"), "nặng": Flow("i32").filter("x % 7 != 0").map("x * x + 3 * x")}
d = tempfile.mkdtemp(); res = {}
for rows in (1 << 24, 1 << 26):
    v = np.random.default_rng(1).integers(-1000, 1000, rows, dtype=np.int32)
    p = os.path.join(d, f"c{rows}.sbcl"); columns.write(p, {"x": v}); ref = columns.ColumnRef(p, "x")
    for rep in range(7):
        for name, fl in flows.items():
            for ch in (1 << 22, 1 << 24):
                for ahead in (0, 2):
                    t = time.perf_counter(); streaming.reduce(fl, ref, rows=ch, backend="vulkan", ahead=ahead)
                    res.setdefault((rows, name, ch, ahead), []).append(time.perf_counter() - t)
for (rows, name, ch, ahead), ts in res.items():
    print(f"{rows>>20}M dòng {name} khúc {ch>>20}M ahead={ahead}: {statistics.median(ts)*1e3:.0f} ms (min {min(ts)*1e3:.0f}, max {max(ts)*1e3:.0f})")

import gc, shutil
gc.collect(); shutil.rmtree(d, ignore_errors=True)   # tệp cột tạm (hàng trăm MB)
