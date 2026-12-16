import sys, time, statistics, tempfile, os
import numpy as np
sys.path.insert(0, "H:/SynBit")
from synbit import columns, streaming
from synbit.blocks import Flow
light = Flow("i32").map("x + 1"); heavy = Flow("i32").filter("x % 7 != 0").map("x * x + 3 * x")
def med(f, n=7):
    f(); t=[]
    for _ in range(n):
        s=time.perf_counter(); r=f(); t.append(time.perf_counter()-s)
    return statistics.median(t)*1000, r
with tempfile.TemporaryDirectory() as d:
    for rows in (1<<24, 1<<26):
        v = np.random.default_rng(1).integers(-1000, 1000, rows, dtype=np.int32)
        p = os.path.join(d, "c.sbcl"); columns.write(p, {"x": v}); ref = columns.ColumnRef(p, "x")
        for name, fl in (("nhẹ", light), ("nặng", heavy)):
            for be in ("vulkan", "gpu"):
                a, ra = med(lambda: streaming.reduce(fl, ref, rows="auto", backend=be))
                b, rb = med(lambda: streaming.reduce(fl, ref, backend=be))
                assert ra == rb
                print(f"{rows>>20}M dòng {name} {be}: auto {a:.0f} ms | mặc định 4M {b:.0f} ms | {b/a:.2f}x", flush=True)
