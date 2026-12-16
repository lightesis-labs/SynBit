"""Buffer.upload of an ordinary array, with and without pinning it in place (SYNBIT_PIN_UPLOAD_MB).
Run twice in alternation: python experiments/ram_to_card/upload_default.py"""
import os
import statistics
import subprocess
import sys
import time

CHILD = r'''
import statistics, sys, time
import numpy as np
sys.path.insert(0, ".")
from synbit.cuda import Gpu
g = Gpu()
out = []
for mb in (4, 16, 64, 256, 1024):
    a = np.random.default_rng(1).integers(0, 2**32, mb << 18, dtype=np.uint32)
    b = g.alloc(a.nbytes)
    ts = []
    for _ in range(9):
        t = time.perf_counter(); b.upload(a); ts.append(time.perf_counter() - t)
    out.append(f"{mb}:{statistics.median(ts[1:])*1e3:.2f}")
    b.free()
print(" ".join(out))
'''
rows = {"on": [], "off": []}
for _ in range(3):
    for label, value in (("on", "16"), ("off", "0")):
        env = dict(os.environ, SYNBIT_PIN_UPLOAD_MB=value, PYTHONIOENCODING="utf-8")
        text = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True).stdout.split()
        rows[label].append({int(k): float(v) for k, v in (x.split(":") for x in text)})
print("MB     off (ms)   on (ms)   speedup   (median of 3 processes)")
for mb in (4, 16, 64, 256, 1024):
    off, on = (statistics.median(r[mb] for r in rows[k]) for k in ("off", "on"))
    print(f"{mb:5d} {off:10.2f} {on:9.2f} {off / on:8.2f}x   {mb / off * 1e3 / 1024:5.1f} -> {mb / on * 1e3 / 1024:5.1f} GB/s")
