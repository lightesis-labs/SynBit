"""Do thu: Synbit cham diem embedding (tich vo huong f32) dat bao nhieu % bang thong bo nho cua card?

Chay: .venv\\Scripts\\python bench\\vec_score_bench.py
Moi luong lo mot vector. Hai bo cuc bo nho:
  hang  : v[t*dim + i]  (moi vector lien tiep, luong canh nhau doc cach nhau dim*4 byte -> khong gop)
  cot   : v[i*n + t]    (luong canh nhau doc o canh nhau -> gop)
Thu tu cong f32 giong het vong lap tuan tu cua NumPy nen ket qua phai trung tung bit.
"""
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

ROW = '''def score(t: index, v: f32s, q: f32s, dim: i32) -> f32:
    s = 0.0
    i = 0
    base = t * dim
    while i < dim:
        s += v[base + i] * q[i]
        i += 1
    return s
'''
COL = '''def score(t: index, v: f32s, q: f32s, dim: i32, n: i32) -> f32:
    s = 0.0
    i = 0
    while i < dim:
        s += v[i * n + t] * q[i]
        i += 1
    return s
'''


def median_ms(fn, repeats=7):
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def case(gpu, n, dim):
    rng = np.random.default_rng(3)
    mat = rng.standard_normal((n, dim), dtype=np.float32)  # hang: [n, dim]
    q = rng.standard_normal(dim, dtype=np.float32)
    colmat = np.ascontiguousarray(mat.T)                    # cot: [dim, n]
    want = np.zeros(n, np.float32)
    for i in range(dim):
        want += colmat[i] * q[i]                            # cung thu tu cong, khong FMA
    nbytes = mat.nbytes
    row = {"n": n, "dim": dim, "mb": nbytes / 2 ** 20}
    d_q = gpu.alloc(q.nbytes).upload(q.view(np.uint32))
    out = gpu.alloc(4 * n).zero()
    for name, src, data, extra in (("row", ROW, mat, []), ("col", COL, colmat, [n])):
        d_v = gpu.alloc(data.nbytes).upload(data.view(np.uint32))
        try:
            runner = Runner(gpu, rust_core.compile_source(src))
            scalars = [dim] + extra

            def go():
                runner.reset_status()
                runner.launch(n, out, scalars, [(d_v, data.size), (d_q, dim)])
                runner.check()
            go()
            if not np.array_equal(out.download(n), want.view(np.uint32)):
                raise SystemExit(f"{name} n={n} dim={dim}: khac NumPy")
            ms = median_ms(go)
            row[name + "_ms"] = ms
            row[name + "_gbs"] = nbytes / (ms / 1000) / 1e9
        finally:
            d_v.free()
    d_q.free()
    out.free()
    return row


def main():
    gpu = Gpu()
    rows = []
    for n, dim in ((1_000_000, 128), (200_000, 768), (1_000_000, 64), (200_000, 1024)):
        r = case(gpu, n, dim)
        rows.append(r)
        print(json.dumps(r), flush=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(ROOT, "results", "vec_score.json"), "w", encoding="utf-8") as f:
        json.dump({"gpu": smi, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
