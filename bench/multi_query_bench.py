"""Do thu: cham diem Q truy van trong MOT luot doc du lieu (moi luong 1 vector, Q bo cong don).

Chay: .venv\\Scripts\\python -m bench.multi_query_bench
Bo cuc cot; diem cua truy van j nam o out[j*n + t]. Phai trung tung bit voi NumPy
(cung thu tu cong, khong FMA). So voi Q lan chay 1 truy van.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from bench.fused_rank_bench import median_ms  # noqa: E402
from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402


def source(nq):
    lines = ["def rank(t: index, v: f32s, q: f32s, o: f32s, dim: i32, n: i32) -> None:"]
    lines += [f"    s{j} = 0.0" for j in range(nq)]
    lines += ["    i = 0", "    while i < dim:", "        x = v[i * n + t]"]
    lines += [f"        s{j} += x * q[{j} * dim + i]" for j in range(nq)]
    lines += ["        i += 1"]
    lines += [f"    o[{j} * n + t] = s{j}" for j in range(nq)]
    return "\n".join(lines) + "\n"


def case(gpu, n, dim, qs):
    rng = np.random.default_rng(5)
    colmat = np.ascontiguousarray(rng.standard_normal((n, dim), dtype=np.float32).T)
    queries = rng.standard_normal((max(qs), dim), dtype=np.float32)
    d_v = gpu.alloc(colmat.nbytes).upload(colmat.view(np.uint32))
    rows = []
    single = None
    for nq in qs:
        q = np.ascontiguousarray(queries[:nq])
        want = np.zeros((nq, n), np.float32)
        for j in range(nq):
            for i in range(dim):
                want[j] += colmat[i] * q[j, i]
        d_q = gpu.alloc(q.nbytes).upload(q.view(np.uint32))
        out = gpu.alloc(4 * nq * n).zero()
        dummy = gpu.alloc(4 * n).zero()
        runner = Runner(gpu, rust_core.compile_source(source(nq)))

        def go():
            runner.reset_status()
            runner.launch(n, dummy, [dim, n], [(d_v, colmat.size), (d_q, q.size), (out, nq * n)])
            runner.check()
        go()
        if not np.array_equal(out.download(nq * n).reshape(nq, n), want.view(np.uint32)):
            raise SystemExit(f"Q={nq}: khac NumPy")
        ms = median_ms(go)
        single = single or ms
        rows.append({"n": n, "dim": dim, "queries": nq, "ms": ms, "ms_per_query": ms / nq,
                     "gain_vs_repeat": single * nq / ms})
        print(json.dumps(rows[-1]), flush=True)
        d_q.free()
        out.free()
        dummy.free()
    d_v.free()
    return rows


def main():
    gpu = Gpu()
    rows = case(gpu, 500_000, 768, (1, 2, 4, 8, 16))
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    with open(os.path.join(ROOT, "results", "multi_query.json"), "w", encoding="utf-8") as f:
        json.dump({"gpu": smi, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
