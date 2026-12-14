"""Do thu: lan truyen do mo (max-product) 3 buoc tren do thi thua, SynBit GPU vs NumPy.

Chay: .venv\\Scripts\\python bench\\graph_bench.py [--quick]
Ghi results/graph_fuzzy.json (bao cao tieng Viet: results/graph_fuzzy.md viet tay tu so lieu nay).

Phep tinh mot buoc (keo theo dich, CSR theo nut dich):
    y[t] = max(x[t], max_{e vao t} w[e] * x[src[e]])      # nua vong max-product cua logic mo
Moi luong GPU lo mot nut dich, khong can nguyen tu float. Bao ket qua bit-by-bit trung NumPy
(max va nhan f32 deu chinh xac nhu nhau), neu lech thi dung.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from synbit import rust_core  # noqa: E402
from synbit.agent import Session  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

REPEATS = 5
HOPS = 3
SEEDS = 10

HOP = '''def hop(t: index, rp: i32s, src: i32s, w: f32s, x: f32s) -> f32:
    best = x[t]
    e = rp[t]
    end = rp[t + 1]
    while e < end:
        v = w[e] * x[src[e]]
        if v > best:
            best = v
        e += 1
    return best
'''


CHUNK = 32
# Buoc 1: mot luong / manh canh. Trong so > 0 va x >= 0 nen 0.0 la phan tu trung hoa cua max.
CHUNK_MAX = '''def chunk_max(c: index, cs: i32s, ce: i32s, src: i32s, w: f32s, x: f32s) -> f32:
    best = 0.0
    e = cs[c]
    end = ce[c]
    while e < end:
        v = w[e] * x[src[e]]
        if v > best:
            best = v
        e += 1
    return best
'''
# Buoc 2: mot luong / nut, gop cac manh cua hang do.
ROW_MAX = '''def row_max(t: index, crp: i32s, part: f32s, x: f32s) -> f32:
    best = x[t]
    c = crp[t]
    end = crp[t + 1]
    while c < end:
        v = part[c]
        if v > best:
            best = v
        c += 1
    return best
'''


def make_graph(n, e, skew, seed=7):
    """CSR theo nut dich. skew=0: dich deu; skew>0: dich lech ve cac nut id nho (nut 'hub')."""
    rng = np.random.default_rng(seed)
    dst = rng.random(e)
    dst = (dst ** (1 + skew) * n).astype(np.int64) if skew else (dst * n).astype(np.int64)
    src = rng.integers(0, n, e, dtype=np.int32)
    order = np.argsort(dst, kind="stable")
    dst, src = dst[order], src[order]
    w = rng.uniform(0.1, 1.0, e).astype(np.float32)[order]
    rp = np.zeros(n + 1, np.int32)
    np.cumsum(np.bincount(dst, minlength=n), out=rp[1:])
    return rp, src, w


def numpy_hop_factory(rp, src, w):
    deg = np.diff(rp)
    nonempty = np.flatnonzero(deg > 0)
    starts = rp[:-1][nonempty]

    def hop(x):
        v = w * x[src]
        y = x.copy()
        y[nonempty] = np.maximum(x[nonempty], np.maximum.reduceat(v, starts))
        return y
    return hop


def median_ms(fn, repeats=REPEATS):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def run_case(label, n, e, skew, gpu, runner, program, session):
    rp, src, w = make_graph(n, e, skew)
    deg = np.diff(rp)
    x0 = np.zeros(n, np.float32)
    x0[np.random.default_rng(1).choice(n, SEEDS, replace=False)] = 1.0
    row = {"label": label, "nodes": n, "edges": e, "skew": skew, "max_in_degree": int(deg.max()),
           "mean_in_degree": float(deg.mean())}

    np_hop = numpy_hop_factory(rp, src, w)

    def numpy_run():
        x = x0
        for _ in range(HOPS):
            x = np_hop(x)
        return x
    want = numpy_run()
    row["reached"] = int(np.count_nonzero(want))
    row["numpy_ms"] = median_ms(numpy_run, 3)

    # ---- SynBit CUDA, du lieu nam san tren card ----
    t0 = time.perf_counter()
    d_rp = gpu.alloc(rp.nbytes).upload(rp.view(np.uint32))
    d_src = gpu.alloc(src.nbytes).upload(src.view(np.uint32))
    d_w = gpu.alloc(w.nbytes).upload(w.view(np.uint32))
    bufs_x = [gpu.alloc(4 * n).upload(x0.view(np.uint32)), gpu.alloc(4 * n)]
    outs = [gpu.alloc(4 * n).zero(), gpu.alloc(4 * n).zero()]
    gpu.sync()
    row["upload_ms"] = (time.perf_counter() - t0) * 1000
    row["graph_mb"] = (rp.nbytes + src.nbytes + w.nbytes) / 2 ** 20
    try:
        graph = [(d_rp, rp.size), (d_src, src.size), (d_w, w.size)]

        def one_hop(x_buf, out_buf):
            runner.reset_status()
            runner.launch(n, out_buf, [], graph + [(x_buf, n)])
            runner.check()

        def gpu_run():
            # x0 -> outs[0] -> outs[1] -> outs[0]  (ping-pong, khong chep ve CPU)
            one_hop(bufs_x[0], outs[0])
            one_hop(outs[0], outs[1])
            one_hop(outs[1], outs[0])
            return outs[0]
        got = gpu_run().download(n).view(np.float32)
        if not np.array_equal(got.view(np.uint32), want.view(np.uint32)):
            raise SystemExit(f"{label}: CUDA khac NumPy ({int(np.count_nonzero(got.view(np.uint32) != want.view(np.uint32)))} nut)")
        row["cuda_3hop_ms"] = median_ms(gpu_run)
        row["cuda_1hop_ms"] = median_ms(lambda: one_hop(bufs_x[0], outs[1]))
        # tra ket qua ve CPU (chi phi neu caller can mang day du)
        row["download_ms"] = median_ms(lambda: outs[0].download(n))

        # ---- Bien the can tai: cat moi hang thanh cac manh <= CHUNK canh, 2 kernel moi buoc ----
        nch = (deg + CHUNK - 1) // CHUNK
        crp = np.zeros(n + 1, np.int32)
        np.cumsum(nch, out=crp[1:])
        total = int(crp[-1])
        row_of = np.repeat(np.arange(n, dtype=np.int64), nch)
        cs = (rp[row_of] + (np.arange(total) - crp[row_of]) * CHUNK).astype(np.int32)
        ce = np.minimum(cs + CHUNK, rp[row_of + 1]).astype(np.int32)
        d_crp = gpu.alloc(crp.nbytes).upload(crp.view(np.uint32))
        d_cs = gpu.alloc(cs.nbytes).upload(cs.view(np.uint32))
        d_ce = gpu.alloc(ce.nbytes).upload(ce.view(np.uint32))
        part = gpu.alloc(4 * total).zero()
        try:
            r1 = Runner(gpu, rust_core.compile_source(CHUNK_MAX))
            r2 = Runner(gpu, rust_core.compile_source(ROW_MAX))
            row["chunks"] = total

            def balanced_hop(x_buf, out_buf):
                r1.reset_status()
                r1.launch(total, part, [], [(d_cs, total), (d_ce, total), (d_src, src.size), (d_w, w.size), (x_buf, n)])
                r2.reset_status()
                r2.launch(n, out_buf, [], [(d_crp, n + 1), (part, total), (x_buf, n)])
                r2.check()
                r1.check()

            def balanced_run():
                balanced_hop(bufs_x[0], outs[0])
                balanced_hop(outs[0], outs[1])
                balanced_hop(outs[1], outs[0])
            balanced_run()
            got = outs[0].download(n)
            if not np.array_equal(got, want.view(np.uint32)):
                raise SystemExit(f"{label}: bien the can tai khac NumPy")
            row["cuda_balanced_3hop_ms"] = median_ms(balanced_run)
        finally:
            for b in (d_crp, d_cs, d_ce, part):
                b.free()
    finally:
        for b in [d_rp, d_src, d_w] + bufs_x + outs:
            b.free()

    # ---- Qua API Session cua AI (moi buoc: handle, tai ket qua ve + bam sha256) ----
    h = {k: session.put(v, d)["h"] for k, v, d in
         (("rp", rp, "i32"), ("src", src, "i32"), ("w", w, "f32"), ("x0", x0, "f32"))}

    def session_run():
        x = h["x0"]
        for _ in range(HOPS):
            r = session.run(HOP, n, [h["rp"], h["src"], h["w"], x], backend="gpu", verify=False)
            if not r["ok"]:
                raise SystemExit(f"{label}: Session loi {r}")
            x = r["out"]
        return x
    out_handle = session_run()
    sess = session._array(out_handle)[0].view(np.float32)
    if not np.array_equal(sess.view(np.uint32), want.view(np.uint32)):
        raise SystemExit(f"{label}: Session khac NumPy")
    session._cache.clear()
    row["session_3hop_ms"] = median_ms(lambda: (session._cache.clear(), session_run()))
    return row


def environment():
    def query(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "unavailable"
    return {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
            "cpu": platform.processor(),
            "gpu": query("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"),
            "repeats": REPEATS, "hops": HOPS, "seeds": SEEDS}


def main():
    quick = "--quick" in sys.argv
    cases = ([("nho dieu", 100_000, 2_000_000, 0)] if quick else
             [("100K nut / 2M canh, deu", 100_000, 2_000_000, 0),
              ("1M nut / 20M canh, deu", 1_000_000, 20_000_000, 0),
              ("1M nut / 20M canh, lech (hub)", 1_000_000, 20_000_000, 3)])
    gpu = Gpu()
    program = rust_core.compile_source(HOP)
    runner = Runner(gpu, program)
    session = Session(resident_bytes=2 << 30)
    rows = []
    for label, n, e, skew in cases:
        row = run_case(label, n, e, skew, gpu, runner, program, session)
        rows.append(row)
        print(json.dumps(row), flush=True)
    data = {"env": environment(), "rows": rows}
    if not quick:
        with open(os.path.join(ROOT, "results", "graph_fuzzy.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
