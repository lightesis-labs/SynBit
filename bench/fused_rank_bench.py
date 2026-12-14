"""Do thu: xep hang embedding gop (do giong + do moi + quyen xem) trong MOT luot tren Synbit.

Chay: .venv\\Scripts\\python -m bench.fused_rank_bench
Diem = dot(v, q) + wf / (1 + (now - ts) * decay); vector thuoc nhom khong duoc xem -> -1e30.
Bo cuc cot (xem results/vec_score.md). Hai cach cua cung phep tinh:
  skip : kiem quyen truoc, nhom bi cam thi KHONG doc vector
  full : van tinh het roi moi che (giong cach chay tung buoc)
Du lieu hai kieu: nhom xep lien nhau (da sap theo nhom) va xen ke ngau nhien.
So voi NumPy (BLAS) tinh het roi che, va NumPy loc truoc roi nhan.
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

BLOCKED = np.float32(-1e30)
SKIP = '''def rank(t: index, v: f32s, q: f32s, ts: f32s, grp: i32s, ok: i32s, dim: i32, n: i32, now: f32, decay: f32, wf: f32) -> f32:
    if ok[grp[t]] == 0:
        return -1e30
    s = 0.0
    i = 0
    while i < dim:
        s += v[i * n + t] * q[i]
        i += 1
    return s + wf / (1.0 + (now - ts[t]) * decay)
'''
FULL = SKIP.replace("    if ok[grp[t]] == 0:\n        return -1e30\n", "").replace(
    "    return s + wf", "    if ok[grp[t]] == 0:\n        return -1e30\n    return s + wf")


GROUP = 64
GROUP_MAX = f'''def gmax(g: index, sc: f32s, n: i32) -> f32:
    m = -3.0e38
    i = g * {GROUP}
    end = i + {GROUP}
    if end > n:
        end = n
    while i < end:
        if sc[i] > m:
            m = sc[i]
        i += 1
    return m
'''
GATHER = f'''def gather(j: index, sc: f32s, gid: i32s, n: i32) -> f32:
    i = gid[j // {GROUP}] * {GROUP} + j % {GROUP}
    if i >= n:
        return -3.0e38
    return sc[i]
'''


class GpuTopK:
    """Chon k diem lon nhat chinh xac, chi chep ve phan nho.

    Moi nhom GROUP diem co mot max. Ngưỡng T = max thu k trong cac max nhom;
    k nhom khac nhau deu co diem >= T nen diem thu k toan cuc >= T, do do chi
    nhom co max >= T moi co the chua ung vien (hoa thi lay het).
    """

    def __init__(self, gpu, n, cap=256):
        self.gpu, self.n, self.cap = gpu, n, cap
        self.groups = -(-n // GROUP)
        self.gmax = Runner(gpu, rust_core.compile_source(GROUP_MAX))
        self.gather = Runner(gpu, rust_core.compile_source(GATHER))
        self.d_gmax = gpu.alloc(4 * self.groups).zero()
        self.d_gid = gpu.alloc(4 * cap).zero()
        self.d_cand = gpu.alloc(4 * cap * GROUP).zero()

    def __call__(self, d_scores, k):
        n = self.n
        self.gmax.reset_status()
        self.gmax.launch(self.groups, self.d_gmax, [n], [(d_scores, n)])
        self.gmax.check()
        gm = self.d_gmax.download(self.groups).view(np.float32)
        if k > self.groups:
            raise ValueError("k lon hon so nhom")
        thr = np.partition(gm, self.groups - k)[self.groups - k]
        gids = np.flatnonzero(gm >= thr).astype(np.int32)
        if len(gids) > self.cap:  # nhieu diem hoa: lay het, van chinh xac
            sc = d_scores.download(n).view(np.float32)
            idx = np.lexsort((np.arange(n), -sc))[:k]
            return idx, sc[idx]
        self.d_gid.upload(np.resize(gids, self.cap).view(np.uint32))
        m = len(gids) * GROUP
        self.gather.reset_status()
        self.gather.launch(m, self.d_cand, [n], [(d_scores, n), (self.d_gid, self.cap)])
        self.gather.check()
        cand = self.d_cand.download(m).view(np.float32)
        index = (gids[:, None].astype(np.int64) * GROUP + np.arange(GROUP)).ravel()
        keep = index < n
        cand, index = cand[keep], index[keep]
        order = np.lexsort((index, -cand))[:k]
        return index[order], cand[order]


def median_ms(fn, repeats=7):
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def numpy_reference(colmat, q, ts, grp, ok, now, decay, wf):
    s = np.zeros(colmat.shape[1], np.float32)
    for i in range(colmat.shape[0]):
        s += colmat[i] * q[i]
    fresh = np.float32(wf) / (np.float32(1) + (np.float32(now) - ts) * np.float32(decay))
    return np.where(ok[grp] == 0, BLOCKED, s + fresh).astype(np.float32)


def case(gpu, n, dim, groups, visible, clustered):
    rng = np.random.default_rng(11)
    mat = rng.standard_normal((n, dim), dtype=np.float32)
    q = rng.standard_normal(dim, dtype=np.float32)
    ts = rng.uniform(0, 1000, n).astype(np.float32)
    grp = np.sort(rng.integers(0, groups, n)).astype(np.int32) if clustered \
        else rng.integers(0, groups, n).astype(np.int32)
    ok = np.zeros(groups, np.int32)
    ok[rng.permutation(groups)[:max(1, round(groups * visible))]] = 1
    now, decay, wf = np.float32(1000), np.float32(0.01), np.float32(0.5)
    colmat = np.ascontiguousarray(mat.T)
    want = numpy_reference(colmat, q, ts, grp, ok, now, decay, wf)
    row = {"n": n, "dim": dim, "visible": float(ok[grp].mean()), "clustered": clustered}

    def upload(a):
        buf = gpu.alloc(a.nbytes).upload(a.view(np.uint32))
        return buf, a.size
    bufs = [upload(a) for a in (colmat, q, ts, grp, ok)]
    out = gpu.alloc(4 * n).zero()
    scalars = [dim, n, float(now), float(decay), float(wf)]
    for name, src in (("skip", SKIP), ("full", FULL)):
        runner = Runner(gpu, rust_core.compile_source(src))

        def go():
            runner.reset_status()
            runner.launch(n, out, scalars, bufs)
            runner.check()
        go()
        if not np.array_equal(out.download(n), want.view(np.uint32)):
            raise SystemExit(f"{name}: khac NumPy")
        row[name + "_ms"] = median_ms(go)
    topk = GpuTopK(gpu, n)
    ids, vals = topk(out, 10)
    ref = np.lexsort((np.arange(n), -want))[:10]
    if not (np.array_equal(ids, ref) and np.array_equal(vals, want[ref])):
        raise SystemExit("top-k GPU khac sap xep day du")
    row["topk_gpu_ms"] = median_ms(lambda: topk(out, 10))
    row["topk_cpu_ms"] = median_ms(lambda: np.argpartition(-out.download(n).view(np.float32), 10)[:10])
    for b, _ in bufs:
        b.free()
    out.free()

    def np_blas():
        s = mat @ q
        fresh = wf / (1 + (now - ts) * decay)
        return np.where(ok[grp] == 0, BLOCKED, s + fresh)
    row["numpy_full_ms"] = median_ms(np_blas, 3)

    def np_prefilter():
        idx = np.flatnonzero(ok[grp])
        return idx, mat[idx] @ q + wf / (1 + (now - ts[idx]) * decay)
    row["numpy_prefilter_ms"] = median_ms(np_prefilter, 3)
    top_gpu = np.argsort(-want, kind="stable")[:10]
    idx, sc = np_prefilter()
    row["top10_overlap_numpy_blas"] = len(set(top_gpu) & set(idx[np.argsort(-sc)[:10]]))
    return row


def main():
    gpu = Gpu()
    rows = []
    for visible in (1.0, 0.1, 0.01):
        for clustered in (True, False):
            r = case(gpu, 500_000, 768, 1000, visible, clustered)
            rows.append(r)
            print(json.dumps(r), flush=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    with open(os.path.join(ROOT, "results", "fused_rank.json"), "w", encoding="utf-8") as f:
        json.dump({"gpu": smi, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
