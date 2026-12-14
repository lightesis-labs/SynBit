"""Do thu: duong chay embedding gop (nhieu truy van + loc quyen + do moi + top-K) tren card.

Chay: .venv\\Scripts\\python -m bench.embedding_bench
Thoi gian tinh ca: tinh diem, max theo nhom, chep ung vien ve, chon top-K. So voi NumPy
(BLAS) tinh het + che + chon top-K tren CPU. Kiem ket qua trung voi NumPy tung bit.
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
from synbit.cuda import Gpu  # noqa: E402
from synbit.embedding import BLOCKED, EmbeddingIndex, top_k_reference  # noqa: E402

N, DIM, GROUPS, K = 500_000, 768, 1000, 10
NOW, DECAY, WEIGHT = np.float32(1000), np.float32(0.01), np.float32(0.5)


def numpy_search(mat, queries, ts, grp, ok):
    fresh = WEIGHT / (1 + (NOW - ts) * DECAY)
    s = np.where(ok[grp] == 0, BLOCKED, queries @ mat.T + fresh)
    out = []
    for row in s:
        top = np.argpartition(-row, K)[:K]
        top = top[np.lexsort((top, -row[top]))]
        out.append(top[row[top] != BLOCKED])
    return out


def main():
    gpu = Gpu()
    rng = np.random.default_rng(11)
    mat = rng.standard_normal((N, DIM), dtype=np.float32)
    ts = rng.uniform(0, 1000, N).astype(np.float32)
    queries = rng.standard_normal((16, DIM), dtype=np.float32)
    rows = []
    for clustered in (True, False):
        grp = rng.integers(0, GROUPS, N).astype(np.int32)
        if clustered:
            grp.sort()
        index = EmbeddingIndex(gpu, mat, ts, grp, group_count=GROUPS)
        for visible in (1.0, 0.1, 0.01):
            ok = np.zeros(GROUPS, np.int32)
            ok[rng.permutation(GROUPS)[:max(1, round(GROUPS * visible))]] = 1
            for nq in (1, 8, 16):
                q = queries[:nq]
                found = index.search(q, ok, NOW, DECAY, WEIGHT, K)
                scores = index.scores(q, ok, NOW, DECAY, WEIGHT)
                for j, (ids, vals) in enumerate(found):          # chinh xac theo diem tren card
                    want_ids, want_vals = top_k_reference(scores[j], K)
                    if not (np.array_equal(ids, want_ids) and np.array_equal(vals, want_vals)):
                        raise SystemExit("top-K khac sap xep day du")
                row = {"clustered": clustered, "visible": float(ok[grp].mean()), "queries": nq,
                       "gpu_ms": median_ms(lambda: index.search(q, ok, NOW, DECAY, WEIGHT, K)),
                       "numpy_ms": median_ms(lambda: numpy_search(mat, q, ts, grp, ok), 3)}
                row["gpu_ms_per_query"] = row["gpu_ms"] / nq
                same = sum(len(set(a.tolist()) & set(b[0].tolist())) for a, b in
                           zip(numpy_search(mat, q, ts, grp, ok), found))
                row["top10_overlap_numpy"] = same / (nq * K) if row["visible"] else None
                rows.append(row)
                print(json.dumps(row), flush=True)
        index.close()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    with open(os.path.join(ROOT, "results", "embedding_pipeline.json"), "w", encoding="utf-8") as f:
        json.dump({"gpu": smi, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
