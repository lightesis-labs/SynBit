"""Cách truyền thống trên CPU: thư viện FAISS (quét 8 bit, quét 1 bit, chỉ mục HNSW 8 bit).

    .venv/Scripts/python experiments/quant_1m/cpu.py cohere|glove

FAISS cài riêng vào experiments/quant_1m/pylib (pip install --target ... faiss-cpu).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "pylib"))
import faiss                                     # noqa: E402

K, CHUNK = 10, 100_000


def main(name):
    data = HERE / "data" / name
    base = np.load(data / "base.npy", mmap_mode="r")
    q = np.load(data / "queries.npy")
    ref = np.load(data / "ref.npz")
    gt, mean = ref["gt"][:, :K], ref["mean"]
    n, dim = base.shape
    sample = np.array(base[::10])
    result = {"faiss": faiss.__version__, "threads": faiss.omp_get_max_threads(), "runs": []}

    def chunks():
        for lo in range(0, n, CHUNK):
            yield np.ascontiguousarray(base[lo:lo + CHUNK])

    def pack(x):
        return np.packbits(x - mean[:dim] > 0, axis=1)

    def recall(ids):
        return round(float(np.mean([len(np.intersect1d(a[:K], b)) / K for a, b in zip(ids, gt)])), 4)

    def rerank(ids):
        out = []
        for qv, row in zip(q, ids):
            row = np.sort(row[row >= 0])
            out.append(row[np.argsort(-(base[row] @ qv), kind="stable")[:K]])
        return out

    def measure(label, search, fetch, prep=lambda x: x, extra=None):
        """fetch = số ứng viên; > K thì chấm lại bằng float32 gốc."""
        def one(batch):
            found = search(prep(batch), fetch)[1]
            if fetch == K:
                return found
            out = []
            for qv, row in zip(batch, found):
                row = np.sort(row[row >= 0])
                out.append(row[np.argsort(-(base[row] @ qv), kind="stable")[:K]])
            return out

        row = {"method": label, "candidates": fetch, **(extra or {})}
        for nq, reps in ((1, 30), (16, 10)):
            times = []
            for i in range(reps + 2):
                batch = q[i * nq:(i + 1) * nq]
                a = time.perf_counter()
                one(batch)
                times.append((time.perf_counter() - a) * 1000)
            row[f"batch{nq}_ms"] = round(float(np.median(times[2:])), 3)
        ids = prep(q[:200])
        found = search(ids, fetch)[1]
        row["recall10"] = recall(rerank(found) if fetch > K else found)
        result["runs"].append(row)
        print(json.dumps(row), flush=True)
        (HERE / f"cpu_{name}.json").write_text(json.dumps(result, indent=1), "utf8")   # ghi dần, bị ngắt vẫn còn số

    start = time.perf_counter()
    index = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    index.train(sample)
    for x in chunks():
        index.add(x)
    built = {"build_s": round(time.perf_counter() - start, 1)}
    for fetch in (K, 100):
        measure("flat_sq8", index.search, fetch, extra=built)
    del index

    binary = faiss.IndexBinaryFlat((dim + 7) // 8 * 8)
    for x in chunks():
        binary.add(pack(x))
    for fetch in (K, 100, 500, 1000):
        measure("flat_binary", binary.search, fetch, prep=pack)
    del binary

    start = time.perf_counter()
    hnsw = faiss.IndexHNSWSQ(dim, faiss.ScalarQuantizer.QT_8bit, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 100
    hnsw.train(sample)
    for i, x in enumerate(chunks()):
        hnsw.add(x)
        print("hnsw", (i + 1) * CHUNK, round(time.perf_counter() - start), "s", flush=True)
    path = data / "hnsw.faiss"
    faiss.write_index(hnsw, str(path))
    built = {"build_s": round(time.perf_counter() - start, 1), "index_MB": round(path.stat().st_size / 1e6)}
    path.unlink()
    for ef in (32, 64, 128, 256, 512):
        hnsw.hnsw.efSearch = ef
        for fetch in (K, 100):
            if fetch <= ef or fetch == K:
                measure("hnsw_sq8", hnsw.search, fetch, extra={**built, "efSearch": ef})

    (HERE / f"cpu_{name}.json").write_text(json.dumps(result, indent=1), "utf8")


if __name__ == "__main__":
    main(sys.argv[1])
