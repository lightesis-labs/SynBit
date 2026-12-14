"""Đo độ đúng (recall) của nén 8 bit và 1 bit bằng NumPy (đường chuẩn độc lập với card).

    .venv/Scripts/python experiments/quant_1m/recall.py cohere|glove

Điểm số nguyên nhân bằng BLAS float32 vẫn chính xác tuyệt đối (tổng < 2^24).
Hoà điểm: số thứ tự nhỏ đứng trước. Ghi recall_<tên>.json và data/<tên>/ref.npz
(ứng viên đúng thứ tự, để speed.py đối chiếu kết quả trên card từng id).
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHUNK = 100_000
KEEP = 1000          # số ứng viên giữ lại cho bước chấm lại
CANDIDATES = (10, 50, 100, 200, 500, 1000)


def codecs(base):
    """Tham số nén học từ mẫu 100k vector (không nhìn vào truy vấn)."""
    sample = np.array(base[::max(1, len(base) // 100_000)])
    mean = sample.mean(0).astype(np.float32)
    scale = float(np.quantile(np.abs(sample), 0.999))          # một thang chung
    dim_scale = np.quantile(np.abs(sample - mean), 0.999, axis=0).astype(np.float32).clip(1e-9)
    return mean, scale, dim_scale


def int8_global(x, scale):
    return np.clip(np.rint(x * (127.0 / scale)), -127, 127).astype(np.float32)


def top(score_chunk, n, nq, keep):
    """k lớn nhất mỗi hàng; score_chunk(lo, hi) -> [nq, hi-lo]. Trả (ids, điểm) đã xếp."""
    ids = np.zeros((nq, 0), np.int64)
    val = np.zeros((nq, 0), np.float32)
    for lo in range(0, n, CHUNK):
        s = score_chunk(lo, min(lo + CHUNK, n))
        k = min(keep, s.shape[1])
        new_ids, new_val = [], []
        for j in range(nq):
            thr = np.partition(s[j], s.shape[1] - k)[s.shape[1] - k]
            pick = np.flatnonzero(s[j] >= thr)          # gồm cả các phần tử hoà ở ngưỡng
            i = np.concatenate([ids[j], pick + lo])
            v = np.concatenate([val[j], s[j][pick]])
            order = np.lexsort((i, -v))[:keep]
            new_ids.append(i[order])
            new_val.append(v[order])
        ids, val = np.array(new_ids), np.array(new_val)
    return ids, val


def recall(found, truth):
    return float(np.mean([len(np.intersect1d(f, t)) / len(t) for f, t in zip(found, truth)]))


def rerank(cand, qs, vectors_of, c, k=10):
    """Chấm lại c ứng viên đầu bằng vectors_of(ids) rồi lấy k."""
    out = []
    for j, ids in enumerate(cand[:, :c]):
        ids = np.sort(ids)
        score = vectors_of(ids) @ qs[j]
        out.append(ids[np.lexsort((ids, -score))[:k]])
    return out


def main(name):
    data = HERE / "data" / name
    base = np.load(data / "base.npy", mmap_mode="r")
    q = np.load(data / "queries.npy")
    n, dim = base.shape
    nq = len(q)
    mean, scale, dim_scale = codecs(base)

    print("chính xác float32...", flush=True)
    gt, _ = top(lambda a, b: q @ base[a:b].T, n, nq, 100)
    result = {"n": n, "dim": dim, "queries": nq, "int8_scale": scale, "methods": {}}
    if (data / "published_neighbors.npy").exists():
        pub = np.load(data / "published_neighbors.npy")
        result["gt_vs_published_top10"] = recall(gt[:, :10], pub[:, :10])

    qi = int8_global(q, scale)
    qb = np.where(q - mean > 0, 1.0, -1.0).astype(np.float32)
    qr = np.where(q > 0, 1.0, -1.0).astype(np.float32)
    qd = q * (dim_scale / 127.0)                                 # truy vấn giữ float

    def per_dim(x):
        return np.clip(np.rint((x - mean) / dim_scale * 127.0), -127, 127).astype(np.float32)

    methods = {
        "int8": lambda a, b: qi @ int8_global(base[a:b], scale).T,
        "int8_per_dim": lambda a, b: qd @ per_dim(base[a:b]).T,
        "bit_sign": lambda a, b: qr @ np.where(base[a:b] > 0, 1.0, -1.0).astype(np.float32).T,
        "bit_mean": lambda a, b: qb @ np.where(base[a:b] - mean > 0, 1.0, -1.0).astype(np.float32).T,
    }
    ref = {"gt": gt, "mean": mean, "scale": np.float32(scale)}

    def exact_of(ids):
        return np.asarray(base[ids])

    def int8_of(ids):
        return int8_global(np.asarray(base[ids]), scale)

    for label, fn in methods.items():
        print(label, "...", flush=True)
        ids, val = top(fn, n, nq, KEEP)
        ref[label] = ids
        m = result["methods"][label] = {
            "recall10_raw": recall(ids[:, :10], gt[:, :10]),
            "recall100_raw": recall(ids[:, :100], gt[:, :100]),
            "recall10_rerank_float32": {},
        }
        for c in CANDIDATES:
            m["recall10_rerank_float32"][c] = recall(rerank(ids, q, exact_of, c), gt[:, :10])
        if label.startswith("bit"):
            m["recall10_rerank_int8"] = {
                c: recall(rerank(ids, qi, int8_of, c), gt[:, :10]) for c in CANDIDATES}
        print(json.dumps(m), flush=True)

    np.savez(data / "ref.npz", **ref)
    (HERE / f"recall_{name}.json").write_text(json.dumps(result, indent=1), "utf8")


if __name__ == "__main__":
    main(sys.argv[1])
