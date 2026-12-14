"""Đổi dữ liệu tải về thành .npy (chuẩn hoá độ dài 1, đọc theo lô để tốn ít RAM).

    .venv/Scripts/python -I experiments/quant_1m/convert.py cohere experiments/quant_1m/data
    python -I experiments/quant_1m/convert.py glove experiments/quant_1m/data
"""

import sys
from pathlib import Path

N = 1_000_000


def unit(np, x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def cohere(data):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "pylib"))
    import numpy as np
    import pyarrow.parquet as pq

    src, out = data / "cohere", data / "cohere"

    def batches(name):
        for b in pq.ParquetFile(src / name).iter_batches(20_000, columns=["id", "emb"]):
            emb = b.column("emb")
            yield b.column("id").to_numpy(), emb.flatten().to_numpy(zero_copy_only=False).reshape(len(emb), -1)

    base = None
    seen = 0
    raw_norm = []
    for ids, x in batches("shuffle_train.parquet"):
        if base is None:
            base = np.lib.format.open_memmap(out / "base.npy", "w+", np.float32, (N, x.shape[1]))
        x = x.astype(np.float32)
        raw_norm.append(np.linalg.norm(x[:100], axis=1))
        base[ids] = unit(np, x)      # hàng = id, khớp với neighbors.parquet
        seen += len(ids)
    assert seen == N, seen
    base.flush()
    q = np.concatenate([x for _, x in batches("test.parquet")]).astype(np.float32)
    np.save(out / "queries.npy", unit(np, q))
    t = pq.read_table(src / "neighbors.parquet")
    print(t.column_names)
    nb = np.array(t.column("neighbors_id").to_pylist())
    np.save(out / "published_neighbors.npy", nb[np.argsort(t.column("id").to_numpy())])
    norms = np.concatenate(raw_norm)
    print("base", base.shape, "queries", q.shape, "raw norm min/median/max",
          norms.min(), np.median(norms), norms.max())


def glove(data):
    import h5py
    import numpy as np

    out = data / "glove"
    with h5py.File(out / "glove.hdf5", "r") as f:
        train = f["train"][:]
        pick = np.sort(np.random.default_rng(1).choice(len(train), N, replace=False))
        np.save(out / "base.npy", unit(np, train[pick].astype(np.float32)))
        np.save(out / "queries.npy", unit(np, f["test"][:1000].astype(np.float32)))
        print("base", (N, train.shape[1]), "from", train.shape)


if __name__ == "__main__":
    {"cohere": cohere, "glove": glove}[sys.argv[1]](Path(sys.argv[2]).resolve())
