"""Đo thử: đưa một bảng 3 cột lên bộ nhớ card từ nhiều định dạng tệp.

Tính từ lúc mở tệp tới lúc cả 3 cột nằm trên card; so từng cột với dữ liệu gốc.
Tệp nằm sẵn trong bộ đệm của hệ điều hành (đã đọc một lần trước khi đo).
Chạy: .venv-duel\\Scripts\\python experiments\\loop_to_matrix\\format_load.py
"""
import csv
import json
import os
import sys
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.feather as feather
import pyarrow.json as pajson
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from synbit.cuda import Gpu
from synbit.fileio import FileReader

SEED = 2026
ROWS = (1 << 16, 1 << 20)
REPEATS = 5
COLUMNS = (("a", np.int32), ("b", np.uint32), ("c", np.float32))


def make(rows):
    rng = np.random.default_rng(SEED)
    return {"a": rng.integers(-2**31, 2**31, rows, dtype=np.int32),
            "b": rng.integers(0, 2**32, rows, dtype=np.uint32),
            "c": rng.random(rows, dtype=np.float32)}


def write(folder, data):
    rows = len(data["a"])
    names = [n for n, _ in COLUMNS]
    paths = {}
    paths["json_rows"] = os.path.join(folder, "rows.json")
    with open(paths["json_rows"], "w") as f:
        json.dump([{n: data[n][i].item() for n in names} for i in range(rows)], f)
    paths["json_columns"] = os.path.join(folder, "columns.json")
    with open(paths["json_columns"], "w") as f:
        json.dump({n: data[n].tolist() for n in names}, f)
    paths["csv"] = os.path.join(folder, "table.csv")
    with open(paths["csv"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        w.writerows(zip(*(data[n].tolist() for n in names)))
    paths["columns_raw"] = os.path.join(folder, "columns.bin")  # three columns back to back
    with open(paths["columns_raw"], "wb") as f:
        for n in names:
            f.write(data[n].tobytes())
    table = pa.table({n: data[n] for n in names})
    paths["arrow_json_lines"] = os.path.join(folder, "rows.jsonl")
    with open(paths["arrow_json_lines"], "w") as f:
        for i in range(rows):
            f.write(json.dumps({n: data[n][i].item() for n in names}) + "\n")
    paths["arrow_csv"] = paths["csv"]
    paths["arrow_ipc"] = os.path.join(folder, "table.arrow")
    feather.write_feather(table, paths["arrow_ipc"], compression="uncompressed")
    paths["parquet"] = os.path.join(folder, "table.parquet")
    pq.write_table(table, paths["parquet"], compression="none")
    paths["parquet_zstd"] = os.path.join(folder, "table_zstd.parquet")
    pq.write_table(table, paths["parquet_zstd"], compression="zstd")
    return paths


def from_table(gpu, table, rows):
    host = {n: table[n].to_numpy().astype(t) for n, t in COLUMNS}
    return upload(gpu, None, host)


def load_arrow_json_lines(gpu, path, rows):
    return from_table(gpu, pajson.read_json(path), rows)


def load_arrow_csv(gpu, path, rows):
    return from_table(gpu, pacsv.read_csv(path), rows)


def load_arrow_ipc(gpu, path, rows):
    with pa.memory_map(path) as source:
        return from_table(gpu, pa.ipc.open_file(source).read_all(), rows)


def load_parquet(gpu, path, rows):
    return from_table(gpu, pq.read_table(path), rows)


def upload(gpu, data, host):
    return [gpu.alloc(host[n].nbytes).upload(np.ascontiguousarray(host[n]).view(np.uint32)) for n, _ in COLUMNS]


def load_json_rows(gpu, path, rows):
    with open(path) as f:
        items = json.load(f)
    host = {n: np.array([r[n] for r in items], t) for n, t in COLUMNS}
    return upload(gpu, None, host)


def load_json_columns(gpu, path, rows):
    with open(path) as f:
        items = json.load(f)
    return upload(gpu, None, {n: np.array(items[n], t) for n, t in COLUMNS})


def load_csv(gpu, path, rows):
    table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)  # exact for i32/u32
    host = {n: table[:, i].astype(t) for i, (n, t) in enumerate(COLUMNS)}
    return upload(gpu, None, host)


def load_numpy_raw(gpu, path, rows):
    raw = np.fromfile(path, np.uint32)
    return [gpu.alloc(4 * rows).upload(raw[i * rows:(i + 1) * rows]) for i in range(3)]


def make_reader_load(reader):
    def load(gpu, path, rows):
        whole, _ = reader.load(path)  # one transfer of the whole file; columns are views at fixed offsets
        return whole
    return load


def timed(fn):
    fn()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), out


def main():
    gpu = Gpu(0)
    reader = FileReader(gpu, direct=False)
    loaders = {"json_rows": load_json_rows, "json_columns": load_json_columns, "csv": load_csv,
               "columns_raw": load_numpy_raw,
               "arrow_json_lines": load_arrow_json_lines, "arrow_csv": load_arrow_csv,
               "arrow_ipc": load_arrow_ipc, "parquet": load_parquet, "parquet_zstd": load_parquet}
    with tempfile.TemporaryDirectory() as folder:
        for rows in ROWS:
            data = make(rows)
            paths = write(folder, data)
            print(f"{rows} dòng, 3 cột (12 byte/dòng = {rows * 12 / 1e6:.1f} MB nhị phân)")
            base = None
            for name, loader in loaders.items():
                ms, out = timed(lambda: loader(gpu, paths[name], rows))
                for i, (n, t) in enumerate(COLUMNS):
                    got = out[i].download(rows).view(t)
                    assert np.array_equal(got.view(np.uint32), data[n].view(np.uint32)), (name, n)
                size = os.path.getsize(paths[name]) / 1e6
                print(f"  {name:13} {size:8.1f} MB  {ms:9.2f} ms")
            ms, whole = timed(lambda: reader.load(paths["columns_raw"])[0])
            got = whole.download(3 * rows)
            for i, (n, _) in enumerate(COLUMNS):
                assert np.array_equal(got[i * rows:(i + 1) * rows], data[n].view(np.uint32)), n
            print(f"  {'raw_reader':13} {3 * rows * 4 / 1e6:8.1f} MB  {ms:9.2f} ms  (FileReader, 1 lần chép cả tệp)")
    reader.close()


main()
