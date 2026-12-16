"""Đo thử: nạp ảnh chụp của SynVec và synGraph so với tệp cột (synbit.columns, SBCL).

SynVec: dùng ẢNH CHỤP THẬT (1.013.692 vector 768 chiều, 795 MB) do bench_io tạo ra; mô phỏng đúng các bước của
`Collection._load_snapshot` (đọc cả tệp, CRC32 trên bản cắt, chép vào mảng, dựng từ điển id -> (đoạn, dòng)),
rồi so với việc ghi cùng nội dung ra tệp cột và nạp thẳng từ tệp.
synGraph: KHÔNG có kho thật đủ lớn trên đĩa, nên dựng bảng cạnh tổng hợp cùng dạng (`EdgeTable.state()`):
ids/sims [quan hệ, dòng, K], cut/alive kiểu bool, khoá và thuộc tính là JSON; so `np.savez` + `np.load` với tệp cột.

Chạy: .venv-duel\\Scripts\\python experiments\\snapshot_columns\\snapshot_vs_columns.py [snapshot.bin]
Kết quả và cách đọc: results/snapshot_columns.md
"""
import json
import os
import struct
import sys
import tempfile
import time
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from synbit import columns
from synbit.cuda import Gpu
from synbit.fileio import FileReader

SNAPSHOT = r"H:\SynVec-bench-io\bench\io1000000\snapshot.bin"
MAGIC = b"SYNVECS2"
REPEATS = 5


def median_ms(fn, repeats=REPEATS):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def timed(label, fn):
    start = time.perf_counter()
    out = fn()
    print(f"    {label:<46}{(time.perf_counter() - start) * 1000:10.1f} ms")
    return out


# ---------------------------------------------------------------- SynVec
def synvec_load_today(path):
    """Các bước của Collection._load_snapshot (synvec/collection.py), cho một đoạn; trả về các mảng đã nạp."""
    data = timed("đọc cả tệp (read_bytes)", lambda: open(path, "rb").read())
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError("sai dấu nhận dạng")
    crc = timed("CRC32 (bản cắt data[:-4] chép thêm cả tệp)", lambda: zlib.crc32(data[:-4]))
    if crc != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC32 không khớp")
    n = struct.unpack("<I", data[len(MAGIC):len(MAGIC) + 4])[0]
    at = len(MAGIC) + 4
    h = json.loads(data[at:at + n])
    at += n
    u, cap, words, ncols = h["used"][0], h["caps"][0], h["words"], h["ncols"]
    ids = np.full(cap, -1, np.int64)
    cols = np.zeros((ncols + 1, cap), np.int32)
    codes = np.zeros((words, cap), np.uint32)

    def copy_in():
        pos = at
        for arr in (ids, cols, codes):
            width = arr.shape[0] if arr.ndim == 2 else 1
            block = np.frombuffer(data, arr.dtype, width * u, pos)
            if arr.ndim == 2:
                arr[:, :u] = block.reshape(width, u)
            else:
                arr[:u] = block
            pos += width * u * arr.itemsize
    timed("chép vào mảng của đoạn", copy_in)

    def where():
        live = np.flatnonzero(cols[0, :u])
        table = {}
        table.update(zip(ids[live].tolist(), ((0, int(p)) for p in live)))
        return table
    timed("dựng từ điển id -> (đoạn, dòng)", where)
    return h, ids, cols, codes


def synvec_part(gpu, folder, path):
    print("== SynVec: ảnh chụp thật ==", path, f"({os.path.getsize(path) / 1e6:.0f} MB)")
    print("  Cách hiện tại, từng bước (một lần chạy, tệp trong bộ đệm hệ điều hành):")
    h, ids, cols, codes = synvec_load_today(path)
    u, cap = h["used"][0], h["caps"][0]
    print(f"    {u} dòng, {h['words']} từ mã/dòng, đoạn chứa {cap} dòng")
    total_today = median_ms(lambda: synvec_load_today_quiet(path), 3)
    print(f"  Cách hiện tại, tổng (trung vị 3 lần): {total_today:.0f} ms")

    def upload_today():
        return gpu.alloc(codes.nbytes).upload(codes)
    up = median_ms(upload_today)
    print(f"  Chép mảng mã từ RAM lên card (cuMemcpyHtoD, {codes.nbytes / 1e6:.0f} MB): {up:.0f} ms")

    # Ghi hai tệp cột: mã (một cột duy nhất, đúng bố cục mảng [từ, dòng] của đoạn, có lề 4096), và id + cột lọc.
    codes_flat = np.ascontiguousarray(codes[:, :u]).reshape(-1)
    id_lo = (ids[:u] & 0xFFFFFFFF).astype(np.uint32)
    id_hi = (ids[:u] >> 32).astype(np.int32)
    side = {"id_lo": id_lo, "id_hi": id_hi}
    for r in range(cols.shape[0]):
        side[f"cols{r}"] = np.ascontiguousarray(cols[r, :u])
    code_path, side_path = os.path.join(folder, "codes.sbcl"), os.path.join(folder, "side.sbcl")
    write_ms = median_ms(lambda: columns.write(code_path, {"codes": codes_flat}), 1)
    columns.write(side_path, side)
    print(f"  Ghi tệp cột (mã {os.path.getsize(code_path) / 1e6:.0f} MB + id/cột lọc "
          f"{os.path.getsize(side_path) / 1e6:.0f} MB): {write_ms:.0f} ms (cho một lần ghi mã)")

    with FileReader(gpu, direct=False) as warm, FileReader(gpu, direct=True) as cold:
        def verify(workers=1):
            def run():
                with columns.Table.open(code_path) as t:
                    t.verify(workers=workers)
            return run

        def to_card(reader):
            def run():
                with columns.Table.open(code_path) as t:
                    buffers = t.to_gpu(reader)
                    for b in buffers.values():
                        b.free()
            return run

        def side_cpu():
            with columns.Table.open(side_path) as t:
                lo = np.array(t.column("id_lo"), copy=True)
                hi = np.array(t.column("id_hi"), copy=True)
                live = np.flatnonzero(t.column("cols0"))
                got = lo.astype(np.int64) | (hi.astype(np.int64) << 32)
                table = {}
                table.update(zip(got[live].tolist(), ((0, int(p)) for p in live)))
                return len(table)

        print("  Tệp cột (trung vị 5 lần):")
        print(f"    mở + đóng (chỉ đọc tiêu đề)                {median_ms(lambda: columns.Table.open(code_path).close()):10.2f} ms")
        for workers in (1, 8):
            print(f"    kiểm tra tổng kiểm cả tệp mã, {workers} luồng       {median_ms(verify(workers), 3):10.0f} ms")
        a = median_ms(to_card(warm))
        print(f"    mở + mã lên thẳng card (đọc thường)        {a:10.0f} ms")
        b = median_ms(to_card(cold))
        print(f"    mở + mã lên thẳng card (không qua bộ đệm)  {b:10.0f} ms")
        print(f"    id + cột lọc -> CPU + dựng từ điển         {median_ms(side_cpu):10.0f} ms")
        with columns.Table.open(code_path) as t:
            buffer = t.to_gpu(warm)["codes"]
            got = buffer.download(h["words"] * u)
            buffer.free()
        assert np.array_equal(got, codes_flat), "mã trên card khác ảnh chụp"
        print("    mã trên card khớp từng bit với ảnh chụp: đúng")

    # Cùng mã, nhưng mỗi từ mã một cột (192 cột): kiểm tra tổng kiểm chạy song song được theo cột.
    many_path = os.path.join(folder, "codes_many.sbcl")
    columns.write(many_path, {f"w{i}": np.ascontiguousarray(codes[i, :u]) for i in range(h["words"])})
    print(f"  Mã chia {h['words']} cột (mỗi từ mã một cột), tệp {os.path.getsize(many_path) / 1e6:.0f} MB:")
    with columns.Table.open(many_path) as t:
        for workers in (1, 4, 8, 16):
            print(f"    kiểm tra tổng kiểm, {workers:2d} luồng          {median_ms(lambda: t.verify(workers=workers), 3):10.0f} ms")
        with FileReader(gpu, direct=False) as reader:
            def many_to_card():
                for b in t.to_gpu(reader).values():
                    b.free()
            print(f"    {h['words']} cột lên card (mỗi cột một vùng)       {median_ms(many_to_card):10.0f} ms")
    return total_today, up, a, b


def synvec_load_today_quiet(path):
    data = open(path, "rb").read()
    zlib.crc32(data[:-4])
    n = struct.unpack("<I", data[len(MAGIC):len(MAGIC) + 4])[0]
    at = len(MAGIC) + 4
    h = json.loads(data[at:at + n])
    at += n
    u, cap, words, ncols = h["used"][0], h["caps"][0], h["words"], h["ncols"]
    ids = np.full(cap, -1, np.int64)
    cols = np.zeros((ncols + 1, cap), np.int32)
    codes = np.zeros((words, cap), np.uint32)
    for arr in (ids, cols, codes):
        width = arr.shape[0] if arr.ndim == 2 else 1
        block = np.frombuffer(data, arr.dtype, width * u, at)
        if arr.ndim == 2:
            arr[:, :u] = block.reshape(width, u)
        else:
            arr[:u] = block
        at += width * u * arr.itemsize
    live = np.flatnonzero(cols[0, :u])
    table = {}
    table.update(zip(ids[live].tolist(), ((0, int(p)) for p in live)))
    return len(table)


# ---------------------------------------------------------------- synGraph
def graph_part(gpu, folder):
    rng = np.random.default_rng(2026)
    rows, relations, k = 1_000_000, 2, 16
    print(f"== synGraph: bảng cạnh tổng hợp {rows} bản ghi, {relations} quan hệ, K={k} (không phải kho thật) ==")
    ids = rng.integers(-1, rows, (relations, rows, k), dtype=np.int32)
    sims = rng.random((relations, rows, k), dtype=np.float32)
    cut = rng.random((relations, rows)) < 0.1
    alive = rng.random(rows) < 0.98
    row_crc = rng.integers(0, 2**32, (2, rows), dtype=np.uint32)
    keys = json.dumps([f"khoa-{i}" for i in range(rows)]).encode()
    links = json.dumps([[int(a), int(b), 0, 1.0] for a, b in zip(range(0, 20000), range(5, 20005))]).encode()
    npz = os.path.join(folder, "snapshot.npz")
    np.savez(npz, keys=np.frombuffer(keys, np.uint8), links=np.frombuffer(links, np.uint8),
             row_crc=row_crc, alive=alive, ids=ids, sims=sims, cut=cut)
    print(f"  tệp npz {os.path.getsize(npz) / 1e6:.0f} MB; ids+sims {(ids.nbytes + sims.nbytes) / 1e6:.0f} MB, "
          f"khoá JSON {len(keys) / 1e6:.0f} MB")

    def load_npz():
        with np.load(npz, allow_pickle=False) as d:
            snapshot = {name: d[name] for name in d.files}
        store_ids = np.zeros_like(ids)
        store_sims = np.zeros_like(sims)
        store_ids[:, :rows] = snapshot["ids"]
        store_sims[:, :rows] = snapshot["sims"]
        return snapshot

    def parse_keys():
        return len(json.loads(keys))

    print("  npz hiện tại (trung vị 5 lần):")
    npz_ms = median_ms(load_npz)
    keys_ms = median_ms(parse_keys)
    print(f"    np.load + lấy hết + chép vào bảng cạnh     {npz_ms:10.0f} ms")
    print(f"    (riêng đọc JSON {rows} khoá — không đổi dù dùng tệp nào) {keys_ms:6.0f} ms")

    # tệp cột: mỗi mảng một tệp một cột (kiểu 32 bit; bool phải đóng gói) — bảng cột đòi các cột cùng số dòng.
    ids_path, sims_path = os.path.join(folder, "ids.sbcl"), os.path.join(folder, "sims.sbcl")
    columns.write(ids_path, {"ids": ids.reshape(-1)})
    columns.write(sims_path, {"sims": sims.reshape(-1)})
    packed = {"alive": np.packbits(alive).view(np.uint8)}
    pad = (-packed["alive"].size) % 4
    packed["alive"] = np.concatenate([packed["alive"], np.zeros(pad, np.uint8)]).view(np.uint32)
    packed_cut = np.packbits(cut.reshape(-1))
    packed_cut = np.concatenate([packed_cut, np.zeros((-packed_cut.size) % 4, np.uint8)]).view(np.uint32)
    columns.write(os.path.join(folder, "small.sbcl"), {"crc0": row_crc[0], "crc1": row_crc[1]})
    columns.write(os.path.join(folder, "alive.sbcl"), {"alive": packed["alive"]})
    columns.write(os.path.join(folder, "cut.sbcl"), {"cut": packed_cut})

    def load_columns_cpu():
        store_ids = np.zeros_like(ids)
        store_sims = np.zeros_like(sims)
        with columns.Table.open(ids_path) as a, columns.Table.open(sims_path) as b:
            store_ids[:, :rows] = a.column("ids").reshape(relations, rows, k)
            store_sims[:, :rows] = b.column("sims").reshape(relations, rows, k)

    def load_columns_map():
        with columns.Table.open(ids_path) as a, columns.Table.open(sims_path) as b:
            return int(a.column("ids")[0]) + int(b.column("sims")[0] > 0)

    print("  Tệp cột (mỗi mảng một tệp):")
    cc = median_ms(load_columns_cpu)
    print(f"    mở + chép vào bảng cạnh (cùng việc như npz) {cc:9.0f} ms")
    print(f"    mở rồi dùng thẳng vùng ánh xạ (không chép)  {median_ms(load_columns_map):9.2f} ms")
    with FileReader(gpu, direct=False) as reader:
        def to_card():
            with columns.Table.open(ids_path) as a, columns.Table.open(sims_path) as b:
                for t in (a, b):
                    for buf in t.to_gpu(reader).values():
                        buf.free()
        print(f"    ids + sims lên thẳng card                   {median_ms(to_card):9.0f} ms")
    return npz_ms, keys_ms, cc


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else SNAPSHOT
    gpu = Gpu(0)
    with tempfile.TemporaryDirectory() as folder:
        synvec_part(gpu, folder, path)
        print()
        graph_part(gpu, folder)


main()
