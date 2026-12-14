"""Đo tốc độ tìm chính xác (quét hết) trên card: float32, 8 bit, 1 bit.

    .venv/Scripts/python experiments/quant_1m/speed.py cohere|glove

Chạy sau recall.py (cần data/<tên>/ref.npz để đối chiếu từng id với NumPy).
Hai loại kernel chấm điểm: viết bằng SynBit, và CUDA viết tay (mức trần của card,
dùng lệnh phần cứng popc / dp4a mà SynBit chưa có). Phần lấy top-k giống nhau:
max mỗi khối 64 -> gom các khối đủ điểm -> xếp trên máy -> chấm lại (nếu có).
"""

import ctypes as C
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]))   # cuối danh sách: kernels.py ở gốc không che gói kernels đã cài (SynVec nạp tệp này)

from synbit import rust_core                      # noqa: E402
from synbit.backends import Runner                # noqa: E402
from synbit.cuda import Gpu                       # noqa: E402

GROUP, K = 64, 10
BATCHES = (1, 16)
POP = """def pop(x: u32) -> u32:
    x = x - ((x >> u32(1)) & u32(1431655765))
    x = (x & u32(858993459)) + ((x >> u32(2)) & u32(858993459))
    x = (x + (x >> u32(4))) & u32(252645135)
    return (x * u32(16843009)) >> u32(24)
"""


def synbit_source(kind, nq):
    out = "f32s" if kind == "float32" else "i32s"
    vt, qt = {"float32": ("f32s", "f32s"), "int8": ("i32s", "i32s"), "bit": ("u32s", "u32s")}[kind]
    lines = [f"def score(t: index, v: {vt}, q: {qt}, o: {out}, words: i32, n: i32) -> None:"]
    lines += [f"    s{j} = {'0.0' if kind == 'float32' else '0'}" for j in range(nq)]
    lines += ["    i = 0", "    while i < words:", "        x = v[i * n + t]"]
    if kind == "int8":
        lines += ["        a = (x << 24) >> 24", "        b = (x << 16) >> 24",
                  "        c = (x << 8) >> 24", "        d = x >> 24"]
    for j in range(nq):
        if kind == "float32":
            lines.append(f"        s{j} += x * q[{j} * words + i]")
        elif kind == "int8":
            p = f"{j} * words * 4 + i * 4"
            lines.append(f"        s{j} += a * q[{p}] + b * q[{p} + 1] + c * q[{p} + 2] + d * q[{p} + 3]")
        else:
            lines.append(f"        s{j} -= i32(pop(x ^ q[{j} * words + i]))")
    lines.append("        i += 1")
    lines += [f"    o[{j} * n + t] = s{j}" for j in range(nq)]
    return (POP if kind == "bit" else "") + "\n".join(lines) + "\n"


def cuda_source(kind, nq, dp4a=False):
    elem = {"float32": "float", "int8": "unsigned", "bit": "unsigned"}[kind]
    qelem = "int" if (kind == "int8" and not dp4a) else elem
    res = "float" if kind == "float32" else "int"
    body = []
    for j in range(nq):
        if kind == "float32":
            body.append(f"s{j} += x * q[{j} * words + i];")
        elif kind == "bit":
            body.append(f"s{j} -= __popc(x ^ q[{j} * words + i]);")
        elif dp4a:
            body.append(f's{j} = dot4(s{j}, x, q[{j} * words + i]);')
        else:
            p = f"{j} * words * 4 + i * 4"
            body.append(f"s{j} += a * q[{p}] + b * q[{p} + 1] + c * q[{p} + 2] + d * q[{p} + 3];")
    unpack = ("int y = (int)x; int a = (y << 24) >> 24, b = (y << 16) >> 24, c = (y << 8) >> 24, d = y >> 24;"
              if kind == "int8" and not dp4a else "")
    helper = ('__device__ __forceinline__ int dot4(int acc, unsigned a, unsigned b) { int d; '
              'asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(acc)); return d; }\n'
              if dp4a else "")
    return helper + f"""extern "C" __global__ void score(const {elem}* v, const {qelem}* q, {res}* o, int words, int n) {{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  {' '.join(f'{res} s{j} = 0;' for j in range(nq))}
  for (int i = 0; i < words; ++i) {{
    {elem} x = v[(size_t)i * n + t];
    {unpack}
    {' '.join(body)}
  }}
  {' '.join(f'o[{j} * (size_t)n + t] = s{j};' for j in range(nq))}
}}
"""


def topk_sources(t):
    lowest = "-3.0e38" if t == "f32" else "-2147483647"
    gmax = f"""def gmax(g: index, sc: {t}s, n: i32, blocks: i32) -> {t}:
    base = (g // blocks) * n
    first = (g % blocks) * {GROUP}
    last = min(first + {GROUP}, n)
    m = sc[base + first]
    i = first + 1
    while i < last:
        x = sc[base + i]
        if x > m:
            m = x
        i += 1
    return m
"""
    gather = f"""def gather(j: index, sc: {t}s, gid: i32s, n: i32, per_query: i32) -> {t}:
    slot = j // {GROUP}
    g = gid[slot]
    if g < 0:
        return {lowest}
    i = g * {GROUP} + j % {GROUP}
    if i >= n:
        return {lowest}
    return sc[(slot // per_query) * n + i]
"""
    return gmax, gather


class Store:
    """Mã đã nén của một kiểu: bản trên card (cột-trước) và bản trên máy để chấm lại."""

    def __init__(self, gpu, kind, base, mean, scale):
        n, dim = base.shape
        self.kind, self.n, self.dim = kind, n, dim
        self.mean, self.scale = mean, scale
        start = time.perf_counter()
        if kind == "float32":
            self.words = dim
            self.d_col = gpu.alloc(4 * n * dim)
            for d in range(0, dim, 64):
                part = np.ascontiguousarray(base[:, d:d + 64].T)
                gpu._ck(gpu.cu.cuMemcpyHtoD_v2(C.c_uint64(self.d_col.ptr.value + 4 * n * d),
                                               part.ctypes.data_as(C.c_void_p), C.c_size_t(part.nbytes)))
        else:
            per = 4 if kind == "int8" else 32
            self.words = -(-dim // per)
            col = np.zeros((self.words, n), np.uint32)
            for lo in range(0, n, 100_000):
                col[:, lo:lo + 100_000] = self.encode(np.asarray(base[lo:lo + 100_000])).T
            self.col = col
            self.d_col = gpu.alloc(col.nbytes).upload(col)
        gpu.sync()
        self.load_s = time.perf_counter() - start
        self.bytes = self.d_col.nbytes

    def int8(self, x):
        return np.clip(np.rint(x * (127.0 / self.scale)), -127, 127).astype(np.int8)

    def encode(self, x):
        """[m, dim] float -> [m, words] uint32 (byte/bit thấp nhất là chiều đầu)."""
        if self.kind == "int8":
            raw = np.zeros((len(x), self.words * 4), np.int8)
            raw[:, :self.dim] = self.int8(x)
        else:
            raw = np.zeros((len(x), self.words * 4), np.uint8)
            bits = np.packbits(x - self.mean > 0, axis=1, bitorder="little")
            raw[:, :bits.shape[1]] = bits
        return raw.view(np.uint32)


class Search:
    def __init__(self, gpu, store, impl, nq):
        self.gpu, self.s, self.impl, self.nq = gpu, store, impl, nq
        kind, n = store.kind, store.n
        self.t = "f32" if kind == "float32" else "i32"
        self.np_type = np.float32 if kind == "float32" else np.int32
        self.blocks = -(-n // GROUP)
        self.d_scores = gpu.alloc(4 * nq * n)
        self.d_dummy = gpu.alloc(4 * n)
        self.d_gmax = gpu.alloc(4 * nq * self.blocks)
        if impl == "synbit":
            self.score_runner = Runner(gpu, rust_core.compile_source(synbit_source(kind, nq)))
        else:
            self.fn = gpu.compile(cuda_source(kind, nq, impl == "cuda_dp4a"), "score")
        gmax, gather = topk_sources(self.t)
        self.gmax = Runner(gpu, rust_core.compile_source(gmax))
        self.gather = Runner(gpu, rust_core.compile_source(gather))
        self.d_q = None
        self.d_gid = self.d_cand = None
        self.cap = 0

    def close(self):
        for buf in (self.d_scores, self.d_dummy, self.d_gmax, self.d_q, self.d_gid, self.d_cand):
            if buf is not None:
                buf.free()

    def prepare(self, q):
        s = self.s
        if s.kind == "float32":
            return np.ascontiguousarray(q)
        if s.kind == "bit":
            return s.encode(q)
        if self.impl == "cuda_dp4a":
            return s.encode(q)
        return np.ascontiguousarray(s.encode(q).view(np.int8).astype(np.int32))

    def run(self, runner, count, out, scalars, arrays):
        runner.reset_status()
        runner.launch(count, out, scalars, arrays)
        runner.check()

    def score(self, q):
        s, nq = self.s, self.nq
        code = self.prepare(q)
        if self.d_q is None:
            self.d_q = self.gpu.alloc(code.nbytes)
        self.d_q.upload(code.view(np.uint32))
        col = (s.d_col, s.words * s.n)
        if self.impl == "synbit":
            self.run(self.score_runner, s.n, self.d_dummy, [s.words, s.n],
                     [col, (self.d_q, code.size), (self.d_scores, nq * s.n)])
        else:
            self.gpu.launch(self.fn, s.n, [s.d_col, self.d_q, self.d_scores,
                                           C.c_int(s.words), C.c_int(s.n)])
            self.gpu.sync()

    def candidates(self, c):
        """c id điểm cao nhất mỗi truy vấn (hoà: id nhỏ trước), chính xác."""
        nq, n = self.nq, self.s.n
        self.run(self.gmax, nq * self.blocks, self.d_gmax, [n, self.blocks], [(self.d_scores, nq * n)])
        gmax = self.d_gmax.download(nq * self.blocks, self.np_type).reshape(nq, self.blocks)
        lists = []
        for row in gmax:
            threshold = np.partition(row, self.blocks - c)[self.blocks - c]
            lists.append(np.flatnonzero(row >= threshold).astype(np.int32))
        per_query = max(len(g) for g in lists)
        table = np.full((nq, per_query), -1, np.int32)
        for j, g in enumerate(lists):
            table[j, :len(g)] = g
        count = nq * per_query * GROUP
        if per_query > self.cap:
            for buf in (self.d_gid, self.d_cand):
                if buf is not None:
                    buf.free()
            self.cap = per_query * 2
            self.d_gid = self.gpu.alloc(4 * nq * self.cap)
            self.d_cand = self.gpu.alloc(4 * nq * self.cap * GROUP)
        self.d_gid.upload(table.view(np.uint32))
        self.run(self.gather, count, self.d_cand, [n, per_query],
                 [(self.d_scores, nq * n), (self.d_gid, table.size)])
        cand = self.d_cand.download(count, self.np_type).reshape(nq, -1)
        out = []
        for j, g in enumerate(lists):
            m = len(g) * GROUP
            val = cand[j, :m]
            ids = (g[:, None].astype(np.int64) * GROUP + np.arange(GROUP)).ravel()
            thr = np.partition(val, m - c)[m - c]
            pick = np.flatnonzero(val >= thr)
            pick = pick[ids[pick] < n]
            order = np.lexsort((ids[pick], -val[pick]))[:c]
            out.append(ids[pick][order])
        return out

    def search(self, q, c, rerank, base, int8_store):
        self.score(q)
        found = self.candidates(c)
        if rerank is None:
            return [f[:K] for f in found]
        out = []
        qi = int8_store.int8(q).astype(np.float32) if rerank == "int8" else None
        for j, ids in enumerate(found):
            ids = np.sort(ids)
            if rerank == "float32":
                score = base[ids] @ q[j]
            else:
                codes = np.ascontiguousarray(int8_store.col[:, ids].T).view(np.int8)[:, :int8_store.dim]
                score = codes.astype(np.float32) @ qi[j]
            out.append(ids[np.lexsort((ids, -score))[:K]])
        return out


def median_ms(fn, reps, warm=2):
    for i in range(warm):
        fn(i)
    times = []
    for i in range(reps):
        a = time.perf_counter()
        fn(i)
        times.append((time.perf_counter() - a) * 1000)
    return round(float(np.median(times)), 3)


def pick_c(table, goal):
    for c, value in sorted((int(k), v) for k, v in table.items()):
        if value >= goal:
            return c
    return None


def main(name):
    data = HERE / "data" / name
    base = np.load(data / "base.npy", mmap_mode="r")
    queries = np.load(data / "queries.npy")
    ref = np.load(data / "ref.npz")
    recall = json.loads((HERE / f"recall_{name}.json").read_text("utf8"))["methods"]
    gpu = Gpu()
    mean, scale = ref["mean"], float(ref["scale"])
    gt = ref["gt"][:, :K]
    result = {"gpu": gpu.name, "n": base.shape[0], "dim": base.shape[1], "runs": [], "stores": {}}
    stores = {}
    for kind in ("float32", "int8", "bit"):
        stores[kind] = s = Store(gpu, kind, base, mean, scale)
        result["stores"][kind] = {"vram_MB": round(s.bytes / 1e6, 1), "encode_upload_s": round(s.load_s, 2)}
        print(kind, result["stores"][kind], flush=True)
        plans = []                                   # (c, chấm lại, nhãn mục tiêu)
        if kind == "float32":
            plans = [(K, None)]
            method = None
        else:
            method = "int8" if kind == "int8" else "bit_mean"
            plans = [(K, None)]
            for table, mode in (("recall10_rerank_float32", "float32"), ("recall10_rerank_int8", "int8")):
                if table in recall[method]:
                    for goal in (0.95, 0.99):
                        c = pick_c(recall[method][table], goal)
                        if c is not None and (c, mode) not in plans and c > K:
                            plans.append((c, mode))
        impls = ["synbit", "cuda"] + (["cuda_dp4a"] if kind == "int8" else [])
        for impl in impls:
            for nq in BATCHES:
                search = Search(gpu, s, impl, nq)
                batches = [queries[i * nq:(i + 1) * nq] for i in range(min(24, len(queries) // nq))]
                kernel_ms = median_ms(lambda i: search.score(batches[i % len(batches)]), 15)
                for c, mode in plans:
                    def one(i, c=c, mode=mode):
                        return search.search(batches[i % len(batches)], c, mode, base, stores.get("int8"))
                    for i in range(len(batches)):       # nạp sẵn trang dữ liệu chấm lại
                        one(i)
                    total = median_ms(one, 15)
                    # đối chiếu + recall trên các truy vấn đã chạy
                    found = [f for i in range(len(batches)) for f in one(i)]
                    hit = float(np.mean([len(np.intersect1d(f, g)) / K for f, g in zip(found, gt)]))
                    same = None
                    if method and mode is None:
                        same = all(np.array_equal(f, ref[method][j][:K]) for j, f in enumerate(found))
                    row = {"kind": kind, "impl": impl, "batch": nq, "candidates": c, "rerank": mode,
                           "kernel_ms": kernel_ms, "total_ms": total,
                           "ms_per_query": round(total / nq, 3), "recall10_checked": round(hit, 4),
                           "checked_queries": len(found), "ids_equal_numpy": same}
                    result["runs"].append(row)
                    print(json.dumps(row), flush=True)
                if method:
                    search.score(batches[0])
                    got = search.candidates(1000)
                    row = {"kind": kind, "impl": impl, "batch": nq, "check_top1000_equal_numpy":
                           all(np.array_equal(g, ref[method][j]) for j, g in enumerate(got))}
                    result["runs"].append(row)
                    print(json.dumps(row), flush=True)
                search.close()
        if kind == "float32":
            s.d_col.free()

    # CPU: NumPy (BLAS nhiều luồng) trên float32, và 1 bit bằng bitwise_count
    full = base
    np.asarray(full[::512]).sum()
    cpu = {"float32_batch1_ms": median_ms(lambda i: np.argpartition(full @ queries[i], -K)[-K:], 7),
           "float32_batch16_ms": median_ms(
               lambda i: np.argpartition(queries[:16] @ full.T, -K, axis=1)[:, -K:], 5)}
    rows = np.ascontiguousarray(stores["bit"].col.T).view(np.uint64)
    qb = stores["bit"].encode(queries[:32]).view(np.uint64)
    cpu["bit_numpy_batch1_ms"] = median_ms(
        lambda i: np.argpartition(np.bitwise_count(rows ^ qb[i]).sum(1, dtype=np.int32), K)[:K], 7)
    result["cpu_numpy"] = cpu
    print(json.dumps(cpu))
    (HERE / f"speed_{name}.json").write_text(json.dumps(result, indent=1), "utf8")


if __name__ == "__main__":
    main(sys.argv[1])
