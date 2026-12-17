"""Nhân ma trận số nguyên nhỏ (int8, int4): đo trọn gói, chỉ nhân, giữ trọng số trên card, và tách từng bước.

    PYTHONPATH=. python bench/int8_matmul_bench.py [--runs 9] [--sizes 256,1024,4096] [--peak-tops 120]
        [--only cuda|tech|coop|sparse|tiles] [--shapes 16x4096x4096,256x4096x4096,2048x2048x2048]
        [--tile-shapes 16x4096x4096,512x4096x512]

Cách đo (để số liệu tin được):
- Trước khi đo in tải card (nvidia-smi) và tải CPU toàn máy; máy bận thì số chậm hơn thật.
- Các cách chạy trọn gói được đo XEN KẼ theo vòng (vòng 1: A, B, C; vòng 2: A, B, C ...), mỗi cách một lần
  nóng máy trước, rồi lấy trung vị kèm nhỏ nhất–lớn nhất. Hạt giống 2026; đúng sai: so từng giá trị với NumPy.
- "Chỉ nhân" đo riêng, BACK_TO_BACK lần nhân liền nhau rồi mới đợi card, chia ra ms mỗi lần: xen giữa NumPy (hàng trăm ms chỉ CPU làm) thì card nghỉ, hạ xung nhịp,
  và lần nhân sau chậm 5–15 lần (đã gặp: 2048² 3,0 ms thay vì 0,21 ms).
- "Trần chép": số byte phải qua đường nối máy chủ–card chia cho tốc độ chép đo ngay trên máy này; trọn gói
  không thể nhanh hơn trần này nếu dữ liệu xuất phát từ RAM. --peak-tops (số của nhà sản xuất cho card, do
  người chạy đưa vào) cho thêm cột % đỉnh tính toán.
- "tech" (lượng tử lại, kiểm Freivalds, 2:4): ô chỉ nhân lấy NHỎ NHẤT của các vòng xen kẽ (card dùng chung với
  phiên khác thì nhiễu chỉ làm chậm thêm, không làm nhanh hơn); 2:4 nhân với B đã cắt tỉa bằng prune_2_4.
- "sparse" (Vulkan): cùng một B đã cắt tỉa, giữ dày và giữ nén 2:4; lấy thời gian nhân theo đồng hồ card, nhỏ
  nhất / trung vị của các vòng xen kẽ.
Kết quả ghi ở results/int8_matmul.md."""
import argparse
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synbit import int8_matmul as m  # noqa: E402

GB = 1e9


def interleaved(variants, runs):
    """variants: {tên: hàm}. Mỗi hàm chạy một lần nóng máy, rồi `runs` vòng xen kẽ. -> {tên: [ms...]}"""
    for f in variants.values():
        f()
    times = {name: [] for name in variants}
    for _ in range(runs):
        for name, f in variants.items():
            start = time.perf_counter()
            f()
            times[name].append((time.perf_counter() - start) * 1e3)
    return times


def show(ts):
    return f"{statistics.median(ts):.3f} ({min(ts):.2f}–{max(ts):.2f})"


def load():
    """Tải card và CPU ngay trước khi đo."""
    parts = []
    try:
        from bench.bandwidth import cpu_busy, smi
        parts.append(f"card: {smi('utilization.gpu,memory.used')}")
        if os.name == "nt":
            parts.append(f"CPU toàn máy {cpu_busy(1.0)}%")
    except Exception as e:   # không có nvidia-smi hay không phải Windows: ghi rõ là không đo được tải
        parts.append(f"không đo được tải máy ({type(e).__name__}: {e})")
    return " | ".join(parts)


def link_speed(gpu, size=64 << 20):
    """Tốc độ chép (GB/s) RAM thường -> card và card -> RAM, đo trên chính máy này."""
    host, dev = np.ones(size, np.uint8), gpu.alloc(size)
    try:
        up = interleaved({"up": lambda: dev.upload(host)}, 5)["up"]
        down = interleaved({"down": lambda: dev.download(size, np.uint8)}, 5)["down"]
    finally:
        dev.free()
    return size / (statistics.median(up) / 1e3) / GB, size / (statistics.median(down) / 1e3) / GB


def tops(s, ms):
    return 2 * s ** 3 / (ms / 1e3) / 1e12


def cuda(sizes, runs, peak):
    from synbit.cuda import Gpu
    gpu = Gpu()
    if not m.tensor_core_ready(gpu):
        print(gpu.name, "dưới sm_80: không có tensor core số nguyên")
        return
    up, down = link_speed(gpu)
    print(f"\n## CUDA tensor core — {gpu.name} {gpu.arch}; chép RAM->card {up:.1f} GB/s, card->RAM {down:.1f} GB/s")
    print("ms: trung vị (nhỏ nhất–lớn nhất),", runs, "vòng xen kẽ. Tải trước khi đo:", load())
    print("cạnh | int8 trọn gói | int8 giữ B trên card | int4 trọn gói | int4 giữ B | int8 chỉ nhân | int4 chỉ nhân"
          " | NumPy f32 | trần chép int8 | TOPS int8/int4 chỉ nhân" + (" | % đỉnh int8" if peak else "") + " | khớp")
    rng = np.random.default_rng(2026)
    for s in sizes:
        a, b = (rng.integers(-128, 128, (s, s), dtype=np.int8) for _ in range(2))
        a4, b4 = (rng.integers(-8, 8, (s, s), dtype=np.int8) for _ in range(2))
        w8, w4 = m.Weights(b, gpu=gpu), m.Weights(b4, bits=4, gpu=gpu)
        ok = "bỏ qua"
        if s <= 2048:
            ok = all(np.array_equal(x, m.reference(p, q)) for x, p, q in [
                (m.matmul_int8(a, b, gpu), a, b), (w8.matmul(a), a, b),
                (m.matmul_int4(a4, b4, gpu), a4, b4), (w4.matmul(a4), a4, b4)])
        kernels, held = {}, []
        for bits, x, w in [(8, a, w8), (4, a4, w4)]:
            kernels[bits], bufs, _ = kernel_only(w, x)
            held += bufs
        af, bf = a.astype(np.float32), b.astype(np.float32)
        t = interleaved({
            "i8": lambda: m.matmul_int8(a, b, gpu), "w8": lambda: w8.matmul(a),
            "i4": lambda: m.matmul_int4(a4, b4, gpu), "w4": lambda: w4.matmul(a4), "f32": lambda: af @ bf}, runs)
        for bits in (8, 4):
            t[f"k{bits}"] = [x / BACK_TO_BACK for x in interleaved({"k": kernels[bits]}, 3 * runs)["k"]]
        w8.close(), w4.close()
        for buf in held:
            buf.free()
        floor = (2 * s * s / (up * GB) + 4 * s * s / (down * GB)) * 1e3
        k8, k4 = statistics.median(t["k8"]), statistics.median(t["k4"])
        cells = [show(t[x]) for x in ("i8", "w8", "i4", "w4", "k8", "k4", "f32")]
        extra = f" | {100 * tops(s, k8) / peak:.0f}%" if peak else ""
        print(f"{s} | " + " | ".join(cells) + f" | {floor:.2f} | {tops(s, k8):.0f}/{tops(s, k4):.0f}{extra} | {ok}")
    m.release_buffers()


BACK_TO_BACK = 20


def kernel_only(w, a, requant=None):
    """Hàm chạy nhân BACK_TO_BACK lần liền rồi mới đợi card (A đã đệm sẵn trên card, B giữ trong Weights `w`,
    không chép), các vùng nhớ cần giải phóng sau, và tên nhân được chọn. Chia thời gian cho BACK_TO_BACK ra
    ms mỗi lần nhân: đợi card sau mỗi lần tốn ~0,2 ms trên Windows, lấn át nhân nhỏ (16 x 4096²: ~0,03 ms).
    requant: nhân ghi int8 lượng tử lại thay cho int32."""
    card, pw, m_ = w._card, w._w, a.shape[0]
    tile = card.tile(m_, pw)
    mp = -(-m_ // tile[1]) * tile[1]
    alloc = card.gpu.alloc
    da, ds = alloc(mp * pw.kp * pw.bits // 8), alloc(4)
    dc = alloc(m_ * pw.n * 4) if requant is None else None
    dy = alloc(m_ * pw.n) if requant else None
    dq = alloc(12 * pw.n).upload(requant.table(pw.n)) if requant else None
    ds.zero()
    with card.lock:
        card.prep(a, da, mp, pw.kp, False, pw.bits, ds)

    def run():
        for _ in range(BACK_TO_BACK):
            card.mm(tile, da, pw, m_, dc, dy, dq, requant, ds)
        card.gpu.sync()
    run()
    m._status(ds, RuntimeError)   # nhân từ chối cỡ vùng nhớ thì số đo vô nghĩa
    return run, [x for x in (da, ds, dc, dy, dq) if x is not None], tile[0]


def techniques(shapes, runs):
    """Bốn kỹ thuật thêm ngày 2026-12-17 trên tensor core: lượng tử lại trên card, kiểm Freivalds, 2:4."""
    from synbit.cuda import Gpu
    gpu = Gpu()
    if not m.tensor_core_ready(gpu):
        return
    print(f"\n## Lượng tử lại, kiểm Freivalds, 2:4 — {gpu.name} {gpu.arch}")
    print("ms: chỉ nhân = nhỏ nhất (trung vị) của", 3 * runs, "vòng xen kẽ; giữ B = trung vị (nhỏ nhất–lớn nhất) của",
          runs, "vòng xen kẽ, gồm gửi A lên và chép kết quả về. Tải trước khi đo:", load())
    print("M x K x N | nhân chọn dày/2:4 | chỉ nhân: dày | dày+lượng tử | 2:4 | 2:4+lượng tử | TOPS dày/2:4"
          " | giữ B: int32 | lượng tử (int8 về) | +kiểm | 2:4 | 2:4+lượng tử+kiểm | khớp")
    rng = np.random.default_rng(2026)
    for mm_, k, n in shapes:
        a = rng.integers(-128, 128, (mm_, k), dtype=np.int8)
        b = rng.integers(-128, 128, (k, n), dtype=np.int8)
        bs = m.prune_2_4(b)
        q = m.Requant(rng.integers(1, 1 << 16, n), 20, rng.integers(-1 << 20, 1 << 20, n))
        with m.Weights(b, gpu=gpu) as wd, m.Weights(bs, gpu=gpu, sparse=True) as ws:
            assert wd.backend == ws.backend == "tensor", (wd.backend, ws.backend)
            ok = "bỏ qua"
            if mm_ * k * n <= 1 << 33:
                c, cs = m.reference(a, b), m.reference(a, bs)
                ok = (np.array_equal(wd.matmul(a), c) and np.array_equal(wd.matmul(a, q, True), q.apply(c))
                      and np.array_equal(ws.matmul(a, q, True), q.apply(cs)))
            held, kern, names = [], {}, []
            for key, w, r in [("d", wd, None), ("dq", wd, q), ("s", ws, None), ("sq", ws, q)]:
                kern[key], bufs, name = kernel_only(w, a, r)
                held += bufs
                names.append(name)
            try:
                tk = {x: [v / BACK_TO_BACK for v in ts] for x, ts in interleaved(kern, 3 * runs).items()}
            finally:
                for x in held:
                    x.free()
            t = interleaved({"i32": lambda: wd.matmul(a), "q": lambda: wd.matmul(a, q),
                             "v": lambda: wd.matmul(a, verify=True), "s": lambda: ws.matmul(a),
                             "sqv": lambda: ws.matmul(a, q, True)}, runs)
        best = {x: min(v) for x, v in tk.items()}
        cells = [f"{best[x]:.3f} ({statistics.median(tk[x]):.3f})" for x in ("d", "dq", "s", "sq")]
        flops = 2 * mm_ * k * n / 1e12
        print(f"{mm_}x{k}x{n} | {names[0]}/{names[2]} | " + " | ".join(cells)
              + f" | {flops / (best['d'] / 1e3):.0f}/{flops / (best['s'] / 1e3):.0f} | "
              + " | ".join(show(t[x]) for x in ("i32", "q", "v", "s", "sqv")) + f" | {ok}")
    m.release_buffers()


def coop(sizes, runs, peak):
    name = m.coop_ready()
    if name is None:
        print("\nkhông có card Vulkan chạy được ma trận hợp tác int8 (hay lõi Rust chưa dựng lại)")
        return
    m.matmul_int8(np.ones((1, 1), np.int8), np.ones((1, 1), np.int8), backend="coop")   # mở đường Vulkan
    print(f"\n## Vulkan ma trận hợp tác — {name}, ô chọn theo cỡ kết quả")
    print("ms: trung vị (nhỏ nhất–lớn nhất),", runs, "vòng xen kẽ. Tải trước khi đo:", load())
    print("cạnh | trọn gói | giữ B trên card | NumPy f32 | (các lần liền nhau:) chuẩn bị | gửi lên | nhân | chép về | đọc ra"
          " | TOPS nhân | gửi lên GB/s" + (" | % đỉnh" if peak else "") + " | khớp")
    rng = np.random.default_rng(2026)
    for s in sizes:
        a, b = (rng.integers(-128, 128, (s, s), dtype=np.int8) for _ in range(2))
        with m.Weights(b, backend="coop") as w:
            ok = "bỏ qua"
            if s <= 2048:
                ok = all(np.array_equal(x, m.reference(a, b)) for x in (m.matmul_int8(a, b, backend="coop"), w.matmul(a)))
            af, bf = a.astype(np.float32), b.astype(np.float32)
            def full():
                m.matmul_int8(a, b, backend="coop")
            t = interleaved({"full": full, "w": lambda: w.matmul(a), "f32": lambda: af @ bf}, runs)
            steps = []   # tách bước: các lần liền nhau (card đã nóng), như "chỉ nhân" bên CUDA
            for _ in range(runs):
                full()
                steps.append(m.coop_last_times())
        part = {k: statistics.median(x[k] for x in steps) for k in steps[0]}
        up = 2 * s * s / (part["upload"] / 1e3) / GB
        extra = f" | {100 * tops(s, part['kernel']) / peak:.0f}%" if peak else ""
        print(f"{s} | {show(t['full'])} | {show(t['w'])} | {show(t['f32'])} | {part['stage']:.2f} | "
              f"{part['upload']:.2f} | {part['kernel']:.2f} | {part['download']:.2f} | {part['readout']:.2f} | "
              f"{tops(s, part['kernel']):.1f} | {up:.1f}{extra} | {ok}")
    m.release_buffers()


def coop_sparse(shapes, runs):
    """Vulkan: B dày so với B 2:4 (nén 5/8 trên card, nhân tự bung). Thời gian nhân theo đồng hồ card."""
    name = m.coop_ready()
    if name is None:
        return
    m.matmul_int8(np.ones((1, 1), np.int8), np.ones((1, 1), np.int8), backend="coop")   # mở đường Vulkan
    print(f"\n## Vulkan 2:4 — {name}, ô chọn theo cỡ kết quả")
    print("ms nhân (đồng hồ card): nhỏ nhất / trung vị của", 3 * runs, "vòng xen kẽ. Tải trước khi đo:", load())
    print("M x K x N | dày | 2:4 | 2:4 / dày | TOPS dày/2:4 | khớp")
    rng = np.random.default_rng(2026)
    for mm_, k, n in shapes:
        a = rng.integers(-128, 128, (mm_, k), dtype=np.int8)
        bs = m.prune_2_4(rng.integers(-128, 128, (k, n), dtype=np.int8))
        with m.Weights(bs, backend="coop") as wd, m.Weights(bs, backend="coop", sparse=True) as ws:
            ok = "bỏ qua"
            if mm_ * k * n <= 1 << 33:
                c = m.reference(a, bs)
                ok = np.array_equal(wd.matmul(a), c) and np.array_equal(ws.matmul(a), c)
            kernel = {"d": [], "s": []}

            def timed(w, key):
                def run():
                    w.matmul(a)
                    kernel[key].append(m.coop_last_times()["kernel"])
                return run
            interleaved({"d": timed(wd, "d"), "s": timed(ws, "s")}, 3 * runs)
        best = {x: min(v[1:]) for x, v in kernel.items()}   # bỏ lần nóng máy
        cells = [f"{best[x]:.3f} / {statistics.median(kernel[x][1:]):.3f}" for x in ("d", "s")]
        flops = 2 * mm_ * k * n / 1e12
        print(f"{mm_}x{k}x{n} | " + " | ".join(cells) + f" | {best['s'] / best['d']:.2f} | "
              f"{flops / (best['d'] / 1e3):.0f}/{flops / (best['s'] / 1e3):.0f} | {ok}")
    m.release_buffers()


def tiles(shapes, runs):
    """Mỗi hình M×K×N: đo cả 9 ô (đồng hồ card, xen kẽ theo vòng), so ô nhanh nhất với ô 4×4 (ô một-cho-cả-card
    cũ trên RTX 4070) và với ô mà lớp cỡ chọn khi đo ở K = TUNE_K."""
    if m.coop_ready() is None:
        return
    print(f"\n## Cỡ ô Vulkan theo hình (ms nhân nhỏ nhất của {runs} vòng xen kẽ, đồng hồ card). Tải trước khi đo:", load())
    print("M x K x N | lớp | ô nhanh nhất | ms | ô 4×4 ms | ô lớp chọn (đo ở K=%d) | ms | lợi so với 4×4" % m.TUNE_K)
    for mm_, k, n in shapes:
        best, times = m.tune_coop(m=mm_, n=n, k=k, runs=runs, save=False)
        pick, _ = m.tune_coop(m=mm_, n=n, k=m.TUNE_K, runs=runs, save=False) if k != m.TUNE_K else (best, None)
        ms = times[pick]
        print(f"{mm_}x{k}x{n} | {m.shape_class(mm_, n)} | {best[0]}x{best[1]} | {times[best]:.3f} | {times[(4, 4)]:.3f}"
              f" | {pick[0]}x{pick[1]} | {ms:.3f} | {times[(4, 4)] / ms:.2f}×")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=9)
    p.add_argument("--sizes", default="256,512,1024,2048,4096")
    p.add_argument("--peak-tops", type=float, default=None, help="đỉnh int8 của card theo nhà sản xuất")
    p.add_argument("--only", choices=["cuda", "tech", "coop", "sparse", "tiles"])
    p.add_argument("--shapes", default="16x4096x4096,256x4096x4096,1024x1024x1024,2048x2048x2048,4096x4096x4096",
                   help="M x K x N cho bảng tech và sparse")
    p.add_argument("--tile-shapes", default="16x1024x512,16x4096x4096,128x4096x4096,512x4096x512,512x4096x4096,"
                   "2048x4096x512,2048x4096x4096,4096x4096x4096", help="M x K x N cho bảng cỡ ô")
    args = p.parse_args()
    sizes = [int(x) for x in args.sizes.split(",")]
    shapes = [tuple(int(v) for v in x.split("x")) for x in args.shapes.split(",")]
    if args.only in (None, "cuda"):
        try:
            cuda(sizes, args.runs, args.peak_tops)
        except OSError as e:   # máy không có driver CUDA
            print("\nkhông có CUDA:", e)
    if args.only in (None, "tech"):
        try:
            techniques(shapes, args.runs)
        except OSError as e:
            print("\nkhông có CUDA:", e)
    if args.only in (None, "coop"):
        coop(sizes, args.runs, args.peak_tops)
    if args.only in (None, "sparse"):
        coop_sparse(shapes, args.runs)
    if args.only in (None, "tiles"):
        tiles([tuple(int(v) for v in x.split("x")) for x in args.tile_shapes.split(",")], args.runs)


if __name__ == "__main__":
    main()
