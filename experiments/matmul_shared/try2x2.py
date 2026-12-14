"""Thử nhân ma trận chia ô 32x32, mỗi luồng 2x2 ô, bằng vùng nhớ dùng chung của SynBit.
Chạy: .venv-duel\\Scripts\\python experiments\\matmul_shared\\try2x2.py"""
import os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from synbit import rust_core, ndarray as nd
from synbit.backends import Runner
from synbit.cuda import Gpu
import matmul_gap_bench as mg

BLOCK = """def matmul(t: index, a: f32s, b: f32s, c: f32s, n: i32) -> None:
    left: f32s = shared(512)
    right: f32s = shared(512)
    tiles = n // 32
    group = t // 256
    lane = t % 256
    tx = lane % 16
    ty = lane // 16
    r0 = group // tiles * 32
    c0 = group % tiles * 32
    s00 = 0.0
    s01 = 0.0
    s10 = 0.0
    s11 = 0.0
    k0 = 0
    while k0 < n:
        left[lane] = a[(r0 + ty) * n + k0 + tx]
        left[lane + 256] = a[(r0 + ty + 16) * n + k0 + tx]
        right[lane] = b[(k0 + lane // 32) * n + c0 + lane % 32]
        right[lane + 256] = b[(k0 + lane // 32 + 8) * n + c0 + lane % 32]
        barrier()
""" + "".join(f"""        x0 = left[ty * 16 + {k}]
        x1 = left[ty * 16 + {k + 256}]
        y0 = right[{k * 32} + tx]
        y1 = right[{k * 32 + 16} + tx]
        s00 += x0 * y0
        s01 += x0 * y1
        s10 += x1 * y0
        s11 += x1 * y1
""" for k in range(16)) + """        barrier()
        k0 += 16
    c[(r0 + ty) * n + c0 + tx] = s00
    c[(r0 + ty) * n + c0 + tx + 16] = s01
    c[(r0 + ty + 16) * n + c0 + tx] = s10
    c[(r0 + ty + 16) * n + c0 + tx + 16] = s11
"""

def main():
    gpu = Gpu(0)
    for n in (1024, 2048):
        rng = np.random.default_rng(2026)
        a, b = rng.random(n * n, dtype=np.float32), rng.random(n * n, dtype=np.float32)
        da, db = gpu.alloc(a.nbytes).upload(a.view(np.uint32)), gpu.alloc(b.nbytes).upload(b.view(np.uint32))
        out = gpu.alloc(4 * n * n).zero(); scratch = gpu.alloc(4 * n * n)
        ref = gpu.alloc(4 * n * n).zero()
        base = Runner(gpu, rust_core.compile_source(mg.SYNBIT))
        base.reset_status(); base.launch(n * n, ref, (n,), [(da, a.size), (db, b.size)]); base.check(); gpu.sync()
        r = Runner(gpu, rust_core.compile_source(BLOCK))
        def go():
            r.reset_status()
            r.launch(n * n // 4, scratch, (n,), [(da, a.size), (db, b.size), (out, n * n)])
            r.check()
        ms = mg.timed(go)
        diff = int(np.count_nonzero(out.download(n * n) != ref.download(n * n)))
        four = Runner(gpu, rust_core.compile_source(nd._tiled_source("f32")))
        out4 = gpu.alloc(4 * n * n).zero()
        def go4():
            four.reset_status()
            four.launch(n * n // 16, scratch, (n, n, n), [(da, a.size), (db, b.size), (out4, n * n)])
            four.check()
        ms4 = mg.timed(go4)
        same = out4.download(n * n).tobytes() == out.download(n * n).tobytes()
        print(f"n={n} lõi mặc định 4x4 thanh ghi {ms4:.3f} ms {2.0*n**3/ms4/1e9:.2f} TFLOP/s; giống từng bit với bản chia ô: {same}")
        print(f"n={n} block2x2 {ms:.3f} ms {2.0*n**3/ms/1e9:.2f} TFLOP/s differ={diff}")

main()
