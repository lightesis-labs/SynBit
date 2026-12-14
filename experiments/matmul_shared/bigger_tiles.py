"""Thử lõi nhân ma trận mỗi luồng khối TILE x TILE với TILE lớn hơn 4: có dịch được không (giới hạn 64 thanh ghi), có nhanh hơn không.
Chạy: .venv-duel\\Scripts\\python experiments\\matmul_shared\\bigger_tiles.py"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "bench"))
from synbit import rust_core, ndarray as nd
from synbit.backends import Runner
from synbit.cuda import Gpu
import matmul_gap_bench as mg

gpu = Gpu(0)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
rng = np.random.default_rng(2026)
a, b = rng.random(n * n, dtype=np.float32), rng.random(n * n, dtype=np.float32)
da, db = gpu.alloc(a.nbytes).upload(a.view(np.uint32)), gpu.alloc(b.nbytes).upload(b.view(np.uint32))
scratch = gpu.alloc(4 * n * n)
want = None
for tile in (4, 5, 6, 7, 8):
    nd.TILE = tile
    try:
        program = rust_core.compile_source(nd._tiled_source("f32"))
    except Exception as e:
        print(f"TILE={tile}: không dịch được: {str(e)[:90]}")
        continue
    r = Runner(gpu, program)
    out = gpu.alloc(4 * n * n).zero()
    threads = (-(-n // tile)) ** 2
    def go():
        r.reset_status(); r.launch(threads, scratch, (n, n, n), [(da, a.size), (db, b.size), (out, n * n)]); r.check()
    ms = mg.timed(go)
    got = out.download(n * n).copy()
    want = got if want is None else want
    print(f"TILE={tile}: {program.n_regs} thanh ghi, {ms:.3f} ms, {2.0*n**3/ms/1e9:.2f} TFLOP/s, giống TILE=4: {got.tobytes()==want.tobytes()}")
