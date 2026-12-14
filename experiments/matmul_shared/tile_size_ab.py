"""So TILE=4 với các TILE lớn hơn (6, 7, 8; cần định dạng chương trình v6, tới 256 thanh ghi) của lõi nhân ma trận mặc định qua đường `@` (gồm tải kết quả), CUDA và Vulkan, xen kẽ 3 vòng.
Chạy: .venv-duel\\Scripts\\python experiments\\matmul_shared\\tile_size_ab.py"""
import os, sys, time
from unittest import mock
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from synbit import array as sa, ndarray as nd

rng = np.random.default_rng(2026)
for backend in ("gpu", "vulkan"):
    for n in (1024, 1500, 2048, 3000):
        x, y = rng.random((n, n), dtype=np.float32), rng.random((n, n), dtype=np.float32)
        TILES = (4, 6, 7, 8)
        times = {t: [] for t in TILES}; outs = {}
        for round_ in range(3):
            for tile in (TILES if round_ % 2 == 0 else TILES[::-1]):
                with mock.patch.object(nd, "TILE", tile), mock.patch.object(nd, "TILED_CELLS", 1), \
                        sa.Context(backend, verify=False) as ctx:
                    a, b = nd.asarray(x, context=ctx), nd.asarray(y, context=ctx)
                    (a @ b).to_numpy()
                    ts = []
                    for _ in range(9):
                        t0 = time.perf_counter(); out = (a @ b).to_numpy(); ts.append((time.perf_counter() - t0) * 1000)
                    times[tile].append(float(np.median(ts))); outs[tile] = out
        same = all(outs[4].tobytes() == outs[t].tobytes() for t in TILES)
        line = ", ".join(f"TILE={t} {np.median(times[t]):.2f} ms" for t in TILES)
        print(f"{backend} n={n}: {line}, giống từng bit={same}")
