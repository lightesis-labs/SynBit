"""Phí của lệnh đợi thêm sau mỗi lần nạp (Buffer.upload).

    .venv\\Scripts\\python experiments\\ram_to_card\\upload_sync_cost.py
"""
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from synbit.cuda import Gpu

gpu = Gpu()
real = gpu.sync_stream
for words in (1, 4096, 200_000, 4_000_000):
    data = np.ones(words, np.uint32)
    buffer = gpu.alloc(data.nbytes)
    times = {"không đợi": [], "có đợi": []}
    for turn in range(400):
        for name, call in (("không đợi", lambda stream: None), ("có đợi", real)):
            gpu.sync_stream = call
            gpu.sync()  # mỗi lần đo bắt đầu khi card đã nhận xong lần trước
            start = time.perf_counter()
            buffer.upload(data)
            times[name].append((time.perf_counter() - start) * 1e6)
    buffer.free()
    print(f"{data.nbytes:>10} byte:", "  ".join(f"{name} {statistics.median(t):8.1f} µs" for name, t in times.items()))
