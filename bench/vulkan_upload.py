"""Vulkan: gửi một mảng lên card vào bộ đệm cũ (cùng độ dài) so với cấp mới mỗi lần. Xem results/chunk_sweep.md."""
import sys, time, statistics
import numpy as np
sys.path.insert(0, "H:/SynBit")
from synbit import blocks
dev = blocks._open_card("vulkan", 0)
for words in (1 << 22, 1 << 24):
    x = np.random.default_rng(1).integers(0, 1 << 31, words, dtype=np.uint32)
    same, fresh = [], []
    i = dev.shared._new(4 * words); dev._call("upload", x, id=i)
    for r in range(8):
        t = time.perf_counter(); dev._call("upload", x, id=i); same.append(time.perf_counter() - t)
    dev._call("free", id=i)
    for r in range(8):
        j = dev.shared._new(4 * words)
        t = time.perf_counter(); dev._call("upload", x, id=j); fresh.append(time.perf_counter() - t)
        t2 = time.perf_counter(); dev._call("free", id=j); f = time.perf_counter() - t2
    m = lambda a: statistics.median(a) * 1e3
    print(f"{words>>20}M từ ({words*4>>20} MB): ghi vào bộ đệm cũ {m(same):.1f} ms ({words*4/m(same)/1e6:.1f} GB/s) | cấp mới mỗi lần {m(fresh):.1f} ms ({words*4/m(fresh)/1e6:.1f} GB/s), trả {f*1e3:.1f} ms")
