"""Is it worth pinning an ordinary array in place for ONE upload?

Per size: copy from an ordinary NumPy array as is (pageable), versus register it in place
(cuMemHostRegister), copy, unregister. Also the copy alone once pinned. Medians of REPS.
Run: python experiments/ram_to_card/register_oneshot.py"""
import ctypes as C
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from synbit.cuda import Buffer, Gpu  # noqa: E402

MB, REPS = 1 << 20, 11
g = Gpu()
cu = g.cu


def med(fn):
    ts = []
    for _ in range(REPS + 1):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[1:]) * 1e3


print(g.name, "(ms; GB/s)")
print(f"{'size':>8} {'pageable':>16} {'register+copy+unreg':>22} {'register':>10} {'copy pinned':>14} {'unreg':>7}")
for size in (1, 4, 16, 64, 256, 1024):
    n = size * MB
    a = np.random.default_rng(3).integers(0, 2**32, n // 4, dtype=np.uint32)
    ptr, dev = C.c_void_p(a.ctypes.data), Buffer(g, n)
    copy = lambda: g._ck(cu.cuMemcpyHtoD_v2(dev.ptr, ptr, C.c_size_t(n)))
    reg = lambda: g._ck(cu.cuMemHostRegister_v2(ptr, C.c_size_t(n), 0))
    unreg = lambda: g._ck(cu.cuMemHostUnregister(ptr))
    pageable = med(copy)

    def all_three():
        reg(), copy(), unreg()

    one = med(all_three)
    t_reg = med(lambda: (reg(), unreg()))
    reg()
    pinned, _ = med(copy), None
    unreg()
    t_un = med(lambda: (reg(), unreg())) - 0  # register+unregister; unregister alone = this - register
    f = lambda ms: f"{ms:7.2f} {n / ms / 1e6:5.1f}"
    print(f"{size:>6}MB {f(pageable):>16} {f(one):>22} {t_reg:10.2f} {f(pinned):>14}")
    dev.free()
