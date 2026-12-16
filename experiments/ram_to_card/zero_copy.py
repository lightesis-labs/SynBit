"""Can the card read host RAM directly (no copy) faster than copy-then-read?

One pass over `n` bytes (XOR of every word), five ways. Medians of REPS runs; every way must
give the same XOR. Run: python experiments/ram_to_card/zero_copy.py [MB ...]"""
import ctypes as C
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from synbit.cuda import Buffer, Gpu  # noqa: E402

MB, REPS = 1 << 20, 9
SRC = r'''
extern "C" __global__ void fold(const uint4* x, unsigned long long n, unsigned int* out) {
    unsigned int acc = 0;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        uint4 v = x[i];  // 16-byte loads: the widest the card issues, fewest requests over PCIe
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    for (int o = 16; o; o >>= 1) acc ^= __shfl_xor_sync(0xffffffff, acc, o);
    if ((threadIdx.x & 31) == 0) atomicXor(out, acc);
}'''


def timed(fn):
    ts = []
    for _ in range(REPS + 1):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[1:]) * 1e3  # first run warms up


def main(sizes):
    g = Gpu()
    cu, fold = g.cu, g.compile(SRC, "fold")
    out = Buffer(g, 4)
    print(f"{g.name}")
    for size in sizes:
        n = size * MB
        words = n // 4
        data = np.random.default_rng(5).integers(0, 2**32, words, dtype=np.uint32)
        want = int(np.bitwise_xor.reduce(data))

        def run(ptr, threads=1 << 20):
            out.zero()
            g.launch(fold, threads, [C.c_void_p(ptr), C.c_uint64(words // 4), out], block=256)
            g.sync()

        def result():
            return int(out.download(1)[0])

        dev = Buffer(g, n)
        pin = C.c_void_p()
        g._ck(cu.cuMemHostAlloc(C.byref(pin), C.c_size_t(n), 2))  # 2 = device-mapped
        np.ctypeslib.as_array((C.c_uint32 * words).from_address(pin.value))[:] = data
        rows = {}

        def pageable():
            g._ck(cu.cuMemcpyHtoD_v2(dev.ptr, data.ctypes.data_as(C.c_void_p), C.c_size_t(n)))
            run(dev.ptr.value)

        def pinned_copy():
            g._ck(cu.cuMemcpyHtoD_v2(dev.ptr, pin, C.c_size_t(n)))
            run(dev.ptr.value)

        def resident():
            run(dev.ptr.value)

        def zero_copy_pinned():
            run(pin.value)

        reg = data.copy()  # an ordinary NumPy array, registered in place

        def zero_copy_registered(with_register):
            if with_register:
                g._ck(cu.cuMemHostRegister_v2(C.c_void_p(reg.ctypes.data), C.c_size_t(n), 2))
            dptr = C.c_uint64()
            g._ck(cu.cuMemHostGetDevicePointer_v2(C.byref(dptr), C.c_void_p(reg.ctypes.data), 0))
            run(dptr.value)
            if with_register:
                g._ck(cu.cuMemHostUnregister(C.c_void_p(reg.ctypes.data)))

        for label, fn in [("pageable copy + read", pageable), ("pinned copy + read", pinned_copy)]:
            rows[label] = timed(fn)
            assert result() == want, label
        g._ck(cu.cuMemcpyHtoD_v2(dev.ptr, pin, C.c_size_t(n)))
        rows["already on card (read only)"] = timed(resident)
        assert result() == want
        rows["zero-copy, pinned memory"] = timed(zero_copy_pinned)
        assert result() == want
        rows["zero-copy, registered array (incl. register)"] = timed(lambda: zero_copy_registered(True))
        assert result() == want
        g._ck(cu.cuMemHostRegister_v2(C.c_void_p(reg.ctypes.data), C.c_size_t(n), 2))
        rows["zero-copy, array registered once"] = timed(lambda: zero_copy_registered(False))
        assert result() == want
        g._ck(cu.cuMemHostUnregister(C.c_void_p(reg.ctypes.data)))
        print(f"\n{size} MB   (ms, median of {REPS}; GB/s = bytes / time)")
        for k, v in rows.items():
            print(f"  {k:46s} {v:8.2f} ms  {n / v / 1e6:6.1f} GB/s")
        cu.cuMemFreeHost(pin)
        dev.free()


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [64, 256])
