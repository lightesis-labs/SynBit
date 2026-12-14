"""Measure the machine's real ceilings: disk, CPU RAM, CPU<->GPU link, GPU memory,
and disk -> GPU end to end. Windows only (unbuffered file I/O).

    python bench/bandwidth.py --dirs <folder on disk 1> <folder on disk 2> ...

Each folder gets a temporary file that is removed afterwards."""
import argparse
import ctypes as C
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from ctypes import wintypes as W

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from synbit.cuda import Gpu  # noqa: E402

MB, GB = 1 << 20, 10 ** 9
BLOCK = 8 * MB

# None elsewhere: other scripts import this module on Linux without running the measurements
k32 = C.WinDLL("kernel32", use_last_error=True) if os.name == "nt" else None
if k32:
    k32.CreateFileW.restype = W.HANDLE
    k32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
    k32.VirtualAlloc.restype = C.c_void_p
    k32.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, W.DWORD, W.DWORD]
    k32.CloseHandle.argtypes = [W.HANDLE]


class Overlapped(C.Structure):
    _fields_ = [("Internal", C.c_size_t), ("InternalHigh", C.c_size_t),
                ("Offset", W.DWORD), ("OffsetHigh", W.DWORD), ("hEvent", W.HANDLE)]


if k32:
    k32.ReadFile.argtypes = k32.WriteFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD),
                                                      C.POINTER(Overlapped)]


def aligned(n):
    """Page aligned memory, as unbuffered I/O requires."""
    p = k32.VirtualAlloc(None, n, 0x3000, 4)
    if not p:
        raise C.WinError(C.get_last_error())
    return p


def open_direct(path, write=False):
    """Handle that bypasses the OS file cache."""
    flags = 0x20000000 | 0x08000000 | (0x80000000 if write else 0)  # no buffering, sequential, write through
    h = k32.CreateFileW(path, 0x40000000 if write else 0x80000000, 3, None, 2 if write else 3, flags, None)
    if h == W.HANDLE(-1).value:
        raise C.WinError(C.get_last_error())
    return h


def transfer(fn, handle, ptr, size, offset):
    ov = Overlapped(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32)
    done = W.DWORD()
    if not fn(handle, ptr, size, C.byref(done), C.byref(ov)) or done.value != size:
        raise C.WinError(C.get_last_error())


def parallel(n, work):
    errors = []

    def run(i):
        try:
            work(i)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return time.perf_counter() - start


def disk_write(path, size):
    buf = aligned(BLOCK)
    data = os.urandom(BLOCK)
    C.memmove(buf, data, BLOCK)
    h = open_direct(path, write=True)
    start = time.perf_counter()
    for off in range(0, size, BLOCK):
        transfer(k32.WriteFile, h, buf, BLOCK, off)
    elapsed = time.perf_counter() - start
    k32.CloseHandle(h)
    return size / elapsed / GB


def disk_read(path, size, depth):
    bufs = [aligned(BLOCK) for _ in range(depth)]

    def work(i):
        h = open_direct(path)
        for off in range(i * BLOCK, size, depth * BLOCK):
            transfer(k32.ReadFile, h, bufs[i], BLOCK, off)
        k32.CloseHandle(h)

    return size / parallel(depth, work) / GB


def cached_read(path, size):
    buf = bytearray(BLOCK)
    for _ in range(2):  # the first pass fills the OS cache
        start = time.perf_counter()
        with open(path, "rb", buffering=0) as f:
            while f.readinto(buf):
                pass
        elapsed = time.perf_counter() - start
    return size / elapsed / GB


def ram_copy(threads, size=256 * MB, repeat=8):
    pairs = [(np.ones(size // threads, np.uint8), np.zeros(size // threads, np.uint8)) for _ in range(threads)]
    for a, b in pairs:
        b[:] = 1  # touch pages before timing

    def work(i):
        a, b = pairs[i]
        for _ in range(repeat):
            np.copyto(b, a)  # ctypes.memmove is about 2x slower here

    return pairs[0][0].nbytes * threads * repeat / parallel(threads, work) / GB


def median_time(fn, repeat):
    fn()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def pinned(gpu, n):
    p = C.c_void_p()
    gpu._ck(gpu.cu.cuMemHostAlloc(C.byref(p), C.c_size_t(n), 0))
    return p


def smi(fields):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[0]


def cpu_busy(seconds=2.0):
    """Percent of all CPU time used by everything on the machine."""
    def times():
        idle, kernel, user = (W.FILETIME() for _ in range(3))
        k32.GetSystemTimes(C.byref(idle), C.byref(kernel), C.byref(user))
        value = lambda f: f.dwHighDateTime << 32 | f.dwLowDateTime
        return value(idle), value(kernel) + value(user)  # kernel time includes idle

    i0, t0 = times()
    time.sleep(seconds)
    i1, t1 = times()
    return round(100 * (1 - (i1 - i0) / (t1 - t0)))


def link(gpu):
    cu, n = gpu.cu, 256 * MB
    dev = gpu.alloc(n)
    pageable = np.ones(n, np.uint8)
    pin = pinned(gpu, n)
    C.memset(pin, 1, n)
    hosts = {"pageable": C.c_void_p(pageable.ctypes.data), "pinned": pin}
    rows = []
    for size in (4096, 64 * 1024, MB, 16 * MB, n):
        row = {"bytes": size}
        for kind, host in hosts.items():
            for name, call in (("to_gpu", lambda: cu.cuMemcpyHtoD_v2(dev.ptr, host, C.c_size_t(size))),
                               ("from_gpu", lambda: cu.cuMemcpyDtoH_v2(host, dev.ptr, C.c_size_t(size)))):
                t = median_time(lambda: gpu._ck(call()), 9 if size == n else 101)
                row[f"{kind}_{name}_GBs"] = size / t / GB
        rows.append(row)

    # link generation drops when idle, so sample it while copying
    stop = threading.Event()

    def busy():
        gpu._ck(cu.cuCtxSetCurrent(ctx))
        while not stop.is_set():
            gpu._ck(cu.cuMemcpyHtoD_v2(dev.ptr, pin, C.c_size_t(n)))

    ctx = C.c_void_p()
    gpu._ck(cu.cuCtxGetCurrent(C.byref(ctx)))
    t = threading.Thread(target=busy)
    t.start()
    time.sleep(0.5)
    loaded = smi("pcie.link.gen.current,pcie.link.width.current")
    stop.set()
    t.join()
    dev.free()
    gpu._ck(cu.cuMemFreeHost(pin))
    return rows, loaded


# Each thread xors 16-byte items i, i+stride, ... (PTX, so no CUDA compiler is needed).
READ_KERNEL = """
.version 7.0
.target sm_80
.address_size 64
.visible .entry read_sum(.param .u64 data, .param .u32 n, .param .u64 out)
{
  .reg .u64 %rd<4>;
  .reg .u32 %r<12>;
  .reg .pred %p<2>;
  ld.param.u64 %rd0, [data];
  ld.param.u32 %r0, [n];
  ld.param.u64 %rd1, [out];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mad.lo.u32 %r4, %r1, %r2, %r3;
  mov.u32 %r5, %nctaid.x;
  mul.lo.u32 %r5, %r5, %r2;
  mov.u32 %r6, 0;
LOOP:
  setp.ge.u32 %p0, %r4, %r0;
  @%p0 bra DONE;
  mul.wide.u32 %rd2, %r4, 16;
  add.u64 %rd3, %rd0, %rd2;
  ld.global.v4.u32 {%r7, %r8, %r9, %r10}, [%rd3];
  xor.b32 %r6, %r6, %r7;
  xor.b32 %r6, %r6, %r8;
  xor.b32 %r6, %r6, %r9;
  xor.b32 %r6, %r6, %r10;
  add.u32 %r4, %r4, %r5;
  bra LOOP;
DONE:
  setp.ne.u32 %p1, %r6, 305419896;
  @%p1 bra END;
  st.global.u32 [%rd1], %r6;
END:
  ret;
}
"""


def gpu_side(gpu):
    cu, n = gpu.cu, 1024 * MB
    a, b, out = gpu.alloc(n), gpu.alloc(n), gpu.alloc(4)
    a.zero(), b.zero()

    def copy():
        gpu._ck(cu.cuMemcpyDtoD_v2(b.ptr, a.ptr, C.c_size_t(n)))
        gpu.sync()

    fn = gpu.load_ptx(READ_KERNEL, "read_sum")

    def read():
        gpu.launch(fn, 1 << 16, [a, C.c_uint32(n // 16), out])
        gpu.sync()

    result = {"copy_read_plus_write_GBs": 2 * n / median_time(copy, 15) / GB,
              "kernel_read_GBs": n / median_time(read, 15) / GB}

    word = C.c_uint32()

    def launch():
        gpu.launch(fn, 1, [a, C.c_uint32(0), out], block=1)
        gpu.sync()

    result["latency_us"] = {
        "to_gpu_4B": 1e6 * median_time(lambda: gpu._ck(cu.cuMemcpyHtoD_v2(out.ptr, C.byref(word), C.c_size_t(4))), 1001),
        "from_gpu_4B": 1e6 * median_time(lambda: gpu._ck(cu.cuMemcpyDtoH_v2(C.byref(word), out.ptr, C.c_size_t(4))), 1001),
        "empty_kernel_and_wait": 1e6 * median_time(launch, 1001),
    }
    a.free(), b.free(), out.free()
    return result


def disk_to_gpu(gpu, path, size, depth=4):
    """Naive: read everything, then copy. Overlapped: each thread reads a block
    into pinned memory and copies it while the other threads keep reading."""
    cu = gpu.cu
    dev = gpu.alloc(size)
    ctx = C.c_void_p()
    gpu._ck(cu.cuCtxGetCurrent(C.byref(ctx)))

    whole = aligned(size)
    C.memset(whole, 0, size)
    start = time.perf_counter()
    h = open_direct(path)
    for off in range(0, size, BLOCK):
        transfer(k32.ReadFile, h, whole + off, BLOCK, off)
    k32.CloseHandle(h)
    gpu._ck(cu.cuMemcpyHtoD_v2(dev.ptr, C.c_void_p(whole), C.c_size_t(size)))
    naive = size / (time.perf_counter() - start) / GB
    k32.VirtualFree.argtypes = [C.c_void_p, C.c_size_t, W.DWORD]
    k32.VirtualFree(whole, 0, 0x8000)

    bufs = [pinned(gpu, BLOCK) for _ in range(depth)]

    def work(i):
        gpu._ck(cu.cuCtxSetCurrent(ctx))
        stream = C.c_void_p()
        gpu._ck(cu.cuStreamCreate(C.byref(stream), 0))
        h = open_direct(path)
        for off in range(i * BLOCK, size, depth * BLOCK):
            transfer(k32.ReadFile, h, bufs[i], BLOCK, off)
            gpu._ck(cu.cuMemcpyHtoDAsync_v2(C.c_uint64(dev.ptr.value + off), bufs[i], C.c_size_t(BLOCK), stream))
            gpu._ck(cu.cuStreamSynchronize(stream))
        k32.CloseHandle(h)
        cu.cuStreamDestroy_v2(stream)

    overlapped = size / parallel(depth, work) / GB
    for p in bufs:
        gpu._ck(cu.cuMemFreeHost(p))
    dev.free()
    return {"naive_GBs": naive, "overlapped_GBs": overlapped}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", default=[tempfile.gettempdir(), ROOT])
    ap.add_argument("--size-mb", type=int, default=2048)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "bandwidth.json"))
    args = ap.parse_args()
    size = args.size_mb * MB // BLOCK * BLOCK

    gpu = Gpu()
    report = {"gpu": gpu.name, "driver": smi("driver_version"),
              "gpu_load_before": smi("utilization.gpu,memory.used"), "cpu_busy_before_pct": cpu_busy(),
              "file_bytes": size}
    report["ram_copy_GBs"] = {str(t): ram_copy(t) for t in (1, 4, 8)}
    rows, loaded = link(gpu)
    report["link"], report["pcie_gen_width_under_load"] = rows, loaded
    report["gpu_memory"] = gpu_side(gpu)
    report["disks"] = []
    for folder in args.dirs:
        fd, path = tempfile.mkstemp(prefix="bandwidth_", suffix=".bin", dir=folder)
        os.close(fd)
        try:
            d = {"dir": folder, "write_GBs": disk_write(path, size)}
            d["read_GBs_by_depth"] = {str(n): statistics.median(disk_read(path, size, n) for _ in range(3))
                                      for n in (1, 4, 8)}
            d["cached_read_GBs"] = cached_read(path, size)
            runs = [disk_to_gpu(gpu, path, size) for _ in range(3)]
            d["to_gpu"] = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
            report["disks"].append(d)
        finally:
            os.remove(path)
    report["cpu_busy_after_pct"] = cpu_busy()
    with open(args.out, "w", encoding="utf8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
