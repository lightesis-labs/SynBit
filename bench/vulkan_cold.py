"""Streaming from a file that is not in the operating system's file cache (Windows).

Before every timed run the file is made cold: each aligned block is read and written back
unchanged through a handle opened without the cache (FILE_FLAG_NO_BUFFERING). Windows drops
a range from the file cache when it is written that way, so the content stays the same and
the next read has to come from the disk. This needs no administrator rights; the last
partial block (under 4 KiB) may stay cached. A plain single-thread read after each eviction
is timed too, to show the disk speed and that the eviction worked.

    python bench/vulkan_cold.py [folder] [reps] [aheads]

`aheads` (for example 1,2,4) times the Vulkan path once per number of chunks read ahead,
with the AHEAD_BYTES cap lifted; without it the path runs with the defaults.
Result: results/chunk_sweep.md ("Tệp nguội")."""
import ctypes
import gc
import shutil
import statistics
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synbit import streaming  # noqa: E402
from synbit.blocks import Flow  # noqa: E402

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else None
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
AHEADS = [int(k) for k in sys.argv[3].split(",")] if len(sys.argv) > 3 else []
FLOW = Flow("i32").filter("x > 0")
BLOCK = 16 << 20

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileW.restype = wintypes.HANDLE
kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                 wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
kernel32.VirtualAlloc.restype = ctypes.c_void_p
kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
kernel32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
kernel32.WriteFile.argtypes = kernel32.ReadFile.argtypes
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


class Overlapped(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]


def evict(path):
    """Rewrites the file's aligned blocks without the cache, which drops them from it."""
    gc.collect()  # a mapped view left open would keep the pages
    handle = kernel32.CreateFileW(str(path), 0xC0000000, 3, None, 3, 0x20000000 | 0x80000000, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        raise OSError(ctypes.get_last_error(), "CreateFileW", str(path))
    buffer = kernel32.VirtualAlloc(None, BLOCK, 0x3000, 0x04)
    try:
        size = Path(path).stat().st_size // 4096 * 4096
        for start in range(0, size, BLOCK):
            length = min(BLOCK, size - start)
            for call in (kernel32.ReadFile, kernel32.WriteFile):
                where = Overlapped(Offset=start & 0xFFFFFFFF, OffsetHigh=start >> 32)
                done = wintypes.DWORD()
                if not call(handle, buffer, length, ctypes.byref(done), ctypes.byref(where)) or done.value != length:
                    raise OSError(ctypes.get_last_error(), call.__name__, str(path))
    finally:
        kernel32.VirtualFree(buffer, 0, 0x8000)
        kernel32.CloseHandle(handle)


def plain_read(path):
    out = np.empty(Path(path).stat().st_size, np.uint8)
    with open(path, "rb", buffering=0) as f:
        f.readinto(memoryview(out))
    return int(out[-1])


def memmap_route(path):
    mapped = np.load(path, mmap_mode="r")
    try:
        return streaming.reduce(FLOW, mapped, "add", backend="vulkan")
    finally:
        del mapped


def main():
    folder = Path(tempfile.mkdtemp(dir=FOLDER))
    try:
        rng = np.random.default_rng(7)
        for n in (1 << 26, 1 << 28):
            path = folder / f"i{n}.npy"
            np.save(path, rng.integers(-1000, 1000, n, dtype=np.int32))
            routes = {
                "plain read": lambda: plain_read(path),
                "vulkan path": lambda: streaming.reduce(FLOW, path, "add", backend="vulkan"),
                "vulkan direct": lambda: streaming.reduce(FLOW, path, "add", backend="vulkan", direct=True),
                "vulkan memmap": lambda: memmap_route(path),
                "cuda path": lambda: streaming.reduce(FLOW, path, "add", backend="gpu"),
            }
            if AHEADS:
                streaming.AHEAD_BYTES = 1 << 40
                del routes["vulkan path"], routes["vulkan direct"], routes["vulkan memmap"]
                for k in AHEADS:
                    routes[f"vulkan ahead={k}"] = (
                        lambda k=k: streaming.reduce(FLOW, path, "add", backend="vulkan", ahead=k))
            warm = {}
            for key, route in routes.items():
                route()  # kernels built, file cached
                start = time.perf_counter()
                route()
                warm[key] = (time.perf_counter() - start) * 1e3
            cold = {k: [] for k in routes}
            values = {}
            for _ in range(REPS):
                for key, route in routes.items():
                    evict(path)
                    start = time.perf_counter()
                    values[key] = route()
                    cold[key].append((time.perf_counter() - start) * 1e3)
            same = len({float(values[k]) for k in routes if k != "plain read"}) == 1
            print(f"{n >> 20}M rows ({path.stat().st_size >> 20} MiB) in {folder.drive}")
            for key in routes:
                print(f"  {key:16s} cold {statistics.median(cold[key]):6.0f} ms "
                      f"({min(cold[key]):.0f}-{max(cold[key]):.0f})   warm {warm[key]:5.0f} ms")
            print(f"  same result on every route: {same}", flush=True)
            path.unlink()
    finally:
        gc.collect()
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
