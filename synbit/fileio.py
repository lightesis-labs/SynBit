"""Fast path from a binary file to GPU memory.

Several threads each read one block straight into page-locked ("pinned") memory
and copy it to the card while the others keep reading; by default the OS file
cache is bypassed. Numbers: results/fileio.md.

    with FileReader(gpu) as reader:
        data, nbytes = reader.load(path)                      # whole file (or a range)
        for chunk, nbytes in reader.chunks(path, 256 << 20):  # larger than GPU memory
            ...   # launch on `chunk`; the next one is being read meanwhile

The bytes are copied as they are on disk: no parsing, no byte swapping."""
import ctypes as C
import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait

ALIGN = 4096  # offsets, sizes and addresses of unbuffered I/O; covers 512-byte sectors
DEFAULT_BLOCK = 8 << 20
DEFAULT_DEPTH = 4

if os.name == "nt":
    from ctypes import wintypes as W

    class _Overlapped(C.Structure):
        _fields_ = [("Internal", C.c_size_t), ("InternalHigh", C.c_size_t),
                    ("Offset", W.DWORD), ("OffsetHigh", W.DWORD), ("hEvent", W.HANDLE)]

    _k32 = C.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileW.restype = W.HANDLE
    _k32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
    _k32.ReadFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD), C.POINTER(_Overlapped)]
    _k32.CloseHandle.argtypes = [W.HANDLE]

    def _open(path, direct):
        # read, share read/write, open existing, sequential scan [+ no buffering]
        for flags in ([0x28000000] if direct else []) + [0x08000000]:
            handle = _k32.CreateFileW(os.fspath(path), 0x80000000, 3, None, 3, flags, None)
            if handle != W.HANDLE(-1).value:
                return handle
        raise C.WinError(C.get_last_error())

    def _read_at(handle, address, size, offset):
        ov = _Overlapped(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32)
        done = W.DWORD()
        if not _k32.ReadFile(handle, address, size, C.byref(done), C.byref(ov)):
            if C.get_last_error() != 38:  # end of file
                raise C.WinError(C.get_last_error())
        return done.value

    _close = _k32.CloseHandle
else:
    def _open(path, direct):
        if direct and hasattr(os, "O_DIRECT"):
            try:
                return os.open(path, os.O_RDONLY | os.O_DIRECT)
            except OSError:  # file system without direct I/O
                pass
        return os.open(path, os.O_RDONLY)

    def _read_at(handle, address, size, offset):
        return os.preadv(handle, [(C.c_ubyte * size).from_address(address)], offset)

    _close = os.close


def _up(n, to):
    return (n + to - 1) // to * to


class FileReader:
    """Owns `depth` pinned blocks and copy streams, reused by every call."""

    def __init__(self, gpu, block=DEFAULT_BLOCK, depth=DEFAULT_DEPTH, direct=True):
        if block <= 0 or block % ALIGN or depth < 1:
            raise ValueError(f"block must be a positive multiple of {ALIGN}, depth at least 1")
        self.gpu, self.block, self.depth, self.direct = gpu, block, depth, direct
        cu = gpu.cu
        self._ctx = C.c_void_p()
        gpu._ck(cu.cuCtxGetCurrent(C.byref(self._ctx)))
        self._pinned, self._streams = [], []
        self._lock = threading.Lock()  # one load at a time uses the pinned blocks
        self._pool = ThreadPoolExecutor(depth)
        self._loader = ThreadPoolExecutor(1)  # reads ahead for chunks()
        try:
            for _ in range(depth):
                memory, stream = C.c_void_p(), C.c_void_p()
                gpu._ck(cu.cuMemHostAlloc(C.byref(memory), C.c_size_t(block), 0))
                self._pinned.append(memory)
                # non blocking: copies overlap kernels on the default stream
                gpu._ck(cu.cuStreamCreate(C.byref(stream), 1))
                self._streams.append(stream)
        except Exception:
            self.close()
            raise

    def close(self):
        self._loader.shutdown()
        self._pool.shutdown()
        cu = self.gpu.cu
        for stream in self._streams:
            cu.cuStreamDestroy_v2(stream)
        for memory in self._pinned:
            cu.cuMemFreeHost(memory)
        self._pinned, self._streams = [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def _span(path, offset, length):
        size = os.path.getsize(path)
        length = size - offset if length is None else length
        if offset < 0 or length < 0 or offset + length > size:
            raise ValueError(f"range {offset}+{length} is outside the file ({size} bytes)")
        return length

    def load(self, path, offset=0, length=None, out=None):
        """Copy a byte range of the file to the GPU -> (Buffer, bytes read).
        `out` reuses a buffer; bytes after the range up to a whole 32-bit word are zeroed.
        Waits for earlier GPU work first, so it never overwrites data still in use."""
        length = self._span(path, offset, length)
        need = max(_up(length, 4), 4)
        if out is not None and out.nbytes < need:
            raise ValueError(f"buffer holds {out.nbytes} bytes, {need} needed")
        self.gpu.sync()
        buffer = out or self.gpu.alloc(need)
        try:
            self._load(path, offset, length, buffer)
        except BaseException:
            if out is None:
                buffer.free()
            raise
        return buffer, length

    def _load(self, path, offset, length, out):
        cu, end = self.gpu.cu, offset + length
        # Buffered reads can start after the .npy header without an extra disk block.
        first = offset // ALIGN * ALIGN if self.direct else offset
        need = max(_up(length, 4), 4)

        def work(i):
            self.gpu._ck(cu.cuCtxSetCurrent(self._ctx))
            memory, stream = self._pinned[i].value, self._streams[i]
            handle = _open(path, self.direct)
            try:
                for pos in range(first + i * self.block, end, self.depth * self.block):
                    stop, start = min(pos + self.block, end), max(pos, offset)
                    want, got = stop - pos, 0
                    size = _up(want, ALIGN) if self.direct else want
                    while got < want:
                        n = _read_at(handle, memory + got, size - got, pos + got)
                        got += n
                        if not n or (self.direct and got < want and got % ALIGN):
                            raise OSError(f"{path}: file ended early (changed while reading?)")
                    self.gpu._ck(cu.cuMemcpyHtoDAsync_v2(
                        C.c_uint64(out.ptr.value + start - offset), C.c_void_p(memory + start - pos),
                        C.c_size_t(stop - start), stream))
                    self.gpu._ck(cu.cuStreamSynchronize(stream))
            finally:
                _close(handle)

        with self._lock:
            if need > length:
                self.gpu._ck(cu.cuMemsetD8_v2(C.c_uint64(out.ptr.value + length), 0, C.c_size_t(need - length)))
                self.gpu.sync_stream(None)  # a memset does not wait; the reader may use another stream
            workers = min(self.depth, -(-(end - first) // self.block))
            jobs = [self._pool.submit(work, i) for i in range(workers)]
            wait(jobs)  # every thread is done with the buffers before an error surfaces
            for job in jobs:
                job.result()

    def chunks(self, path, chunk_bytes, offset=0, length=None):
        """Yield (Buffer, bytes) over the range in pieces of chunk_bytes (a multiple of 4,
        so 32-bit items are never split). Two GPU buffers take turns: while the caller
        computes on one, the other is filled. A yielded buffer is only valid until the
        next one is requested."""
        if chunk_bytes <= 0 or chunk_bytes % 4:
            raise ValueError("chunk_bytes must be a positive multiple of 4")
        length = self._span(path, offset, length)
        if not length:
            return
        starts = range(offset, offset + length, chunk_bytes)
        buffers = []
        pending = None

        def size(k):
            return min(chunk_bytes, offset + length - starts[k])

        def fill(k):
            self.gpu._ck(self.gpu.cu.cuCtxSetCurrent(self._ctx))
            self._load(path, starts[k], size(k), buffers[k % 2])

        try:
            for _ in range(min(2, len(starts))):
                buffers.append(self.gpu.alloc(_up(min(chunk_bytes, length), 4)))
            self.gpu.sync()
            pending = self._loader.submit(fill, 0)
            for k in range(len(starts)):
                pending.result()
                if k + 1 < len(starts):
                    self.gpu.sync()  # the caller's kernels on the buffer about to be refilled
                    pending = self._loader.submit(fill, k + 1)
                yield buffers[k % 2], size(k)
        finally:
            if pending is not None:
                wait([pending])
            self.gpu.sync()
            for buffer in buffers:
                buffer.free()
