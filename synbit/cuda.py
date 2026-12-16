"""Minimal CUDA access: the driver DLL that ships with the NVIDIA driver, plus
NVRTC from pip. No CUDA Toolkit or Visual Studio needed."""
import ctypes as C
import glob
import os
import sys
import threading
import weakref

import numpy as np


class CudaError(RuntimeError):
    pass


def _load_nvrtc():
    root = os.path.join(sys.prefix, "Lib" if os.name == "nt" else "lib")
    pattern = "nvrtc64_*.dll" if os.name == "nt" else "libnvrtc.so*"
    hits = [h for h in glob.glob(os.path.join(root, "**", "cuda_nvrtc", "*", pattern), recursive=True)
            if ".alt." not in h]
    if not hits:
        raise CudaError("NVRTC not found: pip install nvidia-cuda-nvrtc-cu12")
    if os.name == "nt":
        os.add_dll_directory(os.path.dirname(hits[0]))
        os.environ["PATH"] = os.path.dirname(hits[0]) + os.pathsep + os.environ["PATH"]
    return C.CDLL(hits[0])


class _PinnedDownloads:
    """Giữ lại vùng nhớ tải về. Hạn mức tính cả các mảng người gọi còn giữ."""

    def __init__(self, cu):
        self.cu = cu
        self.limit = int(os.getenv("SYNBIT_PINNED_MB", "128")) * 1024**2
        self.used = 0
        self.idle = []
        self.lock = threading.Lock()

    def _put(self, size, ptr):
        with self.lock:
            self.idle.append((size, ptr))

    def __del__(self):
        for _, ptr in getattr(self, "idle", ()):
            self.cu.cuMemFreeHost(ptr)

    def array(self, count, dtype):
        n = count * dtype.itemsize
        if not 256 * 1024 <= n <= self.limit:
            return np.empty(count, dtype)
        with self.lock:
            for i, (size, ptr) in enumerate(self.idle):
                if size >= n:
                    self.idle.pop(i)
                    break
            else:
                while self.idle and self.used + n > self.limit:
                    size, ptr = self.idle.pop()
                    self.cu.cuMemFreeHost(ptr)
                    self.used -= size
                if self.used + n > self.limit:
                    return np.empty(count, dtype)
                size, ptr = n, C.c_void_p()
                status = self.cu.cuMemHostAlloc(C.byref(ptr), C.c_size_t(size), 0)
                if status == 2:  # CUDA_ERROR_OUT_OF_MEMORY
                    return np.empty(count, dtype)
                if status:
                    raise CudaError(f"cuMemHostAlloc: CUDA error {status}")
                self.used += size
        # Gắn vòng đời vào bộ nhớ gốc để các lát cắt NumPy vẫn giữ được dữ liệu.
        owner = (C.c_ubyte * n).from_address(ptr.value)
        owner._synbit_pinned = True
        weakref.finalize(owner, self._put, size, ptr).atexit = False
        return np.ndarray(count, dtype, buffer=owner)


def _is_pinned(a):
    while isinstance(a, (np.ndarray, memoryview)):
        a = a.obj if isinstance(a, memoryview) else a.base
    return getattr(a, "_synbit_pinned", False)


_INVALID_VALUE = 1  # CUDA_ERROR_INVALID_VALUE


class Buffer:
    def __init__(self, gpu, nbytes):
        self.gpu, self.nbytes = gpu, max(int(nbytes), 4)
        self.ptr = C.c_uint64()
        gpu._ck(gpu.cu.cuMemAlloc_v2(C.byref(self.ptr), C.c_size_t(self.nbytes)))

    def upload(self, a):
        a = np.ascontiguousarray(a)
        if a.nbytes:
            src, size = a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes)
            if self.gpu._pin_for_upload(a):
                try:
                    code = self.gpu.cu.cuMemcpyHtoD_v2(self.ptr, src, size)
                finally:
                    self.gpu.cu.cuMemHostUnregister(src)
                    self.gpu._pin_lock.release()
            else:
                code = self.gpu.cu.cuMemcpyHtoD_v2(self.ptr, src, size)
            if code == _INVALID_VALUE:
                # Another thread has part of this range pinned: the driver refuses a copy that starts
                # inside a pinned range and ends after it. A private copy overlaps nobody's.
                own = a.copy()
                code = self.gpu.cu.cuMemcpyHtoD_v2(self.ptr, own.ctypes.data_as(C.c_void_p), size)
            self.gpu._ck(code)
            # A copy from ordinary memory may return while the card is still receiving it (the bytes
            # only reached the driver's staging area). Work on other streams does not wait for the
            # default stream, so it would read the old content: wait here.
            self.gpu.sync_stream(None)
        return self

    def upload_in_order(self, a, stream=None):
        """Like upload, but queued behind earlier launches (of `stream`) instead of waiting for them.
        Dùng bản sao thường nếu đầu vào là kết quả tải về đã ghim."""
        a = np.ascontiguousarray(a)
        if a.nbytes:
            if _is_pinned(a):
                a = a.copy()
            code = self.gpu.cu.cuMemcpyHtoDAsync_v2(
                self.ptr, a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes), stream)
            if code == _INVALID_VALUE:  # part of the range is pinned by another thread: see upload
                own = a.copy()
                self.gpu._ck(self.gpu.cu.cuMemcpyHtoDAsync_v2(
                    self.ptr, own.ctypes.data_as(C.c_void_p), C.c_size_t(own.nbytes), stream))
                self.gpu.sync_stream(stream)  # before `own` goes away
            else:
                self.gpu._ck(code)
        return self

    def download(self, count, dtype=np.uint32, stream=None):
        """Copy back; with `stream`, after the work already queued on it (and only that)."""
        count, dtype = int(count), np.dtype(dtype)
        if count < 0 or count * dtype.itemsize > self.nbytes or dtype.hasobject:
            raise ValueError("invalid CUDA download size or dtype")
        a = self.gpu._downloads.array(count, dtype)
        if stream is None:
            self.gpu._ck(self.gpu.cu.cuMemcpyDtoH_v2(a.ctypes.data_as(C.c_void_p), self.ptr, C.c_size_t(a.nbytes)))
        else:
            self.gpu._ck(self.gpu.cu.cuMemcpyDtoHAsync_v2(
                a.ctypes.data_as(C.c_void_p), self.ptr, C.c_size_t(a.nbytes), stream))
            self.gpu.sync_stream(stream)
        return a

    def zero(self, stream=None):
        if stream is None:
            self.gpu._ck(self.gpu.cu.cuMemsetD8_v2(self.ptr, 0, C.c_size_t(self.nbytes)))
        else:
            self.gpu._ck(self.gpu.cu.cuMemsetD8Async(self.ptr, 0, C.c_size_t(self.nbytes), stream))
        return self

    def free(self):
        if self.ptr.value:
            self.gpu.cu.cuMemFree_v2(self.ptr)
            self.ptr.value = 0


def _driver():
    return C.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")


def device_names():
    """Names of the CUDA cards this process can see (CUDA_VISIBLE_DEVICES applies), in the order
    of their indexes. No context is made on any of them."""
    cu = _driver()

    def ck(code):
        if code:
            raise CudaError(f"CUDA error {code} while listing cards")

    ck(cu.cuInit(0))
    count, dev = C.c_int(), C.c_int()
    ck(cu.cuDeviceGetCount(C.byref(count)))
    names = []
    for index in range(count.value):
        name = C.create_string_buffer(128)
        ck(cu.cuDeviceGet(C.byref(dev), index))
        ck(cu.cuDeviceGetName(name, 128, dev))
        names.append(name.value.decode())
    return names


class Gpu:
    def __init__(self, index=0):
        self.cu = _driver()
        self._downloads = _PinnedDownloads(self.cu)
        self._pin_min = int(float(os.getenv("SYNBIT_PIN_UPLOAD_MB", "16")) * 1024**2) or 1 << 62
        self._pin_lock = threading.Lock()  # one pinned-in-place upload at a time (see _pin_for_upload)
        self.rtc = None
        self._modules = {}  # kernel function -> the module it was loaded from
        self._ck(self.cu.cuInit(0))
        dev = C.c_int()
        self._ck(self.cu.cuDeviceGet(C.byref(dev), index))
        name = C.create_string_buffer(128)
        self._ck(self.cu.cuDeviceGetName(name, 128, dev))
        self.name = name.value.decode()
        self.label = f"gpu:{index}"   # names this card in counters, logs and fault bundles
        major, minor = C.c_int(), C.c_int()
        self._ck(self.cu.cuDeviceGetAttribute(C.byref(major), 75, dev))
        self._ck(self.cu.cuDeviceGetAttribute(C.byref(minor), 76, dev))
        self.arch = f"compute_{major.value}{minor.value}"
        ctx = C.c_void_p()
        self._ck(self.cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev))
        self._ck(self.cu.cuCtxSetCurrent(ctx))

    def _pin_for_upload(self, a):
        """Pin the array where it is, for one synchronous copy: from pinned memory the card's copy
        engine runs at ~22 GB/s, from ordinary memory the driver stages it at 5-7 GB/s. Pinning costs
        ~45% of the copy, so it pays from ~16 MB (SYNBIT_PIN_UPLOAD_MB; 0 turns it off). Returns True
        with `_pin_lock` held and the array registered (the caller unregisters and releases);
        False, nothing held, when the array is small, already pinned, or cannot be registered
        (read-only mapping the driver refuses, already registered by someone else: the plain copy
        is used and gives the same bytes)."""
        if a.nbytes < self._pin_min or _is_pinned(a):
            return False
        if not self._pin_lock.acquire(blocking=False):
            return False  # another thread is mid-upload; do not queue behind it
        flags = 0 if a.flags.writeable else 8  # 8 = read-only mapping
        if self.cu.cuMemHostRegister_v2(a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes), flags):
            self._pin_lock.release()
            return False
        return True

    def _ck(self, code):
        if code:
            msg = C.c_char_p()
            self.cu.cuGetErrorString(code, C.byref(msg))
            raise CudaError(f"CUDA error {code}: {(msg.value or b'?').decode()}")

    def alloc(self, nbytes):
        return Buffer(self, nbytes)

    def compile(self, source, entry, optimise=True):
        """CUDA C++ source -> kernel function handle. No fused multiply-add, so
        float results match the CPU bit for bit."""
        if self.rtc is None:
            self.rtc = _load_nvrtc()
        rtc, prog = self.rtc, C.c_void_p()
        rtc.nvrtcCreateProgram(C.byref(prog), source.encode(), b"k.cu", 0, None, None)
        opts = [f"--gpu-architecture={self.arch}".encode(), b"--fmad=false"]
        arr = (C.c_char_p * len(opts))(*opts)
        result = rtc.nvrtcCompileProgram(prog, len(opts), arr)
        if result:
            n = C.c_size_t()
            rtc.nvrtcGetProgramLogSize(prog, C.byref(n))
            log = C.create_string_buffer(n.value)
            rtc.nvrtcGetProgramLog(prog, log)
            raise CudaError(log.value.decode(errors="replace"))
        n = C.c_size_t()
        rtc.nvrtcGetPTXSize(prog, C.byref(n))
        ptx = C.create_string_buffer(n.value)
        rtc.nvrtcGetPTX(prog, ptx)
        rtc.nvrtcDestroyProgram(C.byref(prog))
        return self.load_ptx(ptx.value, entry, optimise)

    def load_ptx(self, ptx, entry, optimise=True):
        """Load generated PTX directly, without the CUDA C++ compiler."""
        if isinstance(ptx, str):
            ptx = ptx.encode("utf8")
        module, fn = C.c_void_p(), C.c_void_p()
        log = C.create_string_buffer(8192)
        # JIT error buffer, its byte size, and the optimisation level (0 = off)
        options = (C.c_int * 3)(5, 6, 7)
        values = (C.c_void_p * 3)(C.cast(log, C.c_void_p), len(log), 0)
        result = self.cu.cuModuleLoadDataEx(C.byref(module), ptx, 2 if optimise else 3, options, values)
        if result and log.value:
            raise CudaError(log.value.decode(errors="replace"))
        self._ck(result)
        self._ck(self.cu.cuModuleGetFunction(C.byref(fn), module, entry.encode()))
        self._modules[fn.value] = module
        return fn

    def unload(self, fn):
        """Give back the module of a kernel that nothing will launch again."""
        module = self._modules.pop(fn.value, None)
        if module is not None:
            self._ck(self.cu.cuModuleUnload(module))

    def stream(self):
        """A queue of its own: launches on it may overlap launches on other queues.
        It does not wait for the default queue, so sync() first when it must."""
        stream = C.c_void_p()
        self._ck(self.cu.cuStreamCreate(C.byref(stream), 1))  # 1 = CU_STREAM_NON_BLOCKING
        return stream

    def free_stream(self, stream):
        self._ck(self.cu.cuStreamDestroy_v2(stream))

    def launch(self, fn, threads, args, block=256, stream=None):
        """args: ctypes values, or Buffers (passed as device pointers)."""
        values = [a.ptr if isinstance(a, Buffer) else a for a in args]
        params = (C.c_void_p * len(values))(*[C.cast(C.byref(v), C.c_void_p) for v in values])
        grid = int((threads + block - 1) // block)  # ctypes refuses NumPy integers
        self._ck(self.cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, params, None))

    def sync(self):
        self._ck(self.cu.cuCtxSynchronize())

    def sync_stream(self, stream):
        """Wait for the work queued on one stream only, not for other callers' streams."""
        self._ck(self.cu.cuStreamSynchronize(stream))
