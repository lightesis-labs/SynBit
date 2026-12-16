"""Nhân ma trận int8 x int8 -> int32, dùng tensor core khi card có (sm_80 trở lên).

Phép tính là số nguyên nên cộng theo thứ tự nào cũng ra cùng kết quả: đường tensor core và đường NumPy
cho CÙNG từng giá trị (cả khi tràn int32, hai bên đều cuốn vòng). Vì vậy đây là đường mặc định, không phải
lựa chọn làm đổi kết quả. Card không đủ đời (dưới sm_80), không có card, hoặc ma trận quá lớn thì tự lùi
sang đường dot4 rồi NumPy (xem dưới).

    from synbit.int8_matmul import matmul_int8
    c = matmul_int8(a, b)        # a: (M, K) int8, b: (K, N) int8 -> (M, N) int32

Cách làm: mỗi khối 128 luồng tính một ô 64 x 64 qua vùng nhớ chung; mỗi warp tính ô 32 x 32 bằng lệnh
mma.m16n8k32. Đệm số 0 (M, N, K lên bội của 64) và chuyển vị B làm ngay trên card, nên mọi chỉ số trong nhân
đều nằm trong vùng đã đệm và máy chủ không phải sao chép lại. Nhân vẫn kiểm độ dài từng vùng nhớ một lần ở
đầu: sai thì ghi mã lỗi 1 và không đọc/ghi. Không có tensor core thì chạy chương trình SynBit dùng dot4
(CPU/Vulkan/CUDA), rồi mới tới NumPy. Bản f16 (lựa chọn bật khi chạy) ở f16_matmul.py.
Tài liệu: docs/INT8_MATMUL.md.
"""
import ctypes as C
import threading

import numpy as np

MIN_ARCH = 80
MAX_BYTES = 1 << 31          # mỗi vùng nhớ dưới 2 GiB: chỉ số 32 bit đủ dùng

_SOURCE = r"""
#define P 20   // số từ 32 bit mỗi hàng trong vùng nhớ chung (20 thay vì 16: không đụng ngăn nhớ)

// Chép src (sr x sc, byte) vào dst (dr x dc), đệm 0; transpose thì dst[r][c] = src[c][r].
extern "C" __global__ void i8prep(const signed char* src, signed char* dst, unsigned sr, unsigned sc,
                                  unsigned dr, unsigned dc, int transpose, unsigned long long lens,
                                  unsigned long long lend, int* status) {
  unsigned long long n = (unsigned long long)dr * dc;
  if ((unsigned long long)sr * sc > lens || n > lend || (transpose ? (sc > dr || sr > dc) : (sr > dr || sc > dc))) {
    atomicExch(status, 1);
    return;
  }
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned r = (unsigned)(i / dc), c = (unsigned)(i % dc);
  signed char v = 0;
  if (transpose) { if (r < sc && c < sr) v = src[(unsigned long long)c * sc + r]; }
  else           { if (r < sr && c < sc) v = src[(unsigned long long)r * sc + c]; }
  dst[i] = v;
}

// C (M x N, int32) = A (Mp x Kp) * Bt (Np x Kp)^T; Mp, Np, Kp bội của 64. Khối 128 luồng tính ô 64 x 64.
extern "C" __global__ void i8mm(const unsigned* A, const unsigned* B, int* C,
                                unsigned M, unsigned N, unsigned Mp, unsigned Np, unsigned Kp,
                                unsigned long long lenA, unsigned long long lenB,
                                unsigned long long lenC, int* status) {
  if ((unsigned long long)Mp * Kp > lenA || (unsigned long long)Np * Kp > lenB ||
      (unsigned long long)M * N > lenC || M > Mp || N > Np || (Mp & 63) || (Np & 63) || (Kp & 63)) {
    atomicExch(status, 1);
    return;
  }
  __shared__ unsigned sA[64 * P], sB[64 * P];
  unsigned tilesN = Np >> 6;
  unsigned bn = blockIdx.x % tilesN, bm = blockIdx.x / tilesN;
  unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, tig = lane & 3;
  unsigned wm = warp >> 1, wn = warp & 1;
  unsigned W = Kp >> 2;
  int c[2][4][4];
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) for (int e = 0; e < 4; ++e) c[i][j][e] = 0;
  for (unsigned kw = 0; kw < W; kw += 16) {
    for (int i = 0; i < 8; ++i) {
      unsigned idx = t + i * 128, r = idx >> 4, cc = idx & 15;
      sA[r * P + cc] = A[(unsigned long long)(bm * 64 + r) * W + kw + cc];
      sB[r * P + cc] = B[(unsigned long long)(bn * 64 + r) * W + kw + cc];
    }
    __syncthreads();
    for (int ks = 0; ks < 2; ++ks) {
      unsigned a[2][4], b[4][2];
      for (int mi = 0; mi < 2; ++mi) {
        unsigned r0 = (wm * 32 + mi * 16 + g) * P + ks * 8 + tig;
        a[mi][0] = sA[r0]; a[mi][1] = sA[r0 + 8 * P]; a[mi][2] = sA[r0 + 4]; a[mi][3] = sA[r0 + 8 * P + 4];
      }
      for (int nj = 0; nj < 4; ++nj) {
        unsigned r0 = (wn * 32 + nj * 8 + g) * P + ks * 8 + tig;
        b[nj][0] = sB[r0]; b[nj][1] = sB[r0 + 4];
      }
      for (int mi = 0; mi < 2; ++mi) for (int nj = 0; nj < 4; ++nj)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[mi][nj][0]), "+r"(c[mi][nj][1]), "+r"(c[mi][nj][2]), "+r"(c[mi][nj][3])
                     : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[nj][0]), "r"(b[nj][1]));
    }
    __syncthreads();
  }
  for (int mi = 0; mi < 2; ++mi) for (int nj = 0; nj < 4; ++nj) {
    unsigned row = bm * 64 + wm * 32 + mi * 16 + g, col = bn * 64 + wn * 32 + nj * 8 + tig * 2;
    for (int h = 0; h < 2; ++h) {
      unsigned r = row + h * 8;
      if (r < M) {
        if (col < N) C[(unsigned long long)r * N + col] = c[mi][nj][h * 2];
        if (col + 1 < N) C[(unsigned long long)r * N + col + 1] = c[mi][nj][h * 2 + 1];
      }
    }
  }
}
"""

_kernels = {}
_lock = threading.Lock()


def reference(a, b):
    """Bản đối chiếu độc lập: NumPy, cộng int32 cuốn vòng."""
    a, b = _check(a, b)
    return a.astype(np.int32) @ b.astype(np.int32)


def _check(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != np.int8 or b.dtype != np.int8:
        raise TypeError("matmul_int8 nhận mảng int8")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"hình không khớp: {a.shape} và {b.shape}")
    return a, b


_PORTABLE = """
def mm(i: index, a: u32s, bt: u32s, c: i32s, n: i32, w: i32):
    row = i // n
    col = i - row * n
    acc = 0
    for t in range(w):
        acc = acc + dot4(a[row * w + t], bt[col * w + t])
    c[i] = acc
"""
_program = []


def portable(a, b, backend):
    """Cùng phép nhân bằng chương trình SynBit thường dùng dot4 (4 tích 8 bit mỗi lệnh): chạy trên mọi
    đường của SynBit ('cpu', 'vulkan', 'gpu'), kết quả vẫn giống từng giá trị. Mỗi luồng một ô kết quả."""
    from . import rust_core
    a, b = _check(a, b)
    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0 or k == 0:
        return np.zeros((m, n), np.int32)
    if m * n >= 1 << 31 or max(m, n) * ((k + 3) // 4) >= 1 << 31:
        return reference(a, b)
    kp = -(-k // 4) * 4
    pa = np.zeros((m, kp), np.int8)
    pa[:, :k] = a
    pb = np.zeros((n, kp), np.int8)
    pb[:, :k] = b.T
    if not _program:
        _program.append(rust_core.compile_source(_PORTABLE))
    out = np.zeros(m * n, np.uint32)
    rust_core.run(_program[0], m * n, scalars=[n, kp // 4],
                  arrays=[pa.view(np.uint32).reshape(-1), pb.view(np.uint32).reshape(-1), out], backend=backend)
    return out.view(np.int32).reshape(m, n)


def tensor_core_ready(gpu):
    return int(gpu.arch.split("_")[1]) >= MIN_ARCH


def _kernels_for(gpu):
    with _lock:
        key = id(gpu)
        if key not in _kernels:
            _kernels[key] = (gpu, gpu.compile(_SOURCE, "i8mm"), gpu.compile(_SOURCE, "i8prep"))
        return _kernels[key][1:]


def matmul_int8(a, b, gpu=None, backend="auto"):
    """a (M, K) int8 @ b (K, N) int8 -> (M, N) int32, mọi đường cho cùng từng giá trị.

    backend "auto": tensor core nếu có card CUDA sm_80+ (`gpu`: một synbit.cuda.Gpu, không đưa thì tự mở
    card đầu tiên); không thì ma trận hợp tác của Vulkan (cùng phần cứng, mọi hãng có
    VK_KHR_cooperative_matrix); không thì chương trình SynBit dùng dot4 trên đường tốt nhất có (card
    Vulkan/CUDA, hay CPU); không chạy được nữa thì NumPy. "tensor", "coop", "cpu", "vulkan", "gpu" ép một
    đường (lỗi nếu không có); "numpy" là bản đối chiếu."""
    a, b = _check(a, b)
    if backend == "numpy":
        return reference(a, b)
    if backend == "coop":
        return _coop(a, b)
    if backend not in ("auto", "tensor"):
        return portable(a, b, backend)
    if backend == "auto":
        try:
            return _tensor(a, b, gpu)
        except _NoTensorCore:
            pass
        try:
            return _coop(a, b)
        except _NoCoop:
            pass
        try:
            return portable(a, b, "auto")
        except Exception:
            return reference(a, b)
    return _tensor(a, b, gpu)


class _NoTensorCore(RuntimeError):
    pass


class _NoCoop(RuntimeError):
    """Máy này không chạy được đường ma trận hợp tác Vulkan (không card/thiếu tính năng/quá lớn)."""


def _coop_lib():
    from . import rust_core
    try:
        lib = rust_core._load()
        fn = lib.synbit_coop_matmul_i8
    except (OSError, AttributeError) as e:   # chưa dựng lõi Rust, hay lõi cũ chưa có hàm này
        raise _NoCoop(f"lõi Rust không có đường ma trận hợp tác: {e}") from e
    if not getattr(lib, "_coop_typed", False):
        lib.synbit_coop_ready.argtypes = [C.c_int32, C.POINTER(C.c_int32)]
        lib.synbit_coop_ready.restype = C.c_void_p
        fn.argtypes = [C.c_int32, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p]
        fn.restype = C.c_void_p
        lib._coop_typed = True
    return lib


def _text(lib, ptr):
    try:
        return C.string_at(ptr).decode("utf8", "replace")
    finally:
        lib.synbit_free(ptr)


def coop_ready(device=-1):
    """Tên card chạy được ma trận hợp tác int8 của Vulkan (device -1: card đầu tiên dùng được), hay None."""
    try:
        lib = _coop_lib()
    except _NoCoop:
        return None
    ok = C.c_int32(0)
    text = _text(lib, lib.synbit_coop_ready(device, C.byref(ok)))
    return text if ok.value else None


def _coop(a, b, device=-1):
    """Ma trận hợp tác Vulkan (lõi Rust: `rust/src/coop.rs`). Chỉ lỗi "không hỗ trợ" mới thành _NoCoop;
    lỗi khi đã chạy được thì nêu ra, không âm thầm đổi đường."""
    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0 or k == 0:
        return np.zeros((m, n), np.int32)
    mp, np_, kp = -(-m // 64) * 64, -(-n // 64) * 64, -(-k // 32) * 32
    if max(mp * kp, np_ * kp, mp * np_ * 4) >= MAX_BYTES:
        raise _NoCoop("ma trận quá lớn cho chỉ số 32 bit")
    lib = _coop_lib()
    ok = C.c_int32(0)
    name = _text(lib, lib.synbit_coop_ready(device, C.byref(ok)))
    if not ok.value:
        raise _NoCoop(name)
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    c = np.empty((m, n), np.int32)
    err = lib.synbit_coop_matmul_i8(device, a.ctypes.data, b.ctypes.data, m, n, k, c.ctypes.data)
    if err:
        raise RuntimeError(f"ma trận hợp tác Vulkan: {_text(lib, err)}")
    return c


def _tensor(a, b, gpu):
    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0 or k == 0:
        return np.zeros((m, n), np.int32)
    mp, np_, kp = (-(-x // 64) * 64 for x in (m, n, k))
    if max(mp * kp, np_ * kp, m * n * 4) >= MAX_BYTES:
        raise _NoTensorCore("ma trận quá lớn cho chỉ số 32 bit")
    if gpu is None:
        gpu = _default_gpu()
    if gpu is None or not tensor_core_ready(gpu):
        raise _NoTensorCore("không có card CUDA sm_80 trở lên")
    from .cuda import CudaError
    mm, prep = _kernels_for(gpu)
    raw_a, raw_b = gpu.alloc(m * k), gpu.alloc(k * n)
    da, db = gpu.alloc(mp * kp), gpu.alloc(np_ * kp)
    dc, ds = gpu.alloc(m * n * 4), gpu.alloc(4)
    u32, u64 = C.c_uint32, C.c_uint64
    try:
        raw_a.upload(np.ascontiguousarray(a))
        raw_b.upload(np.ascontiguousarray(b))
        ds.zero()
        # B se chuyển vị và đệm trên card (NumPy chuyển vị mảng int8 chậm: ~110 ms ở 4096 x 4096)
        gpu.launch(prep, mp * kp, [raw_a, da, u32(m), u32(k), u32(mp), u32(kp), C.c_int(0),
                                   u64(m * k), u64(mp * kp), ds])
        gpu.launch(prep, np_ * kp, [raw_b, db, u32(k), u32(n), u32(np_), u32(kp), C.c_int(1),
                                    u64(k * n), u64(np_ * kp), ds])
        blocks = (mp // 64) * (np_ // 64)
        gpu.launch(mm, blocks * 128, [da, db, dc, u32(m), u32(n), u32(mp), u32(np_), u32(kp),
                                      u64(mp * kp), u64(np_ * kp), u64(m * n), ds], block=128)
        gpu.sync()
        if int(ds.download(1, np.int32)[0]):
            raise CudaError("nhân int8 từ chối kích thước vùng nhớ")
        return dc.download(m * n, np.int32).reshape(m, n).copy()
    finally:
        for buf in (raw_a, raw_b, da, db, dc, ds):
            buf.free()


_gpu = []


def _default_gpu():
    with _lock:
        if not _gpu:
            try:
                from .cuda import Gpu
                _gpu.append(Gpu())
            except Exception:
                _gpu.append(None)
        return _gpu[0]
