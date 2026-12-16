"""Nhân ma trận f16 x f16 -> f32 bằng tensor core (CUDA sm_80 trở lên). LỰA CHỌN BẬT KHI CHẠY, không phải mặc định.

Khác với int8 (xem int8_matmul.py), số thực không cho cùng kết quả mọi nơi: tensor core cộng các tích theo
thứ tự và độ chính xác riêng của phần cứng, nên từng giá trị có thể lệch vài đơn vị cuối so với NumPy hay CPU.
Theo quy tắc dự án, tăng tốc làm đổi kết quả chỉ được là lựa chọn lúc chạy và không bao giờ lưu trong chương
trình. Vì vậy:
  - phải gọi rõ `matmul_f16` (không có đường "tự động" nào rơi vào đây);
  - không có card sm_80+ thì báo lỗi, KHÔNG âm thầm đổi sang CPU (kết quả sẽ khác mà người dùng không biết);
  - cùng card, cùng cỡ, cùng dữ liệu thì chạy lại cho CÙNG từng bit (nhân cố định thứ tự cộng, không dùng
    cộng nguyên tử); chỉ khác giữa các đời card/CPU.
Các tích f16 x f16 tính đúng trong f32; sai lệch chỉ đến từ cách cộng. Nếu dữ liệu là số nguyên nhỏ (tổng
dưới 2^24) thì mọi cách cộng đều đúng và kết quả khớp NumPy từng bit (kiểm thử dùng điều này).

    from synbit.f16_matmul import matmul_f16, reference
    c = matmul_f16(a, b)        # a: (M, K) float16, b: (K, N) float16 -> (M, N) float32

Cách làm giống nhân int8: khối 128 luồng tính ô 64 x 64, vùng nhớ chung đệm 20 từ mỗi hàng, lệnh
mma.m16n8k16 (A, B dạng f16, cộng f32); đệm số 0 và chuyển vị B làm ngay trên card; kết quả cắt đúng M x N.
Nhân kiểm độ dài từng vùng nhớ một lần ở đầu, sai thì ghi mã lỗi 1 và không đọc/ghi. Tài liệu: docs/INT8_MATMUL.md.
"""
import ctypes as C
import threading

import numpy as np

from .int8_matmul import MAX_BYTES, MIN_ARCH, tensor_core_ready  # noqa: F401  (dùng chung ngưỡng)

_SOURCE = r"""
#define P 20   // số từ 32 bit mỗi hàng trong vùng nhớ chung (20 thay vì 16: không đụng ngăn nhớ)

// Chép src (sr x sc, f16) vào dst (dr x dc), đệm 0; transpose thì dst[r][c] = src[c][r].
extern "C" __global__ void f16prep(const unsigned short* src, unsigned short* dst, unsigned sr, unsigned sc,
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
  unsigned short v = 0;
  if (transpose) { if (r < sc && c < sr) v = src[(unsigned long long)c * sc + r]; }
  else           { if (r < sr && c < sc) v = src[(unsigned long long)r * sc + c]; }
  dst[i] = v;
}

// C (M x N, f32) = A (Mp x Kp) * Bt (Np x Kp)^T; Mp, Np, Kp bội của 64 (Kp tính theo phần tử f16).
extern "C" __global__ void f16mm(const unsigned* A, const unsigned* B, float* C,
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
  unsigned W = Kp >> 1;   // từ 32 bit mỗi hàng (2 phần tử f16 mỗi từ)
  float c[2][4][4];
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) for (int e = 0; e < 4; ++e) c[i][j][e] = 0.f;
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
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[mi][nj][0]), "+f"(c[mi][nj][1]), "+f"(c[mi][nj][2]), "+f"(c[mi][nj][3])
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


class NoTensorCore(RuntimeError):
    """Không có card CUDA sm_80+ (hoặc ma trận quá lớn): đường f16 không có nơi chạy khác."""


def _check(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != np.float16 or b.dtype != np.float16:
        raise TypeError("matmul_f16 nhận mảng float16")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"hình không khớp: {a.shape} và {b.shape}")
    return a, b


def reference(a, b):
    """Bản đối chiếu độc lập: NumPy, cộng float64 rồi làm tròn về f32 (gần giá trị đúng nhất có thể)."""
    a, b = _check(a, b)
    return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)


def error_bound(a, b):
    """Cận sai số cho từng ô: cộng K số hạng trong f32 lệch không quá K * 2^-24 * tổng |tích|."""
    a, b = _check(a, b)
    k = a.shape[1]
    return (np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64))) * (max(k, 1) * 2.0 ** -23)


def _kernels_for(gpu):
    with _lock:
        key = id(gpu)
        if key not in _kernels:
            _kernels[key] = (gpu, gpu.compile(_SOURCE, "f16mm"), gpu.compile(_SOURCE, "f16prep"))
        return _kernels[key][1:]


def matmul_f16(a, b, gpu=None):
    """a (M, K) float16 @ b (K, N) float16 -> (M, N) float32 bằng tensor core. Chỉ CUDA sm_80+.

    Kết quả có thể lệch NumPy vài đơn vị cuối (xem `error_bound`); cùng card thì lặp lại giống từng bit."""
    a, b = _check(a, b)
    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0 or k == 0:
        return np.zeros((m, n), np.float32)
    mp, np_, kp = (-(-x // 64) * 64 for x in (m, n, k))
    if max(mp * kp * 2, np_ * kp * 2, m * n * 4) >= MAX_BYTES:
        raise NoTensorCore("ma trận quá lớn cho chỉ số 32 bit")
    if gpu is None:
        from .int8_matmul import _default_gpu
        gpu = _default_gpu()
    if gpu is None or not tensor_core_ready(gpu):
        raise NoTensorCore("không có card CUDA sm_80 trở lên")
    from .cuda import CudaError
    mm, prep = _kernels_for(gpu)
    raw_a, raw_b = gpu.alloc(m * k * 2), gpu.alloc(k * n * 2)
    da, db = gpu.alloc(mp * kp * 2), gpu.alloc(np_ * kp * 2)
    dc, ds = gpu.alloc(m * n * 4), gpu.alloc(4)
    u32, u64 = C.c_uint32, C.c_uint64
    try:
        raw_a.upload(np.ascontiguousarray(a))
        raw_b.upload(np.ascontiguousarray(b))
        ds.zero()
        gpu.launch(prep, mp * kp, [raw_a, da, u32(m), u32(k), u32(mp), u32(kp), C.c_int(0),
                                   u64(m * k), u64(mp * kp), ds])
        gpu.launch(prep, np_ * kp, [raw_b, db, u32(k), u32(n), u32(np_), u32(kp), C.c_int(1),
                                    u64(k * n), u64(np_ * kp), ds])
        blocks = (mp // 64) * (np_ // 64)
        gpu.launch(mm, blocks * 128, [da, db, dc, u32(m), u32(n), u32(mp), u32(np_), u32(kp),
                                      u64(mp * kp), u64(np_ * kp), u64(m * n), ds], block=128)
        gpu.sync()
        if int(ds.download(1, np.int32)[0]):
            raise CudaError("nhân f16 từ chối kích thước vùng nhớ")
        return dc.download(m * n, np.float32).reshape(m, n).copy()
    finally:
        for buf in (raw_a, raw_b, da, db, dc, ds):
            buf.free()
